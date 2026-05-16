"""
api/app.py — FastAPI server per Hedge AI ML backend.

Espone il modello addestrato (HedgeAIModel) come REST API consumata
dal frontend React tramite MlApiService.ts.

Endpoint
────────
  GET  /health          — liveness check
  GET  /model/info      — info sui modelli caricati
  POST /predict         — predice regime + return + vol da feature di mercato
  POST /predict/live    — versione semplificata: accetta solo price series raw

Avvio
─────
  python3 api/app.py
  # oppure in prod:
  uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Aggiunge root del progetto al path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.ml.model_v3  import HedgeAIModelV3 as HedgeAIModel, MODELS_DIR
from src.ml.garch_fit import fit_garch, log_returns
from src.ml.features_v2 import build_features_v2, STATE_FEATURES_V2
from src.ml.transitions import validate_raw_df

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ─── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "Hedge AI — ML API",
    description = "Commodity hedging regime classifier + return/volatility predictor (v3 final)",
    version     = "3.0.0",
)

# CORS: permette al frontend React (localhost:5173/5174) di chiamare l'API
app.add_middleware(
    CORSMiddleware,
    allow_origins     = [
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:5175",
    ],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ─── Caricamento modello (singleton) ─────────────────────────────────────────

_model: Optional[HedgeAIModel] = None
_model_loaded_at: float        = 0.0
_model_info: Dict              = {}


def get_model() -> HedgeAIModel:
    global _model, _model_loaded_at, _model_info
    if _model is None:
        logger.info(f"Carico HedgeAIModel da {MODELS_DIR} ...")
        t0 = time.time()
        try:
            _model = HedgeAIModel.load(MODELS_DIR)
            _model_loaded_at = time.time()
            elapsed = _model_loaded_at - t0

            feat_path = MODELS_DIR / "feature_names.json"
            import json
            meta = json.loads(feat_path.read_text()) if feat_path.exists() else {}

            _model_info = {
                "classes":           _model.regime_clf.classes_,
                "strategy_classes":  _model.strategy_clf.classes_,
                "n_features":        len(_model.regime_clf.feature_names),
                "feature_names":     _model.regime_clf.feature_names,
                "loaded_in_s":       round(elapsed, 2),
                "version":           "final_v3",
            }
            logger.info(f"Modello v3 caricato in {elapsed:.2f}s — "
                        f"regime: {_model.regime_clf.classes_}  "
                        f"strategy: {_model.strategy_clf.classes_}")
        except Exception as e:
            logger.error(f"Impossibile caricare il modello: {e}")
            raise HTTPException(status_code=503, detail=f"Modello non disponibile: {e}")
    return _model


# ─── Pydantic models ──────────────────────────────────────────────────────────

class OHLCVBar(BaseModel):
    date:           str
    open:           float
    high:           float
    low:            float
    close:          float
    volume:         float = 0.0
    open_interest:  float = 0.0


class PredictRequest(BaseModel):
    """
    Request per /predict/live — accetta una serie OHLCV raw.
    Il backend calcola le feature, poi chiama il modello.
    """
    bars:      List[OHLCVBar]  = Field(..., min_length=65, description="Serie storica OHLCV (min 65 barre)")
    commodity: str             = Field(default="UNKNOWN", description="Ticker / nome commodity")


class FeatureRequest(BaseModel):
    """
    Request avanzata per /predict — accetta le feature già calcolate.
    Usata internamente o da client avanzati.
    """
    features: Dict[str, float] = Field(..., description="Mappa feature_name → valore")


class PredictResponse(BaseModel):
    # Regime
    regime:             str
    regime_confidence:  float
    proba_BULL:         float
    proba_BEAR:         float
    proba_HIGH_VOL:     float
    proba_SIDEWAYS:     float
    # Return forward 20gg
    return_pred:        float
    return_lower:       float
    return_upper:       float
    # Volatilità forward 20gg
    vol_pred:           float
    # Hedge score (0-100)
    hedge_score:        float
    # Strategia ottimale predetta dal modello ML
    strategy_recommendation: str   = "COLLAR"
    strategy_confidence:     float = 0.0
    strategy_scores:         Dict[str, float] = {}
    # GARCH summary (calcolato lato API)
    garch_annualized_vol:  float
    garch_persistence:     float
    garch_half_life:       float
    # Meta
    commodity:          str
    n_bars_used:        int
    model_version:      str = "final_v3"


class HealthResponse(BaseModel):
    status:       str
    model_ready:  bool
    uptime_s:     float


# ─── Utility ─────────────────────────────────────────────────────────────────

_start_time = time.time()


def _bars_to_df(bars: List[OHLCVBar]) -> pd.DataFrame:
    """Converte lista di OHLCVBar in DataFrame compatibile con validate_raw_df."""
    records = [b.model_dump() for b in bars]
    df = pd.DataFrame(records)
    return validate_raw_df(df)


def _build_single_row_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Calcola le feature per l'ultima riga del DataFrame.
    Include le 4 feature estese richieste dal classificatore fine-grained:
      sharpe_120d, price_ma120_ratio, vol_hist_120d, vol_term_struct
    """
    df_feat = build_features_v2(df_raw)

    # Extended features (same as train.py build_dataset)
    close_s  = df_feat["close"].astype(float)
    logret_s = df_feat["ret_1d"].fillna(0.0)
    mu_120   = logret_s.rolling(120, min_periods=60).mean()
    std_120  = logret_s.rolling(120, min_periods=60).std().replace(0, float("nan"))
    df_feat["sharpe_120d"]       = (mu_120 - 0.035 / 252) / std_120 * np.sqrt(252)
    df_feat["price_ma120_ratio"] = close_s / close_s.rolling(120, min_periods=60).mean() - 1.0
    df_feat["vol_hist_120d"]     = logret_s.rolling(120, min_periods=60).std() * np.sqrt(252)
    df_feat["vol_term_struct"]   = (
        df_feat["vol_hist_20d"] / df_feat["vol_hist_60d"].replace(0, float("nan"))
    ).clip(0.3, 3.0)

    feat_cols = [f for f in STATE_FEATURES_V2 if f in df_feat.columns]
    last_valid = df_feat[feat_cols].dropna(how="all")
    if last_valid.empty:
        raise ValueError("Non abbastanza dati per calcolare le feature.")
    return df_feat.iloc[[-1]]  # ultima riga


def _align_features(df: pd.DataFrame, expected_features: list[str]) -> pd.DataFrame:
    """
    Allinea il DataFrame alle feature attese dal modello.
    Le colonne mancanti (es. cross-commodity non disponibili) vengono aggiunte con NaN;
    il SimpleImputer nella pipeline le imputerà con la mediana del training set.
    """
    for col in expected_features:
        if col not in df.columns:
            df[col] = float('nan')
    return df[expected_features]


def _safe_float(val, default: float = 0.0) -> float:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    return float(val)


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    model_ready = _model is not None
    # Prova a caricare il modello se non ancora caricato
    try:
        get_model()
        model_ready = True
    except Exception:
        pass
    return HealthResponse(
        status      = "ok" if model_ready else "degraded",
        model_ready = model_ready,
        uptime_s    = round(time.time() - _start_time, 1),
    )


@app.get("/model/info", tags=["System"])
def model_info():
    get_model()  # assicura caricamento
    return {
        "status":        "loaded",
        "loaded_at":     _model_loaded_at,
        "info":          _model_info,
        "models_dir":    str(MODELS_DIR),
    }


@app.post("/predict/live", response_model=PredictResponse, tags=["Prediction"])
def predict_live(req: PredictRequest):
    """
    Endpoint principale. Accetta una serie OHLCV (min 65 barre),
    calcola le feature internamente e restituisce la predizione completa.

    Il frontend passa le ultime N barre di prezzo per la commodity dell'esposizione.
    """
    model = get_model()

    # 1. Converti in DataFrame
    try:
        df_raw = _bars_to_df(req.bars)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Dati OHLCV non validi: {e}")

    if len(df_raw) < 65:
        raise HTTPException(status_code=422, detail="Servono almeno 65 barre OHLCV.")

    # 2. Feature engineering
    try:
        df_feat = _build_single_row_features(df_raw)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Feature engineering fallito: {e}")

    # 3. Allinea le feature al feature set del modello (padding NaN per colonne mancanti)
    df_feat = _align_features(df_feat, model.regime_clf.feature_names)

    # 4. Predizione
    try:
        preds = model.predict(df_feat)
        row   = preds.iloc[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore predizione: {e}")

    # 4. GARCH sulla serie chiusa
    try:
        garch = fit_garch(df_raw["close"].values)
    except Exception:
        from src.ml.garch_fit import _fallback
        rets  = log_returns(df_raw["close"].values)
        garch = _fallback(rets, 252)

    # 5. Probabilità regime per classe
    regime_classes = model.regime_clf.classes_
    proba_map      = {cls: _safe_float(row.get(f"proba_{cls}", 0.0)) for cls in regime_classes}

    # 6. Strategia raccomandata — usa il classificatore fine-grained (5 classi) se disponibile
    strategy_rec  = str(row.get("strategy_pred", "COLLAR"))
    strategy_conf = _safe_float(row.get("strategy_confidence", 0.0))
    strategy_scores: Dict[str, float] = {}

    _FINE_STRATEGIES = ["SHORT_HEDGE", "PROTECTIVE_PUT", "COVERED_CALL", "COLLAR", "FORWARD_SWAP"]
    _fine_available  = model.fine_strategy_clf is not None if hasattr(model, "fine_strategy_clf") else False
    _score_classes   = _FINE_STRATEGIES if _fine_available else list(model.strategy_clf.classes_)
    for cls in _score_classes:
        strategy_scores[cls] = _safe_float(row.get(f"score_{cls}", 0.0))

    return PredictResponse(
        regime              = str(row.get("regime_pred", "SIDEWAYS")),
        regime_confidence   = _safe_float(row.get("regime_confidence", 0.5)),
        proba_BULL          = proba_map.get("BULL",     0.25),
        proba_BEAR          = proba_map.get("BEAR",     0.25),
        proba_HIGH_VOL      = proba_map.get("HIGH_VOL", 0.25),
        proba_SIDEWAYS      = proba_map.get("SIDEWAYS", 0.25),
        return_pred         = _safe_float(row.get("return_pred",  0.0)),
        return_lower        = _safe_float(row.get("return_lower", -0.05)),
        return_upper        = _safe_float(row.get("return_upper",  0.05)),
        vol_pred            = _safe_float(row.get("vol_pred", garch.annualized_vol)),
        hedge_score         = _safe_float(row.get("hedge_score", 50.0)),
        strategy_recommendation = strategy_rec,
        strategy_confidence     = strategy_conf,
        strategy_scores         = strategy_scores,
        garch_annualized_vol = garch.annualized_vol,
        garch_persistence    = garch.persistence,
        garch_half_life      = garch.half_life,
        commodity            = req.commodity,
        n_bars_used          = len(df_raw),
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_features(req: FeatureRequest):
    """
    Endpoint avanzato: accetta le feature già calcolate (mappa nome→valore).
    Utile per client che pre-calcolano le feature o per testing.
    """
    model = get_model()

    df = pd.DataFrame([req.features])
    df = _align_features(df, model.regime_clf.feature_names)
    try:
        preds = model.predict(df)
        row   = preds.iloc[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore predizione: {e}")

    regime_classes = model.regime_clf.classes_
    proba_map      = {cls: _safe_float(row.get(f"proba_{cls}", 0.0)) for cls in regime_classes}

    strategy_rec  = str(row.get("strategy_pred", "COLLAR"))
    strategy_conf = _safe_float(row.get("strategy_confidence", 0.0))
    _fine_available   = model.fine_strategy_clf is not None if hasattr(model, "fine_strategy_clf") else False
    _score_classes    = ["SHORT_HEDGE", "PROTECTIVE_PUT", "COVERED_CALL", "COLLAR", "FORWARD_SWAP"] if _fine_available else list(model.strategy_clf.classes_)
    strategy_scores: Dict[str, float] = {
        cls: _safe_float(row.get(f"score_{cls}", 0.0))
        for cls in _score_classes
    }

    return PredictResponse(
        regime              = str(row.get("regime_pred", "SIDEWAYS")),
        regime_confidence   = _safe_float(row.get("regime_confidence", 0.5)),
        proba_BULL          = proba_map.get("BULL",     0.25),
        proba_BEAR          = proba_map.get("BEAR",     0.25),
        proba_HIGH_VOL      = proba_map.get("HIGH_VOL", 0.25),
        proba_SIDEWAYS      = proba_map.get("SIDEWAYS", 0.25),
        return_pred         = _safe_float(row.get("return_pred",  0.0)),
        return_lower        = _safe_float(row.get("return_lower", -0.05)),
        return_upper        = _safe_float(row.get("return_upper",  0.05)),
        vol_pred            = _safe_float(row.get("vol_pred", 0.25)),
        hedge_score         = _safe_float(row.get("hedge_score", 50.0)),
        strategy_recommendation = strategy_rec,
        strategy_confidence     = strategy_conf,
        strategy_scores         = strategy_scores,
        garch_annualized_vol = _safe_float(req.features.get("vol_garch_ann", 0.25)),
        garch_persistence    = 0.95,
        garch_half_life      = 14.0,
        commodity            = "UNKNOWN",
        n_bars_used          = 0,
    )


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("Avvio Hedge AI ML API su http://localhost:8000")
    logger.info("Docs: http://localhost:8000/docs")
    uvicorn.run(
        "api.app:app",
        host     = "0.0.0.0",
        port     = 8000,
        reload   = False,
        log_level= "info",
    )
