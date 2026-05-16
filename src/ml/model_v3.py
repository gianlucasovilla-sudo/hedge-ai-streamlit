"""
model_v3.py — Loaders per i modelli Hedge AI v3 (train_final.py format).

I modelli v3 usano LightGBM + XGBoost con un formato joblib diverso
rispetto ai modelli v1/v2 (XGBoost puro con Pipeline sklearn).
Questo modulo espone HedgeAIModelV3 con la stessa interfaccia di
HedgeAIModel, compatibile con api/app.py senza modifiche alla logica.

Classi strategia (3 macro):
  HEDGE_STRONG  → SHORT_HEDGE, PROTECTIVE_PUT, TAIL_HEDGE
  HEDGE_PARTIAL → COLLAR, COVERED_CALL
  HOLD          → BUFFER, COLLAR_BUFFER  (raro / non sempre presente)

Classi regime (4):
  BULL | BEAR | HIGH_VOL | SIDEWAYS
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import joblib

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


# ─── Regime Classifier V3 ────────────────────────────────────────────────────

class RegimeCLFV3:
    """
    Wrapper per RegimeCLF (train_final.py).
    Formato pickle: {"lgb", "cal", "imp", "le", "feats", "cls"}
    """

    def __init__(self) -> None:
        self.lgb           = None
        self.cal           = None   # CalibratedClassifierCV (isotonic) — opzionale
        self.imp           = None   # SimpleImputer
        self.le            = None   # LabelEncoder
        self.feature_names: List[str] = []
        self.classes_:      List[str] = []

    @classmethod
    def load(cls, path: Path) -> "RegimeCLFV3":
        d = joblib.load(path)
        obj = cls.__new__(cls)
        obj.lgb           = d["lgb"]
        obj.cal           = d.get("cal")
        obj.imp           = d["imp"]
        obj.le            = d["le"]
        obj.feature_names = d["feats"]
        obj.classes_      = d["cls"]
        logger.info(f"RegimeCLFV3 caricato — {len(obj.feature_names)} feature  classi: {obj.classes_}")
        return obj

    def _proba(self, Xi: np.ndarray) -> np.ndarray:
        if self.cal is not None:
            return self.cal.predict_proba(Xi)
        return self.lgb.predict_proba(Xi)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        f   = [c for c in self.feature_names if c in df.columns]
        Xi  = self.imp.transform(df[f].values.astype(np.float32))
        p   = self._proba(Xi)
        lbl = self.le.inverse_transform(np.argmax(p, axis=1))

        out = pd.DataFrame({"regime_pred": lbl}, index=df.index)
        for i, c in enumerate(self.classes_):
            out[f"proba_{c}"] = p[:, i]
        out["regime_confidence"] = p.max(axis=1)
        return out


# ─── Return Predictor V3 ─────────────────────────────────────────────────────

class ReturnPREDV3:
    """
    Wrapper per ReturnPRED (train_final.py).
    Formato pickle: {"gm", "rm", "imp", "feats", "std"}
    Usa within-commodity rank target + blending regime-condizionale 50/50.
    """

    def __init__(self) -> None:
        self.global_mdl             = None
        self.regime_mdls: Dict[str, Any] = {}
        self.imp                    = None
        self.feature_names:  List[str] = []
        self._std: float            = 0.1

    @classmethod
    def load(cls, path: Path) -> "ReturnPREDV3":
        d = joblib.load(path)
        obj = cls.__new__(cls)
        obj.global_mdl    = d["gm"]
        obj.regime_mdls   = d.get("rm", {})
        obj.imp           = d["imp"]
        obj.feature_names = d["feats"]
        obj._std          = d.get("std", 0.1)
        logger.info(f"ReturnPREDV3 caricato — {len(obj.feature_names)} feature  "
                    f"regime models: {list(obj.regime_mdls.keys())}")
        return obj

    def predict(self, df: pd.DataFrame, rcol: str = "regime_adaptive") -> pd.DataFrame:
        f   = [c for c in self.feature_names if c in df.columns]
        Xi  = self.imp.transform(df[f].values.astype(np.float32))
        yh  = self.global_mdl.predict(Xi).copy()

        # Blending 50/50 con modello regime-condizionale (se disponibile)
        if rcol in df.columns and self.regime_mdls:
            for regime, m in self.regime_mdls.items():
                mask = (df[rcol] == regime).values
                if mask.any():
                    yh[mask] = 0.5 * yh[mask] + 0.5 * m.predict(Xi[mask])

        z = 1.645  # intervallo confidenza 90%
        return pd.DataFrame({
            "return_pred":  yh,
            "return_lower": yh - z * self._std,
            "return_upper": yh + z * self._std,
        }, index=df.index)


# ─── Volatility Predictor V3 ─────────────────────────────────────────────────

class VolPREDV3:
    """
    Wrapper per VolPRED (train_final.py).
    Formato pickle: {"mdl", "imp", "feats"}
    Target: log1p(fwd_vol_20d) — output in scala originale (expm1).
    """

    def __init__(self) -> None:
        self.mdl            = None
        self.imp            = None
        self.feature_names: List[str] = []

    @classmethod
    def load(cls, path: Path) -> "VolPREDV3":
        d = joblib.load(path)
        obj = cls.__new__(cls)
        obj.mdl           = d["mdl"]
        obj.imp           = d["imp"]
        obj.feature_names = d["feats"]
        logger.info(f"VolPREDV3 caricato — {len(obj.feature_names)} feature")
        return obj

    def predict(self, df: pd.DataFrame) -> pd.Series:
        f   = [c for c in self.feature_names if c in df.columns]
        Xi  = self.imp.transform(df[f].values.astype(np.float32))
        return pd.Series(np.expm1(self.mdl.predict(Xi)), index=df.index, name="vol_pred")


# ─── Strategy Classifier V3 ──────────────────────────────────────────────────

class StrategyCLFV3:
    """
    Wrapper per StrategyCLF (train_final.py).
    Formato pickle: {"lgb", "xgb", "imp", "le", "feats", "cls", "pidx"}

    3 macro-classi:
      HEDGE_STRONG  → SHORT_HEDGE / PROTECTIVE_PUT / TAIL_HEDGE
      HEDGE_PARTIAL → COLLAR / COVERED_CALL
      HOLD          → BUFFER / COLLAR_BUFFER

    Ensemble LightGBM + XGBoost con Focal loss + SMOTE.
    """

    def __init__(self) -> None:
        self.lgb             = None
        self.xgb             = None
        self.imp             = None
        self.le              = None
        self.feature_names:  List[str] = []
        self.classes_:       List[str] = []
        self._partial_idx:   int = 0

    @classmethod
    def load(cls, path: Path) -> "StrategyCLFV3":
        d = joblib.load(path)
        obj = cls.__new__(cls)
        obj.lgb           = d["lgb"]
        obj.xgb           = d["xgb"]
        obj.imp           = d["imp"]
        obj.le            = d["le"]
        obj.feature_names = d["feats"]
        obj.classes_      = d["cls"]
        obj._partial_idx  = d.get("pidx", 0)
        logger.info(f"StrategyCLFV3 caricato — classi: {obj.classes_}")
        return obj

    def _proba(self, Xi: np.ndarray) -> np.ndarray:
        pl = self.lgb.predict_proba(Xi)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            px = self.xgb.predict_proba(Xi)
        return 0.5 * pl + 0.5 * px

    def predict(self, df: pd.DataFrame, min_conf: float = 0.33) -> pd.DataFrame:
        f    = [c for c in self.feature_names if c in df.columns]
        Xi   = self.imp.transform(df[f].values.astype(np.float32))
        p    = self._proba(Xi)
        idx  = np.argmax(p, axis=1)
        conf = p.max(axis=1)
        idx[conf < min_conf] = self._partial_idx  # fallback HEDGE_PARTIAL
        lbl  = self.le.inverse_transform(idx)

        out = pd.DataFrame({"strategy_pred": lbl}, index=df.index)
        for i, c in enumerate(self.classes_):
            out[f"score_{c}"] = np.round(p[:, i] * 100, 1)
        out["strategy_confidence"] = np.round(conf, 4)
        return out


# ─── Fine-grained Strategy Classifier (5-class, train.py) ───────────────────

class HedgeStrategyFineCLF:
    """
    Loads hedge_strategy_clf.pkl produced by train.py.
    Format: {"model": sklearn/xgb estimator, "label_encoder": LabelEncoder}
    Outputs 5 fine-grained strategies: SHORT_HEDGE, PROTECTIVE_PUT,
    COVERED_CALL, COLLAR, FORWARD_SWAP.
    """

    STRATEGY_NAMES = {
        0: "SHORT_HEDGE",
        1: "PROTECTIVE_PUT",
        2: "COVERED_CALL",
        3: "COLLAR",
        4: "FORWARD_SWAP",
    }

    def __init__(self) -> None:
        self.model          = None
        self.le             = None
        self.feature_names: List[str] = []
        self.classes_:      List[str] = []

    @classmethod
    def load(cls, path: Path) -> "HedgeStrategyFineCLF":
        saved = joblib.load(path)
        obj   = cls.__new__(cls)
        if isinstance(saved, dict):
            obj.model = saved["model"]
            obj.le    = saved.get("label_encoder")
        else:
            obj.model, obj.le = saved, None

        if hasattr(obj.model, "feature_names_in_"):
            obj.feature_names = list(obj.model.feature_names_in_)
        else:
            obj.feature_names = []

        _names = HedgeStrategyFineCLF.STRATEGY_NAMES
        if obj.le is not None:
            obj.classes_ = [_names.get(int(c), str(c)) for c in obj.le.classes_]
        else:
            obj.classes_ = list(_names.values())

        logger.info(f"HedgeStrategyFineCLF loaded — classes: {obj.classes_}")
        return obj

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self.feature_names if self.feature_names else list(df.columns)
        X    = df.reindex(columns=cols)
        X    = X.fillna(X.median())

        if hasattr(self.model, "predict_proba"):
            p       = self.model.predict_proba(X)
            idx     = np.argmax(p, axis=1)
            conf    = p.max(axis=1)
        else:
            idx  = self.model.predict(X)
            p    = None
            conf = np.ones(len(idx))

        if self.le is not None:
            orig_labels = self.le.inverse_transform(idx)
            lbl = np.array([self.STRATEGY_NAMES.get(int(l), str(l)) for l in orig_labels])
        else:
            lbl = np.array([self.STRATEGY_NAMES.get(int(i), "COLLAR") for i in idx])

        out = pd.DataFrame({"fine_strategy_pred": lbl}, index=df.index)
        out["fine_strategy_confidence"] = np.round(conf, 4)
        if p is not None:
            for i, name in enumerate(self.classes_):
                out[f"fine_score_{name}"] = np.round(p[:, i], 4) if i < p.shape[1] else 0.0
        return out


# ─── HedgeAIModelV3 — facade unificata ───────────────────────────────────────

class HedgeAIModelV3:
    """
    Facade che combina i 4 modelli v3 con la stessa interfaccia di HedgeAIModel,
    compatibile con api/app.py senza modifiche.

    Output di predict() per ogni osservazione:
      regime_pred, proba_BULL/BEAR/HIGH_VOL/SIDEWAYS, regime_confidence
      return_pred, return_lower, return_upper
      vol_pred
      strategy_pred, score_HEDGE_STRONG, score_HEDGE_PARTIAL, strategy_confidence
      hedge_score (0-100)
    """

    def __init__(self) -> None:
        self.regime_clf        = RegimeCLFV3()
        self.return_pred       = ReturnPREDV3()
        self.vol_pred          = VolPREDV3()
        self.strategy_clf      = StrategyCLFV3()
        self.fine_strategy_clf: Any = None   # HedgeStrategyFineCLF, optional

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "HedgeAIModelV3":
        obj = cls.__new__(cls)
        logger.info(f"Carico HedgeAIModelV3 da {models_dir} ...")
        obj.regime_clf   = RegimeCLFV3.load(models_dir / "regime_classifier.pkl")
        obj.return_pred  = ReturnPREDV3.load(models_dir / "return_predictor.pkl")
        obj.vol_pred     = VolPREDV3.load(models_dir / "vol_predictor.pkl")
        obj.strategy_clf = StrategyCLFV3.load(models_dir / "strategy_classifier.pkl")

        fine_path = models_dir / "hedge_strategy_clf.pkl"
        if fine_path.exists():
            try:
                obj.fine_strategy_clf = HedgeStrategyFineCLF.load(fine_path)
            except Exception as e:
                logger.warning(f"Fine-grained strategy clf not loaded: {e}")
                obj.fine_strategy_clf = None
        else:
            obj.fine_strategy_clf = None
            logger.info("hedge_strategy_clf.pkl not found — fine-grained strategy disabled")

        logger.info("HedgeAIModelV3 pronto.")
        return obj

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        regime_df    = self.regime_clf.predict(df)
        return_df    = self.return_pred.predict(df)
        vol_series   = self.vol_pred.predict(df)
        strategy_df  = self.strategy_clf.predict(df)

        out = pd.concat([regime_df, return_df, vol_series, strategy_df], axis=1)

        # Fine-grained strategy (5-class) overrides macro strategy when available
        if self.fine_strategy_clf is not None:
            try:
                fine_df = self.fine_strategy_clf.predict(df)
                out["strategy_pred"]       = fine_df["fine_strategy_pred"]
                out["strategy_confidence"] = fine_df["fine_strategy_confidence"]
                for col in fine_df.columns:
                    if col.startswith("fine_score_"):
                        strategy_name = col[len("fine_score_"):]
                        out[f"score_{strategy_name}"] = fine_df[col]
            except Exception as e:
                logger.warning(f"Fine strategy prediction failed, using macro fallback: {e}")

        out["hedge_score"] = out.apply(
            lambda row: _compute_hedge_score(
                regime      = row.get("regime_pred",      "SIDEWAYS"),
                regime_conf = row.get("regime_confidence", 0.5),
                return_pred = row.get("return_pred",       0.0),
                vol_pred    = row.get("vol_pred",          0.20),
            ),
            axis=1,
        )
        return out


# ─── Hedge Score ──────────────────────────────────────────────────────────────

def _compute_hedge_score(
    regime:      str,
    regime_conf: float,
    return_pred: float,
    vol_pred:    float,
) -> float:
    """
    Score 0-100: urgenza di coprirsi.
      - Regime HIGH_VOL/BEAR → base alta
      - Volatilità alta → aumenta score
      - Return atteso positivo → riduce score
    """
    base: Dict[str, float] = {
        "HIGH_VOL": 80.0,
        "BEAR":     75.0,
        "SIDEWAYS": 55.0,
        "BULL":     35.0,
    }
    score       = base.get(regime, 55.0) * regime_conf
    vol_bonus   = min((vol_pred / 0.40) * 15.0, 20.0)
    ret_penalty = min(max(return_pred * 100.0, 0.0), 15.0)
    score       = score + vol_bonus - ret_penalty
    return round(min(max(score, 0.0), 100.0), 1)
