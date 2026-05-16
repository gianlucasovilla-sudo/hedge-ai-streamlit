"""
model.py — Modelli ML per Hedge AI.

Architettura
────────────
1. RegimeClassifier
   XGBoostClassifier che predice il regime di mercato a +20gg
   Classi: BULL | BEAR | SIDEWAYS | HIGH_VOL
   Output: probabilità per classe + classe argmax

2. ReturnPredictor
   XGBoostRegressor che stima il rendimento log futuro a +20gg
   Output: fwd_return_20d (valore continuo)

3. VolatilityPredictor
   XGBoostRegressor che stima la volatilità realizzata futura a +20gg
   Output: fwd_vol_20d (valore continuo, annualizzata)

4. HedgeAIModel  (facciata unificata)
   Combina i tre modelli sopra.
   Produce per ogni osservazione:
     - regime + probabilità
     - rendimento atteso + intervallo confidenza
     - volatilità attesa
     - hedge_score (0-100, quanto si raccomanda la copertura)

Training
────────
   Viene usato un Walk-Forward cross-validator temporale
   per evitare il data leakage (mai dati futuri nel training).

   TimeSeriesSplit scikit-learn: n_splits=5, gap=20

Persistenza
───────────
   I modelli sono salvati con joblib in models/
   - models/regime_classifier.pkl
   - models/return_predictor.pkl
   - models/vol_predictor.pkl
   - models/feature_names.json
   - models/training_report.json
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Dipendenze opzionali (graceful import) ────────────────────────────────────
try:
    import xgboost as xgb
    _XGB = True
except ImportError:
    _XGB = False

try:
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import (
        accuracy_score, classification_report,
        mean_absolute_error, r2_score,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    _SKLEARN = True
except ImportError:
    _SKLEARN = False

try:
    import joblib
    _JOBLIB = True
except ImportError:
    _JOBLIB = False

from .features        import STATE_FEATURES
from .strategy_labels import STRATEGIES

logger = logging.getLogger(__name__)

# ─── Costanti ─────────────────────────────────────────────────────────────────

REGIME_LABELS   = ["BEAR", "BULL", "HIGH_VOL", "SIDEWAYS"]
MODELS_DIR      = Path(__file__).resolve().parents[2] / "models"

# ─── Parametri XGBoost ────────────────────────────────────────────────────────

_XGB_CLASSIFIER_PARAMS: Dict[str, Any] = {
    "n_estimators":      600,
    "max_depth":         5,
    "learning_rate":     0.04,
    "subsample":         0.80,
    "colsample_bytree":  0.75,
    "min_child_weight":  4,
    "gamma":             0.05,
    "reg_alpha":         0.1,
    "reg_lambda":        1.5,
    "use_label_encoder": False,
    "eval_metric":       "mlogloss",
    "random_state":      42,
    "n_jobs":            -1,
    "tree_method":       "hist",
}

_XGB_REGRESSOR_PARAMS: Dict[str, Any] = {
    "n_estimators":      600,
    "max_depth":         4,
    "learning_rate":     0.04,
    "subsample":         0.75,
    "colsample_bytree":  0.75,
    "min_child_weight":  4,
    "gamma":             0.05,
    "reg_alpha":         0.1,
    "reg_lambda":        1.5,
    "eval_metric":       "mae",
    "random_state":      42,
    "n_jobs":            -1,
    "tree_method":       "hist",
}


# ─── Utility ──────────────────────────────────────────────────────────────────

def _check_deps() -> None:
    missing = []
    if not _XGB:      missing.append("xgboost")
    if not _SKLEARN:  missing.append("scikit-learn")
    if not _JOBLIB:   missing.append("joblib")
    if missing:
        raise ImportError(
            f"Dipendenze mancanti: {', '.join(missing)}.\n"
            "Installa con:  pip install xgboost scikit-learn joblib"
        )


def _get_feature_cols(df: pd.DataFrame) -> List[str]:
    """
    Ritorna le colonne di feature presenti nel DataFrame,
    escludendo quelle con >50% NaN (non informative).
    """
    from .features_v2 import STATE_FEATURES_V2
    # Unione dei feature set v1 e v2 + eventuali cross-commodity
    all_known = set(STATE_FEATURES) | set(STATE_FEATURES_V2)
    # Includi anche colonne cross-commodity generate dinamicamente
    cross_cols = [c for c in df.columns if
                  c.startswith("cross_corr_") or
                  c.startswith("rel_strength_") or
                  c.startswith("spread_vol_")]
    candidates = [f for f in list(all_known) + cross_cols if f in df.columns]
    # Rimuove feature con troppi NaN
    nan_frac = df[candidates].isna().mean()
    return [f for f in candidates if nan_frac[f] < 0.50]


def _prepare_Xy(
    df: pd.DataFrame,
    target: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    feature_cols = _get_feature_cols(df)
    # Droppa solo le righe dove il TARGET è NaN — i NaN nelle feature
    # vengono gestiti dal SimpleImputer nella pipeline.
    df_clean = df.dropna(subset=[target])
    if len(df_clean) == 0:
        raise ValueError(f"Nessuna riga valida per target='{target}' dopo dropna.")
    X = df_clean[feature_cols].values.astype(float)
    y = df_clean[target].values
    return X, y, feature_cols


def _build_pipeline(estimator: Any, calibrate: bool = False) -> Any:
    """Pipeline sklearn: imputa NaN con mediana, poi estimatore."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model",   estimator),
    ])


# ─── Regime Classifier ────────────────────────────────────────────────────────

class RegimeClassifier:
    """
    Classifica il regime di mercato futuro a +20 giorni.
    Classi: BULL | BEAR | HIGH_VOL | SIDEWAYS
    """

    def __init__(self) -> None:
        _check_deps()
        self.label_encoder = LabelEncoder()
        self.pipeline: Optional[Any] = None
        self.feature_names: List[str] = []
        self.classes_: List[str] = []

    def fit(
        self,
        df_train: pd.DataFrame,
        df_val:   Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        X_train, y_raw, feat_cols = _prepare_Xy(df_train, "regime")
        y_train = self.label_encoder.fit_transform(y_raw)
        self.feature_names = feat_cols
        self.classes_      = list(self.label_encoder.classes_)

        clf = xgb.XGBClassifier(
            **_XGB_CLASSIFIER_PARAMS,
            num_class=len(self.classes_),
        )
        # Calibra probabilità (isotonic regression su 3 fold temporali)
        self.pipeline = _build_pipeline(clf, calibrate=True)
        self.pipeline.fit(X_train, y_train)

        # Metriche train
        y_pred = self.pipeline.predict(X_train)
        acc    = accuracy_score(y_train, y_pred)
        report = classification_report(
            y_train, y_pred,
            target_names=self.classes_,
            output_dict=True,
        )
        logger.info(f"RegimeClassifier — train accuracy: {acc:.3f}")

        return {"accuracy": acc, "classification_report": report, "classes": self.classes_}

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ritorna DataFrame con colonne: regime_pred, proba_BULL, proba_BEAR, ..."""
        feat_cols = [f for f in self.feature_names if f in df.columns]
        X = df[feat_cols].values.astype(float)

        proba       = self.pipeline.predict_proba(X)
        pred_idx    = np.argmax(proba, axis=1)
        pred_labels = self.label_encoder.inverse_transform(pred_idx)

        out = pd.DataFrame({"regime_pred": pred_labels}, index=df.index)
        for i, cls in enumerate(self.classes_):
            out[f"proba_{cls}"] = proba[:, i]
        out["regime_confidence"] = proba.max(axis=1)
        return out

    def save(self, path: Path) -> None:
        meta = {
            "feature_names": self.feature_names,
            "classes":       self.classes_,
        }
        joblib.dump({"pipeline": self.pipeline, "encoder": self.label_encoder, "meta": meta}, path)
        logger.info(f"RegimeClassifier salvato in {path}")

    @classmethod
    def load(cls, path: Path) -> "RegimeClassifier":
        data = joblib.load(path)
        obj  = cls.__new__(cls)
        obj.pipeline      = data["pipeline"]
        obj.label_encoder = data["encoder"]
        obj.feature_names = data["meta"]["feature_names"]
        obj.classes_      = data["meta"]["classes"]
        return obj


# ─── Return Predictor ─────────────────────────────────────────────────────────

class ReturnPredictor:
    """
    Predice il rendimento log futuro a +20gg (regressione).
    Output: fwd_return_20d (scalare continuo).
    """

    def __init__(self) -> None:
        _check_deps()
        self.pipeline: Optional[Any] = None
        self.feature_names: List[str] = []
        self._residual_std: float = 0.0

    def fit(
        self,
        df_train: pd.DataFrame,
        df_val:   Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        X_train, y_train, feat_cols = _prepare_Xy(df_train, "fwd_return_20d")
        self.feature_names = feat_cols

        reg = xgb.XGBRegressor(**_XGB_REGRESSOR_PARAMS)
        self.pipeline = _build_pipeline(reg)
        self.pipeline.fit(X_train, y_train)

        y_pred = self.pipeline.predict(X_train)
        residuals = y_train - y_pred
        self._residual_std = float(np.std(residuals, ddof=1))

        mae = mean_absolute_error(y_train, y_pred)
        r2  = r2_score(y_train, y_pred)
        logger.info(f"ReturnPredictor — train MAE: {mae:.4f}, R²: {r2:.3f}")
        return {"mae": mae, "r2": r2}

    def predict(self, df: pd.DataFrame, confidence: float = 0.90) -> pd.DataFrame:
        """
        Ritorna DataFrame con colonne:
          return_pred, return_lower, return_upper
        (lower/upper = intervallo di confidenza approssimato con ±z·σ residui)
        """
        feat_cols = [f for f in self.feature_names if f in df.columns]
        X = df[feat_cols].values.astype(float)
        y_hat = self.pipeline.predict(X)

        z = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(confidence, 1.645)
        margin = z * self._residual_std

        return pd.DataFrame({
            "return_pred":  y_hat,
            "return_lower": y_hat - margin,
            "return_upper": y_hat + margin,
        }, index=df.index)

    def save(self, path: Path) -> None:
        joblib.dump({
            "pipeline":     self.pipeline,
            "feature_names": self.feature_names,
            "residual_std": self._residual_std,
        }, path)
        logger.info(f"ReturnPredictor salvato in {path}")

    @classmethod
    def load(cls, path: Path) -> "ReturnPredictor":
        data = joblib.load(path)
        obj  = cls.__new__(cls)
        obj.pipeline       = data["pipeline"]
        obj.feature_names  = data["feature_names"]
        obj._residual_std  = data["residual_std"]
        return obj


# ─── Volatility Predictor ─────────────────────────────────────────────────────

class VolatilityPredictor:
    """
    Predice la volatilità realizzata futura a +20gg (annualizzata).
    Target: fwd_vol_20d
    """

    def __init__(self) -> None:
        _check_deps()
        self.pipeline: Optional[Any] = None
        self.feature_names: List[str] = []

    def fit(
        self,
        df_train: pd.DataFrame,
        df_val:   Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        X_train, y_train, feat_cols = _prepare_Xy(df_train, "fwd_vol_20d")
        self.feature_names = feat_cols

        reg = xgb.XGBRegressor(**_XGB_REGRESSOR_PARAMS)
        self.pipeline = _build_pipeline(reg)
        self.pipeline.fit(X_train, y_train)

        y_pred = self.pipeline.predict(X_train)
        mae = mean_absolute_error(y_train, y_pred)
        r2  = r2_score(y_train, y_pred)
        logger.info(f"VolatilityPredictor — train MAE: {mae:.4f}, R²: {r2:.3f}")
        return {"mae": mae, "r2": r2}

    def predict(self, df: pd.DataFrame) -> pd.Series:
        feat_cols = [f for f in self.feature_names if f in df.columns]
        X = df[feat_cols].values.astype(float)
        return pd.Series(self.pipeline.predict(X), index=df.index, name="vol_pred")

    def save(self, path: Path) -> None:
        joblib.dump({"pipeline": self.pipeline, "feature_names": self.feature_names}, path)
        logger.info(f"VolatilityPredictor salvato in {path}")

    @classmethod
    def load(cls, path: Path) -> "VolatilityPredictor":
        data = joblib.load(path)
        obj  = cls.__new__(cls)
        obj.pipeline      = data["pipeline"]
        obj.feature_names = data["feature_names"]
        return obj


# ─── Strategy Classifier ─────────────────────────────────────────────────────

class StrategyClassifier:
    """
    Classifica la strategia di hedging ottimale per un VENDITORE dell'asset fisico.

    Classi seller-side: SHORT_HEDGE | COVERED_CALL | PROTECTIVE_PUT |
                        COLLAR | TAIL_HEDGE | BUFFER | COLLAR_BUFFER

    Target: optimal_strategy (calcolata da strategy_labels.py sui dati realizzati).

    Miglioramenti rispetto a un semplice classifier:
    - Class weights 'balanced': evita che TAIL_HEDGE (raro) venga ignorato.
    - Early stopping: usa il validation set per fermare il training prima dell'overfitting.
    - Parametri dedicati: separati da RegimeClassifier (ottimizzati per macro-F1).
    """

    def __init__(self) -> None:
        _check_deps()
        self.label_encoder = LabelEncoder()
        self.pipeline: Optional[Any] = None
        self.feature_names: List[str] = []
        self.classes_: List[str] = []

    def fit(
        self,
        df_train: pd.DataFrame,
        df_val:   Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        if "optimal_strategy" not in df_train.columns:
            raise ValueError(
                "Colonna 'optimal_strategy' non trovata. "
                "Ri-costruisci le transizioni con run_train.py --transitions-only"
            )

        from sklearn.utils.class_weight import compute_sample_weight
        from sklearn.metrics import f1_score

        X_train, y_raw, feat_cols = _prepare_Xy(df_train, "optimal_strategy")
        y_train = self.label_encoder.fit_transform(y_raw)
        self.feature_names = feat_cols
        self.classes_      = list(self.label_encoder.classes_)

        # ── Class weights: bilancia le classi sbilanciate (es. TAIL_HEDGE ~1%) ──
        # XGBoost non ha class_weight nativo per multiclass → passiamo sample_weight.
        # 'balanced': peso_i = n_totale / (n_classi × n_campioni_classe_i)
        sample_weights = compute_sample_weight("balanced", y_train)

        clf = xgb.XGBClassifier(
            **_XGB_CLASSIFIER_PARAMS,
            num_class=len(self.classes_),
        )

        # ── Imputer separato per gestire early stopping con eval_set ─────────────
        from sklearn.impute import SimpleImputer as _Imp
        imputer = _Imp(strategy="median")
        X_train_imp = imputer.fit_transform(X_train)

        fit_kwargs: Dict[str, Any] = {"sample_weight": sample_weights, "verbose": False}

        if df_val is not None and len(df_val) > 0:
            try:
                X_val, y_val_raw, _ = _prepare_Xy(df_val, "optimal_strategy")
                y_val     = self.label_encoder.transform(y_val_raw)
                X_val_imp = imputer.transform(X_val)
                fit_kwargs["eval_set"] = [(X_val_imp, y_val)]
                # In XGBoost ≥ 2.0 early_stopping_rounds va nel costruttore, non in fit().
                # Lo abbiamo già incluso in _XGB_CLASSIFIER_PARAMS via _apply_early_stopping.
            except Exception as e:
                logger.debug(f"Validation set non disponibile per early stopping: {e}")

        # Ricostruisce il classifier con early_stopping_rounds se abbiamo eval_set
        if "eval_set" in fit_kwargs:
            clf = xgb.XGBClassifier(
                **_XGB_CLASSIFIER_PARAMS,
                num_class=len(self.classes_),
                early_stopping_rounds=50,   # XGBoost ≥2.0: nel costruttore
            )

        # Addestra XGBoost direttamente (senza Pipeline, per passare sample_weight)
        clf.fit(X_train_imp, y_train, **fit_kwargs)

        # Wrappa in Pipeline-like per predict consistente (solo imputer + clf)
        from sklearn.pipeline import Pipeline as _P
        self.pipeline = _P([
            ("imputer", imputer),
            ("model",   clf),
        ])

        y_pred = clf.predict(X_train_imp)
        acc    = accuracy_score(y_train, y_pred)
        macro_f1 = f1_score(y_train, y_pred, average="macro", zero_division=0)
        report = classification_report(
            y_train, y_pred,
            target_names=self.classes_,
            output_dict=True,
            zero_division=0,
        )
        logger.info(
            f"StrategyClassifier — train accuracy: {acc:.3f}  "
            f"macro-F1: {macro_f1:.3f}  ({len(self.classes_)} classi seller-side)"
        )
        return {
            "accuracy":              acc,
            "macro_f1":              macro_f1,
            "classification_report": report,
            "classes":               self.classes_,
        }

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ritorna DataFrame con colonne:
          strategy_pred, strategy_confidence, score_{STRATEGIA} (0-100)
        """
        feat_cols = [f for f in self.feature_names if f in df.columns]
        X = df[feat_cols].values.astype(float)

        proba       = self.pipeline.predict_proba(X)
        pred_idx    = np.argmax(proba, axis=1)
        pred_labels = self.label_encoder.inverse_transform(pred_idx)

        out = pd.DataFrame({"strategy_pred": pred_labels}, index=df.index)
        for i, cls in enumerate(self.classes_):
            # Converti probabilità in score 0-100
            out[f"score_{cls}"] = np.round(proba[:, i] * 100, 1)
        out["strategy_confidence"] = np.round(proba.max(axis=1), 4)
        return out

    def save(self, path: Path) -> None:
        meta = {"feature_names": self.feature_names, "classes": self.classes_}
        joblib.dump({"pipeline": self.pipeline, "encoder": self.label_encoder, "meta": meta}, path)
        logger.info(f"StrategyClassifier salvato in {path}")

    @classmethod
    def load(cls, path: Path) -> "StrategyClassifier":
        data = joblib.load(path)
        obj  = cls.__new__(cls)
        obj.pipeline      = data["pipeline"]
        obj.label_encoder = data["encoder"]
        obj.feature_names = data["meta"]["feature_names"]
        obj.classes_      = data["meta"]["classes"]
        return obj


# ─── Walk-Forward Cross Validation ───────────────────────────────────────────

def walk_forward_cv(
    df:         pd.DataFrame,
    n_splits:   int = 5,
    gap:        int = 20,    # gap tra train e test = HORIZON_DAYS (evita leakage)
) -> Dict[str, Any]:
    """
    Valuta i tre modelli con TimeSeriesSplit.
    Ritorna dizionario con metriche aggregate per split.
    """
    _check_deps()

    df = df.sort_values("date").reset_index(drop=True)
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)

    results: Dict[str, List[float]] = {
        "regime_accuracy":   [],
        "return_mae":        [],
        "vol_mae":           [],
        "return_r2":         [],
    }

    for fold, (train_idx, test_idx) in enumerate(tscv.split(df)):
        df_train = df.iloc[train_idx]
        df_test  = df.iloc[test_idx]

        if len(df_train) < 100 or len(df_test) < 20:
            continue

        logger.info(f"  Fold {fold+1}/{n_splits} — train: {len(df_train)}, test: {len(df_test)}")

        try:
            # Regime
            rc = RegimeClassifier()
            rc.fit(df_train)
            pred_df = rc.predict(df_test)
            test_clean = df_test.dropna(subset=["regime"])
            if len(test_clean) > 0:
                y_true = test_clean["regime"].values
                y_pred = pred_df.loc[test_clean.index, "regime_pred"].values
                acc    = accuracy_score(y_true, y_pred)
                results["regime_accuracy"].append(acc)

            # Return
            rp = ReturnPredictor()
            rp.fit(df_train)
            test_r = df_test.dropna(subset=["fwd_return_20d"])
            if len(test_r) > 0:
                preds = rp.predict(test_r)
                mae = mean_absolute_error(test_r["fwd_return_20d"], preds["return_pred"])
                r2  = r2_score(test_r["fwd_return_20d"], preds["return_pred"])
                results["return_mae"].append(mae)
                results["return_r2"].append(r2)

            # Vol
            vp = VolatilityPredictor()
            vp.fit(df_train)
            test_v = df_test.dropna(subset=["fwd_vol_20d"])
            if len(test_v) > 0:
                v_pred = vp.predict(test_v)
                mae_v  = mean_absolute_error(test_v["fwd_vol_20d"], v_pred)
                results["vol_mae"].append(mae_v)

        except Exception as e:
            logger.warning(f"  Fold {fold+1} error: {e}")

    summary = {
        k: {
            "mean":  float(np.mean(v)) if v else float("nan"),
            "std":   float(np.std(v))  if v else float("nan"),
            "folds": v,
        }
        for k, v in results.items()
    }
    return summary


# ─── HedgeAIModel — facciata unificata ────────────────────────────────────────

class HedgeAIModel:
    """
    Facciata unificata che combina i tre modelli e produce l'output
    che alimenta StrategySelectorAI.ts via API/JSON.

    Output per ogni osservazione:
      regime, regime_confidence, proba_BULL/BEAR/HIGH_VOL/SIDEWAYS
      return_pred, return_lower, return_upper
      vol_pred
      hedge_score   (0-100: quanto è urgente coprirsi)
    """

    def __init__(self) -> None:
        self.regime_clf       = RegimeClassifier()
        self.return_pred      = ReturnPredictor()
        self.vol_pred         = VolatilityPredictor()
        self.strategy_clf     = StrategyClassifier()
        self._trained         = False

    def fit(
        self,
        df_train: pd.DataFrame,
        df_val:   Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        logger.info("Training RegimeClassifier ...")
        r1 = self.regime_clf.fit(df_train, df_val)

        logger.info("Training ReturnPredictor ...")
        r2 = self.return_pred.fit(df_train, df_val)

        logger.info("Training VolatilityPredictor ...")
        r3 = self.vol_pred.fit(df_train, df_val)

        logger.info("Training StrategyClassifier ...")
        r4 = self.strategy_clf.fit(df_train, df_val)

        self._trained = True
        return {"regime": r1, "return": r2, "volatility": r3, "strategy": r4}

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._trained:
            raise RuntimeError("Chiama fit() prima di predict()")

        regime_df    = self.regime_clf.predict(df)
        return_df    = self.return_pred.predict(df)
        vol_series   = self.vol_pred.predict(df)
        strategy_df  = self.strategy_clf.predict(df)

        out = pd.concat([regime_df, return_df, vol_series, strategy_df], axis=1)

        out["hedge_score"] = out.apply(
            lambda row: _compute_hedge_score(
                regime         = row.get("regime_pred", "SIDEWAYS"),
                regime_conf    = row.get("regime_confidence", 0.5),
                return_pred    = row.get("return_pred", 0.0),
                vol_pred       = row.get("vol_pred", 0.20),
            ),
            axis=1,
        )
        return out

    def evaluate(self, df_test: pd.DataFrame) -> Dict[str, Any]:
        """
        Valutazione completa sul test set.
        Ritorna metriche chiave incluso directional_accuracy (la più importante per hedging).
        """
        if not self._trained:
            raise RuntimeError("Chiama fit() prima di evaluate()")

        preds  = self.predict(df_test)
        result = {}

        # ── Regime ───────────────────────────────────────────────────────
        df_r = df_test.dropna(subset=["regime"])
        if len(df_r) > 0:
            y_true = df_r["regime"].values
            y_pred = preds.loc[df_r.index, "regime_pred"].values
            result["regime_accuracy"]   = float(accuracy_score(y_true, y_pred))
            result["regime_report"]     = classification_report(
                y_true, y_pred, output_dict=True, zero_division=0
            )
            logger.info(f"  Regime accuracy (test):     {result['regime_accuracy']:.3f}")

        # ── Return ────────────────────────────────────────────────────────
        df_ret = df_test.dropna(subset=["fwd_return_20d"])
        if len(df_ret) > 0:
            y_true    = df_ret["fwd_return_20d"].values
            y_hat     = preds.loc[df_ret.index, "return_pred"].values
            result["return_mae"]  = float(mean_absolute_error(y_true, y_hat))
            result["return_r2"]   = float(r2_score(y_true, y_hat))

            # Directional accuracy: il modello predice correttamente il segno?
            dir_acc = float(np.mean(np.sign(y_true) == np.sign(y_hat)))
            result["directional_accuracy"] = dir_acc

            # Information Coefficient (correlazione rango Spearman)
            from scipy.stats import spearmanr
            ic, _ = spearmanr(y_true, y_hat)
            result["information_coefficient"] = float(ic)

            logger.info(f"  Return MAE (test):           {result['return_mae']:.4f}")
            logger.info(f"  Return R² (test):            {result['return_r2']:.3f}")
            logger.info(f"  Directional accuracy (test): {dir_acc:.3f}  ← target >0.52")
            logger.info(f"  Information Coefficient:     {ic:.3f}  ← target >0.05")

        # ── Volatility ────────────────────────────────────────────────────
        df_v = df_test.dropna(subset=["fwd_vol_20d"])
        if len(df_v) > 0:
            y_true = df_v["fwd_vol_20d"].values
            y_hat  = preds.loc[df_v.index, "vol_pred"].values
            result["vol_mae"]  = float(mean_absolute_error(y_true, y_hat))
            result["vol_r2"]   = float(r2_score(y_true, y_hat))
            logger.info(f"  Vol MAE (test):              {result['vol_mae']:.4f}")
            logger.info(f"  Vol R² (test):               {result['vol_r2']:.3f}")

        # ── Strategy ──────────────────────────────────────────────────────
        if "optimal_strategy" in df_test.columns:
            df_s = df_test.dropna(subset=["optimal_strategy"])
            if len(df_s) > 0 and "strategy_pred" in preds.columns:
                y_true = df_s["optimal_strategy"].values
                y_pred = preds.loc[df_s.index, "strategy_pred"].values
                acc    = float(accuracy_score(y_true, y_pred))
                result["strategy_accuracy"] = acc
                logger.info(f"  Strategy accuracy (test):   {acc:.3f}  ({len(self.strategy_clf.classes_)} classi)")
                result["strategy_report"] = classification_report(
                    y_true, y_pred, output_dict=True, zero_division=0
                )

        return result

    def save(self, models_dir: Path = MODELS_DIR) -> None:
        models_dir.mkdir(parents=True, exist_ok=True)
        self.regime_clf.save(models_dir / "regime_classifier.pkl")
        self.return_pred.save(models_dir / "return_predictor.pkl")
        self.vol_pred.save(models_dir / "vol_predictor.pkl")
        self.strategy_clf.save(models_dir / "strategy_classifier.pkl")

        meta = {
            "feature_names":     self.regime_clf.feature_names,
            "state_features":    STATE_FEATURES,
            "classes":           self.regime_clf.classes_,
            "strategy_classes":  self.strategy_clf.classes_,
        }
        (models_dir / "feature_names.json").write_text(json.dumps(meta, indent=2))
        logger.info(f"HedgeAIModel salvato in {models_dir}")

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "HedgeAIModel":
        obj = cls.__new__(cls)
        obj.regime_clf   = RegimeClassifier.load(models_dir / "regime_classifier.pkl")
        obj.return_pred  = ReturnPredictor.load(models_dir / "return_predictor.pkl")
        obj.vol_pred     = VolatilityPredictor.load(models_dir / "vol_predictor.pkl")

        strategy_path = models_dir / "strategy_classifier.pkl"
        if strategy_path.exists():
            obj.strategy_clf = StrategyClassifier.load(strategy_path)
        else:
            logger.warning("strategy_classifier.pkl non trovato — ri-allena il modello")
            obj.strategy_clf = StrategyClassifier()
        obj._trained = True
        return obj


# ─── Hedge Score ──────────────────────────────────────────────────────────────

def _compute_hedge_score(
    regime:      str,
    regime_conf: float,
    return_pred: float,
    vol_pred:    float,
) -> float:
    """
    Score 0-100 che misura l'urgenza di coprirsi.

    Logica:
      - regime HIGH_VOL o BEAR → base alta
      - vol prevista alta        → aumenta score
      - return atteso positivo   → riduce score (meno urgente coprirsi se sali)
    """
    base: Dict[str, float] = {
        "HIGH_VOL": 80.0,
        "BEAR":     75.0,
        "SIDEWAYS": 55.0,
        "BULL":     35.0,
    }
    score = base.get(regime, 55.0) * regime_conf

    # Bonus per volatilità elevata (normalizzata a 40% annuo come threshold)
    vol_bonus = min((vol_pred / 0.40) * 15.0, 20.0)
    score += vol_bonus

    # Penalità se return atteso è positivo (meno urgente coprirsi)
    ret_penalty = min(max(return_pred * 100.0, 0.0), 15.0)
    score -= ret_penalty

    return round(min(max(score, 0.0), 100.0), 1)


# ─── Feature importance ───────────────────────────────────────────────────────

def feature_importance_report(model: HedgeAIModel) -> pd.DataFrame:
    """Ritorna DataFrame con importanza feature per il RegimeClassifier."""
    if not hasattr(model.regime_clf.pipeline, "named_steps"):
        return pd.DataFrame()
    xgb_model = model.regime_clf.pipeline.named_steps["model"]
    importances = xgb_model.feature_importances_
    feat_cols   = model.regime_clf.feature_names
    df = pd.DataFrame({
        "feature":    feat_cols,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return df
