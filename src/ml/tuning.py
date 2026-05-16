"""
tuning.py — Ottimizzazione bayesiana degli iperparametri con Optuna.

Per ogni modello (RegimeClassifier, ReturnPredictor, VolatilityPredictor)
cerca i parametri XGBoost ottimali usando TimeSeriesSplit cross-validation
e un campionamento TPE (Tree-structured Parzen Estimator).

Flusso
──────
1. Carica transitions.csv
2. Per ogni modello lancia N trial Optuna
3. Ogni trial: addestra XGBoost con parametri campionati, valuta su fold temporali
4. Al termine: salva best_params in models/best_params.json
5. Aggiorna _XGB_CLASSIFIER_PARAMS e _XGB_REGRESSOR_PARAMS in model.py
   con i migliori parametri trovati e riaddestra i modelli finali

Utilizzo
────────
  python run_train.py --tune               # 50 trial per modello (default)
  python run_train.py --tune --n-trials 100  # 100 trial (più accurato)
"""

from __future__ import annotations

import json
import logging
import math
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import spearmanr as _spearmanr
    _SCIPY = True
except ImportError:
    _SCIPY = False

logger = logging.getLogger(__name__)

# ─── Dipendenze ───────────────────────────────────────────────────────────────

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _OPTUNA = True
except ImportError:
    _OPTUNA = False

try:
    import xgboost as xgb
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import accuracy_score, mean_absolute_error
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.utils.class_weight import compute_sample_weight
    _DEPS = True
except ImportError:
    _DEPS = False

from .features import STATE_FEATURES


# ─── Utility ─────────────────────────────────────────────────────────────────

def _get_X_y(df: pd.DataFrame, target: str) -> Tuple[np.ndarray, np.ndarray]:
    feat_cols = [f for f in STATE_FEATURES if f in df.columns]
    df_clean  = df.dropna(subset=[target])
    X = df_clean[feat_cols].values.astype(float)
    y = df_clean[target].values
    return X, y


def _impute(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    imp = SimpleImputer(strategy="median")
    X_train = imp.fit_transform(X_train)
    X_test  = imp.transform(X_test)
    return X_train, X_test


# ─── Spazio di ricerca iperparametri ─────────────────────────────────────────

def _suggest_params(trial: "optuna.Trial", model_type: str) -> Dict[str, Any]:
    """Campiona iperparametri XGBoost dallo spazio di ricerca."""
    params: Dict[str, Any] = {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 1000, step=50),
        "max_depth":        trial.suggest_int("max_depth", 3, 8),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
        "subsample":        trial.suggest_float("subsample", 0.50, 1.00),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 1.00),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma":            trial.suggest_float("gamma", 0.0, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 0.1, 5.0),
        "tree_method":      "hist",
        "random_state":     42,
        "n_jobs":           -1,
    }
    if model_type == "classifier":
        params["use_label_encoder"] = False
        params["eval_metric"]       = "mlogloss"
    else:
        params["eval_metric"] = "mae"
    return params


# ─── Objective functions ──────────────────────────────────────────────────────

def _objective_regime(
    trial:    "optuna.Trial",
    df:       pd.DataFrame,
    n_splits: int,
    gap:      int,
) -> float:
    """Massimizza l'accuracy media out-of-sample del RegimeClassifier."""
    params = _suggest_params(trial, "classifier")
    X, y_raw = _get_X_y(df, "regime")

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)
    n_classes = len(le.classes_)

    tscv   = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    scores = []

    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        if len(X_tr) < 50 or len(X_te) < 10:
            continue

        X_tr, X_te = _impute(X_tr, X_te)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = xgb.XGBClassifier(**params, num_class=n_classes)
            model.fit(X_tr, y_tr)

        y_pred = model.predict(X_te)
        scores.append(accuracy_score(y_te, y_pred))

    return float(np.mean(scores)) if scores else 0.0


def _objective_return(
    trial:    "optuna.Trial",
    df:       pd.DataFrame,
    n_splits: int,
    gap:      int,
) -> float:
    """
    Massimizza l'IC (Information Coefficient = Spearman rank correlation)
    del ReturnPredictor out-of-sample.

    Per un hedger conta la DIREZIONE della previsione, non l'errore assoluto.
    MAE ottimizzato porta a modelli che predicono bene in media ma con rank
    ordering errato → IC basso → hedge score inaffidabile.
    IC > 0.05 è il target minimo per segnali utili.
    """
    params = _suggest_params(trial, "regressor")
    X, y = _get_X_y(df, "fwd_return_20d")

    tscv   = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    scores = []

    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        if len(X_tr) < 50 or len(X_te) < 10:
            continue

        X_tr, X_te = _impute(X_tr, X_te)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = xgb.XGBRegressor(**params)
            model.fit(X_tr, y_tr)

        y_pred = model.predict(X_te)

        # Information Coefficient (Spearman rank correlation)
        if _SCIPY:
            ic, _ = _spearmanr(y_te, y_pred)
        else:
            # Fallback: Pearson correlation se scipy non disponibile
            corr = np.corrcoef(y_te, y_pred)
            ic   = float(corr[0, 1]) if corr.shape == (2, 2) else 0.0

        if not math.isnan(ic):
            scores.append(ic)

    return float(np.mean(scores)) if scores else -1.0


def _objective_vol(
    trial:    "optuna.Trial",
    df:       pd.DataFrame,
    n_splits: int,
    gap:      int,
) -> float:
    """Minimizza il MAE medio out-of-sample del VolatilityPredictor."""
    params = _suggest_params(trial, "regressor")
    X, y = _get_X_y(df, "fwd_vol_20d")

    tscv   = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    scores = []

    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        if len(X_tr) < 50 or len(X_te) < 10:
            continue

        X_tr, X_te = _impute(X_tr, X_te)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = xgb.XGBRegressor(**params)
            model.fit(X_tr, y_tr)

        y_pred = model.predict(X_te)
        scores.append(mean_absolute_error(y_te, y_pred))

    return float(np.mean(scores)) if scores else 1.0


def _objective_strategy(
    trial:    "optuna.Trial",
    df:       pd.DataFrame,
    n_splits: int,
    gap:      int,
) -> float:
    """
    Massimizza la macro-F1 media out-of-sample dello StrategyClassifier.

    Si usa macro-F1 invece di accuracy perché le classi sono sbilanciate:
    TAIL_HEDGE ha pochissimi campioni (<1%) ma è strategicamente critico.
    Macro-F1 penalizza il modello se ignora le classi rare.
    Usa class weights 'balanced' per ogni fold.
    """
    from sklearn.metrics import f1_score as _f1_score

    params = _suggest_params(trial, "classifier")
    X, y_raw = _get_X_y(df, "optimal_strategy")

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)
    n_classes = len(le.classes_)

    tscv   = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    scores = []

    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        if len(X_tr) < 50 or len(X_te) < 10:
            continue

        X_tr, X_te = _impute(X_tr, X_te)

        # Class weights per classi sbilanciate (es. TAIL_HEDGE raro)
        sample_weights = compute_sample_weight("balanced", y_tr)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = xgb.XGBClassifier(**params, num_class=n_classes)
            model.fit(X_tr, y_tr, sample_weight=sample_weights)

        y_pred = model.predict(X_te)
        # Macro-F1: media non pesata per classe → premia il recall su classi rare
        f1 = _f1_score(y_te, y_pred, average="macro", zero_division=0)
        scores.append(f1)

    return float(np.mean(scores)) if scores else 0.0


# ─── Runner principale ────────────────────────────────────────────────────────

def run_tuning(
    df:          pd.DataFrame,
    n_trials:    int  = 50,
    n_splits:    int  = 5,
    gap:         int  = 20,
    models_dir:  Path = Path("models"),
) -> Dict[str, Any]:
    """
    Esegue il tuning bayesiano per i tre modelli e salva i parametri ottimali.

    Parameters
    ----------
    df         : DataFrame transitions già caricato
    n_trials   : numero di trial Optuna per modello
    n_splits   : fold TimeSeriesSplit
    gap        : gap tra train e test (= HORIZON_DAYS)
    models_dir : dove salvare best_params.json

    Returns
    -------
    dict con best_params per regime, return, volatility
    """
    if not _OPTUNA:
        raise ImportError("Optuna non installato. Esegui: pip install optuna")
    if not _DEPS:
        raise ImportError("xgboost o scikit-learn mancanti.")

    df = df.sort_values("date").reset_index(drop=True)
    best_params: Dict[str, Any] = {}

    # ── 1. RegimeClassifier ───────────────────────────────────────────────
    logger.info(f"Tuning RegimeClassifier ({n_trials} trial) ...")
    study_regime = optuna.create_study(
        direction  = "maximize",
        study_name = "regime_classifier",
        sampler    = optuna.samplers.TPESampler(seed=42),
        pruner     = optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    study_regime.optimize(
        lambda t: _objective_regime(t, df, n_splits, gap),
        n_trials  = n_trials,
        show_progress_bar = True,
    )
    best_params["regime"] = study_regime.best_params
    logger.info(
        f"  Best regime accuracy: {study_regime.best_value:.4f}\n"
        f"  Params: {study_regime.best_params}"
    )

    # ── 2. ReturnPredictor — ottimizza IC (direzione), non MAE ───────────────
    logger.info(f"Tuning ReturnPredictor ({n_trials} trial) — obiettivo: IC (Spearman) ...")
    study_return = optuna.create_study(
        direction  = "maximize",   # massimizza IC, non minimizza MAE
        study_name = "return_predictor",
        sampler    = optuna.samplers.TPESampler(seed=42),
        pruner     = optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    study_return.optimize(
        lambda t: _objective_return(t, df, n_splits, gap),
        n_trials  = n_trials,
        show_progress_bar = True,
    )
    best_params["return"] = study_return.best_params
    logger.info(
        f"  Best return IC (Spearman): {study_return.best_value:.4f}\n"
        f"  Params: {study_return.best_params}"
    )

    # ── 3. VolatilityPredictor ────────────────────────────────────────────
    logger.info(f"Tuning VolatilityPredictor ({n_trials} trial) ...")
    study_vol = optuna.create_study(
        direction  = "minimize",
        study_name = "vol_predictor",
        sampler    = optuna.samplers.TPESampler(seed=42),
        pruner     = optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    study_vol.optimize(
        lambda t: _objective_vol(t, df, n_splits, gap),
        n_trials  = n_trials,
        show_progress_bar = True,
    )
    best_params["volatility"] = study_vol.best_params
    logger.info(
        f"  Best vol MAE: {study_vol.best_value:.6f}\n"
        f"  Params: {study_vol.best_params}"
    )

    # ── 4. StrategyClassifier — ottimizza macro-F1 (bilancia classi rare) ────
    logger.info(f"Tuning StrategyClassifier ({n_trials} trial) — obiettivo: macro-F1 ...")
    if "optimal_strategy" in df.columns:
        study_strategy = optuna.create_study(
            direction  = "maximize",   # massimizza macro-F1
            study_name = "strategy_classifier",
            sampler    = optuna.samplers.TPESampler(seed=42),
            pruner     = optuna.pruners.MedianPruner(n_startup_trials=10),
        )
        study_strategy.optimize(
            lambda t: _objective_strategy(t, df, n_splits, gap),
            n_trials  = n_trials,
            show_progress_bar = True,
        )
        best_params["strategy"] = study_strategy.best_params
        logger.info(
            f"  Best strategy macro-F1: {study_strategy.best_value:.4f}\n"
            f"  Params: {study_strategy.best_params}"
        )
    else:
        logger.warning(
            "Colonna 'optimal_strategy' non trovata — skip tuning StrategyClassifier. "
            "Esegui prima: python run_train.py --transitions-only"
        )

    # ── Salva best_params.json ────────────────────────────────────────────
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / "best_params.json"
    with open(out_path, "w") as f:
        json.dump(best_params, f, indent=2)
    logger.info(f"Best params salvati in {out_path}")

    # ── Summary ───────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("TUNING COMPLETATO")
    logger.info(f"  Regime accuracy       : {study_regime.best_value:.4f}")
    logger.info(f"  Return IC (Spearman)  : {study_return.best_value:.4f}  (target >0.05)")
    logger.info(f"  Volatility MAE        : {study_vol.best_value:.6f}")
    if "strategy" in best_params:
        logger.info(f"  Strategy macro-F1     : {study_strategy.best_value:.4f}")
    logger.info("=" * 50)

    return best_params


# ─── Carica best_params e aggiorna i dict globali in model.py ─────────────────

def load_best_params(models_dir: Path = Path("models")) -> Dict[str, Any]:
    """
    Legge best_params.json e ritorna i parametri ottimali per i tre modelli.
    Se il file non esiste, ritorna dict vuoto (si useranno i default).
    """
    path = models_dir / "best_params.json"
    if not path.exists():
        logger.warning("best_params.json non trovato — si usano i parametri default.")
        return {}
    with open(path) as f:
        return json.load(f)


def build_xgb_params_from_best(
    best: Dict[str, Any],
    model_type: str,   # "regime" | "return" | "volatility" | "strategy"
) -> Dict[str, Any]:
    """
    Costruisce il dizionario parametri XGBoost completo a partire
    da best_params[model_type] salvato da Optuna.
    Aggiunge i parametri fissi (tree_method, random_state, ecc.)
    """
    raw = best.get(model_type, {})
    base: Dict[str, Any] = {
        "tree_method":  "hist",
        "random_state": 42,
        "n_jobs":       -1,
    }
    if model_type in ("regime", "strategy"):
        base["use_label_encoder"] = False
        base["eval_metric"]       = "mlogloss"
    else:
        base["eval_metric"] = "mae"

    base.update(raw)
    return base
