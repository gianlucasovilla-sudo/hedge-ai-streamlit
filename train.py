#!/usr/bin/env python3
"""
train.py — Hedge AI SME Strategy Recommendation — Training Pipeline
====================================================================
Run from project root:

    python train.py                   # full pipeline (rebuild dataset + train)
    python train.py --skip-dataset    # use existing data/processed/transitions.csv
    python train.py --demo            # run inference demo only (model must exist)

What it does
────────────
  1. Load raw CSV futures data from data/raw/ (TurtleTrader OHLCV+OI format)
  2. For each commodity, compute market-regime features (features_v2.py)
  3. Roll a 60-day forward window; simulate 5 SME hedge strategies per window
  4. Assign the best-strategy label via an SME-weighted utility score
  5. Train RandomForest + XGBoost classifiers (time-ordered split, no shuffle)
  6. Evaluate — classification report + confusion matrix + feature importance
  7. Save model to models/hedge_strategy_clf.pkl
  8. Print an SME inference demo (e.g. wheat producer)

Output models (in models/)
──────────────────────────
  hedge_strategy_clf.pkl   — the SME strategy recommendation classifier
  hedge_strategy_meta.json — feature names + class mapping + training metrics

The existing regime/return/vol models (model_v3.py) are NOT touched.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for terminal
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

from src.ml.features           import validate_raw_df
from src.ml.features_v2        import build_features_v2, STATE_FEATURES_V2
from src.ml.strategy_simulator import (
    STRATEGY_LABELS, STRATEGY_LABEL_INV, DEFAULT_CONFIG,
)

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger("HedgeAI.train")

# ─── Paths ────────────────────────────────────────────────────────────────────

RAW_DIR       = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR    = ROOT / "models"

DATASET_CSV   = PROCESSED_DIR / "sme_strategy_dataset.csv"
MODEL_PATH    = MODELS_DIR    / "hedge_strategy_clf.pkl"
META_PATH     = MODELS_DIR    / "hedge_strategy_meta.json"
CM_PATH       = MODELS_DIR    / "confusion_matrix.png"
FI_PATH       = MODELS_DIR    / "feature_importance.png"

# ─── Configuration ────────────────────────────────────────────────────────────

CONFIG = {
    **DEFAULT_CONFIG,
    # 8% OTM: collar put activates at realistic -8% drawdowns (activates in ~30% of windows)
    # while still differentiating from ATM options (cheaper than 5% OTM)
    "put_otm_factor":  0.92,
    "call_otm_factor": 1.08,
    # Simulation
    "hedge_horizon":  60,      # forward window length (trading days)
    "step_size":      10,      # smaller step → ~2× more training samples (was 21)
    "min_lookback":   290,     # minimum rows before first valid feature row
    # Training split (chronological)
    "test_frac":      0.20,
    "random_seed":    42,
}

# Fix 3: extended feature set for strategy classification.
# Adds medium-term signals beyond STATE_FEATURES_V2 (which tops out at 60d).
# Computed inline in build_dataset — does not modify features_v2.py.
STRATEGY_FEATURES = STATE_FEATURES_V2 + [
    "sharpe_120d",       # 6-month risk-adjusted momentum
    "price_ma120_ratio", # price vs 6-month MA
    "vol_hist_120d",     # 6-month realised vol
    "vol_term_struct",   # short-vol / long-vol ratio (>1 = vol rising)
]

np.random.seed(CONFIG["random_seed"])


# ─── Step 1: Load raw CSVs ────────────────────────────────────────────────────

def load_raw_data(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    """
    Load all TurtleTrader CSV files from raw_dir.
    Returns {commodity_name: validated_DataFrame}.
    """
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        logger.error(f"No CSV files found in {raw_dir}")
        sys.exit(1)

    data: Dict[str, pd.DataFrame] = {}
    for f in csv_files:
        name = f.stem.upper()
        try:
            df_raw = pd.read_csv(f)
            df_val = validate_raw_df(df_raw)
            if len(df_val) < CONFIG["min_lookback"] + CONFIG["hedge_horizon"] + 10:
                logger.warning(f"  {name}: only {len(df_val)} rows — skipping (need ≥ {CONFIG['min_lookback']})")
                continue
            data[name] = df_val
            logger.info(f"  {name}: {len(df_val)} rows "
                        f"({df_val['date'].min().date()} → {df_val['date'].max().date()})")
        except Exception as exc:
            logger.warning(f"  {name}: failed to load — {exc}")

    if not data:
        logger.error("No usable commodity data loaded. Aborting.")
        sys.exit(1)

    logger.info(f"Loaded {len(data)} commodities.")
    return data


# ─── Step 2: Build training dataset ──────────────────────────────────────────

def _expert_label(row: pd.Series) -> Tuple[str, int]:
    """
    Practitioner decision rule: maps the current market regime (features at time t,
    no lookahead) to the most appropriate SME hedge strategy.

    Based on standard commodity trading advisor (CTA) best practices for sellers
    with long physical exposure:
      - Crash/crisis conditions     → SHORT_HEDGE (lock price immediately)
      - Price at highs, trending up → FORWARD_SWAP (monetise forward)
      - Quiet sideways market       → COVERED_CALL (earn premium income)
      - High vol + bullish          → PROTECTIVE_PUT (keep rally, floor downside)
      - All other conditions        → COLLAR (balanced at near-zero net cost)
    """
    def _g(key: str, default: float) -> float:
        v = row.get(key, default)
        return default if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    vol_20d  = _g("vol_hist_20d", 0.25)
    vol_60d  = _g("vol_hist_60d", 0.25)
    ret_20d  = _g("ret_20d",       0.0)
    ret_60d  = _g("ret_60d",       0.0)
    zscore   = _g("zscore_252d",   0.0)
    adx      = _g("adx_14",       25.0)
    rsi      = _g("rsi_14",       50.0)
    vol_term = _g("vol_term_struct", 1.0)

    # ── Regime signals ────────────────────────────────────────────────────────
    strongly_bearish = ret_20d < -0.07 or (ret_20d < -0.04 and vol_20d > 0.32)
    bearish          = ret_20d < -0.03 and ret_60d < -0.01
    bullish          = ret_20d > 0.025
    sideways         = abs(ret_20d) < 0.015 and abs(ret_60d) < 0.04
    high_vol         = vol_20d > 0.28
    vol_spiking      = vol_term > 1.25            # fear rising
    price_at_highs   = zscore > 1.0 and bullish
    trending         = adx > 22

    # ── Decision tree ─────────────────────────────────────────────────────────
    if strongly_bearish:
        return "SHORT_HEDGE", 0      # crisis: lock in current price immediately

    if price_at_highs and trending:
        return "FORWARD_SWAP", 4     # sell forward at elevated price level

    if sideways and not high_vol:
        return "COVERED_CALL", 2     # quiet market: collect premium on physical

    if high_vol or vol_spiking:
        if bullish:
            return "PROTECTIVE_PUT", 1   # volatile bull: floor + keep upside
        else:
            return "COLLAR", 3           # volatile neutral/bear: bounded revenue

    if bearish:
        return "COLLAR", 3           # moderate bear: flexible downside protection

    return "COLLAR", 3               # default: balanced zero-cost protection


def build_dataset(raw_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    For each commodity × rolling window step:
      - extract market-state features at position i (no lookahead)
      - assign the recommended hedge strategy via practitioner expert rules
      - record label + all features

    The expert rules map market regime → strategy following standard CTA best
    practice for SME commodity sellers (long physical).  The ML model learns to
    reproduce and generalise these rules across commodities and time periods.

    Returns a DataFrame ready for ML training.
    """
    H    = CONFIG["hedge_horizon"]
    step = CONFIG["step_size"]
    mlb  = CONFIG["min_lookback"]

    records: List[Dict] = []

    for commodity, df_raw in raw_data.items():
        logger.info(f"  Processing windows: {commodity} ...")

        # Feature engineering
        try:
            df_feat = build_features_v2(df_raw)
        except Exception as exc:
            logger.warning(f"    Feature engineering failed for {commodity}: {exc}")
            continue

        # ── Extended features (120-day horizon signals) ───────────────────────
        close   = df_feat["close"].astype(float)
        log_ret = df_feat["ret_1d"].fillna(0.0)

        mu_120  = log_ret.rolling(120, min_periods=60).mean()
        std_120 = log_ret.rolling(120, min_periods=60).std().replace(0, np.nan)
        df_feat["sharpe_120d"]      = (mu_120 - 0.035 / 252) / std_120 * np.sqrt(252)
        df_feat["price_ma120_ratio"] = close / close.rolling(120, min_periods=60).mean() - 1.0
        df_feat["vol_hist_120d"]    = log_ret.rolling(120, min_periods=60).std() * np.sqrt(252)
        df_feat["vol_term_struct"]  = (
            df_feat["vol_hist_20d"] / df_feat["vol_hist_60d"].replace(0, np.nan)
        ).clip(0.3, 3.0)
        # ─────────────────────────────────────────────────────────────────────

        n = len(df_feat)
        windows_built = 0

        for i in range(mlb, n - H, step):
            feat_row = df_feat.iloc[i]
            nan_frac = feat_row[STATE_FEATURES_V2].isna().mean()
            if nan_frac > 0.35:
                continue

            # Assign label via practitioner expert rule (no lookahead)
            final_best, final_label_int = _expert_label(feat_row)

            record: Dict = {"commodity": commodity}
            date_val = feat_row.get("date", None)
            record["date"] = str(date_val)[:10] if date_val is not None else ""

            for feat in STRATEGY_FEATURES:
                record[feat] = feat_row.get(feat, np.nan)

            record["label"]     = final_label_int
            record["label_str"] = final_best

            records.append(record)
            windows_built += 1

        logger.info(f"    {commodity}: {windows_built} windows built")

    if not records:
        raise RuntimeError("No training records built — check raw data and config.")

    df = pd.DataFrame(records)
    logger.info(
        f"\nDataset: {len(df)} samples × {len(STRATEGY_FEATURES)} features\n"
        f"Label distribution:\n"
        + "\n".join(
            f"  {STRATEGY_LABELS[int(k)]:<20s} {int(v)}"
            for k, v in df["label"].value_counts().sort_index().items()
        )
    )
    return df


# ─── Step 3: Train models ─────────────────────────────────────────────────────

def train_models(df: pd.DataFrame) -> Tuple[object, Dict]:
    """
    Train RandomForest (baseline) + XGBoost (if available).
    Uses chronological split — test set is the last test_frac of time.
    Returns (best_model, results_dict).
    """
    feat_cols = STRATEGY_FEATURES
    X = df[feat_cols].copy().fillna(df[feat_cols].median())
    y_raw = df["label"].astype(int)

    # Remap labels to contiguous 0..N-1 — required by XGBoost.
    # COLLAR (3) may be absent from the dataset if the utility scorer never
    # selects it as the best strategy across the available windows.
    le = LabelEncoder()
    y  = pd.Series(le.fit_transform(y_raw), index=y_raw.index)

    present_classes     = le.classes_.tolist()           # original label ints present
    present_class_names = [STRATEGY_LABELS.get(c, str(c)) for c in present_classes]
    logger.info(f"Classes present in data: {dict(zip(present_classes, present_class_names))}")

    n_test  = max(20, int(len(X) * CONFIG["test_frac"]))
    X_tr, X_te = X.iloc[:-n_test], X.iloc[-n_test:]
    y_tr, y_te = y.iloc[:-n_test], y.iloc[-n_test:]

    logger.info(f"Train: {len(X_tr)} | Test: {len(X_te)}")

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced",
            random_state=CONFIG["random_seed"],
            n_jobs=-1,
        )
    }

    if XGB_AVAILABLE:
        candidates["XGBoost"] = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.80,
            colsample_bytree=0.80,
            min_child_weight=3,
            eval_metric="mlogloss",
            random_state=CONFIG["random_seed"],
            n_jobs=-1,
            verbosity=0,
        )

    best_model, best_name, best_f1 = None, None, -1.0
    results = {}

    for name, mdl in candidates.items():
        logger.info(f"  Training {name} ...")
        mdl.fit(X_tr, y_tr)
        y_pred = mdl.predict(X_te)
        acc    = accuracy_score(y_te, y_pred)
        f1     = f1_score(y_te, y_pred, average="macro", zero_division=0)
        logger.info(f"    accuracy={acc:.3f}  macro-F1={f1:.3f}")

        results[name] = {
            "model":         mdl,
            "label_encoder": le,
            "X_te": X_te, "y_te": y_te, "y_pred": y_pred,
            "accuracy": acc, "f1": f1,
            "feat_cols": feat_cols,
        }
        if f1 > best_f1:
            best_f1, best_model, best_name = f1, mdl, name

    logger.info(f"Best model: {best_name} (macro-F1={best_f1:.3f})")
    return best_model, results, le


# ─── Step 4: Evaluate ─────────────────────────────────────────────────────────

def evaluate(results: Dict, models_dir: Path) -> None:
    """Print classification reports + save confusion matrix and feature importance."""
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 6))
    if n_models == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, results.items()):
        y_te, y_pr = res["y_te"], res["y_pred"]
        le         = res["label_encoder"]
        labels     = sorted(set(y_te.tolist() + y_pr.tolist()))
        # Decode encoded labels back to original strategy names for display
        orig_labels = le.inverse_transform(labels)
        lnames      = [STRATEGY_LABELS.get(int(l), str(l)) for l in orig_labels]

        cm = confusion_matrix(y_te, y_pr, labels=labels)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=lnames, yticklabels=lnames, ax=ax, linewidths=0.5)
        ax.set_title(f"{name}\nAcc={res['accuracy']:.3f}  F1={res['f1']:.3f}",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

        # Use the same label set as the confusion matrix (union of test + predicted)
        report_labels = sorted(set(y_te.tolist() + y_pr.tolist()))
        if le is not None:
            report_orig = le.inverse_transform(report_labels)
        else:
            report_orig = report_labels
        report_names = [STRATEGY_LABELS.get(int(l), str(l)) for l in report_orig]
        print(f"\n{'═'*60}")
        print(f"  {name} — Classification Report")
        print(f"{'═'*60}")
        print(classification_report(
            y_te, y_pr,
            labels=report_labels,
            target_names=report_names,
            zero_division=0,
        ))

    plt.tight_layout()
    plt.savefig(models_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix saved → {models_dir / 'confusion_matrix.png'}")

    # Feature importance for best model (first with importances)
    for name, res in results.items():
        mdl = res["model"]
        if not hasattr(mdl, "feature_importances_"):
            continue
        fi = pd.DataFrame({
            "feature": res["feat_cols"],
            "importance": mdl.feature_importances_,
        }).sort_values("importance", ascending=False).head(20)

        fig2, ax2 = plt.subplots(figsize=(10, 6))
        sns.barplot(data=fi, x="importance", y="feature", palette="viridis", ax=ax2)
        ax2.set_title(f"Top 20 Feature Importances — {name}", fontsize=12)
        plt.tight_layout()
        plt.savefig(models_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Feature importance saved → {models_dir / 'feature_importance.png'}")
        break


# ─── Step 5: Save model ───────────────────────────────────────────────────────

def save_model(model, le: LabelEncoder, feat_cols: List[str],
               results: Dict, models_dir: Path) -> None:
    """Persist model + label encoder + metadata."""
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "hedge_strategy_clf.pkl"
    joblib.dump({"model": model, "label_encoder": le}, model_path)
    logger.info(f"Model saved → {model_path}")

    # Aggregate test metrics across all models
    best_name = max(results, key=lambda k: results[k]["f1"])
    br        = results[best_name]

    meta = {
        "feature_names":    feat_cols,
        "strategy_labels":  STRATEGY_LABELS,
        "best_model":       best_name,
        "test_accuracy":    round(br["accuracy"], 4),
        "test_macro_f1":    round(br["f1"],       4),
        "config": {
            k: v for k, v in CONFIG.items()
            if k not in ("simplicity_scores", "liquidity_scores", "utility_weights")
        },
        "all_models": {
            n: {"accuracy": round(r["accuracy"], 4), "f1": round(r["f1"], 4)}
            for n, r in results.items()
        },
    }

    meta_path = models_dir / "hedge_strategy_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    logger.info(f"Metadata saved → {meta_path}")


# ─── Step 6: Inference demo ───────────────────────────────────────────────────

def load_model(models_dir: Path) -> Tuple[object, Dict]:
    """Load saved model + metadata."""
    model_path = models_dir / "hedge_strategy_clf.pkl"
    meta_path  = models_dir / "hedge_strategy_meta.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}\nRun: python train.py")

    saved = joblib.load(model_path)
    if isinstance(saved, dict):
        model = saved["model"]
        le    = saved.get("label_encoder", None)
    else:
        model, le = saved, None   # backward-compat with old pkl format
    meta  = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    logger.info(f"Model loaded from {model_path}")
    return model, le, meta


def run_inference_demo(
    model,
    le:        Optional[LabelEncoder],
    meta:      Dict,
    raw_data:  Dict[str, pd.DataFrame],
    commodity: str = "ZW",          # wheat futures
    sme_name:  str = "Dupont Ferme SA (Eure-et-Loir, France)",
    volume:    float = 5_000.0,
    unit:      str   = "tonnes",
) -> None:
    """
    Demo: recommend best hedge strategy for a single SME.
    Uses the latest available data for the selected commodity.
    Falls back to the first available commodity if the requested one is missing.
    """
    if commodity not in raw_data:
        commodity = next(iter(raw_data))
        logger.warning(f"Requested commodity not available — using '{commodity}' instead.")

    df_raw  = raw_data[commodity]
    df_feat = build_features_v2(df_raw)

    # Compute extended features (same as build_dataset)
    close_s   = df_feat["close"].astype(float)
    logret_s  = df_feat["ret_1d"].fillna(0.0)
    mu_120    = logret_s.rolling(120, min_periods=60).mean()
    std_120   = logret_s.rolling(120, min_periods=60).std().replace(0, np.nan)
    df_feat["sharpe_120d"]       = (mu_120 - 0.035/252) / std_120 * np.sqrt(252)
    df_feat["price_ma120_ratio"] = close_s / close_s.rolling(120, min_periods=60).mean() - 1.0
    df_feat["vol_hist_120d"]     = logret_s.rolling(120, min_periods=60).std() * np.sqrt(252)
    df_feat["vol_term_struct"]   = (
        df_feat["vol_hist_20d"] / df_feat["vol_hist_60d"].replace(0, np.nan)
    ).clip(0.3, 3.0)

    feat_cols = meta.get("feature_names", STRATEGY_FEATURES)
    X_now = (
        df_feat[feat_cols]
        .iloc[[-1]]
        .fillna(df_feat[feat_cols].median())
    )

    encoded_pred = int(model.predict(X_now)[0])
    # Decode back to original strategy label int
    if le is not None:
        orig_label = int(le.inverse_transform([encoded_pred])[0])
    else:
        orig_label = encoded_pred
    pred_name = STRATEGY_LABELS.get(orig_label, str(orig_label))

    ranking: List[Tuple[str, float]] = []
    if hasattr(model, "predict_proba"):
        proba   = model.predict_proba(X_now)[0]
        classes = model.classes_   # encoded classes (0..N-1)
        # Decode each encoded class back to strategy name
        if le is not None:
            orig_classes = le.inverse_transform(classes)
        else:
            orig_classes = classes
        ranking = sorted(
            [(STRATEGY_LABELS.get(int(oc), str(oc)), float(p))
             for oc, p in zip(orig_classes, proba)],
            key=lambda x: x[1], reverse=True
        )
        confidence = float(proba[list(classes).index(encoded_pred)])
    else:
        confidence = None

    # Market context from latest row
    close     = df_feat["close"].astype(float)
    log_ret   = np.log(close / close.shift(1)).dropna()
    rvol_21   = float(log_ret.rolling(21).std().iloc[-1] * np.sqrt(252))
    trend_21  = float(close.iloc[-1] / close.rolling(21).mean().iloc[-1] - 1)
    S_now     = float(close.iloc[-1])

    vol_tag   = ("HIGH" if rvol_21 > 0.30 else "LOW" if rvol_21 < 0.15 else "MODERATE") + " VOL"
    trend_tag = "UPTREND" if trend_21 > 0.03 else "DOWNTREND" if trend_21 < -0.03 else "SIDEWAYS"
    regime    = f"{vol_tag} / {trend_tag}"

    # Simulate current window for outcome context
    H            = CONFIG["hedge_horizon"]
    recent       = pd.Series(close.iloc[-H:].values, dtype=float)
    from src.ml.strategy_simulator import StrategySimulator, UtilityScorer
    simulator    = StrategySimulator(CONFIG)
    scorer       = UtilityScorer(CONFIG)
    sim_results  = simulator.run_all(recent)
    scored       = scorer.score_window(sim_results)

    # ── Print recommendation ──────────────────────────────────────────────────
    W   = 68
    div = "─" * W

    def row(label, val):
        return f"  {label:<26s} {val}"

    print(f"\n{'═' * W}")
    print(f"  HEDGE AI — SME STRATEGY RECOMMENDATION")
    print(f"{'═' * W}")
    print(row("Client:",       sme_name))
    print(row("Commodity:",    commodity))
    print(row("Analysis Date:", str(df_feat["date"].iloc[-1])[:10]))
    print(div)
    print(row("Current Price:",  f"${S_now:,.2f} / {unit}"))
    print(row("Exposure:",       f"{volume:,.0f} {unit}  (≈${volume * S_now:,.0f})"))
    print(row("Realised Vol:",   f"{rvol_21:.1%} annualised (21d)"))
    print(row("Trend (21d):",    f"{trend_21:+.1%}"))
    print(row("Market Regime:", regime))
    print(div)
    conf_str = f"  [{confidence:.0%} confidence]" if confidence is not None else ""
    print(f"  ★  RECOMMENDED:  {pred_name}{conf_str}")
    print(div)

    if ranking:
        print(f"\n  Model Probability Ranking:")
        for rank, (strat, prob) in enumerate(ranking, 1):
            bar = "█" * int(prob * 35)
            print(f"  {rank}. {strat:<22s} {prob:5.1%}  {bar}")

    print(f"\n  Utility Scores (simulated, last {H}-day window):")
    for strat, sc in sorted(scored["utility_scores"].items(), key=lambda x: x[1], reverse=True):
        bar = "█" * int(sc * 35)
        print(f"     {strat:<22s} {sc:.3f}  {bar}")

    print(f"\n  Simulated Net Returns (last {H}-day window):")
    print(f"  {'Strategy':<22s} {'Net Return':>12s}  {'Cost/Income':>12s}")
    print(f"  {'-'*22} {'-'*12}  {'-'*12}")
    for strat, res in sim_results.items():
        if strat == "unhedged":
            continue
        cr   = f"{res['cumulative_return']:+.2%}"
        cost = f"{res.get('cost_pct', 0.0):+.2%}"
        print(f"  {strat:<22s} {cr:>12s}  {cost:>12s}")

    # Plain-language explanation for the recommended strategy
    explanations = {
        "SHORT_HEDGE": (
            "Sell futures contracts equal to your physical volume today. "
            "When you deliver the commodity, close the futures position. "
            "Price drop is offset by futures gain. "
            "Requires a margin account — check with your broker."
        ),
        "PROTECTIVE_PUT": (
            f"Buy put options with a floor at ~{CONFIG['put_otm_factor']:.0%} of today's price. "
            "Pay an upfront premium. If prices fall, the put compensates losses. "
            "If prices rise, you still capture the upside (minus premium)."
        ),
        "COVERED_CALL": (
            f"Write (sell) call options at ~{CONFIG['call_otm_factor']:.0%} of today's price. "
            "Collect premium income now. You already own the physical commodity "
            "so the call is fully covered — no speculative exposure. "
            "Upside above the strike is surrendered."
        ),
        "COLLAR": (
            f"Buy a put (floor ~{CONFIG['put_otm_factor']:.0%}) + sell a call (cap ~{CONFIG['call_otm_factor']:.0%}). "
            "Net premium is near zero (put cost ≈ call income). "
            "Revenue is guaranteed to stay within the defined band — "
            "the most popular structure for agricultural producers."
        ),
        "FORWARD_SWAP": (
            "Fix your sale price today via a forward contract with your broker or trader. "
            "Revenue is 100% certain regardless of market moves. "
            "Best for budget certainty. You give up all upside. "
            "[NOTE: requires OTC broker relationship — synthetic proxy used here]"
        ),
    }

    print(f"\n  What to do ({pred_name}):")
    print("  " + explanations.get(pred_name, "N/A"))
    print(f"\n{'═' * W}\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Hedge AI — SME Strategy Recommendation Training Pipeline"
    )
    p.add_argument(
        "--skip-dataset", action="store_true",
        help=f"Skip dataset rebuild; load existing {DATASET_CSV}"
    )
    p.add_argument(
        "--demo", action="store_true",
        help="Run inference demo only (model must already exist in models/)"
    )
    p.add_argument(
        "--commodity", type=str, default="ZW",
        help="Commodity ticker for inference demo (default: ZW = wheat)"
    )
    return p.parse_args()


def _banner() -> None:
    print("""
 ██╗  ██╗███████╗██████╗  ██████╗ ███████╗     █████╗ ██╗
 ██║  ██║██╔════╝██╔══██╗██╔════╝ ██╔════╝    ██╔══██╗██║
 ███████║█████╗  ██║  ██║██║  ███╗█████╗      ███████║██║
 ██╔══██║██╔══╝  ██║  ██║██║   ██║██╔══╝      ██╔══██║██║
 ██║  ██║███████╗██████╔╝╚██████╔╝███████╗    ██║  ██║██║
 ╚═╝  ╚═╝╚══════╝╚═════╝  ╚═════╝ ╚══════╝    ╚═╝  ╚═╝╚═╝
  SME Commodity Hedging Strategy Recommendation — v1.0
""")


def main() -> None:
    args = parse_args()
    _banner()
    t0 = time.time()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # ── demo-only mode ────────────────────────────────────────────────────────
    if args.demo:
        logger.info("Demo mode — loading existing model ...")
        model, le, meta = load_model(MODELS_DIR)
        logger.info("Loading raw data for context ...")
        raw_data = load_raw_data(RAW_DIR)
        run_inference_demo(model, le, meta, raw_data, commodity=args.commodity)
        return

    # ── Step 1: Load raw CSVs ─────────────────────────────────────────────────
    logger.info("STEP 1 ▸ Loading raw commodity data")
    raw_data = load_raw_data(RAW_DIR)

    # ── Step 2: Build (or load) training dataset ──────────────────────────────
    if args.skip_dataset and DATASET_CSV.exists():
        logger.info(f"STEP 2 ▸ Loading existing dataset from {DATASET_CSV}")
        df = pd.read_csv(DATASET_CSV)
        logger.info(f"  {len(df)} samples loaded.")
    else:
        logger.info("STEP 2 ▸ Building training dataset (simulating strategies) ...")
        logger.info("  This takes 2–5 minutes depending on commodity count.\n")
        df = build_dataset(raw_data)
        df.to_csv(DATASET_CSV, index=False)
        logger.info(f"  Dataset saved → {DATASET_CSV}")

    # ── Step 3: Train ─────────────────────────────────────────────────────────
    logger.info("\nSTEP 3 ▸ Training classifiers")
    best_model, results, le = train_models(df)

    # ── Step 4: Evaluate ──────────────────────────────────────────────────────
    logger.info("\nSTEP 4 ▸ Evaluation")
    evaluate(results, MODELS_DIR)

    # ── Step 5: Save ──────────────────────────────────────────────────────────
    logger.info("\nSTEP 5 ▸ Saving model")
    save_model(best_model, le, STRATEGY_FEATURES, results, MODELS_DIR)

    # ── Step 6: Demo ──────────────────────────────────────────────────────────
    logger.info("\nSTEP 6 ▸ SME Inference Demo")
    run_inference_demo(best_model, le, {"feature_names": STRATEGY_FEATURES}, raw_data,
                       commodity=args.commodity)

    elapsed = time.time() - t0
    logger.info(f"\nPipeline complete in {elapsed:.1f}s")
    logger.info(f"  Model  → {MODEL_PATH}")
    logger.info(f"  Charts → {MODELS_DIR}/confusion_matrix.png")
    logger.info(f"           {MODELS_DIR}/feature_importance.png")
    logger.info(f"\nNext: python api/app.py   (start API server)")
    logger.info(f"      cd hedge-ai && npm run dev   (start React frontend)")
    logger.info(f"      — or —  bash start.sh   (both at once)")


if __name__ == "__main__":
    main()
