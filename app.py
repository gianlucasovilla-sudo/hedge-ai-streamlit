"""
app.py — Hedge AI · Streamlit Demo (self-contained, no API needed)
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ─── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Hedge AI",
    page_icon="📈",
    layout="wide",
)

# ─── Constants ────────────────────────────────────────────────────────────────

DATA_DIR   = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"

COMMODITY_NAMES = {
    "CL": "Crude Oil (WTI)",
    "GC": "Gold",
    "SI": "Silver",
    "HG": "Copper",
    "NG": "Natural Gas",
    "ZC": "Corn",
    "ZW": "Wheat",
    "ZS": "Soybeans",
    "ZM": "Soybean Meal",
    "KC": "Coffee",
    "CT": "Cotton",
    "CC": "Cocoa",
    "SB": "Sugar",
    "HO": "Heating Oil",
}

STRATEGY_COLORS = {
    "SHORT_HEDGE":    "#EF4444",
    "PROTECTIVE_PUT": "#F97316",
    "COLLAR":         "#3B82F6",
    "COVERED_CALL":   "#10B981",
    "FORWARD_SWAP":   "#8B5CF6",
    "TAIL_HEDGE":     "#EC4899",
    "HEDGE_STRONG":   "#EF4444",
    "HEDGE_PARTIAL":  "#F97316",
    "HOLD":           "#6B7280",
}

REGIME_COLORS = {
    "BULL":     "#10B981",
    "BEAR":     "#EF4444",
    "HIGH_VOL": "#F97316",
    "SIDEWAYS": "#6B7280",
}

STRATEGY_DESCRIPTIONS = {
    "SHORT_HEDGE":    "Sell futures to lock in the current price and eliminate downside risk.",
    "PROTECTIVE_PUT": "Buy put options to cap losses while keeping upside exposure.",
    "COLLAR":         "Combine a protective put with a covered call to reduce hedging cost.",
    "COVERED_CALL":   "Sell call options against your position to generate income.",
    "FORWARD_SWAP":   "Fix a future price via a forward swap for full price certainty.",
    "TAIL_HEDGE":     "Hedge against extreme tail-risk events using deep out-of-the-money options.",
    "HEDGE_STRONG":   "Aggressive hedging: lock in prices to protect against large adverse moves.",
    "HEDGE_PARTIAL":  "Partial hedging: maintain some upside while limiting downside exposure.",
    "HOLD":           "Current market conditions do not require an urgent hedge.",
}

# ─── Model loading ────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading ML models...")
def load_model():
    try:
        from src.ml.model_v3 import HedgeAIModelV3
        model = HedgeAIModelV3.load(MODELS_DIR)
        return model, None
    except Exception as e:
        return None, str(e)


@st.cache_data
def load_csv(ticker: str) -> pd.DataFrame:
    path = DATA_DIR / f"{ticker}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def run_prediction(model, df: pd.DataFrame, commodity: str) -> dict:
    import math
    from src.ml.features_v2  import build_features_v2, STATE_FEATURES_V2
    from src.ml.transitions   import validate_raw_df
    from src.ml.garch_fit     import fit_garch, log_returns, _fallback

    df_raw = validate_raw_df(df.copy())

    # Feature engineering
    df_feat = build_features_v2(df_raw)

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

    # Use last valid row
    feat_cols  = [f for f in STATE_FEATURES_V2 if f in df_feat.columns]
    last_valid = df_feat[feat_cols].dropna(how="all")
    if last_valid.empty:
        raise ValueError("Not enough data to compute features.")
    df_last = df_feat.iloc[[-1]]

    # Align features
    for col in model.regime_clf.feature_names:
        if col not in df_last.columns:
            df_last[col] = float("nan")
    df_aligned = df_last[model.regime_clf.feature_names]

    preds = model.predict(df_aligned)
    row   = preds.iloc[0]

    def safe(val, default=0.0):
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        return float(val)

    # GARCH
    try:
        garch = fit_garch(df_raw["close"].values)
    except Exception:
        rets  = log_returns(df_raw["close"].values)
        garch = _fallback(rets, 252)

    regime_classes = model.regime_clf.classes_
    proba_map      = {c: safe(row.get(f"proba_{c}", 0.0)) for c in regime_classes}

    strategy_rec  = str(row.get("strategy_pred",    "COLLAR"))
    strategy_conf = safe(row.get("strategy_confidence", 0.0))

    _FINE = ["SHORT_HEDGE", "PROTECTIVE_PUT", "COVERED_CALL", "COLLAR", "FORWARD_SWAP"]
    _fine_available = hasattr(model, "fine_strategy_clf") and model.fine_strategy_clf is not None
    score_classes   = _FINE if _fine_available else list(model.strategy_clf.classes_)
    strategy_scores = {c: safe(row.get(f"score_{c}", 0.0)) for c in score_classes}

    return {
        "regime":               str(row.get("regime_pred", "SIDEWAYS")),
        "regime_confidence":    safe(row.get("regime_confidence", 0.5)),
        "proba_BULL":           proba_map.get("BULL",     0.25),
        "proba_BEAR":           proba_map.get("BEAR",     0.25),
        "proba_HIGH_VOL":       proba_map.get("HIGH_VOL", 0.25),
        "proba_SIDEWAYS":       proba_map.get("SIDEWAYS", 0.25),
        "return_pred":          safe(row.get("return_pred",  0.0)),
        "return_lower":         safe(row.get("return_lower", -0.05)),
        "return_upper":         safe(row.get("return_upper",  0.05)),
        "vol_pred":             safe(row.get("vol_pred", garch.annualized_vol)),
        "hedge_score":          safe(row.get("hedge_score", 50.0)),
        "strategy_recommendation": strategy_rec,
        "strategy_confidence":     strategy_conf,
        "strategy_scores":         strategy_scores,
        "garch_annualized_vol":    garch.annualized_vol,
        "garch_persistence":       garch.persistence,
        "garch_half_life":         garch.half_life,
        "commodity":               commodity,
    }


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    if (ROOT / "logo.png").exists():
        st.image(str(ROOT / "logo.png"))
    else:
        st.title("📈 Hedge AI")
    st.markdown("**Commodity Hedging Intelligence**")
    st.divider()

    available = [t for t in COMMODITY_NAMES if (DATA_DIR / f"{t}.csv").exists()]
    ticker = st.selectbox(
        "Select commodity",
        available,
        format_func=lambda t: f"{t} — {COMMODITY_NAMES[t]}",
    )

    lookback = st.slider("History window (days)", 120, 1000, 500, step=10)
    st.divider()
    run = st.button("▶ Run Analysis", type="primary", use_container_width=True)

# ─── Load model ───────────────────────────────────────────────────────────────

model, model_error = load_model()

if model_error:
    st.error(f"Could not load ML models: {model_error}")
    st.stop()

# ─── Main ─────────────────────────────────────────────────────────────────────

st.title("Hedge AI · Strategy Recommender")
st.caption("ML-powered commodity hedging strategy recommendations for SMEs")

df_full = load_csv(ticker)
if df_full.empty:
    st.error(f"No data found for {ticker}.")
    st.stop()

df = df_full.tail(lookback).copy()
commodity_label = COMMODITY_NAMES.get(ticker, ticker)

# ─── Price chart ─────────────────────────────────────────────────────────────

col1, col2, col3 = st.columns(3)
latest = df["close"].iloc[-1]
prev   = df["close"].iloc[-2]
change = (latest - prev) / prev * 100
high52 = df["close"].tail(252).max()
low52  = df["close"].tail(252).min()

col1.metric("Last Price",    f"{latest:.2f}", f"{change:+.2f}%")
col2.metric("52-week High",  f"{high52:.2f}")
col3.metric("52-week Low",   f"{low52:.2f}")

st.subheader(f"{commodity_label} — Price History")
chart_df = df.set_index("date")[["close"]].rename(columns={"close": "Close Price"})
st.line_chart(chart_df, height=280)

# ─── Analysis ────────────────────────────────────────────────────────────────

st.divider()

if run or "last_result" in st.session_state:
    if run:
        if len(df) < 65:
            st.error("Not enough data — need at least 65 bars.")
            st.stop()
        with st.spinner("Running ML analysis..."):
            try:
                result = run_prediction(model, df, ticker)
                st.session_state["last_result"] = result
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()
    else:
        result = st.session_state["last_result"]

    strategy = result["strategy_recommendation"]
    s_conf   = result["strategy_confidence"]
    regime   = result["regime"]
    r_conf   = result["regime_confidence"]

    s_color = STRATEGY_COLORS.get(strategy, "#3B82F6")
    r_color = REGIME_COLORS.get(regime,   "#6B7280")

    st.subheader("📊 Analysis Results")
    left, right = st.columns(2)

    with left:
        st.markdown(
            f"""
            <div style="background:{s_color}22;border:2px solid {s_color};
                        border-radius:12px;padding:20px;text-align:center;">
                <div style="font-size:13px;color:{s_color};font-weight:600;
                            text-transform:uppercase;letter-spacing:1px;">
                    Recommended Strategy
                </div>
                <div style="font-size:28px;font-weight:800;color:{s_color};margin:8px 0;">
                    {strategy.replace('_', ' ')}
                </div>
                <div style="font-size:13px;color:#888;">
                    Confidence: {s_conf*100:.0f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(STRATEGY_DESCRIPTIONS.get(strategy, ""))

    with right:
        st.markdown(
            f"""
            <div style="background:{r_color}22;border:2px solid {r_color};
                        border-radius:12px;padding:20px;text-align:center;">
                <div style="font-size:13px;color:{r_color};font-weight:600;
                            text-transform:uppercase;letter-spacing:1px;">
                    Market Regime
                </div>
                <div style="font-size:28px;font-weight:800;color:{r_color};margin:8px 0;">
                    {regime}
                </div>
                <div style="font-size:13px;color:#888;">
                    Confidence: {r_conf*100:.0f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hedge Score",     f"{result['hedge_score']:.0f} / 100")
    c2.metric("Predicted Vol",   f"{result['vol_pred']*100:.1f}%",      "annualized")
    c3.metric("Expected Return", f"{result['return_pred']*100:+.1f}%",
              f"[{result['return_lower']*100:+.1f}%, {result['return_upper']*100:+.1f}%]")
    c4.metric("GARCH Vol",       f"{result['garch_annualized_vol']*100:.1f}%",
              f"half-life {result['garch_half_life']:.0f}d")

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("Regime Probabilities")
    prob_df = pd.DataFrame({
        "Regime":      ["BULL", "BEAR", "HIGH_VOL", "SIDEWAYS"],
        "Probability": [
            result["proba_BULL"]     * 100,
            result["proba_BEAR"]     * 100,
            result["proba_HIGH_VOL"] * 100,
            result["proba_SIDEWAYS"] * 100,
        ],
    }).set_index("Regime")
    st.bar_chart(prob_df, height=200)

    scores = result.get("strategy_scores", {})
    if scores:
        st.subheader("Strategy Scores")
        score_df = pd.DataFrame({
            "Strategy": [k.replace("_", " ") for k in scores],
            "Score":    list(scores.values()),
        }).set_index("Strategy")
        st.bar_chart(score_df, height=200)

else:
    st.info("Select a commodity and click **▶ Run Analysis** to get a strategy recommendation.", icon="👈")
    st.markdown("""
    **How it works:**
    1. Pick a commodity from the sidebar
    2. Adjust the historical window if needed
    3. Click **Run Analysis**
    4. The ML model classifies the market regime and recommends the optimal hedging strategy
    """)
