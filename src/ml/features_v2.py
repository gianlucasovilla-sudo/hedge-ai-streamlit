"""
features_v2.py — Feature set migliorato per Hedge AI.

Differenze rispetto a features.py (v1)
────────────────────────────────────────
RIMOSSO
  - oi_change_5d, oi_change_20d, oi_vol_ratio  (100% NaN perché OI = 0 nei dati Yahoo)

AGGIUNTO
  - ret_120d, ret_252d          — momentum lungo termine
  - sharpe_20d, sharpe_60d      — rendimento aggiustato per rischio (momentum/vol)
  - zscore_252d                 — distanza dal prezzo medio annuo (mean-reversion signal)
  - adx_14                      — forza del trend (proxy ADX)
  - seasonality_sin, _cos       — stagionalità mensile (encoding ciclico)
  - quarter_sin, quarter_cos    — stagionalità trimestrale
  - vol_regime                  — vol corrente vs vol 252d (1=sopra media, 0=sotto)
  - ret_vol_divergence          — divergenza tra momentum e volatilità
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

from .garch_fit import rolling_garch_vol
from .features  import (
    RAW_COLS,
    validate_raw_df,
    _rsi,
    _atr,
    _rolling_hist_vol,
    _rolling_skew,
    _rolling_kurt,
    _log_return_n,
    _pct_change_n,
    _TRADING_DAYS,
    _GARCH_WINDOW,
    _MIN_GARCH_OBS,
)

# ─── Feature names v2 ────────────────────────────────────────────────────────

STATE_FEATURES_V2 = [
    # Rendimenti
    "ret_1d", "ret_5d", "ret_20d", "ret_60d", "ret_120d", "ret_252d",
    # Volatilità
    "vol_garch_ann", "vol_hist_20d", "vol_hist_60d",
    # Momentum / Trend
    "roc_20d", "roc_60d",
    "price_ma20_ratio", "price_ma60_ratio",
    "rsi_14",
    # Momentum aggiustato per rischio
    "sharpe_20d", "sharpe_60d",
    # Mean-reversion
    "zscore_252d",
    # Trend strength
    "adx_14",
    # Range
    "atr_14_norm", "hl_range_20d",
    # Volume
    "vol_change_5d",
    # Distribuzione
    "skew_20d", "kurt_20d",
    # Regime volatilità
    "vol_regime",
    "ret_vol_divergence",
    # Stagionalità
    "seasonality_sin", "seasonality_cos",
    "quarter_sin", "quarter_cos",
]


# ─── Nuove feature ────────────────────────────────────────────────────────────

def _rolling_sharpe(log_ret: pd.Series, window: int, rf_daily: float = 0.035 / 252) -> pd.Series:
    """Sharpe ratio rolling: (mean_ret - rf) / std_ret * sqrt(252)"""
    mu  = log_ret.rolling(window, min_periods=window // 2).mean()
    std = log_ret.rolling(window, min_periods=window // 2).std()
    return ((mu - rf_daily) / std.replace(0, np.nan)) * np.sqrt(_TRADING_DAYS)


def _zscore(series: pd.Series, window: int) -> pd.Series:
    """Z-score rolling: (x - mean) / std"""
    mu  = series.rolling(window, min_periods=window // 2).mean()
    std = series.rolling(window, min_periods=window // 2).std()
    return (series - mu) / std.replace(0, np.nan)


def _adx_proxy(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """
    Proxy ADX semplificato (non identico all'ADX standard, ma cattura la forza del trend).
    ADX proxy = EMA(|HL_range| / ATR) * 100
    Valori > 25 indicano trend forte.
    """
    hl  = high - low
    atr = _atr(high, low, close, window)
    ratio = hl / atr.replace(0, np.nan)
    adx_proxy = ratio.ewm(span=window, min_periods=window // 2, adjust=False).mean() * 100
    return adx_proxy


def _seasonality_encoding(dates: pd.Series) -> pd.DataFrame:
    """
    Encoding ciclico di mese e trimestre.
    Evita discontinuità (gennaio ≠ dicembre numericamente) usando sin/cos.
    """
    month   = pd.to_datetime(dates).dt.month
    quarter = pd.to_datetime(dates).dt.quarter

    return pd.DataFrame({
        "seasonality_sin": np.sin(2 * np.pi * month   / 12),
        "seasonality_cos": np.cos(2 * np.pi * month   / 12),
        "quarter_sin":     np.sin(2 * np.pi * quarter / 4),
        "quarter_cos":     np.cos(2 * np.pi * quarter / 4),
    }, index=dates.index)


# ─── Main ─────────────────────────────────────────────────────────────────────

def build_features_v2(
    df_raw: pd.DataFrame,
    futures_close: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Versione migliorata di build_features con feature set v2.
    Stessa interfaccia di build_features().
    """
    df = df_raw.copy()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

    close  = df["close"].astype(float)
    high   = df["high"].astype(float)
    low    = df["low"].astype(float)
    volume = df["volume"].astype(float).replace(0, np.nan)

    log_ret = np.log(close / close.shift(1))

    # ── Rendimenti log ────────────────────────────────────────────────────
    df["ret_1d"]   = log_ret
    df["ret_5d"]   = _log_return_n(close, 5)
    df["ret_20d"]  = _log_return_n(close, 20)
    df["ret_60d"]  = _log_return_n(close, 60)
    df["ret_120d"] = _log_return_n(close, 120)
    df["ret_252d"] = _log_return_n(close, 252)

    # ── Volatilità GARCH rolling ──────────────────────────────────────────
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        garch_vols = rolling_garch_vol(
            close.values,
            window       = _GARCH_WINDOW,
            trading_days = _TRADING_DAYS,
            min_obs      = _MIN_GARCH_OBS,
        )
    df["vol_garch_ann"] = garch_vols

    # ── Volatilità storica ────────────────────────────────────────────────
    df["vol_hist_20d"] = _rolling_hist_vol(log_ret, 20)
    df["vol_hist_60d"] = _rolling_hist_vol(log_ret, 60)

    # ── Momentum / Trend ─────────────────────────────────────────────────
    df["roc_20d"] = _pct_change_n(close, 20)
    df["roc_60d"] = _pct_change_n(close, 60)

    ma20 = close.rolling(20, min_periods=10).mean()
    ma60 = close.rolling(60, min_periods=30).mean()
    df["price_ma20_ratio"] = close / ma20 - 1.0
    df["price_ma60_ratio"] = close / ma60 - 1.0

    df["rsi_14"] = _rsi(close, 14)

    # ── Sharpe rolling (momentum aggiustato per rischio) ──────────────────
    df["sharpe_20d"] = _rolling_sharpe(log_ret, 20)
    df["sharpe_60d"] = _rolling_sharpe(log_ret, 60)

    # ── Mean-reversion: Z-score a 252gg ───────────────────────────────────
    df["zscore_252d"] = _zscore(close, 252)

    # ── ADX proxy ─────────────────────────────────────────────────────────
    df["adx_14"] = _adx_proxy(high, low, close, 14)

    # ── Range / ATR ───────────────────────────────────────────────────────
    atr = _atr(high, low, close, 14)
    df["atr_14_norm"]  = atr / close
    df["hl_range_20d"] = (
        high.rolling(20, min_periods=10).max() - low.rolling(20, min_periods=10).min()
    ) / close

    # ── Volume ────────────────────────────────────────────────────────────
    vol_ma20 = volume.rolling(20, min_periods=5).mean()
    df["vol_change_5d"] = volume / vol_ma20 - 1.0

    # ── Distribuzione rendimenti ──────────────────────────────────────────
    df["skew_20d"] = _rolling_skew(log_ret, 20)
    df["kurt_20d"] = _rolling_kurt(log_ret, 20)

    # ── Regime volatilità: vol corrente vs media annua ────────────────────
    vol_252_mean = df["vol_hist_60d"].rolling(252, min_periods=60).mean()
    df["vol_regime"] = (df["vol_hist_60d"] > vol_252_mean).astype(float)

    # ── Divergenza rendimento / volatilità ────────────────────────────────
    # Segnale: momentum positivo + vol bassa = forte segnale rialzista
    df["ret_vol_divergence"] = df["roc_20d"] / df["vol_hist_20d"].replace(0, np.nan)

    # ── Stagionalità ──────────────────────────────────────────────────────
    date_col = df["date"] if "date" in df.columns else pd.Series(
        pd.date_range(start="2010-01-01", periods=len(df), freq="B"), index=df.index
    )
    seas = _seasonality_encoding(date_col)
    df = pd.concat([df, seas], axis=1)

    # ── Basis proxy (opzionale) ───────────────────────────────────────────
    if futures_close is not None:
        fc = pd.Series(futures_close.values, index=df.index, dtype=float)
        df["basis"] = (fc - close) / close

    return df
