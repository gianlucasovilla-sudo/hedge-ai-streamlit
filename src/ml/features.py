"""
features.py — Feature engineering da dati OHLCV + Open Interest (TurtleTrader format).

Ogni riga del CSV raw TurtleTrader ha:
    date, open, high, low, close, volume, open_interest

Output: DataFrame con le feature dello STATO al tempo t che entrano nelle transitions.

Feature calcolate
─────────────────
Rendimenti (log)
  ret_1d, ret_5d, ret_20d, ret_60d

Volatilità
  vol_garch_ann    — GARCH(1,1) annualizzata (rolling window 252d)
  vol_hist_20d     — vol storica realizzata 20gg (√252·std)
  vol_hist_60d     — vol storica realizzata 60gg

Momentum / Trend
  roc_20d          — Rate of Change 20gg ((close/close[-20]) − 1)
  roc_60d          — Rate of Change 60gg
  price_ma20_ratio — close / MA(20)
  price_ma60_ratio — close / MA(60)
  rsi_14           — Relative Strength Index 14gg

Range / Volatilità di prezzo
  atr_14_norm      — ATR(14) / close  (normalizzato)
  hl_range_20d     — (max_high − min_low) / close negli ultimi 20gg

Open Interest
  oi_change_5d     — Δ% OI a 5gg
  oi_change_20d    — Δ% OI a 20gg
  oi_vol_ratio     — OI / Volume (liquidità relativa)

Volume
  vol_change_5d    — Δ% volume a 5gg (normalizzato per MA)

Distribuzione rendimenti
  skew_20d         — skewness log-return 20gg
  kurt_20d         — kurtosi in eccesso log-return 20gg

Basis proxy (se presente colonna futures_close)
  basis            — (futures_close − close) / close
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

from .garch_fit import rolling_garch_vol

# ─── Costanti ────────────────────────────────────────────────────────────────

_TRADING_DAYS = 252
_MIN_GARCH_OBS = 60          # minimo osservazioni per GARCH rolling
_GARCH_WINDOW  = 252         # finestra rolling GARCH

# ─── Colonne attese nel CSV raw ───────────────────────────────────────────────

RAW_COLS = ["date", "open", "high", "low", "close", "volume", "open_interest"]

# ─── Nomi delle feature di stato ─────────────────────────────────────────────

STATE_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d",
    "vol_garch_ann", "vol_hist_20d", "vol_hist_60d",
    "roc_20d", "roc_60d",
    "price_ma20_ratio", "price_ma60_ratio",
    "rsi_14",
    "atr_14_norm", "hl_range_20d",
    "oi_change_5d", "oi_change_20d", "oi_vol_ratio",
    "vol_change_5d",
    "skew_20d", "kurt_20d",
]


# ─── Helper ───────────────────────────────────────────────────────────────────

def _pct_change_n(series: pd.Series, n: int) -> pd.Series:
    """Variazione percentuale su n periodi (ritorna NaN se window troppo corta)."""
    return series.pct_change(n)


def _log_return_n(series: pd.Series, n: int) -> pd.Series:
    return np.log(series / series.shift(n))


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta  = close.diff()
    gain   = delta.clip(lower=0)
    loss   = (-delta).clip(lower=0)
    avg_g  = gain.ewm(span=window, min_periods=window, adjust=False).mean()
    avg_l  = loss.ewm(span=window, min_periods=window, adjust=False).mean()
    rs     = avg_g / avg_l.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    hl  = high - low
    hpc = (high - close.shift(1)).abs()
    lpc = (low  - close.shift(1)).abs()
    tr  = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
    return tr.ewm(span=window, min_periods=window, adjust=False).mean()


def _rolling_skew(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window // 2).skew()


def _rolling_kurt(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window // 2).kurt()


def _rolling_hist_vol(log_ret: pd.Series, window: int) -> pd.Series:
    return log_ret.rolling(window, min_periods=window // 2).std() * np.sqrt(_TRADING_DAYS)


# ─── Main function ────────────────────────────────────────────────────────────

def build_features(
    df_raw: pd.DataFrame,
    futures_close: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Calcola tutte le feature di stato da un DataFrame OHLCV+OI.

    Parameters
    ----------
    df_raw        : DataFrame con colonne date, open, high, low, close, volume, open_interest
                    (già ordinato per data crescente, index = RangeIndex o DatetimeIndex)
    futures_close : serie opzionale dei prezzi futures per calcolare il basis

    Returns
    -------
    DataFrame con le stesse righe di df_raw + colonne STATE_FEATURES.
    Le prime ~60 righe avranno NaN su molte feature (window warm-up).
    """
    df = df_raw.copy()

    # ── Assicura datetime index ────────────────────────────────────────────
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

    close  = df["close"].astype(float)
    high   = df["high"].astype(float)
    low    = df["low"].astype(float)
    volume = df["volume"].astype(float).replace(0, np.nan)
    oi     = df["open_interest"].astype(float).replace(0, np.nan)

    log_ret = np.log(close / close.shift(1))

    # ── Rendimenti log ────────────────────────────────────────────────────
    df["ret_1d"]  = log_ret
    df["ret_5d"]  = _log_return_n(close, 5)
    df["ret_20d"] = _log_return_n(close, 20)
    df["ret_60d"] = _log_return_n(close, 60)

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

    # ── RSI ───────────────────────────────────────────────────────────────
    df["rsi_14"] = _rsi(close, 14)

    # ── ATR normalizzato ─────────────────────────────────────────────────
    atr = _atr(high, low, close, 14)
    df["atr_14_norm"]  = atr / close
    df["hl_range_20d"] = (
        high.rolling(20, min_periods=10).max() - low.rolling(20, min_periods=10).min()
    ) / close

    # ── Open Interest ─────────────────────────────────────────────────────
    df["oi_change_5d"]  = _pct_change_n(oi, 5)
    df["oi_change_20d"] = _pct_change_n(oi, 20)
    df["oi_vol_ratio"]  = oi / volume

    # ── Volume ────────────────────────────────────────────────────────────
    vol_ma20 = volume.rolling(20, min_periods=5).mean()
    df["vol_change_5d"] = volume / vol_ma20 - 1.0

    # ── Distribuzione rendimenti ──────────────────────────────────────────
    df["skew_20d"] = _rolling_skew(log_ret, 20)
    df["kurt_20d"] = _rolling_kurt(log_ret, 20)

    # ── Basis proxy (opzionale) ──────────────────────────────────────────
    if futures_close is not None:
        fc = pd.Series(futures_close.values, index=df.index, dtype=float)
        df["basis"] = (fc - close) / close
        if "basis" not in STATE_FEATURES:
            STATE_FEATURES.append("basis")

    return df


def validate_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Valida e normalizza il DataFrame raw TurtleTrader.
    Accetta colonne case-insensitive, rinomina, riempie OI a 0 se mancante.
    """
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Mapping colonne TurtleTrader → nostro schema
    rename_map = {
        "datetime": "date",
        "settle":   "close",
        "oi":       "open_interest",
        "openinterest": "open_interest",
        "open_interest": "open_interest",
    }
    df = df.rename(columns=rename_map)

    # Verifica colonne obbligatorie
    missing = [c for c in ["date", "close"] if c not in df.columns]
    if missing:
        raise ValueError(f"Colonne mancanti nel CSV: {missing}")

    # Aggiunge colonne opzionali se mancanti
    for col in ["open", "high", "low"]:
        if col not in df.columns:
            df[col] = df["close"]
    if "volume" not in df.columns:
        df["volume"] = 1.0
    if "open_interest" not in df.columns:
        df["open_interest"] = 0.0

    # Conversioni
    for col in ["open", "high", "low", "close", "volume", "open_interest"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    df = df.sort_values("date").reset_index(drop=True)

    return df[["date", "open", "high", "low", "close", "volume", "open_interest"]]
