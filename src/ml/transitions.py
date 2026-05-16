"""
transitions.py — Costruisce il dataset di transizioni per il training del modello.

Una TRANSIZIONE è la coppia:
    (stato al tempo t)  →  (outcome a t + HORIZON_DAYS)

Schema di transitions.csv
──────────────────────────
  commodity      : ticker / nome file sorgente
  date           : data dell'osservazione t
  <STATE_FEATURES>: feature di mercato a t  (vedi features.py)
  fwd_return_20d : rendimento log futuro  log(close[t+H] / close[t])
  fwd_vol_20d    : volatilità realizzata  std(ret[t+1..t+H]) × √252
  fwd_drawdown   : max drawdown da close[t] a close[t+H]
  direction      : 1 se fwd_return_20d > 0, 0 altrimenti
  regime         : BULL | BEAR | SIDEWAYS | HIGH_VOL

Definizione regimi
──────────────────
  HIGH_VOL  : fwd_vol_20d > soglia_alta (default 0.35 annualizzata)
  BULL      : fwd_return_20d > +soglia_ret  (default +3%)
  BEAR      : fwd_return_20d < −soglia_ret  (default −3%)
  SIDEWAYS  : resto
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .features        import validate_raw_df
from .features_v2     import STATE_FEATURES_V2, build_features_v2
from .strategy_labels import add_strategy_labels

# Usa features_v2 come default
STATE_FEATURES = STATE_FEATURES_V2
build_features  = build_features_v2

logger = logging.getLogger(__name__)

# ─── Parametri transizioni ────────────────────────────────────────────────────

HORIZON_DAYS      = 20     # t + 20 giorni lavorativi
VOL_HIGH_THRESH   = 0.35   # soglia vol annualizzata per regime HIGH_VOL
RET_BULL_THRESH   = 0.03   # +3% in 20gg → BULL
RET_BEAR_THRESH   = -0.03  # -3% in 20gg → BEAR


# ─── Calcolo outcome ─────────────────────────────────────────────────────────

def _compute_outcomes(
    close: pd.Series,
    log_ret: pd.Series,
    horizon: int,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Restituisce (fwd_return, fwd_vol, fwd_drawdown, direction, regime)
    allineati con l'indice di close.

    fwd_return[i] = log(close[i+H] / close[i])
    fwd_vol[i]    = std(log_ret[i+1 .. i+H]) × √252
    fwd_drawdown[i] = max_drawdown(close[i .. i+H])
    """
    n = len(close)

    fwd_return   = pd.Series(np.nan, index=close.index, dtype=float)
    fwd_vol      = pd.Series(np.nan, index=close.index, dtype=float)
    fwd_drawdown = pd.Series(np.nan, index=close.index, dtype=float)

    for i in range(n - horizon):
        c_t   = close.iloc[i]
        c_th  = close.iloc[i + horizon]

        if c_t <= 0 or c_th <= 0:
            continue

        fwd_return.iloc[i] = math.log(c_th / c_t)

        window_ret  = log_ret.iloc[i + 1 : i + horizon + 1].dropna()
        if len(window_ret) > 1:
            fwd_vol.iloc[i] = float(window_ret.std(ddof=1)) * math.sqrt(252)

        # max drawdown nella finestra [t, t+H]
        window_close = close.iloc[i : i + horizon + 1]
        peak = window_close.iloc[0]
        max_dd = 0.0
        for p in window_close:
            if p > peak:
                peak = p
            dd = (peak - p) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
        fwd_drawdown.iloc[i] = max_dd

    direction = (fwd_return > 0).astype(float)
    direction[fwd_return.isna()] = np.nan

    regime = _assign_regime(fwd_return, fwd_vol)

    return fwd_return, fwd_vol, fwd_drawdown, direction, regime


def _assign_regime(
    fwd_return: pd.Series,
    fwd_vol:    pd.Series,
) -> pd.Series:
    """Assegna il regime di mercato in base a return e vol futuri."""
    regime = pd.Series("SIDEWAYS", index=fwd_return.index, dtype=object)

    regime[fwd_vol  > VOL_HIGH_THRESH]                                 = "HIGH_VOL"
    regime[(fwd_return > RET_BULL_THRESH) & (fwd_vol <= VOL_HIGH_THRESH)] = "BULL"
    regime[(fwd_return < RET_BEAR_THRESH) & (fwd_vol <= VOL_HIGH_THRESH)] = "BEAR"

    regime[fwd_return.isna() | fwd_vol.isna()] = np.nan
    return regime


# ─── Builder per singolo file ─────────────────────────────────────────────────

def build_transitions_for_file(
    csv_path: Path,
    commodity: Optional[str] = None,
    horizon:   int           = HORIZON_DAYS,
) -> pd.DataFrame:
    """
    Legge un CSV TurtleTrader (OHLCV+OI) e restituisce il DataFrame
    delle transizioni per quella commodity.

    Parameters
    ----------
    csv_path  : percorso al file CSV raw
    commodity : nome della commodity (default = nome del file senza estensione)
    horizon   : numero di giorni lavorativi per l'outcome (default 20)

    Returns
    -------
    DataFrame con colonne: commodity, date, <STATE_FEATURES>,
                           fwd_return_20d, fwd_vol_20d, fwd_drawdown,
                           direction, regime
    """
    if commodity is None:
        commodity = csv_path.stem.upper()

    logger.info(f"  Elaboro {commodity} da {csv_path.name} ...")

    # 1. Carica e valida
    df_raw = pd.read_csv(csv_path)
    df_raw = validate_raw_df(df_raw)

    if len(df_raw) < 80:
        logger.warning(f"  {commodity}: solo {len(df_raw)} righe — skip")
        return pd.DataFrame()

    # 2. Feature engineering
    df_feat = build_features(df_raw)

    # 3. Outcome a t+H
    close   = df_feat["close"].astype(float)
    log_ret = df_feat["ret_1d"]

    fwd_return, fwd_vol, fwd_drawdown, direction, regime = _compute_outcomes(
        close, log_ret, horizon
    )

    df_feat["fwd_return_20d"] = fwd_return
    df_feat["fwd_vol_20d"]    = fwd_vol
    df_feat["fwd_drawdown"]   = fwd_drawdown
    df_feat["direction"]      = direction
    df_feat["regime"]         = regime

    # 4. Aggiunge colonna commodity e seleziona colonne
    df_feat.insert(0, "commodity", commodity)

    # Aggiunge etichette di strategia ottimale
    df_feat = add_strategy_labels(df_feat, horizon=horizon)

    output_cols = (
        ["commodity", "date"]
        + [f for f in STATE_FEATURES if f in df_feat.columns]
        + ["fwd_return_20d", "fwd_vol_20d", "fwd_drawdown", "direction", "regime", "optimal_strategy"]
    )
    df_out = df_feat[output_cols].dropna(
        subset=["fwd_return_20d", "fwd_vol_20d", "regime"]
    )

    # Droppa righe dove troppo poche feature sono disponibili
    state_cols = [f for f in STATE_FEATURES if f in df_out.columns]
    min_non_nan = int(len(state_cols) * 0.70)
    mask = df_out[state_cols].notna().sum(axis=1) >= min_non_nan
    df_out = df_out[mask].reset_index(drop=True)

    logger.info(
        f"  {commodity}: {len(df_out)} transizioni valide "
        f"regime={df_out['regime'].value_counts().to_dict()} "
        f"strategy={df_out['optimal_strategy'].value_counts().to_dict()}"
    )
    return df_out


# ─── Builder per cartella di file ─────────────────────────────────────────────

def build_transitions_from_directory(
    raw_dir:    Path,
    output_csv: Path,
    glob:       str = "*.csv",
    horizon:    int = HORIZON_DAYS,
) -> pd.DataFrame:
    """
    Processa tutti i CSV nella cartella raw_dir e salva transitions.csv.

    Parameters
    ----------
    raw_dir    : cartella con i CSV TurtleTrader (es. data/raw/)
    output_csv : dove salvare transitions.csv (es. data/processed/transitions.csv)
    glob       : pattern per filtrare file (default *.csv)
    horizon    : giorni futuri per l'outcome

    Returns
    -------
    DataFrame concatenato di tutte le transizioni.
    """
    csv_files = sorted(raw_dir.glob(glob))
    if not csv_files:
        raise FileNotFoundError(
            f"Nessun file CSV trovato in {raw_dir}. "
            "Metti i file OHLCV+OI di TurtleTrader in data/raw/"
        )

    all_frames: List[pd.DataFrame] = []
    for f in csv_files:
        try:
            df = build_transitions_for_file(f, horizon=horizon)
            if not df.empty:
                all_frames.append(df)
        except Exception as e:
            logger.warning(f"  Errore su {f.name}: {e}")

    if not all_frames:
        raise RuntimeError("Nessuna transizione valida costruita. Controlla i CSV raw.")

    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined.sort_values(["date", "commodity"]).reset_index(drop=True)

    # ── Feature cross-commodity ──────────────────────────────────────────
    combined = _add_cross_commodity_features(combined)

    # Salva
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_csv, index=False)
    logger.info(
        f"\nTransizioni salvate: {output_csv}\n"
        f"  Totale righe      : {len(combined)}\n"
        f"  Commodity         : {combined['commodity'].nunique()}\n"
        f"  Periodo           : {combined['date'].min().date()} → {combined['date'].max().date()}\n"
        f"  Regimi            : {combined['regime'].value_counts().to_dict()}\n"
        f"  Strategie ottimali: {combined['optimal_strategy'].value_counts().to_dict()}"
    )
    return combined


# ─── Feature cross-commodity ─────────────────────────────────────────────────

def _add_cross_commodity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggiunge feature che catturano le relazioni tra commodity diverse.

    Feature aggiunte
    ────────────────
    cross_corr_60d_{A}_{B}  — correlazione rolling 60gg tra ret_1d di A e B
    rel_strength_{C}        — rendimento 20d di C vs media degli altri
    spread_vol_{A}_{B}      — differenza di vol_hist_20d tra A e B

    Se c'è solo una commodity, ritorna df invariato.
    """
    commodities = df["commodity"].unique().tolist()
    if len(commodities) < 2:
        return df

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Pivot: ret_1d per commodity × date
    pivot_ret = df.pivot_table(index="date", columns="commodity", values="ret_1d")
    pivot_ret = pivot_ret.sort_index()

    pivot_vol = df.pivot_table(index="date", columns="commodity", values="vol_hist_20d")
    pivot_vol = pivot_vol.sort_index()

    # ── Correlazione rolling 60gg tra ogni coppia ─────────────────────────
    pairs = []
    for i, a in enumerate(commodities):
        for b in commodities[i + 1:]:
            if a not in pivot_ret.columns or b not in pivot_ret.columns:
                continue
            col = f"cross_corr_{a}_{b}"
            corr_series = pivot_ret[a].rolling(60, min_periods=20).corr(pivot_ret[b])
            pairs.append((col, corr_series))
            logger.info(f"  Cross feature: {col}")

    for col, series in pairs:
        series.name = col
        df = df.merge(
            series.reset_index().rename(columns={series.name: col}),
            on="date", how="left",
        )

    # ── Forza relativa: 20d return di C vs media degli altri ──────────────
    pivot_roc20 = df.pivot_table(index="date", columns="commodity", values="roc_20d")
    pivot_roc20 = pivot_roc20.sort_index()

    for c in commodities:
        if c not in pivot_roc20.columns:
            continue
        others = [x for x in commodities if x != c and x in pivot_roc20.columns]
        if not others:
            continue
        mean_others = pivot_roc20[others].mean(axis=1)
        rel = pivot_roc20[c] - mean_others
        rel.name = f"rel_strength_{c}"
        df = df.merge(
            rel.reset_index().rename(columns={rel.name: f"rel_strength_{c}"}),
            on="date", how="left",
        )

    # ── Spread di volatilità tra coppie ──────────────────────────────────
    for i, a in enumerate(commodities):
        for b in commodities[i + 1:]:
            if a not in pivot_vol.columns or b not in pivot_vol.columns:
                continue
            spread = pivot_vol[a] - pivot_vol[b]
            col    = f"spread_vol_{a}_{b}"
            spread.name = col
            df = df.merge(
                spread.reset_index().rename(columns={col: col}),
                on="date", how="left",
            )

    return df


# ─── Splitting train / validation ─────────────────────────────────────────────

def time_split(
    df:             pd.DataFrame,
    val_cutoff:     str  = "2022-01-01",
    test_cutoff:    str  = "2023-01-01",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split temporale (no data leakage): train / validation / test.

    Returns
    -------
    (df_train, df_val, df_test)
    """
    df["date"] = pd.to_datetime(df["date"])
    val_dt  = pd.Timestamp(val_cutoff)
    test_dt = pd.Timestamp(test_cutoff)

    df_train = df[df["date"] <  val_dt].copy()
    df_val   = df[(df["date"] >= val_dt) & (df["date"] < test_dt)].copy()
    df_test  = df[df["date"] >= test_dt].copy()

    logger.info(
        f"Split temporale → "
        f"train: {len(df_train)}, val: {len(df_val)}, test: {len(df_test)}"
    )
    return df_train, df_val, df_test
