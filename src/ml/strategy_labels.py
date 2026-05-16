"""
strategy_labels.py — Calcola le etichette di strategia ottimale per il training.

Prospettiva: VENDITORE dell'asset fisico.
L'azienda detiene (o produce) la commodity e la vende sul mercato fisico.
I derivati sono usati SOLO come copertura (hedging), mai per speculazione.
→ LONG_HEDGE e LONG_HEDGE_TAIL sono esclusi: acquistare futures sarebbe
  raddoppiare l'esposizione long, non coprirla.

Strategie supportate (seller-side)
────────────────────────────────────
  SHORT_HEDGE     — vendita futures: blocca il prezzo di vendita, copre il ribasso
  COVERED_CALL    — call ATM venduta sulla posizione fisica long (reddito da premio)
  PROTECTIVE_PUT  — put ATM comprata: limita le perdite al ribasso
  COLLAR          — protective put + covered call, range P&L definito a basso costo
  TAIL_HEDGE      — put OTM 20-delta: protezione da eventi estremi (crash)
  BUFFER          — struttura opzionale con buffer 10% e cap 5%
  COLLAR_BUFFER   — combinazione: collar 60% + buffer 40%

La strategia "ottimale" è quella con il payoff netto massimo
dato il risultato realizzato a t+20 (fwd_return, fwd_vol, fwd_drawdown).
I payoff sono approssimazioni analitiche calibrate su volatilità storica.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pandas as pd

# ─── Catalogo strategie ───────────────────────────────────────────────────────

STRATEGIES = [
    "SHORT_HEDGE",
    "COVERED_CALL",
    "PROTECTIVE_PUT",
    "COLLAR",
    "TAIL_HEDGE",
    "BUFFER",
    "COLLAR_BUFFER",
]

STRATEGY_DESCRIPTIONS = {
    "SHORT_HEDGE":    "Short hedge con futures — vendita futures per bloccare il prezzo e coprire il ribasso",
    "COVERED_CALL":   "Covered call — vendita call ATM su posizione fisica long per generare premio",
    "PROTECTIVE_PUT": "Protective put — acquisto put ATM per limitare perdite al ribasso",
    "COLLAR":         "Collar — protective put + covered call, range P&L definito a basso costo",
    "TAIL_HEDGE":     "Tail hedge — put OTM per protezione da eventi estremi (crash)",
    "BUFFER":         "Buffer strategy — struttura opzionale con buffer 10% downside e cap 5%",
    "COLLAR_BUFFER":  "Collar + Buffer — combo collar 60% e struttura buffer 40%",
}


# ─── Costo opzione (approssimazione BSM) ─────────────────────────────────────

def _option_cost(sigma: float, horizon_days: int = 20, moneyness: str = "atm") -> float:
    """
    Approssimazione del costo opzione come frazione del nozionale.
    Basata sull'approssimazione BSM per opzioni ATM: costo ≈ σ√T × 0.40.
    """
    dt = horizon_days / 252.0
    factors = {
        "atm":     0.40,   # opzione ATM (≈ 50-delta)
        "otm_20d": 0.15,   # put OTM circa 20-delta (~8% OTM per vol=25%)
        "otm_10d": 0.07,   # put deep OTM
    }
    return max(sigma, 0.01) * math.sqrt(dt) * factors.get(moneyness, 0.40)


# ─── Calcolo payoff per strategia ────────────────────────────────────────────

def compute_strategy_payoffs(
    fwd_ret:      float,
    fwd_vol:      float,
    fwd_drawdown: float,
    hist_vol:     float,
    horizon:      int = 20,
) -> Dict[str, float]:
    """
    Calcola il payoff netto realizzato per ogni strategia.

    Parameters
    ----------
    fwd_ret      : rendimento log realizzato a t+horizon
    fwd_vol      : volatilità annualizzata realizzata a t+horizon
    fwd_drawdown : max drawdown realizzato nel periodo (valore positivo)
    hist_vol     : volatilità storica a t (per prezzare opzioni)
    horizon      : numero di giorni lavorativi

    Returns
    -------
    Dict {nome_strategia: payoff_netto} come frazione del nozionale.
    Positivo = la strategia ha aggiunto valore in quel periodo.
    """
    atm = _option_cost(hist_vol, horizon, "atm")
    otm = _option_cost(hist_vol, horizon, "otm_20d")
    r   = fwd_ret
    dd  = max(fwd_drawdown, 0.0)

    # Nota: solo strategie seller-side. LONG_HEDGE e LONG_HEDGE_TAIL sono esclusi:
    # il venditore non acquista futures come copertura (sarebbe speculazione).
    payoffs: Dict[str, float] = {}

    # ── 1. SHORT_HEDGE: futures venduto ──────────────────────────────────────
    # Il venditore blocca il prezzo di vendita. Guadagna quando il prezzo scende.
    # Quando r < 0 (ribasso): payoff > 0, compensa la perdita sul fisico.
    # Quando r > 0 (rialzo): payoff < 0, rinuncia all'upside (hedge completo).
    payoffs["SHORT_HEDGE"] = -r

    # ── 2. COVERED_CALL: call ATM venduta su posizione fisica long ────────────
    # Il venditore già detiene l'asset fisico (long). Vende la call ATM per
    # incassare il premio. Se il prezzo sale molto, il premio è "consumato".
    # Payoff = premio incassato - guadagno ceduto all'acquirente della call.
    payoffs["COVERED_CALL"] = atm - max(r, 0.0)

    # ── 3. PROTECTIVE_PUT: put ATM comprata ──────────────────────────────────
    # Acquista protezione per il ribasso. Payoff netto = protezione - costo premio.
    payoffs["PROTECTIVE_PUT"] = max(-r, 0.0) - atm

    # ── 4. COLLAR: protective put + covered call (costo quasi nullo) ─────────
    # Limita il risultato netto a [floor, cap].
    # Costo netto ≈ solo lo spread bid/ask (put e call si bilanciano di premio).
    floor    = -0.05   # perdita massima tollerata sul nozionale
    cap      =  0.06   # guadagno massimo consentito (rinuncia a upside estremo)
    net_cost =  0.005  # costo netto collar (bid-ask spread)
    payoffs["COLLAR"] = float(np.clip(r, floor, cap)) - net_cost

    # ── 5. TAIL_HEDGE: put OTM 20-delta (protezione da eventi estremi) ────────
    # Si attiva solo se il drawdown supera la soglia OTM (≈ 1σ).
    # Payoff = protezione oltre soglia × recovery rate - costo put OTM.
    otm_strike_offset = hist_vol * math.sqrt(horizon / 252.0) * 1.0  # ≈ 1σ OTM
    tail_payoff = max(dd - otm_strike_offset, 0.0) * 0.80 - otm
    payoffs["TAIL_HEDGE"] = tail_payoff

    # ── 6. BUFFER: struttura buffer (10% downside buffer, 5% cap) ────────────
    # Assorbe le prime buffer_depth di perdita; upside limitato a buffer_cap.
    buffer_depth = 0.10
    buffer_cap   = 0.05
    buffer_cost  = 0.008  # costo struttura (delta hedging + spread)
    buffered = float(np.clip(r + buffer_depth, 0.0, buffer_depth + buffer_cap))
    payoffs["BUFFER"] = buffered - buffer_depth - buffer_cost

    # ── 7. COLLAR + BUFFER (combo) ────────────────────────────────────────────
    payoffs["COLLAR_BUFFER"] = payoffs["COLLAR"] * 0.60 + payoffs["BUFFER"] * 0.40

    return payoffs


# ─── Label singola osservazione ───────────────────────────────────────────────

def label_optimal_strategy(
    fwd_ret:      float,
    fwd_vol:      float,
    fwd_drawdown: float,
    hist_vol:     float,
    horizon:      int = 20,
) -> str:
    """
    Ritorna il nome della strategia con il payoff netto massimo.
    Default conservativo 'COLLAR' se i dati contengono NaN.
    """
    if any(math.isnan(v) for v in [fwd_ret, fwd_vol, fwd_drawdown]):
        return "SHORT_HEDGE"  # default conservativo per venditore: blocca il prezzo
    payoffs = compute_strategy_payoffs(
        fwd_ret, fwd_vol, fwd_drawdown, max(hist_vol, 0.01), horizon
    )
    return max(payoffs, key=payoffs.get)


def compute_strategy_suitability_scores(
    fwd_ret:      float,
    fwd_vol:      float,
    fwd_drawdown: float,
    hist_vol:     float,
    horizon:      int = 20,
) -> Dict[str, float]:
    """
    Normalizza i payoff in score 0-100 per ogni strategia.
    Utile per multi-label training o visualizzazione radar UI.
    """
    payoffs = compute_strategy_payoffs(
        fwd_ret, fwd_vol, fwd_drawdown, max(hist_vol, 0.01), horizon
    )
    vals  = np.array(list(payoffs.values()), dtype=float)
    v_min = vals.min()
    v_max = vals.max()
    if v_max <= v_min:
        return {k: 50.0 for k in payoffs}
    return {
        k: float(np.clip((v - v_min) / (v_max - v_min) * 100.0, 0.0, 100.0))
        for k, v in payoffs.items()
    }


# ─── Aggiunge label al DataFrame transizioni ─────────────────────────────────

def add_strategy_labels(df: pd.DataFrame, horizon: int = 20) -> pd.DataFrame:
    """
    Aggiunge la colonna 'optimal_strategy' al DataFrame delle transizioni.

    Colonne richieste: fwd_return_20d, fwd_vol_20d, fwd_drawdown, vol_garch_ann
    """
    required = {"fwd_return_20d", "fwd_vol_20d", "fwd_drawdown", "vol_garch_ann"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonne mancanti per strategy labels: {missing}")

    def _label_row(row: pd.Series) -> str:
        try:
            hv = float(row["vol_garch_ann"])
            if math.isnan(hv):
                hv = 0.25
            return label_optimal_strategy(
                float(row["fwd_return_20d"]),
                float(row["fwd_vol_20d"]),
                float(row["fwd_drawdown"]),
                hv,
                horizon,
            )
        except Exception:
            return "SHORT_HEDGE"

    df = df.copy()
    df["optimal_strategy"] = df.apply(_label_row, axis=1)
    return df
