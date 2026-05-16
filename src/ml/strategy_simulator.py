"""
strategy_simulator.py — SME Hedge Strategy Simulator & Utility Scorer.

Simulates payoff paths for 5 derivative strategies from the perspective of
a SELLER with a long physical commodity position, then assigns an SME-oriented
utility score to determine the best strategy for each market window.

Strategies
──────────
  SHORT_HEDGE     — sell futures; near-zero net market exposure; basis risk only
  PROTECTIVE_PUT  — buy OTM put; floor on downside; retain upside; upfront premium
  COVERED_CALL    — write OTM call against physical; premium income; cap upside
  COLLAR          — long put + short call; bounded revenue band; near zero-cost
  FORWARD_SWAP    — lock fixed sale price via OTC forward/swap (cost-of-carry proxy)

Utility score weights (SME-oriented)
─────────────────────────────────────
  downside_protection   0.30  — CVaR reduction vs unhedged
  revenue_stability     0.25  — σ reduction vs unhedged
  cost_efficiency       0.20  — lower net premium / cost
  opportunity_retention 0.10  — upside capture ratio
  simplicity            0.10  — static per-strategy score
  liquidity             0.05  — exchange vs OTC, data availability

Assumptions
───────────
  - Options are European, exercised at horizon end only.
  - Futures basis is zero in expectation; modelled as small Gaussian noise.
  - OTC forward/swap approximated using cost-of-carry: F0 = S0 * exp(r * T).
  - All premiums computed via Black-Scholes using historical vol when live IV unavailable.
  - Transaction costs proxied in simplicity/liquidity static scores.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

# ─── Strategy catalogue ───────────────────────────────────────────────────────

STRATEGY_LABELS: Dict[int, str] = {
    0: "SHORT_HEDGE",
    1: "PROTECTIVE_PUT",
    2: "COVERED_CALL",
    3: "COLLAR",
    4: "FORWARD_SWAP",
}
STRATEGY_LABEL_INV: Dict[str, int] = {v: k for k, v in STRATEGY_LABELS.items()}

# ─── Config defaults (overridden by train.py CONFIG) ─────────────────────────

DEFAULT_CONFIG: Dict = {
    "put_otm_factor":  0.92,    # put strike  = S0 * 0.92 (8% OTM floor — activates at realistic drawdowns)
    "call_otm_factor": 1.08,    # call strike = S0 * 1.08 (8% OTM cap)
    "risk_free_rate":  0.05,    # annual risk-free rate proxy
    "random_seed":     42,
    "utility_weights": {
        "downside_protection":    0.30,
        "revenue_stability":      0.25,
        "cost_efficiency":        0.20,
        "opportunity_retention":  0.10,
        "simplicity":             0.10,
        "liquidity":              0.05,
    },
    # Simplicity: how easy for an SME to implement (0–1).
    # Exchange-traded instruments score higher than OTC structures.
    "simplicity_scores": {
        "SHORT_HEDGE":    0.70,
        "PROTECTIVE_PUT": 0.65,
        "COVERED_CALL":   0.60,
        "COLLAR":         0.55,
        "FORWARD_SWAP":   0.80,
    },
    # Liquidity: proxy for execution quality and data availability.
    "liquidity_scores": {
        "SHORT_HEDGE":    0.85,
        "PROTECTIVE_PUT": 0.70,
        "COVERED_CALL":   0.70,
        "COLLAR":         0.65,
        "FORWARD_SWAP":   0.75,
    },
}


# ─── Black-Scholes pricer ─────────────────────────────────────────────────────

class OptionsPricer:
    """
    Black-Scholes pricer for European options.
    Returns premium as a fraction of current spot price (premium_pct).
    """

    @staticmethod
    def bs_price(S: float, K: float, T: float, r: float,
                 sigma: float, opt_type: str = "put") -> float:
        """Standard Black-Scholes. T in years, sigma annualised."""
        if T <= 1e-6 or sigma <= 1e-6 or S <= 0 or K <= 0:
            return max(K - S, 0.0) if opt_type == "put" else max(S - K, 0.0)
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        if opt_type == "put":
            price = K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        else:
            price = S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
        return float(max(price, 0.0))

    def premium_pct(self, S: float, K: float, T_days: int,
                    hv_annual: float, r: float, opt_type: str) -> float:
        """Return option cost as fraction of spot. Uses HV * 1.15 (vol-risk premium)."""
        T     = T_days / 252.0
        sigma = hv_annual * 1.15   # synthetic vol-risk-premium scaling
        price = self.bs_price(S, K, T, r, sigma, opt_type)
        return price / S if S > 0 else 0.0


# ─── Strategy simulator ───────────────────────────────────────────────────────

class StrategySimulator:
    """
    Simulates daily P&L paths for each hedge strategy over a forward price window.

    All strategies are from the SELLER's perspective (long physical exposure).
    Physical commodity is sold at S_T at end of horizon.
    Derivatives modify the effective selling price.
    Returns are normalised to S_0.
    """

    def __init__(self, config: Optional[Dict] = None):
        cfg         = config or DEFAULT_CONFIG
        self.r      = cfg["risk_free_rate"]
        self.k_p    = cfg["put_otm_factor"]
        self.k_c    = cfg["call_otm_factor"]
        self.seed   = cfg["random_seed"]
        self.pricer = OptionsPricer()

    def _hv(self, prices: pd.Series) -> float:
        """Annualised historical vol from window."""
        lr = np.log(prices / prices.shift(1)).dropna()
        return float(lr.std() * np.sqrt(252)) if len(lr) > 5 else 0.20

    # ── strategies ────────────────────────────────────────────────────────────

    def simulate_unhedged(self, prices: pd.Series) -> Dict:
        """Long physical only — baseline reference."""
        dr  = prices.pct_change().dropna().values
        cum = float((prices.iloc[-1] / prices.iloc[0]) - 1)
        return {"daily_returns": dr, "cumulative_return": cum, "cost_pct": 0.0}

    def simulate_short_futures(self, prices: pd.Series) -> Dict:
        """
        Sell futures at F0 ≈ S0; close at F_T ≈ S_T; sell physical at S_T.
        Net exposure ≈ 0 + basis noise.
        Basis noise ~ N(0, σ_spot × 0.05) per day.
        """
        dr_spot   = prices.pct_change().dropna().values
        sigma_day = float(np.std(dr_spot))
        rng       = np.random.default_rng(self.seed)
        basis     = rng.normal(0, sigma_day * 0.05, len(dr_spot))

        phys_cum   = float((prices.iloc[-1] / prices.iloc[0]) - 1)
        net_cum    = phys_cum + (-phys_cum) + float(np.prod(1 + basis) - 1)

        return {
            "daily_returns":     basis,
            "cumulative_return": net_cum,
            "cost_pct":          0.002,    # margin + exchange fee proxy
        }

    def simulate_protective_put(self, prices: pd.Series) -> Dict:
        """
        Long physical + long OTM put (K_p = S0 × k_p).
        At expiry: effective price = max(S_T, K_p) − put_premium.
        Below K_p: put absorbs ~90% of downside daily (delta ≈ −1 deep ITM).
        """
        S0, ST  = float(prices.iloc[0]), float(prices.iloc[-1])
        K       = S0 * self.k_p
        T_days  = len(prices)
        sigma   = self._hv(prices)
        prem    = self.pricer.premium_pct(S0, K, T_days, sigma, self.r, "put")

        phys_ret  = (ST - S0) / S0
        put_payof = max(K - ST, 0.0) / S0
        net_cum   = phys_ret + put_payof - prem

        dr_spot = prices.pct_change().dropna().values
        net_dr  = np.empty_like(dr_spot)
        running = S0
        for i, dr in enumerate(dr_spot):
            running *= (1.0 + dr)
            net_dr[i] = (dr * 0.10) if running < K else (dr - prem / max(len(dr_spot), 1))

        return {
            "daily_returns":     net_dr,
            "cumulative_return": net_cum,
            "cost_pct":          prem,
        }

    def simulate_covered_call(self, prices: pd.Series) -> Dict:
        """
        Long physical + short OTM call (K_c = S0 × k_c).

        Seller owns the physical commodity — writing a call is covered.
        Collects premium income; forfeits upside above K_c.
        At expiry: effective price = min(S_T, K_c) + call_premium_received.
        """
        S0, ST = float(prices.iloc[0]), float(prices.iloc[-1])
        K      = S0 * self.k_c
        T_days = len(prices)
        sigma  = self._hv(prices)
        prem   = self.pricer.premium_pct(S0, K, T_days, sigma, self.r, "call")

        phys_ret     = (ST - S0) / S0
        call_pnl     = -max(ST - K, 0.0) / S0   # short call: absorb upside above K
        net_cum      = phys_ret + call_pnl + prem

        dr_spot = prices.pct_change().dropna().values
        net_dr  = np.empty_like(dr_spot)
        running = S0
        for i, dr in enumerate(dr_spot):
            running *= (1.0 + dr)
            net_dr[i] = 0.0 if running > K else (dr + prem / max(len(dr_spot), 1))

        return {
            "daily_returns":     net_dr,
            "cumulative_return": net_cum,
            "cost_pct":          -prem,    # negative = income received
        }

    def simulate_collar(self, prices: pd.Series) -> Dict:
        """
        Long physical + long put (K_p) + short call (K_c).
        Net premium ≈ put_prem − call_prem (near-zero or small net cost).
        Revenue bounded between [K_p, K_c].
        """
        S0, ST = float(prices.iloc[0]), float(prices.iloc[-1])
        K_p    = S0 * self.k_p
        K_c    = S0 * self.k_c
        T_days = len(prices)
        sigma  = self._hv(prices)

        put_prem  = self.pricer.premium_pct(S0, K_p, T_days, sigma, self.r, "put")
        call_prem = self.pricer.premium_pct(S0, K_c, T_days, sigma, self.r, "call")
        net_prem  = put_prem - call_prem   # positive = net cost; negative = net income

        phys_ret  = (ST - S0) / S0
        put_payof = max(K_p - ST, 0.0) / S0
        call_pnl  = -max(ST - K_c, 0.0) / S0
        net_cum   = phys_ret + put_payof + call_pnl - net_prem

        dr_spot = prices.pct_change().dropna().values
        net_dr  = np.empty_like(dr_spot)
        running = S0
        for i, dr in enumerate(dr_spot):
            running *= (1.0 + dr)
            if running < K_p:
                net_dr[i] = dr * 0.10
            elif running > K_c:
                net_dr[i] = 0.0
            else:
                net_dr[i] = dr - net_prem / max(len(dr_spot), 1)

        return {
            "daily_returns":     net_dr,
            "cumulative_return": net_cum,
            "cost_pct":          net_prem,
        }

    def simulate_forward_swap(self, prices: pd.Series) -> Dict:
        """
        OTC Forward / Commodity Swap — SYNTHETIC PROXY.

        Seller locks in forward price F0 = S0 × exp(r × T) today.
        At delivery: receives F0 regardless of market price S_T.

        LIMITATION: Real OTC forwards require broker/ISDA access.
        Cost-of-carry forward is a proxy; actual terms will differ.
        TODO: integrate broker API or forward curve data for live pricing.
        """
        S0     = float(prices.iloc[0])
        ST     = float(prices.iloc[-1])
        T_yr   = len(prices) / 252.0
        F0     = S0 * math.exp(self.r * T_yr)

        phys_ret  = (ST - S0) / S0
        swap_gain = (F0 - ST) / S0
        net_cum   = phys_ret + swap_gain   # ≈ (F0 - S0) / S0 = r * T (small positive)

        rng      = np.random.default_rng(self.seed + 1)
        basis_dr = rng.normal(0, 0.003, len(prices) - 1)   # OTC settlement noise

        return {
            "daily_returns":     basis_dr,
            "cumulative_return": float(net_cum),
            "cost_pct":          0.015,    # OTC: bid-ask + documentation + counterparty margin (realistic for SME)
        }

    def run_all(self, prices: pd.Series) -> Dict[str, Dict]:
        """Simulate all strategies for one price window."""
        return {
            "unhedged":       self.simulate_unhedged(prices),
            "SHORT_HEDGE":    self.simulate_short_futures(prices),
            "PROTECTIVE_PUT": self.simulate_protective_put(prices),
            "COVERED_CALL":   self.simulate_covered_call(prices),
            "COLLAR":         self.simulate_collar(prices),
            "FORWARD_SWAP":   self.simulate_forward_swap(prices),
        }


# ─── Utility scorer ───────────────────────────────────────────────────────────

class UtilityScorer:
    """
    Assigns an SME-oriented utility score to each hedge strategy.

    Dynamic components (CVaR reduction, σ reduction, cost, upside) are
    normalised [0,1] cross-strategy within each window before weighting.
    Static components (simplicity, liquidity) are fixed per strategy type.
    """

    def __init__(self, config: Optional[Dict] = None):
        cfg             = config or DEFAULT_CONFIG
        self.weights    = cfg["utility_weights"]
        self.simplicity = cfg["simplicity_scores"]
        self.liquidity  = cfg["liquidity_scores"]

    @staticmethod
    def _cvar(returns: np.ndarray, alpha: float = 0.05) -> float:
        arr = returns[np.isfinite(returns)]
        if len(arr) == 0:
            return 0.0
        cutoff = max(1, int(math.floor(alpha * len(arr))))
        return float(np.mean(np.sort(arr)[:cutoff]))

    @staticmethod
    def _max_drawdown(returns: np.ndarray) -> float:
        arr = returns[np.isfinite(returns)]
        if len(arr) == 0:
            return 0.0
        wealth = np.cumprod(1.0 + np.clip(arr, -0.99, None))
        peak   = np.maximum.accumulate(wealth)
        dd     = (wealth - peak) / (peak + 1e-8)
        return float(np.min(dd))

    @staticmethod
    def _normalise(values: List[float], higher_better: bool = True) -> np.ndarray:
        arr = np.array(values, dtype=float)
        rng = float(np.nanmax(arr) - np.nanmin(arr))
        if rng < 1e-10:
            return np.full(len(arr), 0.5)
        norm = (arr - np.nanmin(arr)) / rng
        return norm if higher_better else (1.0 - norm)

    def _metrics(self, result: Dict, unhedged: Dict) -> Dict[str, float]:
        r    = np.asarray(result["daily_returns"],          dtype=float)
        r_uh = np.asarray(unhedged["daily_returns"],         dtype=float)
        n    = min(len(r), len(r_uh))
        r, r_uh = r[:n], r_uh[:n]

        cvar_h,  cvar_uh = self._cvar(r), self._cvar(r_uh)
        upside_h  = float(np.mean(r[r > 0]))    if np.any(r > 0)    else 0.0
        upside_uh = float(np.mean(r_uh[r_uh > 0])) if np.any(r_uh > 0) else 1e-8

        return {
            "std_reduction":  max(float(np.std(r_uh)) - float(np.std(r)), 0.0),
            "cvar_reduction": max(cvar_h - cvar_uh, 0.0),   # CVaR is negative; higher (less negative) = better tail risk
            "cost_pct":       result.get("cost_pct", 0.0),
            "upside_ratio":   upside_h / upside_uh,
        }

    def score_window(self, sim_results: Dict[str, Dict]) -> Dict[str, object]:
        """
        Score all strategies for one hedge window.

        Returns
        -------
        {
          "utility_scores":  {strategy_name: float},
          "best_strategy":   str,
          "best_label_int":  int,
        }
        """
        unhedged     = sim_results["unhedged"]
        hedged_names = [k for k in sim_results if k != "unhedged"]

        all_metrics = {n: self._metrics(sim_results[n], unhedged) for n in hedged_names}

        cvar_red = [all_metrics[s]["cvar_reduction"] for s in hedged_names]
        std_red  = [all_metrics[s]["std_reduction"]  for s in hedged_names]
        costs    = [all_metrics[s]["cost_pct"]        for s in hedged_names]
        upside   = [all_metrics[s]["upside_ratio"]    for s in hedged_names]

        norm_dp = self._normalise(cvar_red, True)
        norm_rs = self._normalise(std_red,  True)
        norm_ce = self._normalise(costs,    False)   # lower cost → better
        norm_op = self._normalise(upside,   True)

        utility_scores: Dict[str, float] = {}
        for i, name in enumerate(hedged_names):
            utility_scores[name] = (
                self.weights["downside_protection"]    * norm_dp[i]
                + self.weights["revenue_stability"]    * norm_rs[i]
                + self.weights["cost_efficiency"]      * norm_ce[i]
                + self.weights["opportunity_retention"]* norm_op[i]
                + self.weights["simplicity"]           * self.simplicity.get(name, 0.5)
                + self.weights["liquidity"]            * self.liquidity.get(name, 0.5)
            )

        best     = max(utility_scores, key=utility_scores.get)
        best_int = STRATEGY_LABEL_INV.get(best, 0)

        return {
            "utility_scores": utility_scores,
            "best_strategy":  best,
            "best_label_int": best_int,
        }
