"""Shared helpers for Person C analyses.

Nothing here modifies Person A or Person B code. Person B's modules are imported
read-only. Every public function is deterministic given the config file.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "final" / "person1"
OUT = ROOT / "results" / "person3"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
CACHE = OUT / "cache"
CONFIG_PATH = ROOT / "person3_analysis" / "config.json"


def load_config() -> dict:
    with CONFIG_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs() -> None:
    for d in (TABLES, FIGS, CACHE):
        d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Market inputs (Person A)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    S0: float
    r: float
    q: float
    sigma: float
    T: float
    F: float
    K_market: float
    V_mkt: float
    V_mkt_settle: float

    @property
    def disc(self) -> float:
        return math.exp(-self.r * self.T)


def load_inputs() -> Inputs:
    with (FINAL / "person1_gbm_inputs_20261106.json").open(encoding="utf-8") as f:
        j = json.load(f)
    val = pd.read_csv(FINAL / "person1_option_valuation_20261106.csv")
    row = val.iloc[0]
    return Inputs(
        S0=float(j["spot_price_S0"]),
        r=float(j["continuous_risk_free_rate_r"]),
        q=float(j["dividend_yield_decimal_q"]),
        sigma=float(j["primary_sigma"]),
        T=float(j["time_to_expiry_years"]),
        F=float(j["forward_price_F"]),
        K_market=float(row["actual_strike"]),
        V_mkt=float(row["V_mkt_close"]),
        V_mkt_settle=float(row["V_mkt_settlement"]),
    )


# ----------------------------------------------------------------------------
# Closed form
# ----------------------------------------------------------------------------
def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call(S0: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    """Black-Scholes-Merton European call with continuous dividend yield q."""
    vol = sigma * math.sqrt(T)
    d1 = (math.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / vol
    d2 = d1 - vol
    return S0 * math.exp(-q * T) * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)


def bs_put(S0, K, r, q, sigma, T) -> float:
    c = bs_call(S0, K, r, q, sigma, T)
    return c - S0 * math.exp(-q * T) + K * math.exp(-r * T)


def implied_vol(price: float, S0, K, r, q, T, lo=1e-4, hi=2.0) -> float:
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if bs_call(S0, K, r, q, mid, T) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------------
# Grid (Person A) and oracle -> price mapping (Person B)
# ----------------------------------------------------------------------------
def grid_for_n(n: int):
    d = pd.read_csv(FINAL / "person1_gbm_distribution_20261106.csv")
    g = d[d["n"] == n].sort_values("index")
    return g["S"].to_numpy(), g["p"].to_numpy(), float(g["K_grid"].iloc[0])


@dataclass(frozen=True)
class OraclePoint:
    """Classical summary of the quantum problem at (n, c_approx).

    ``price(a)`` converts a raw objective-qubit amplitude to a discounted price
    through Qiskit's own post_processing(), which is affine in the amplitude.
    """

    n: int
    c: float
    K_grid: float
    B: float                 # payoff scale (max node payoff)
    a_raw: float             # true amplitude the quantum circuit encodes
    u0: float                # payoff = u0 + u1 * a_raw  (undiscounted)
    u1: float
    disc: float
    V_grid: float            # exact discounted grid price (no oracle approximation)
    V_orc: float             # discounted price implied by the gate (= price(a_raw))

    def price(self, a):
        return self.disc * (self.u0 + self.u1 * np.asarray(a, dtype=float))

    @property
    def sens(self) -> float:
        """Rupees of price per unit of raw amplitude."""
        return self.disc * self.u1

    @property
    def oracle_bias(self) -> float:
        return self.V_orc - self.V_grid


def build_oracle_point(n: int, c: float, inputs: Inputs | None = None) -> OraclePoint:
    from person2_quantum_engine.payoff_oracle import build_payoff_oracle
    from person2_quantum_engine.state_prep_loader import load_state_preparation

    inputs = inputs or load_inputs()
    ls = load_state_preparation(n)
    o = build_payoff_oracle(ls, c_approx=c)
    gate = o.payoff_gate
    u0 = float(gate.post_processing(0.0))
    u1 = float(gate.post_processing(1.0)) - u0
    # post_processing must be affine; verify at an interior point.
    mid = float(gate.post_processing(0.37))
    if abs(mid - (u0 + 0.37 * u1)) > 1e-7 * max(1.0, abs(u1)):
        raise RuntimeError("post_processing is not affine; mapping invalid")
    disc = inputs.disc
    V_grid = disc * o.payoff_scale * o.exact_expected_scaled_payoff
    V_orc = disc * (u0 + u1 * o.raw_expected_probability)
    return OraclePoint(n, c, float(ls.strike), float(o.payoff_scale),
                       float(o.raw_expected_probability), u0, u1, disc,
                       float(V_grid), float(V_orc))


def oracle_point_cached(n: int, c: float) -> OraclePoint:
    """Disk-cached build (building the gate for n=8 simulates 10 qubits)."""
    ensure_dirs()
    key = CACHE / f"oracle_n{n}_c{c:g}.json"
    if key.exists():
        return OraclePoint(**json.loads(key.read_text()))
    p = build_oracle_point(n, c)
    key.write_text(json.dumps(p.__dict__))
    return p


# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str) -> Path:
    ensure_dirs()
    path = TABLES / name
    df.to_csv(path, index=False)
    return path
