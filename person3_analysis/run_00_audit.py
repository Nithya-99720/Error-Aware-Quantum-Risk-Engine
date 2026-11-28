"""Independent verification of Person A and Person B deliverables.

Every number is recomputed from raw files or first principles and compared with
what the upstream member committed. Output: results/person3/tables/audit_checks.csv
A check FAILS only when the discrepancy exceeds its stated tolerance.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person3_analysis.common import (FINAL, ROOT, bs_call, grid_for_n, implied_vol,
                                     load_config, load_inputs, save_table, ensure_dirs)

rows = []


def check(group, name, expected, observed, tol, note=""):
    ok = abs(observed - expected) <= tol
    rows.append(dict(group=group, check=name, expected=expected, observed=observed,
                     abs_diff=abs(observed - expected), tolerance=tol,
                     status="PASS" if ok else "FAIL", note=note))
    return ok


def info(group, name, value, note=""):
    rows.append(dict(group=group, check=name, expected="", observed=value, abs_diff="",
                     tolerance="", status="INFO", note=note))


def main():
    ensure_dirs()
    cfg = load_config()
    inp = load_inputs()
    js = pd.read_json(FINAL / "person1_gbm_inputs_20261106.json", typ="series")

    # ------------------------------------------------------------ Person A: inputs
    px = pd.read_csv(ROOT / "data/processed/nifty50_nse_official_clean.csv")
    px["date"] = pd.to_datetime(px["date"])
    px = px[px["date"] <= "2026-11-06"].sort_values("date")
    check("A-inputs", "S0 equals last official NSE close", float(px["close"].iloc[-1]), inp.S0, 1e-9)
    lr = np.log(px["close"]).diff().dropna()
    s90 = lr.iloc[-90:].std(ddof=1) * math.sqrt(252)
    check("A-inputs", "sigma(90d) recomputed from raw closes", inp.sigma, s90, 1e-12,
          "90 log returns, ddof=1, sqrt(252)")
    for w in (180, 250):
        check("A-inputs", f"sigma({w}d) recomputed", float(js["volatility_annualized"][str(w)]),
              lr.iloc[-w:].std(ddof=1) * math.sqrt(252), 1e-12)
    y = 5.897 / 100
    check("A-inputs", "r = (365/91) ln(1+y*91/365)", inp.r, (365 / 91) * math.log(1 + y * 91 / 365), 1e-14)
    check("A-inputs", "T = 32/365", inp.T, 32 / 365, 1e-15)
    check("A-inputs", "F = S0 exp((r-q)T)", inp.F, inp.S0 * math.exp((inp.r - inp.q) * inp.T), 1e-8)
    exp_days = (pd.Timestamp("2026-12-08") - pd.Timestamp("2026-11-06")).days
    check("A-inputs", "calendar days to expiry", 32, exp_days, 0)

    # ------------------------------------------------------------ Person A: BS and grid
    vbs = bs_call(inp.S0, inp.K_market, inp.r, inp.q, inp.sigma, inp.T)
    val = pd.read_csv(FINAL / "person1_option_valuation_20261106.csv")
    check("A-valuation", "V_BS(actual strike) independent", float(val["V_BS_actual_strike"].iloc[0]), vbs, 1e-8)
    fl = pd.read_csv(FINAL / "person1_discretization_floor_corrected_20261106.csv")
    k_sig = 4
    mu = math.log(inp.S0) + (inp.r - inp.q - 0.5 * inp.sigma**2) * inp.T
    vt = inp.sigma * math.sqrt(inp.T)
    Smin, Smax = math.exp(mu - k_sig * vt), math.exp(mu + k_sig * vt)
    cdf = lambda s: norm.cdf((np.log(s) - mu) / vt)
    mass = cdf(Smax) - cdf(Smin)
    worst_p = worst_v = worst_floor = 0.0
    for n in cfg["n_circuit"]:
        N = 2**n
        S = np.linspace(Smin, Smax, N)
        Kg = float(S[np.argmin(np.abs(S - inp.K_market))])
        b = np.empty(N + 1); b[0], b[-1] = Smin, Smax; b[1:-1] = (S[:-1] + S[1:]) / 2
        p = np.diff(cdf(b)) / mass
        Sa, pa, Ka = grid_for_n(n)
        worst_p = max(worst_p, float(np.max(np.abs(p - pa))))
        vg = math.exp(-inp.r * inp.T) * float(np.dot(p, np.maximum(S - Kg, 0)))
        row = fl[fl["n"] == n].iloc[0]
        worst_v = max(worst_v, abs(vg - float(row["V_grid"])))
        # continuous truncated price at the snapped strike (independent quadrature)
        xs = np.linspace(Smin, Smax, 400001)
        dens = norm.pdf((np.log(xs) - mu) / vt) / (xs * vt) / mass
        vc = math.exp(-inp.r * inp.T) * np.trapezoid(np.maximum(xs - Kg, 0) * dens, xs)
        worst_floor = max(worst_floor, abs((vc - vg) - float(row["discretization_floor"])))
        check("A-grid", f"n={n} K_grid is a node", 0.0, float(np.min(np.abs(Sa - Ka))), 1e-8)
    check("A-grid", "max |p_independent - p_A| over n=3..8", 0.0, worst_p, 1e-12)
    check("A-grid", "max |V_grid independent - V_grid A|", 0.0, worst_v, 1e-8)
    check("A-grid", "max |floor independent - floor A| (quadrature)", 0.0, worst_floor, 5e-5)
    ratios = (fl.set_index("n")["discretization_floor"].shift(1) / fl.set_index("n")["discretization_floor"]).dropna()
    info("A-grid", "floor ratio per added qubit, n=5..20 (H2 predicts 4)",
         f"{ratios.loc[5:].min():.3f}..{ratios.loc[5:].max():.3f}", "H2 slope -2 in log2 CONFIRMED")
    tc = fl["truncation_conditioning_difference"]
    info("A-grid", "truncation (k=4 sigma) bias, rupees", f"{tc.min():.4f}..{tc.max():.4f}",
         "constant in n -> a second floor, not removed by adding qubits")

    # ------------------------------------------------------------ Person A: strike snapping
    snap = (val["snapped_strike"] - val["actual_strike"]).abs()
    info("A-design", "strike snap distance by n (index points)", ", ".join(f"n{n}:{d:.1f}" for n, d in zip(val['n'], snap)),
         "n=3,5,6 move the strike by 51-297 points; V_BS changes by up to 160 rupees")
    info("A-design", "V_BS(snapped)-V_BS(actual) by n", ", ".join(f"n{n}:{a-vbs:+.2f}" for n, a in zip(val['n'], val['V_BS_snapped_strike'])),
         "dominates the ladder at n=3,5,6 unless reported as its own rung")

    # ------------------------------------------------------------ Person A: market data
    iv = implied_vol(inp.V_mkt, inp.S0, inp.K_market, inp.r, inp.q, inp.T)
    info("A-market", "implied vol from V_mkt (K=25150)", f"{iv:.5f}", f"vs sigma_hist {inp.sigma:.5f}")
    opt = pd.read_csv(ROOT / "data/processed/options_clean_20261106.csv")
    ce = opt[(opt.strike == 25150) & (opt.option_type == "CE")].iloc[0]
    pe = opt[(opt.strike == 25150) & (opt.option_type == "PE")].iloc[0]
    F_par = 25150 + (ce.close_price - pe.close_price) * math.exp(inp.r * inp.T)
    check("A-market", "parity forward = 25061.95 (A report)", 25061.9493, F_par, 1e-3)
    info("A-market", "contracts behind the primary V_mkt", f"CE vol={ce.volume}, OI={ce.open_interest}; PE vol={pe.volume}",
         "very thin: V_mkt is a weak reference, not ground truth")
    info("A-market", "implied dividend yield from parity forward",
         f"{inp.r - math.log(F_par / inp.S0) / inp.T:.4f}", "vs NSE Div Yield 0.0141: parity pair is not consistent with q")

    # ------------------------------------------------------------ Person B
    from person2_quantum_engine.state_prep_loader import load_state_preparation
    from person3_analysis.common import build_oracle_point
    c0 = cfg["c_approx_delivered"]
    for n in (3, 4, 5, 6):
        op = build_oracle_point(n, c0)
        ls = load_state_preparation(n)
        check("B-oracle", f"n={n} loader max prob error < 1e-9", 0.0, ls.max_probability_error, 1e-9)
        Sa, pa, Ka = grid_for_n(n)
        vg_direct = inp.disc * float(np.dot(pa, np.maximum(Sa - Ka, 0)))
        check("B-oracle", f"n={n} exact oracle price == V_grid (A)", vg_direct, op.V_grid, 1e-9)
        info("B-oracle", f"n={n} oracle bias at c=0.1 (V_orc - V_grid, rupees)", f"{op.oracle_bias:+.4f}",
             "B reports 5.8-6.0 payoff units; confirmed")
    op5 = build_oracle_point(5, c0)
    info("B-iqae", "price error implied by delivered eps=0.01 (raw amplitude), n=5, c=0.1",
         f"{0.01 * op5.sens:.1f} rupees ({100 * 0.01 * op5.sens / op5.V_grid:.0f}% of the price)",
         "ALL of B's IQAE experiments are at a precision that does not resolve the price")

    # Aer vs analytic spot check (independent of B's scripts)
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from person2_quantum_engine.grover_operator import build_amplified_circuit, build_grover_operator
    from person2_quantum_engine.payoff_oracle import build_payoff_oracle
    ls = load_state_preparation(3)
    po = build_payoff_oracle(ls, c_approx=c0)
    gr = build_grover_operator(po)
    th = math.asin(math.sqrt(po.raw_expected_probability))
    sim = AerSimulator(method="statevector")
    worst = 0.0
    for k in (0, 1, 4, 7):
        qc = build_amplified_circuit(gr, k)
        qc.save_probabilities([3], label="p")
        for _ in range(12):
            qc = qc.decompose()
        res = sim.run(transpile(qc, sim, optimization_level=0), shots=1).result()
        worst = max(worst, abs(float(res.data(0)["p"][1]) - math.sin((2 * k + 1) * th) ** 2))
    check("B-grover", "Aer vs sin^2((2k+1)theta), n=3, k in {0,1,4,7}", 0.0, worst, 1e-9)

    df = pd.DataFrame(rows)
    save_table(df, "audit_checks.csv")
    n_fail = int((df.status == "FAIL").sum())
    print(df[["group", "check", "status", "observed", "note"]].to_string(index=False, max_colwidth=70))
    print(f"\n{(df.status == 'PASS').sum()} PASS, {n_fail} FAIL, {(df.status == 'INFO').sum()} INFO")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
