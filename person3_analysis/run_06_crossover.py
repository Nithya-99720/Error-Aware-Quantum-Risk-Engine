"""Floor-aware crossover, equal-accuracy comparison, break-even and resource scaling (plan Section 10)."""
import math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person2_quantum_engine.iqae import IQAEError
from person2_quantum_engine.state_prep_loader import load_state_preparation
from person3_analysis.analytic_iqae import AnalyticProblem, run_iqae_fast
from person3_analysis.common import (FINAL, OUT, ROOT, ensure_dirs, load_config, load_inputs, oracle_point_cached, save_table)
from person3_analysis.monte_carlo import antithetic_pair_std_exact, payoff_std_exact
from qiskit import transpile

Z95 = 1.959964


def loglog_fit(x, y):
    r = stats.linregress(np.log(x), np.log(y))
    return r.slope, r.stderr, r.intercept, r.rvalue**2


def main():
    ensure_dirs(); cfg = load_config(); inp = load_inputs()
    summ = pd.read_csv(OUT / "tables" / "iqae_scaling_summary.csv")
    main_ = summ[summ.shots == cfg["iqae"]["shots_per_round"]].copy()
    fl = pd.read_csv(FINAL / "person1_discretization_floor_corrected_20261106.csv").set_index("n")
    res = pd.read_csv(ROOT / "results/circuit_resources/circuit_resource_metrics.csv")

    # ---------------- H3: slopes with uncertainty -----------------
    fits = []
    for (n, c), g in main_.groupby(["n", "c"]):
        g = g[g.converged > 0]
        s, se, ic, r2 = loglog_fit(g.eps_price.values, g.oracle_calls_mean.values)
        fits.append(dict(n=n, c=c, slope_calls_vs_eps=s, slope_se=se, intercept=ic, r2=r2, n_points=len(g)))
    fits = pd.DataFrame(fits); save_table(fits, "h3_iqae_slopes.csv")
    # collapse test: calls vs eps_raw pooled over c at each n
    col = []
    for n, g in main_.groupby("n"):
        g = g[g.converged > 0].copy()
        o = {c: oracle_point_cached(n, c).sens for c in g.c.unique()}
        g["eps_raw"] = g.eps_price / g.c.map(o)
        s, se, ic, r2 = loglog_fit(g.eps_raw.values, g.oracle_calls_mean.values)
        col.append(dict(n=n, slope_calls_vs_eps_raw=s, slope_se=se, intercept=ic, r2=r2, n_points=len(g)))
    col = pd.DataFrame(col); save_table(col, "h3_collapse_on_eps_raw.csv")
    print(fits.round(4).to_string(index=False)); print(col.round(4).to_string(index=False))

    # ---------------- resources (Person B's committed transpile table) -----------------
    tr = res.pivot(index="state_qubits", columns="component", values="transpiled_two_qubit_gates")
    dp = res.pivot(index="state_qubits", columns="component", values="transpiled_depth")
    rrows = []
    for n in cfg["n_circuit"]:
        ls = load_state_preparation(n)
        t = transpile(ls.circuit, basis_gates=["u", "cx"], optimization_level=1, seed_transpiler=1)
        loader_cx = int(t.count_ops().get("cx", 0))
        rrows.append(dict(n=n, loader_cx=loader_cx, loader_depth=t.depth(), payoff_cx=int(tr.loc[n, "payoff_oracle"]),
                          payoff_depth=int(dp.loc[n, "payoff_oracle"]), A_cx=int(tr.loc[n, "state_preparation"]), A_depth=int(dp.loc[n, "state_preparation"]),
                          Q_cx=int(tr.loc[n, "grover_operator"]), Q_depth=int(dp.loc[n, "grover_operator"]),
                          loader_share_of_A=loader_cx / int(tr.loc[n, "state_preparation"]), qubits=n + 2))
    R = pd.DataFrame(rrows)
    for col_ in ("loader_cx", "payoff_cx", "Q_cx"):
        R[f"{col_}_growth_per_qubit"] = R[col_].pct_change().add(1)
    save_table(R, "resource_scaling.csv"); print(R.round(3).to_string(index=False))
    slopes = {k: np.polyfit(R.n, np.log2(R[k]), 1)[0] for k in ("loader_cx", "payoff_cx", "Q_cx")}
    pd.DataFrame([dict(component=k, log2_growth_per_added_qubit=v, growth_factor=2**v) for k, v in slopes.items()]).to_csv(OUT / "tables" / "resource_growth_fits.csv", index=False)
    print({k: round(2**v, 3) for k, v in slopes.items()})

    # ---------------- floor-aware crossover -----------------
    cross = []
    fitmap = {(r.n, r.c): r for r in fits.itertuples()}
    colmap = {r.n: r for r in col.itertuples()}
    for n in cfg["n_circuit"]:
        K = oracle_point_cached(n, 0.1).K_grid
        sd1 = payoff_std_exact(inp.S0, K, inp.r, inp.q, inp.sigma, inp.T)
        sd2 = antithetic_pair_std_exact(inp.S0, K, inp.r, inp.q, inp.sigma, inp.T)
        floor_disc_trunc = abs(fl.loc[n, "discretization_floor"]) + abs(fl.loc[n, "truncation_conditioning_difference"])
        # c* balances oracle bias with the (disc+trunc) floor: bias = kappa*c^2
        o03 = oracle_point_cached(n, 0.03); kappa = abs(o03.oracle_bias) / 0.03**2
        c_star_raw = math.sqrt(floor_disc_trunc / kappa)
        for label, c in (("delivered", 0.1), ("0.03", 0.03), ("0.01", 0.01), ("c_star", c_star_raw)):
            o = oracle_point_cached(n, c)
            F = floor_disc_trunc + abs(o.oracle_bias)
            eps_raw = F / o.sens
            cm = colmap[n]
            calls_model = math.exp(cm.intercept) * eps_raw**cm.slope_calls_vs_eps_raw
            # direct measurement at that point (200 repeats) to validate the fit
            calls, grov, shots_tot, ok, errs = [], [], [], 0, []
            for rep in range(200):
                try:
                    r = run_iqae_fast(AnalyticProblem(o.a_raw), epsilon=eps_raw, alpha=cfg["iqae"]["alpha"], shots=cfg["iqae"]["shots_per_round"],
                                      max_rounds=cfg["iqae"]["max_rounds"], max_grover_iterations=cfg["iqae"]["max_grover_iterations"],
                                      seed=99_000_000 + n * 100_000 + rep * 1000, stall_guard=True)
                    if r.converged:
                        calls.append(r.total_oracle_queries); grov.append(r.total_grover_iterations); shots_tot.append(r.total_shots); ok += 1
                        errs.append(abs(float(o.price(r.estimated_amplitude) - o.V_orc)))
                except IQAEError:
                    pass
            calls_m = float(np.mean(calls)); g_m = float(np.mean(grov)); s_m = float(np.mean(shots_tot))
            m_med = float(np.median(errs)); N_mc_med = (0.67449 * sd1 / m_med) ** 2   # MC median |error| = 0.6745*sd/sqrt(N)
            N_mc = (Z95 * sd1 / F) ** 2; N_mc_a = (Z95 * math.sqrt(2) * sd2 / F) ** 2  # pair = 2 evaluations
            # eps at which count-crossover happens (IQAE calls == MC samples), via fitted power laws
            beta = colmap[n].slope_calls_vs_eps_raw; A = math.exp(colmap[n].intercept)
            # calls(eps) = A*(eps/sens)^beta ; MC(eps) = (Z*sd/eps)^2 ; solve A*(eps/sens)^beta = (Z*sd)^2 * eps^-2
            eps_cross = ((Z95 * sd1) ** 2 / (A * o.sens ** (-beta))) ** (1.0 / (beta + 2.0))
            Q_cx = int(R.set_index("n").loc[n, "Q_cx"]); A_cx = int(R.set_index("n").loc[n, "A_cx"])
            Q_d = int(R.set_index("n").loc[n, "Q_depth"]); A_d = int(R.set_index("n").loc[n, "A_depth"])
            layers = s_m * A_d + g_m * Q_d
            t_q = layers * cfg["cost_model"]["grover_gate_time_ns_two_qubit"] * 1e-9
            t_mc = N_mc * cfg["cost_model"]["mc_sample_time_ns"] * 1e-9
            cross.append(dict(n=n, c_label=label, c=c, floor_disc_trunc=floor_disc_trunc, oracle_bias=abs(o.oracle_bias), floor_total=F,
                              eps_raw_target=eps_raw, iqae_calls_measured=calls_m, iqae_calls_fit=calls_model, converged_of_200=ok,
                              mc_plain_samples=N_mc, mc_antithetic_samples=N_mc_a, iqae_median_abs_err=m_med, mc_samples_equal_median_err=N_mc_med, count_ratio_equal_median_err=N_mc_med / calls_m, count_ratio_mc_over_iqae=N_mc / calls_m,
                              count_ratio_antithetic_over_iqae=N_mc_a / calls_m, eps_count_crossover=eps_cross,
                              crossover_below_floor=bool(eps_cross < F), iqae_total_cx=s_m * A_cx + g_m * Q_cx, iqae_total_layers=layers,
                              time_iqae_s_at_300ns=t_q, time_mc_s_at_10ns=t_mc, time_ratio_iqae_over_mc=t_q / t_mc,
                              breakeven_layer_time_ns=1e9 * t_mc / layers, realistic_layer_time_ns=cfg["cost_model"]["grover_gate_time_ns_two_qubit"]))
    X = pd.DataFrame(cross); save_table(X, "crossover_floor_aware.csv")
    cols = ["n", "c_label", "c", "floor_total", "count_ratio_equal_median_err", "iqae_calls_measured", "iqae_calls_fit", "mc_plain_samples", "mc_antithetic_samples", "count_ratio_mc_over_iqae", "eps_count_crossover", "crossover_below_floor", "time_ratio_iqae_over_mc", "breakeven_layer_time_ns"]
    print(X[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # ---------------- break-even curve data (n=5 and n=8, c=0.03) -----------------
    rows = []
    for n in (5, 8):
        o = oracle_point_cached(n, 0.03); cm = colmap[n]
        K = o.K_grid; sd1 = payoff_std_exact(inp.S0, K, inp.r, inp.q, inp.sigma, inp.T)
        for eps in np.logspace(math.log10(0.003), math.log10(50), 60):
            calls = math.exp(cm.intercept) * (eps / o.sens) ** cm.slope_calls_vs_eps_raw
            mc = (Z95 * sd1 / eps) ** 2
            rows.append(dict(n=n, eps=eps, iqae_calls=calls, mc_samples=mc, r_star=mc / calls,
                             r_realistic=float(R.set_index("n").loc[n, "A_depth"]) * cfg["cost_model"]["grover_gate_time_ns_two_qubit"] / cfg["cost_model"]["mc_sample_time_ns"]))
    save_table(pd.DataFrame(rows), "breakeven_curve.csv")


if __name__ == "__main__":
    main()
