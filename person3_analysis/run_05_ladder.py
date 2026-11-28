"""Error ladder (plan Section 9): V_mkt -> V_BS -> V_grid -> V_load -> V_orc -> V_iqae -> V_noisy.

Rungs are SIGNED differences so that they telescope exactly:
    V_mkt - V_final = sum of rungs      (checked in code, tolerance 1e-9)
Extra rungs vs the plan, forced by Person A's design: strike snapping, and a separate
truncation rung (the plan's V_grid step merges truncation and discretization).
Also performs the H1 sensitivity test (sigma, r, q) from plan Section 9.
"""
import math, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person2_quantum_engine.iqae import IQAEError
from person3_analysis.analytic_iqae import AnalyticProblem, run_iqae_fast
from person3_analysis.common import (FINAL, OUT, bs_call, ensure_dirs, implied_vol, load_config,
                                     load_inputs, oracle_point_cached, save_table)


def iqae_median_price_error(n, c, eps_raw, shots, cfg, reps=200, seed0=424242):
    o = oracle_point_cached(n, c); errs = []; fails = 0
    for rep in range(reps):
        try:
            r = run_iqae_fast(AnalyticProblem(o.a_raw), epsilon=eps_raw, alpha=cfg["iqae"]["alpha"], shots=shots,
                              max_rounds=cfg["iqae"]["max_rounds"], max_grover_iterations=cfg["iqae"]["max_grover_iterations"],
                              seed=seed0 + rep * 1000, stall_guard=True)
            errs.append(float(o.price(r.estimated_amplitude) - o.V_orc))
        except IQAEError:
            fails += 1
    e = np.array(errs)
    return dict(median=float(np.median(e)), rmse=float(math.sqrt(np.mean(e**2))), p95=float(np.percentile(np.abs(e), 95)),
                std=float(e.std(ddof=1)), failures=fails, reps=reps)


def main():
    ensure_dirs(); cfg = load_config(); inp = load_inputs()
    fl = pd.read_csv(FINAL / "person1_discretization_floor_corrected_20261106.csv").set_index("n")
    val = pd.read_csv(FINAL / "person1_option_valuation_20261106.csv").set_index("n")
    V_bs_mkt = bs_call(inp.S0, inp.K_market, inp.r, inp.q, inp.sigma, inp.T)
    noise = pd.read_csv(OUT / "tables" / "noise_iqae_vnoisy.csv")
    scal = pd.read_csv(OUT / "raw" / "iqae_scaling_raw.csv")

    ops = {  # name -> (c, eps description, how V_iqae is obtained)
        "delivered_c0.1_epsRaw0.01_shots2000": dict(c=0.1, kind="raw", eps_raw=0.01, shots=2000),
        "tuned_c0.03_eps1rupee": dict(c=0.03, kind="price", eps=1.0, shots=100),
        "tuned_c0.03_eps0.1rupee": dict(c=0.03, kind="price", eps=0.1, shots=100),
    }
    rows = []
    for opname, op in ops.items():
        for n in cfg["n_circuit"]:
            o = oracle_point_cached(n, op["c"])
            if op["kind"] == "raw":
                st = iqae_median_price_error(n, op["c"], op["eps_raw"], op["shots"], cfg)
                guaranteed = op["eps_raw"] * o.sens
            else:
                g = scal[(scal.n == n) & (scal.c == op["c"]) & (scal.shots == op["shots"]) & (scal.eps_price == op["eps"])]
                g = g[g.status == "converged"]; e = g.price - g.V_orc
                st = dict(median=float(e.median()), rmse=float(math.sqrt((e**2).mean())), p95=float(e.abs().quantile(0.95)),
                          std=float(e.std(ddof=1)), failures=int(len(scal[(scal.n == n) & (scal.c == op["c"]) & (scal.shots == op["shots"]) & (scal.eps_price == op["eps"])]) - len(g)), reps=int(len(g)))
                guaranteed = op["eps"]
            V0 = inp.V_mkt
            V1 = bs_call(inp.S0, inp.K_market, inp.r, inp.q, inp.sigma, inp.T)
            V2 = float(fl.loc[n, "V_BS_full_distribution"])
            V3 = float(fl.loc[n, "V_continuous_truncated"])
            V4 = float(fl.loc[n, "V_grid"])
            V5 = V4 + float(val.loc[n, "load_minus_grid"])
            V6 = o.V_orc
            V7 = V6 + st["median"]
            row = dict(operating_point=opname, n=n, c=op["c"], K_market=inp.K_market, K_grid=o.K_grid,
                       V_mkt=V0, V_BS_actual_K=V1, V_BS_grid_K=V2, V_cont_trunc=V3, V_grid=V4, V_load=V5, V_orc=V6, V_iqae=V7,
                       R_model=V0 - V1, R_strike_snap=V1 - V2, R_truncation=V2 - V3, R_discretization=V3 - V4,
                       R_loader=V4 - V5, R_oracle=V5 - V6, R_iqae=V6 - V7,
                       iqae_guaranteed_halfwidth=guaranteed, iqae_rmse_all=st["rmse"], iqae_p95_abs=st["p95"], iqae_std=st["std"],
                       iqae_failures=st["failures"], iqae_reps_valid=st["reps"])
            # optional noise rung (n<=5, tuned eps=1 only)
            R_noise = np.nan; V8 = np.nan
            if opname == "tuned_c0.03_eps1rupee" and n in cfg["n_noisy"]:
                nz = noise[(noise.n == n) & (noise.p == 1e-5) & (noise.eps_price == 1.0) & (noise.k_cap == "uncapped")]
                if len(nz):
                    V8 = V6 + float(nz.median_err.iloc[0]); R_noise = V7 - V8
            row.update(V_noisy_p1e5=V8, R_noise_p1e5=R_noise)
            tele = row["R_model"] + row["R_strike_snap"] + row["R_truncation"] + row["R_discretization"] + row["R_loader"] + row["R_oracle"] + row["R_iqae"]
            assert abs((V0 - V7) - tele) < 1e-9, "ladder does not telescope"
            row["telescoping_residual"] = (V0 - V7) - tele
            rows.append(row)
    ladder = pd.DataFrame(rows); save_table(ladder, "error_ladder.csv")
    show = ladder[["operating_point", "n", "R_model", "R_strike_snap", "R_truncation", "R_discretization", "R_loader", "R_oracle", "R_iqae", "iqae_guaranteed_halfwidth"]]
    print(show.round(4).to_string(index=False))

    # ----------------- H1: input-sensitivity test (plan Section 9 fallback, applied also with V_mkt) -----------------
    K = inp.K_market; base = bs_call(inp.S0, K, inp.r, inp.q, inp.sigma, inp.T); s = cfg["sensitivity"]
    sens = []
    def d(label, **kw):
        args = dict(S0=inp.S0, K=K, r=inp.r, q=inp.q, sigma=inp.sigma, T=inp.T); args.update(kw)
        sens.append(dict(perturbation=label, V_BS=bs_call(**args), delta_rupees=bs_call(**args) - base))
    d("sigma +1% relative", sigma=inp.sigma * (1 + s["sigma_rel"])); d("sigma -1% relative", sigma=inp.sigma * (1 - s["sigma_rel"]))
    d("sigma +1 vol point", sigma=inp.sigma + 0.01); d("sigma 180-day window (0.1574)", sigma=0.15738041355574806)
    d("sigma 250-day window (0.1438)", sigma=0.14380125542682093)
    d("r +50bp", r=inp.r + s["r_abs"]); d("r -50bp", r=inp.r - s["r_abs"])
    d("q +0.3%", q=inp.q + s["q_abs"]); d("q -0.3%", q=inp.q - s["q_abs"])
    d("q = implied by parity forward (0.0442)", q=0.0442)
    S = pd.DataFrame(sens); save_table(S, "h1_input_sensitivity.csv"); print(S.round(3).to_string(index=False))
    iv = implied_vol(inp.V_mkt, inp.S0, K, inp.r, inp.q, inp.T)
    opt = pd.read_csv(Path(__file__).resolve().parents[1] / "data/processed/options_clean_20261106.csv")
    pe = opt[(opt.strike == K) & (opt.option_type == "PE")].iloc[0].close_price
    c_from_put = pe + math.exp(-inp.r * inp.T) * (inp.F - K)
    pd.DataFrame([dict(V_mkt_call=inp.V_mkt, V_BS=base, model_gap=inp.V_mkt - base, implied_vol=iv, sigma_hist=inp.sigma,
                       call_implied_by_put_via_GBM_parity=c_from_put, call_vs_put_discrepancy=c_from_put - inp.V_mkt)]).to_csv(OUT / "tables" / "market_reference_quality.csv", index=False)
    print(f"model gap {inp.V_mkt-base:+.3f}; call implied by the PUT through GBM parity = {c_from_put:.2f} (observed call {inp.V_mkt}); discrepancy {c_from_put-inp.V_mkt:+.2f}")


if __name__ == "__main__":
    main()
