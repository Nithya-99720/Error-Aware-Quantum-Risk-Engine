"""Noise study (plan Section 11, hypothesis H5).

1. Aer density-matrix P_k for depolarizing p on every CX, n = 3..5, several k.
2. Fit P_k = a + (P_ideal - a) * exp(-lambda * (G_A + k*G))  with a free.
3. k_max = 1/(lambda*G) from the fit, versus the quick estimate 1/(p*G).
4. IQAE (Person B's algorithm) against the fitted noisy P_k -> V_noisy rung.
"""
import math, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person2_quantum_engine.iqae import IQAEError
from person3_analysis.analytic_iqae import AnalyticProblem, run_iqae_fast
from person3_analysis.common import ensure_dirs, load_config, oracle_point_cached, save_table
from person3_analysis.noise_tools import build_noisy_circuits, noisy_probability


def fit_decay(ks, P_noisy, P_ideal, G_A, G):
    x = G_A + np.asarray(ks) * G
    f = lambda xx, a, lam: a + (np.asarray(P_ideal) - a) * np.exp(-lam * xx)
    try:
        (a, lam), cov = curve_fit(f, x, P_noisy, p0=[0.5, 1e-4], bounds=([0.0, 0.0], [1.0, 1.0]), maxfev=20000)
        resid = float(np.max(np.abs(f(x, a, lam) - P_noisy)))
        return a, lam, math.sqrt(cov[1, 1]) if np.isfinite(cov[1, 1]) else float("nan"), resid
    except Exception:
        return float("nan"), float("nan"), float("nan"), float("nan")


def main():
    ensure_dirs(); cfg = load_config(); nz = cfg["noise"]
    raw_rows, fit_rows = [], []
    t0 = time.time()
    for c in (0.1, 0.03):
        for n in cfg["n_noisy"]:
            ks = nz["k_grid_by_n"][str(n)]
            nc = build_noisy_circuits(n, c, ks)
            th = math.asin(math.sqrt(nc.a_raw))
            print(f"n={n} c={c}: G_A={nc.G_A} CX, G={nc.G:.0f} CX/iterate  ({time.time()-t0:.0f}s)", flush=True)
            for p in nz["p_grid"]:
                Pn = [noisy_probability(nc.circuits[k], p) for k in ks]
                Pi = [math.sin((2 * k + 1) * th) ** 2 for k in ks]
                for k, a_, b_ in zip(ks, Pn, Pi):
                    raw_rows.append(dict(n=n, c=c, p=p, k=k, cx=nc.cx_by_k[k], P_noisy=a_, P_ideal=b_))
                a, lam, lam_se, resid = fit_decay(ks, Pn, Pi, nc.G_A, nc.G)
                fit_rows.append(dict(n=n, c=c, p=p, G_A=nc.G_A, G=nc.G, a_inf=a, lam=lam, lam_se=lam_se,
                                     lam_over_p=lam / p, max_fit_residual=resid,
                                     k_max_quick=1 / (p * nc.G), k_max_fit=1 / (lam * nc.G) if lam > 0 else float("inf")))
    raw = pd.DataFrame(raw_rows); fits = pd.DataFrame(fit_rows)
    save_table(raw, "noise_Pk_aer.csv"); save_table(fits, "noise_fits_kmax.csv")
    print(fits.round(5).to_string(index=False))

    # ---- IQAE against the noisy device model (c = 0.03, the recommended oracle) ----
    rows = []; reps = cfg["iqae"]["repeats"]; sid = 0
    for _, f in fits[fits.c == 0.03].iterrows():
        n, p = int(f.n), float(f.p)
        o = oracle_point_cached(n, 0.03)
        pk = lambda k, f=f: f.a_inf + (math.sin((2 * k + 1) * math.asin(math.sqrt(o.a_raw))) ** 2 - f.a_inf) * math.exp(-f.lam * (f.G_A + k * f.G))
        for eps in (5.0, 1.0):
            for cap_name, cap in (("uncapped", cfg["iqae"]["max_grover_iterations"]), ("capped_at_kmax", max(0, int(f.k_max_fit)))):
                outs = []
                for rep in range(reps):
                    sid += 1
                    try:
                        r = run_iqae_fast(AnalyticProblem(o.a_raw, pk_override=pk), epsilon=eps / o.sens, shots=100,
                                          max_rounds=cfg["iqae"]["max_rounds"], max_grover_iterations=cap,
                                          seed=nz["seed_base"] + sid * 1000, stall_guard=True)
                        lo, hi = o.price(r.confidence_interval[0]), o.price(r.confidence_interval[1])
                        outs.append(dict(status="converged" if r.converged else "not_converged", err=float(o.price(r.estimated_amplitude) - o.V_orc),
                                         hit=bool(lo <= o.V_orc <= hi), calls=r.total_oracle_queries, hw=float((hi - lo) / 2)))
                    except IQAEError:
                        outs.append(dict(status="empty_set"))
                d = pd.DataFrame(outs)
                ret = d[d.status.isin(["converged", "not_converged"])]
                rows.append(dict(n=n, p=p, eps_price=eps, k_cap=cap_name, k_cap_value=cap, repeats=reps,
                                 empty_set=int((d.status == "empty_set").sum()), not_converged=int((d.status == "not_converged").sum()),
                                 converged=int((d.status == "converged").sum()),
                                 median_err=float(ret.err.median()) if len(ret) else float("nan"),
                                 median_abs_err=float(ret.err.abs().median()) if len(ret) else float("nan"),
                                 coverage_failure_penalized=float(ret.hit.sum() / reps) if len(ret) else 0.0,
                                 ci_halfwidth_median=float(ret.hw.median()) if len(ret) else float("nan"),
                                 calls_median=float(ret.calls.median()) if len(ret) else float("nan")))
    ni = pd.DataFrame(rows); save_table(ni, "noise_iqae_vnoisy.csv")
    print(ni.round(4).to_string(index=False)); print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
