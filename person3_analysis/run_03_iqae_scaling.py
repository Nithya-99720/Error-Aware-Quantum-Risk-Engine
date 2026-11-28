"""IQAE at price-relevant precision (analytic simulator, >=200 repeats per setting).

Epsilon is specified in RUPEES (half-width of the price CI) and converted to a raw
amplitude tolerance with the exact affine map from the oracle: eps_raw = eps_price / sens(n, c).
Raw per-run rows go to results/person3/raw/ (git-ignored); aggregates to tables/.
"""
import math, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person2_quantum_engine.iqae import IQAEError
from person3_analysis.analytic_iqae import AnalyticProblem, run_iqae_fast
from person3_analysis.common import OUT, ensure_dirs, load_config, oracle_point_cached, save_table

C_GRID = [0.1, 0.03, 0.01]
SHOTS_SWEEP = [20, 50, 400, 2000]   # 100 is the main design (already in the grid)


def one_setting(n, c, eps_price, shots, reps, cfg, setting_id, guard=True):
    o = oracle_point_cached(n, c)
    eps_raw = eps_price / o.sens
    prob = AnalyticProblem(o.a_raw)
    rows = []
    for rep in range(reps):
        seed = cfg["iqae"]["seed_base"] + setting_id * 1_000_000 + rep * 1000
        rec = dict(n=n, c=c, eps_price=eps_price, eps_raw=eps_raw, shots=shots, rep=rep, seed=seed, V_orc=o.V_orc, V_grid=o.V_grid)
        try:
            r = run_iqae_fast(prob, epsilon=eps_raw, alpha=cfg["iqae"]["alpha"], shots=shots,
                              max_rounds=cfg["iqae"]["max_rounds"],
                              max_grover_iterations=cfg["iqae"]["max_grover_iterations"], seed=seed, stall_guard=guard)
            lo, hi = o.price(r.confidence_interval[0]), o.price(r.confidence_interval[1])
            rec.update(status="converged" if r.converged else "stalled", price=float(o.price(r.estimated_amplitude)),
                       ci_lo=float(lo), ci_hi=float(hi), oracle_calls=r.total_oracle_queries,
                       grover_iters=r.total_grover_iterations, total_shots=r.total_shots, rounds=r.rounds_completed,
                       max_k=max(x.iterations for x in r.rounds))
        except IQAEError:
            rec.update(status="empty_set")
        rows.append(rec)
    return rows


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key, g in raw.groupby(["n", "c", "shots", "eps_price"]):
        n, c, shots, eps = key
        reps = len(g)
        ret = g[g.status.isin(["converged", "stalled"])]
        conv = g[g.status == "converged"]
        err = conv.price - conv.V_orc
        cov = ((conv.ci_lo <= conv.V_orc) & (conv.V_orc <= conv.ci_hi)).sum()
        if len(conv) == 0:
            out.append(dict(n=n, c=c, shots=shots, eps_price=eps, repeats=reps,
                            empty_set_failures=int((g.status == "empty_set").sum()),
                            stalled=int((g.status == "stalled").sum()), converged=0, failure_rate=1.0))
            continue
        out.append(dict(
            n=n, c=c, shots=shots, eps_price=eps, repeats=reps,
            empty_set_failures=int((g.status == "empty_set").sum()), stalled=int((g.status == "stalled").sum()),
            converged=len(conv), failure_rate=1 - len(conv) / reps,
            oracle_calls_mean=conv.oracle_calls.mean(), oracle_calls_median=conv.oracle_calls.median(),
            grover_iters_mean=conv.grover_iters.mean(), max_k_mean=conv.max_k.mean(), rounds_mean=conv.rounds.mean(),
            bias=err.mean(), std=err.std(ddof=1), rmse=math.sqrt(float(np.mean(err**2))),
            median_abs_err=float(np.median(np.abs(err))), p95_abs_err=float(np.percentile(np.abs(err), 95)),
            ci_halfwidth_mean=float(((conv.ci_hi - conv.ci_lo) / 2).mean()),
            coverage_of_converged=cov / len(conv) if len(conv) else float("nan"),
            coverage_failure_penalized=cov / reps,
        ))
    return pd.DataFrame(out)


def main():
    ensure_dirs(); cfg = load_config(); reps = cfg["iqae"]["repeats"]
    shots0 = cfg["iqae"]["shots_per_round"]; eps_grid = cfg["iqae"]["epsilon_price_grid"]
    raw_dir = OUT / "raw"; raw_dir.mkdir(exist_ok=True)
    allrows, sid, t0 = [], 0, time.time()
    for n in cfg["n_circuit"]:
        for c in C_GRID:
            for eps in eps_grid:
                allrows += one_setting(n, c, eps, shots0, reps, cfg, sid); sid += 1
        print(f"n={n} done  ({time.time()-t0:.0f}s)", flush=True)
    # shots sweep at the headline n
    for shots in SHOTS_SWEEP:
        for eps in (1.0, 0.1):
            allrows += one_setting(cfg["headline_n"], 0.03, eps, shots, reps, cfg, sid); sid += 1
    # as-delivered comparison: B's rule without the stall guard at the headline setting
    guardless = []
    for eps in eps_grid:
        rows = one_setting(cfg["headline_n"], 0.1, eps, shots0, reps, cfg, 900 + sid, guard=False)
        for r in rows: r["variant"] = "as_delivered"
        guardless += rows; sid += 1
    raw = pd.DataFrame(allrows); raw.to_csv(raw_dir / "iqae_scaling_raw.csv", index=False)
    agg = aggregate(raw); save_table(agg, "iqae_scaling_summary.csv")
    gl = aggregate(pd.DataFrame(guardless)); save_table(gl, "iqae_stall_guard_off_headline.csv")
    print(agg[(agg.n == 5) & (agg.shots == shots0)].round(4).to_string(index=False))
    print(f"total {time.time()-t0:.0f}s, runs={len(raw)+len(guardless)}")


if __name__ == "__main__":
    main()
