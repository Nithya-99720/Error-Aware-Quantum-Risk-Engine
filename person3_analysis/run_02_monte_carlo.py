"""Monte Carlo baseline: RMSE vs samples, slope fit, variance reduction, CI coverage."""
import math, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person3_analysis.common import bs_call, load_config, load_inputs, oracle_point_cached, save_table, ensure_dirs
from person3_analysis.monte_carlo import mc_price, payoff_std_exact, antithetic_pair_std_exact


def slope_fit(x, y):
    lx, ly = np.log(x), np.log(y)
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, res, *_ = np.linalg.lstsq(A, ly, rcond=None)
    dof = len(x) - 2
    s2 = float(res[0]) / dof if dof > 0 and len(res) else float("nan")
    se = math.sqrt(s2 / np.sum((lx - lx.mean()) ** 2)) if dof > 0 else float("nan")
    return coef[0], se


def main():
    ensure_dirs(); cfg = load_config(); inp = load_inputs(); mc = cfg["monte_carlo"]
    K = oracle_point_cached(cfg["headline_n"], cfg["c_approx_delivered"]).K_grid  # same strike as quantum n=5
    truth = bs_call(inp.S0, K, inp.r, inp.q, inp.sigma, inp.T)
    s1 = payoff_std_exact(inp.S0, K, inp.r, inp.q, inp.sigma, inp.T)
    s2 = antithetic_pair_std_exact(inp.S0, K, inp.r, inp.q, inp.sigma, inp.T)
    rows = []
    for variant in ("plain", "antithetic"):
        for N in mc["n_samples_grid"]:
            errs, covered = [], 0
            for rep in range(mc["repeats"]):
                rng = np.random.default_rng(mc["seed_base"] + 1000 * rep + (0 if variant == "plain" else 7) + N % 997)
                est, se = mc_price(rng, N, inp.S0, K, inp.r, inp.q, inp.sigma, inp.T, antithetic=(variant == "antithetic"))
                errs.append(est - truth)
                covered += abs(est - truth) <= 1.96 * se
            errs = np.array(errs)
            rows.append(dict(variant=variant, payoff_evaluations=N, repeats=mc["repeats"], bias=errs.mean(),
                             std=errs.std(ddof=1), rmse=math.sqrt(np.mean(errs**2)),
                             coverage_95=covered / mc["repeats"]))
    df = pd.DataFrame(rows); save_table(df, "monte_carlo_rmse.csv")
    fits = []
    for v, g in df.groupby("variant"):
        sl, se = slope_fit(g.payoff_evaluations.values, g.rmse.values)
        fits.append(dict(variant=v, slope_rmse_vs_N=sl, slope_se=se, expected=-0.5))
    fits = pd.DataFrame(fits)
    fits["strike"] = K; fits["V_BS_true"] = truth
    fits["payoff_std_plain"] = s1; fits["pair_std_antithetic"] = s2
    fits["variance_reduction_per_evaluation"] = (s1**2) / (2 * s2**2)  # pair costs 2 evaluations
    save_table(fits, "monte_carlo_fits.csv")
    print(f"strike={K:.2f}  V_BS={truth:.4f}  sd(plain)={s1:.2f}  sd(antithetic pair)={s2:.2f}")
    print(df.to_string(index=False)); print(fits.to_string(index=False))


if __name__ == "__main__":
    main()
