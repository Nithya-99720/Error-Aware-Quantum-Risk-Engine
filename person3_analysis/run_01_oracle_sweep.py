"""Oracle approximation study: bias(c) and price-sensitivity(c) for every n.

Answers: how much price error does the payoff rotation itself introduce, and what
does shrinking c_approx cost the amplitude estimator?
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person3_analysis.common import load_config, oracle_point_cached, save_table, ensure_dirs


def main():
    ensure_dirs(); cfg = load_config(); rows = []
    for n in cfg["n_circuit"]:
        for c in cfg["c_approx_sweep"]:
            o = oracle_point_cached(n, c)
            rows.append(dict(n=n, c_approx=c, K_grid=o.K_grid, payoff_scale_B=o.B, a_raw=o.a_raw,
                             V_grid=o.V_grid, V_orc=o.V_orc, oracle_bias=o.oracle_bias,
                             price_sensitivity_per_unit_amplitude=o.sens,
                             eps_raw_for_1_rupee=1.0 / o.sens))
    df = pd.DataFrame(rows)
    save_table(df, "oracle_sweep.csv")
    fits = []
    for n, g in df.groupby("n"):
        g = g[g.c_approx <= 0.3]
        sb = np.polyfit(np.log(g.c_approx), np.log(g.oracle_bias.abs()), 1)[0]
        ss = np.polyfit(np.log(g.c_approx), np.log(g.price_sensitivity_per_unit_amplitude), 1)[0]
        fits.append(dict(n=n, slope_bias_vs_c=sb, slope_sensitivity_vs_c=ss))
    f = pd.DataFrame(fits); save_table(f, "oracle_sweep_fits.csv")
    print(f.to_string(index=False))
    print(df[df.n == 5][["c_approx", "a_raw", "oracle_bias", "price_sensitivity_per_unit_amplitude"]].to_string(index=False))


if __name__ == "__main__":
    main()
