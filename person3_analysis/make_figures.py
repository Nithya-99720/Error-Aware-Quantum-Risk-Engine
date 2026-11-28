"""All Person C figures, generated from results/person3/tables/*.csv (which come from config.json + fixed seeds)."""
import math, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from person3_analysis.common import FIGS, FINAL, TABLES, OUT, ensure_dirs, load_config, load_inputs, oracle_point_cached
from person3_analysis.monte_carlo import payoff_std_exact, antithetic_pair_std_exact

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
T = lambda n: pd.read_csv(TABLES / n)
Z95 = 1.959964


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIGS / name, bbox_inches="tight"); plt.close(fig)


def fig_ladder():
    L = T("error_ladder.csv")
    rungs = [("R_model", "Model vs market"), ("R_truncation", "Truncation (4σ)"), ("R_discretization", "Discretization"),
             ("R_loader", "Loader"), ("R_oracle", "Payoff oracle (c_approx)"), ("R_iqae", "IQAE (median err)")]
    colors = ["#8c6bb1", "#9e9ac8", "#fdae6b", "#bdbdbd", "#e34a33", "#3182bd"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
    for ax, (op, title) in zip(axes, [("delivered_c0.1_epsRaw0.01_shots2000", "As delivered: c=0.1, ε_raw=0.01\n(guaranteed ±₹%.0f)" % 265),
                                      ("tuned_c0.03_eps1rupee", "Tuned: c=0.03, ε=₹1"), ("tuned_c0.03_eps0.1rupee", "Tuned: c=0.03, ε=₹0.1")]):
        d = L[L.operating_point == op].sort_values("n")
        bottom = np.zeros(len(d))
        for (col, lab), colr in zip(rungs, colors):
            v = d[col].abs().to_numpy(); ax.bar(d.n.astype(str), v, bottom=bottom, label=lab, color=colr, edgecolor="white", linewidth=0.4); bottom += v
        for i, (_, r) in enumerate(d.iterrows()):
            ax.text(i, bottom[i] + 0.15, f"snap\n₹{abs(r.R_strike_snap):.0f}" if abs(r.R_strike_snap) > 2 else "", ha="center", va="bottom", fontsize=7, color="#555")
        ax.set_title(title, fontsize=9); ax.set_xlabel("grid qubits n"); ax.set_ylabel("absolute error contribution (₹)")
        ax.set_ylim(0, 1.35 * max(bottom.max(), 1))
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Error ladder (signed rungs telescope exactly; plotted as magnitudes). Strike-snap rung is a grid artifact and is annotated, not stacked.", fontsize=9)
    save(fig, "fig1_error_ladder_stacked.png")

    # log-scale companion
    d = L[L.operating_point == "tuned_c0.03_eps1rupee"].sort_values("n")
    fig, ax = plt.subplots(figsize=(8, 4.4)); w = 0.12
    allr = rungs[:1] + [("R_strike_snap", "Strike snap (grid artifact)")] + rungs[1:]
    for i, (col, lab) in enumerate(allr):
        ax.bar(np.arange(len(d)) + (i - 3) * w, d[col].abs().clip(lower=1e-12), w, label=lab)
    ax.set_yscale("log"); ax.set_xticks(np.arange(len(d))); ax.set_xticklabels(d.n); ax.set_xlabel("grid qubits n"); ax.set_ylabel("|rung| (₹, log)")
    ax.axhline(1.0, color="k", ls=":", lw=0.8); ax.legend(fontsize=7, ncol=2); ax.set_ylim(1e-4, 500)
    ax.set_title("Which rung dominates? (tuned: c=0.03, ε=₹1; loader ≈ 1e-11 clipped)")
    save(fig, "fig2_error_ladder_log.png")


def fig_oracle():
    S = T("oracle_sweep.csv"); g = S[S.n == 5]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].loglog(g.c_approx, g.oracle_bias.abs(), "o-"); ax[0].set_xlabel("c_approx"); ax[0].set_ylabel("oracle bias |V_orc − V_grid| (₹)")
    ax[0].set_title("Bias ∝ c² (fitted slope %.3f)" % T("oracle_sweep_fits.csv").query("n==5").slope_bias_vs_c.iloc[0])
    ax[0].axvline(0.1, color="r", ls="--", lw=0.8); ax[0].text(0.105, g.oracle_bias.abs().min() * 3, "delivered", color="r", fontsize=7)
    ax[1].loglog(g.c_approx, g.price_sensitivity_per_unit_amplitude, "o-", color="C1"); ax[1].set_xlabel("c_approx"); ax[1].set_ylabel("₹ of price per unit of raw amplitude")
    ax[1].set_title("Sensitivity ∝ 1/c (slope %.3f): finer c needs finer amplitude" % T("oracle_sweep_fits.csv").query("n==5").slope_sensitivity_vs_c.iloc[0])
    save(fig, "fig3_oracle_cApprox_tradeoff.png")


def fig_scaling():
    inp = load_inputs(); S = T("iqae_scaling_summary.csv"); S = S[(S.shots == 100) & (S.n == 5)]
    K = oracle_point_cached(5, 0.1).K_grid; sd = payoff_std_exact(inp.S0, K, inp.r, inp.q, inp.sigma, inp.T)
    fits = T("h3_iqae_slopes.csv").query("n==5"); mcf = T("monte_carlo_fits.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for c, col in zip((0.1, 0.03, 0.01), ("C0", "C1", "C2")):
        g = S[S.c == c].sort_values("eps_price"); sl = fits[fits.c == c].slope_calls_vs_eps.iloc[0]; se = fits[fits.c == c].slope_se.iloc[0]
        ax[0].loglog(g.eps_price, g.oracle_calls_mean, "o-", color=col, label=f"IQAE c={c}: slope {sl:.3f}±{se:.3f}")
    e = np.logspace(math.log10(0.05), math.log10(20), 50)
    ax[0].loglog(e, (Z95 * sd / e) ** 2, "k--", label="Monte Carlo plain: slope −2")
    ax[0].loglog(e, (Z95 * math.sqrt(2) * antithetic_pair_std_exact(inp.S0, K, inp.r, inp.q, inp.sigma, inp.T) / e) ** 2, "k:", label="Monte Carlo antithetic")
    fl = pd.read_csv(FINAL / "person1_discretization_floor_corrected_20261106.csv").set_index("n").loc[5, "total_difference_from_full_BS"]
    ax[0].axvline(fl, color="gray", ls="-.", lw=1); ax[0].text(fl * 1.05, ax[0].get_ylim()[0] * 3 if False else 1e5, "n=5 floor\n(disc+trunc)", fontsize=7, color="gray")
    ax[0].set_xlabel("guaranteed price half-width ε (₹, 95%)"); ax[0].set_ylabel("A-calls (IQAE) / payoff samples (MC)"); ax[0].invert_xaxis()
    ax[0].set_title("Equal-accuracy cost, n=5 (200 repeats/point)"); ax[0].legend(fontsize=7)
    g = S[S.c == 0.03].sort_values("eps_price")
    ax[1].semilogx(g.eps_price, g.coverage_failure_penalized, "o-", label="failure-penalized coverage"); ax[1].semilogx(g.eps_price, g.coverage_of_converged, "s--", label="coverage among converged")
    ax[1].axhline(0.95, color="r", ls=":", label="nominal 95%"); ax[1].set_ylim(0.9, 1.005); ax[1].set_xlabel("ε (₹)"); ax[1].set_ylabel("coverage of V_orc"); ax2 = ax[1].twinx()
    ax2.bar(g.eps_price, g.failure_rate * 100, width=g.eps_price * 0.25, alpha=0.25, color="gray"); ax2.set_ylabel("empty-set failure rate (%)"); ax2.set_ylim(0, 12); ax2.grid(False)
    ax[1].invert_xaxis(); ax[1].legend(fontsize=7, loc="lower right"); ax[1].set_title("CI coverage vs ε, n=5, c=0.03 (union bound ⇒ ≥95% incl. failures)")
    save(fig, "fig4_iqae_vs_mc_scaling_and_coverage.png")


def fig_noise():
    P = T("noise_Pk_aer.csv"); F = T("noise_fits_kmax.csv"); P = P[P.c == 0.03]; F = F[F.c == 0.03]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    n = 3; kk = np.arange(0, 9)
    a_true = oracle_point_cached(3, 0.03).a_raw; th = math.asin(math.sqrt(a_true))
    ax[0].plot(kk, np.sin((2 * kk + 1) * th) ** 2, "k-", lw=1, label="ideal sin²((2k+1)θ)")
    for p, col in zip((1e-5, 1e-4, 1e-3, 1e-2), ("C0", "C1", "C2", "C3")):
        g = P[(P.n == n) & (P.p == p)]; ax[0].plot(g.k, g.P_noisy, "o", color=col, label=f"Aer p={p:g}")
        f = F[(F.n == n) & (F.p == p)].iloc[0]; x = f.G_A + kk * f.G
        ax[0].plot(kk, f.a_inf + (np.sin((2 * kk + 1) * th) ** 2 - f.a_inf) * np.exp(-f.lam * x), "--", color=col, lw=0.9)
    ax[0].set_xlabel("Grover iterations k"); ax[0].set_ylabel("P(objective = 1)"); ax[0].legend(fontsize=7); ax[0].set_title("n=3: Aer density-matrix (dots) vs fit (dashes)")
    for n, m in zip((3, 4, 5), ("o", "s", "^")):
        g = F[F.n == n]; ax[1].loglog(g.p, g.k_max_fit, m + "-", label=f"n={n} fit 1/(λG)"); ax[1].loglog(g.p, g.k_max_quick, m + ":", color="gray", lw=0.8)
    ax[1].axhline(2e4, color="r", ls="--", lw=1); ax[1].text(1.2e-5, 2.5e4, "k needed for ε≈₹1 (~2×10⁴)", color="r", fontsize=7); ax[1].set_xlabel("two-qubit error p"); ax[1].set_ylabel("k_max"); ax[1].legend(fontsize=7)
    ax[1].set_title("H5: k_max = 1/(λG); dotted = quick 1/(pG)"); ax[1].set_ylim(1e-2, 1e5)
    inp = load_inputs()
    for n, m in zip((3, 4, 5), ("o", "s", "^")):
        o = oracle_point_cached(n, 0.03); g = P[(P.k == 0) & (P.n == n)].sort_values("p")
        ax[2].loglog(g.p, np.abs(o.price(g.P_noisy.values) - o.V_orc), m + "-", label=f"n={n}, k=0 (no amplification)")
    ax[2].axhline(1.0, color="k", ls=":", lw=0.8); ax[2].set_xlabel("two-qubit error p"); ax[2].set_ylabel("price bias from noise (₹)"); ax[2].legend(fontsize=7)
    ax[2].set_title("Noise bias even at k=0 (A circuit alone)")
    save(fig, "fig5_noise_study.png")


def fig_breakeven():
    B = T("breakeven_curve.csv"); X = T("crossover_floor_aware.csv"); fl = pd.read_csv(FINAL / "person1_discretization_floor_corrected_20261106.csv").set_index("n")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for n, col in ((5, "C0"), (8, "C2")):
        g = B[B.n == n]; ax.loglog(g.eps, g.r_star, color=col, label=f"n={n}: r*(ε) = N_MC / N_IQAE")
        ax.axhline(g.r_realistic.iloc[0], color=col, ls="--", lw=0.9); ax.text(0.0035, g.r_realistic.iloc[0] * 1.15, f"realistic ratio n={n} (300 ns/layer vs 10 ns/sample): {g.r_realistic.iloc[0]:.0f}", fontsize=7, color=col)
        f = X[(X.n == n) & (X.c_label == "c_star")].floor_total.iloc[0]; ax.axvline(f, color=col, ls=":", lw=1); ax.text(f * 1.05, 2e-3, f"n={n} floor", fontsize=7, color=col, rotation=90)
    ax.axhline(1, color="k", lw=0.8); ax.text(0.0035, 1.2, "r = 1 (equal time per call)", fontsize=7)
    ax.set_xlabel("target half-width ε (₹)"); ax.set_ylabel("break-even ratio r* (quantum wins where curve > horizontal line)"); ax.invert_xaxis()
    ax.set_title("Break-even: IQAE wins only left of the floor and above the realistic ratio — never both"); ax.legend(fontsize=7, loc="lower left")
    save(fig, "fig6_breakeven.png")


def fig_resources_floor():
    R = T("resource_scaling.csv"); fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogy(R.n, R.loader_cx, "o-", label="loader (exact StatePreparation)"); ax[0].semilogy(R.n, R.payoff_cx, "s-", label="payoff oracle (LinearAmplitudeFunctionGate)")
    ax[0].semilogy(R.n, R.Q_cx, "^-", label="Grover iterate Q = A S0 A† Sf"); ax[0].set_xlabel("n"); ax[0].set_ylabel("two-qubit gates (CX)"); ax[0].legend(fontsize=7)
    G = T("resource_growth_fits.csv").set_index("component").growth_factor
    ax[0].set_title(f"Growth/qubit: loader ×{G['loader_cx']:.2f}, payoff ×{G['payoff_cx']:.2f}, Q ×{G['Q_cx']:.2f}")
    fl = pd.read_csv(FINAL / "person1_discretization_floor_corrected_20261106.csv"); fl = fl[fl.n <= 14]
    ax[1].semilogy(fl.n, fl.discretization_floor, "o-", label="discretization floor (slope −2 in log₂)")
    ax[1].semilogy(fl.n, fl.truncation_conditioning_difference, "s-", label="truncation (k=4σ) — flat")
    ax[1].axhline(abs(oracle_point_cached(5, 0.03).oracle_bias), color="r", ls="--", label="oracle bias c=0.03")
    ax[1].axhline(abs(oracle_point_cached(5, 0.1).oracle_bias), color="darkred", ls="--", label="oracle bias c=0.1 (delivered)")
    ax[1].axhspan(3.3, 5.3, color="gray", alpha=0.2, label="input uncertainty r±50bp, q±0.3%, σ±1%"); ax[1].axvspan(8.5, 14, color="yellow", alpha=0.08)
    ax[1].text(9, 30, "classical floor\ntable only\n(no circuit)", fontsize=7); ax[1].set_xlabel("n"); ax[1].set_ylabel("₹"); ax[1].legend(fontsize=6.5, loc="lower left")
    ax[1].set_title("Floors per error source vs n (F: halves twice per qubit)")
    save(fig, "fig7_resources_and_floors.png")


def main():
    ensure_dirs()
    for f in (fig_ladder, fig_oracle, fig_scaling, fig_noise, fig_breakeven, fig_resources_floor):
        f(); print("ok", f.__name__)


if __name__ == "__main__":
    main()
