"""Interactive demo: Error-Aware Quantum Risk Engine.

Run from the repository root:   streamlit run demo/app.py

Reads the committed tables in results/person3/tables and runs the project's own IQAE code
(analytic simulator, bit-identical to Person B's run_iqae) live. Nothing here is mocked.
"""
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from person2_quantum_engine.iqae import IQAEError  # noqa: E402
from person3_analysis.analytic_iqae import AnalyticProblem, run_iqae_fast  # noqa: E402
from person3_analysis.common import (TABLES, bs_call, grid_for_n, load_config,  # noqa: E402
                                     load_inputs, oracle_point_cached)
from person3_analysis.monte_carlo import mc_price, payoff_std_exact  # noqa: E402

Z95 = 1.959964
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110, "font.size": 9})
st.set_page_config(page_title="Error-Aware Quantum Risk Engine", page_icon="⚛️", layout="wide")


@st.cache_data
def table(name):
    return pd.read_csv(TABLES / name)


@st.cache_data
def inputs():
    return load_inputs()


@st.cache_data
def oracle(n, c):
    return oracle_point_cached(n, c)


inp, cfg = inputs(), load_config()
C_CHOICES = [0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005]
EPS_CHOICES = [20.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05]

# ------------------------------------------------------------------ header
st.title("⚛️ Error-Aware Quantum Risk Engine")
st.caption("Pricing a NIFTY 50 call with Iterative Quantum Amplitude Estimation, and finding which error source "
           "actually limits the price. No quantum-advantage claim.")
m = st.columns(5)
m[0].metric("NIFTY spot S0", f"{inp.S0:,.2f}")
m[1].metric("Volatility σ (90-day)", f"{inp.sigma:.4f}")
m[2].metric("Rate r / yield q", f"{inp.r:.4f} / {inp.q:.4f}")
m[3].metric("Expiry T", f"{round(inp.T * 365)} days")
m[4].metric("Market call (K=25150)", f"₹{inp.V_mkt:,.2f}")

tabs = st.tabs(["1 · Live pricing", "2 · Error ladder", "3 · Oracle trade-off", "4 · IQAE vs Monte Carlo",
                "5 · Noise", "6 · Distribution & circuits", "7 · Verification"])

# ------------------------------------------------------------------ 1 live pricing
with tabs[0]:
    st.subheader("Run IQAE live")
    st.markdown("Pick a grid size and precision. The app builds the **real** payoff amplitude for that grid, runs "
                "Person B's adaptive IQAE against it, and shows how the confidence interval tightens round by round. "
                "`ε` is the guaranteed 95% half-width of the **price** in rupees.")
    a, b, c_, d, e = st.columns(5)
    n = a.select_slider("Grid qubits n", options=cfg["n_circuit"], value=5)
    cval = b.select_slider("Oracle c_approx", options=C_CHOICES, value=0.03,
                           help="Delivered value was 0.1. Smaller c means less oracle bias but a harder estimation problem.")
    eps = c_.select_slider("Target ε (₹)", options=EPS_CHOICES, value=1.0)
    shots = d.select_slider("Shots / round", options=[50, 100, 400, 2000], value=100)
    seed = e.number_input("Seed", 0, 10**6, 7)
    guard = st.checkbox("Stall guard (fixes a stall found in the delivered IQAE)", value=True)

    op = oracle(n, cval)
    V_bs = bs_call(inp.S0, op.K_grid, inp.r, inp.q, inp.sigma, inp.T)
    eps_raw = eps / op.sens
    run = None
    try:
        run = run_iqae_fast(AnalyticProblem(op.a_raw), epsilon=eps_raw, alpha=0.05, shots=shots,
                            max_rounds=40, max_grover_iterations=5_000_000, seed=int(seed), stall_guard=guard)
    except IQAEError as ex:
        st.warning("IQAE hit an empty feasible set (the interval excluded the truth in some round). This is the "
                   "≤5% failure the confidence budget allows. Change the seed to see a normal run.")

    sd = payoff_std_exact(inp.S0, op.K_grid, inp.r, inp.q, inp.sigma, inp.T)
    n_mc = (Z95 * sd / eps) ** 2
    if run:
        p_est = float(op.price(run.estimated_amplitude))
        lo, hi = float(op.price(run.confidence_interval[0])), float(op.price(run.confidence_interval[1]))
        r = st.columns(6)
        r[0].metric("IQAE price", f"₹{p_est:,.3f}", f"±{(hi - lo) / 2:.3f} (95% CI)")
        r[1].metric("Oracle price V_orc", f"₹{op.V_orc:,.3f}", help="What the circuit encodes, i.e. what IQAE can possibly return.")
        r[2].metric("Grid price V_grid", f"₹{op.V_grid:,.3f}")
        r[3].metric("Closed form V_BS", f"₹{V_bs:,.3f}", help=f"Black-Scholes at the snapped strike {op.K_grid:,.1f}")
        r[4].metric("IQAE oracle calls", f"{run.total_oracle_queries:,}")
        r[5].metric("Monte Carlo samples, same ε", f"{n_mc:,.0f}",
                    f"{'MC cheaper' if n_mc < run.total_oracle_queries else 'IQAE cheaper'} in counts")

        left, right = st.columns([3, 2])
        with left:
            rows = [{"round": x.round_number, "Grover k": x.iterations, "shots": x.shots,
                     "price CI lo": float(op.price(x.amplitude_ci[0])), "price CI hi": float(op.price(x.amplitude_ci[1]))}
                    for x in run.rounds]
            df = pd.DataFrame(rows)
            fig, ax = plt.subplots(figsize=(6.2, 3.4))
            ax.fill_between(df["round"], df["price CI lo"], df["price CI hi"], alpha=0.3, label="IQAE 95% interval")
            ax.axhline(op.V_orc, color="C3", ls="--", lw=1, label="V_orc (target of IQAE)")
            ax.axhline(op.V_grid, color="C2", ls=":", lw=1.2, label="V_grid (exact grid price)")
            ax.axhline(V_bs, color="k", ls="-.", lw=1, label="V_BS (closed form)")
            lo_, hi_ = df["price CI lo"].iloc[-1], df["price CI hi"].iloc[-1]
            pad = max(hi_ - lo_, abs(op.V_orc - op.V_grid), 3.0) * 4
            ax.set_ylim(op.V_orc - pad, op.V_orc + pad)
            ax.set_xlabel("round"); ax.set_ylabel("price (₹)"); ax.legend(fontsize=7)
            ax.set_title("The interval shrinks around V_orc, not necessarily around V_BS")
            st.pyplot(fig); plt.close(fig)
        with right:
            st.dataframe(df.round(3), hide_index=True, height=300)
        st.info(
            f"**How to read this.** IQAE converged to ±₹{(hi - lo) / 2:.3f} after {run.rounds_completed} rounds using Grover powers up to "
            f"k={max(x.iterations for x in run.rounds):,}. It lands on **V_orc = ₹{op.V_orc:,.2f}**. The gap to the closed form is "
            f"₹{abs(op.V_orc - V_bs):.2f}: discretization/truncation ₹{abs(V_bs - op.V_grid):.2f} plus oracle bias ₹{abs(op.oracle_bias):.2f}. "
            "Making ε tighter does **not** shrink that gap. That is the point of the floor-aware stopping rule.")

    st.markdown("---")
    st.markdown("#### Repeat 200 times: bias, spread, coverage")
    if st.button("Run 200 repeats", type="primary"):
        res, fails = [], 0
        for k_ in range(200):
            try:
                rr = run_iqae_fast(AnalyticProblem(op.a_raw), epsilon=eps_raw, alpha=0.05, shots=shots, max_rounds=40,
                                   max_grover_iterations=5_000_000, seed=cfg["iqae"]["seed_base"] + k_ * 1000 + int(seed), stall_guard=guard)
                res.append((float(op.price(rr.estimated_amplitude)), float(op.price(rr.confidence_interval[0])),
                            float(op.price(rr.confidence_interval[1])), rr.total_oracle_queries))
            except IQAEError:
                fails += 1
        R = pd.DataFrame(res, columns=["price", "lo", "hi", "calls"])
        err = R.price - op.V_orc
        cov = ((R.lo <= op.V_orc) & (op.V_orc <= R.hi)).sum() / 200
        q = st.columns(5)
        q[0].metric("Empty-set failures", f"{fails}/200", help="Allowed up to 5% by the confidence budget")
        q[1].metric("Coverage (failure-penalized)", f"{cov:.1%}")
        q[2].metric("Median |error|", f"₹{err.abs().median():.3f}", help="Typically about 0.1×ε")
        q[3].metric("95th pct |error|", f"₹{err.abs().quantile(0.95):.3f}")
        q[4].metric("Mean oracle calls", f"{R.calls.mean():,.0f}")
        fig, ax = plt.subplots(figsize=(7, 2.8))
        clip = max(5 * eps, 1e-6)
        ax.hist(err.clip(-clip, clip), bins=40, color="C0")
        ax.axvline(0, color="k", lw=1); ax.set_xlabel(f"IQAE price − V_orc (₹), clipped at ±{clip:.2g}"); ax.set_ylabel("runs")
        st.pyplot(fig); plt.close(fig)
        st.caption("Rare large misses (≤5% by design) are wrong-branch errors, which is why RMSE is far larger than the median error.")

    st.markdown("#### Compare with real Monte Carlo at the same guaranteed ε")
    if st.button("Run Monte Carlo now"):
        N = int(min(max(n_mc, 1000), 3e7))
        est, se = mc_price(np.random.default_rng(int(seed)), N, inp.S0, op.K_grid, inp.r, inp.q, inp.sigma, inp.T)
        st.write(f"Monte Carlo with **{N:,}** samples → ₹{est:,.3f} ± {Z95 * se:.3f} (95%). Closed form: ₹{V_bs:,.3f}. "
                 "Monte Carlo targets the continuous model, so it has no discretization floor or oracle bias.")

# ------------------------------------------------------------------ 2 ladder
with tabs[1]:
    st.subheader("The error ladder")
    st.markdown("Each rung is a signed difference between neighbouring prices, so the rungs add up **exactly** to "
                "`V_mkt − V_final`. Bars show magnitudes.")
    L = table("error_ladder.csv")
    ops = {"As delivered (c=0.1, ε_raw=0.01)": "delivered_c0.1_epsRaw0.01_shots2000",
           "Tuned (c=0.03, ε=₹1)": "tuned_c0.03_eps1rupee", "Tuned (c=0.03, ε=₹0.1)": "tuned_c0.03_eps0.1rupee"}
    c1, c2 = st.columns(2)
    opn = c1.selectbox("Operating point", list(ops))
    nn = c2.select_slider("n", options=cfg["n_circuit"], value=5, key="ln")
    row = L[(L.operating_point == ops[opn]) & (L.n == nn)].iloc[0]
    names = [("R_model", "Model vs market"), ("R_strike_snap", "Strike snap (grid artifact)"), ("R_truncation", "Truncation (4σ)"),
             ("R_discretization", "Discretization"), ("R_loader", "State loader"), ("R_oracle", "Payoff oracle (c_approx)"),
             ("R_iqae", "IQAE (median error)")]
    vals = [float(row[k]) for k, _ in names]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh([v for _, v in names][::-1], [abs(x) for x in vals][::-1], color=["#3182bd", "#e34a33", "#bdbdbd", "#fdae6b", "#9e9ac8", "#d9b3ff", "#8c6bb1"][::-1])
    ax.set_xscale("symlog", linthresh=1e-3); ax.set_xlabel("|rung| (₹, log-ish scale)")
    for i, x in enumerate(vals[::-1]):
        ax.text(max(abs(x), 1e-3) * 1.15, i, f"{x:+.4g}", va="center", fontsize=8)
    ax.set_xlim(1e-4 if False else 0, max(abs(v) for v in vals) * 6)
    st.pyplot(fig); plt.close(fig)
    k = st.columns(4)
    k[0].metric("V_mkt", f"₹{row.V_mkt:,.2f}"); k[1].metric("V_BS at K_market", f"₹{row.V_BS_actual_K:,.2f}")
    k[2].metric("V_grid", f"₹{row.V_grid:,.2f}"); k[3].metric("V_iqae", f"₹{row.V_iqae:,.2f}")
    st.markdown("**Reading it.** At the delivered setting the *payoff oracle* rung is the largest controllable error from n=4 up. "
                "After tuning `c_approx`, what remains is model/input uncertainty, which no quantum improvement can fix. "
                "The strike-snap rung is an artifact of forcing the strike onto a grid node, not an estimation error.")
    st.markdown("**Input sensitivity (hypothesis H1)**")
    st.dataframe(table("h1_input_sensitivity.csv").round(3), hide_index=True)
    mq = table("market_reference_quality.csv").iloc[0]
    st.warning(f"Market data quality: the call implied by the **put** through GBM parity is ₹{mq.call_implied_by_put_via_GBM_parity:.2f} "
               f"versus the observed ₹{mq.V_mkt_call:.2f}, a ₹{mq.call_vs_put_discrepancy:.1f} inconsistency, about 30× the ₹2.19 'model error'. "
               "The model-vs-market gap is therefore not resolvable.")

# ------------------------------------------------------------------ 3 oracle trade-off
with tabs[2]:
    st.subheader("Oracle approximation: the hidden error source")
    st.markdown("The payoff is written into an amplitude with a linear rotation controlled by `c_approx`. "
                "A larger c gives a **bias ∝ c²**; a smaller c makes the price **sensitivity ∝ 1/c**, "
                "so IQAE must measure the amplitude ever more precisely.")
    S = table("oracle_sweep.csv")
    n3 = st.select_slider("n", options=cfg["n_circuit"], value=5, key="on")
    g = S[S.n == n3].sort_values("c_approx")
    cc = st.select_slider("Highlight c_approx", options=sorted(g.c_approx.unique()), value=0.1)
    gr = g[g.c_approx == cc].iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].loglog(g.c_approx, g.oracle_bias.abs(), "o-"); ax[0].plot(cc, abs(gr.oracle_bias), "ro", ms=9)
    ax[0].set_xlabel("c_approx"); ax[0].set_ylabel("oracle bias (₹)"); ax[0].set_title("Bias ∝ c²")
    ax[1].loglog(g.c_approx, g.price_sensitivity_per_unit_amplitude, "s-", color="C1"); ax[1].plot(cc, gr.price_sensitivity_per_unit_amplitude, "ro", ms=9)
    ax[1].set_xlabel("c_approx"); ax[1].set_ylabel("₹ per unit amplitude"); ax[1].set_title("Sensitivity ∝ 1/c")
    st.pyplot(fig); plt.close(fig)
    q = st.columns(3)
    q[0].metric("Oracle bias", f"₹{gr.oracle_bias:,.3f}")
    q[1].metric("Amplitude precision needed for ₹1", f"{gr.eps_raw_for_1_rupee:.2e}")
    q[2].metric("Discretization floor at this n", f"₹{table('error_ladder.csv').query('n==@n3').R_discretization.iloc[0]:.3f}")
    st.caption("The delivered c=0.1 left a ₹5.8–6.0 bias that is bigger than the discretization floor for every n ≥ 4. "
               "The delivered ε=0.01 on the raw amplitude corresponded to about ₹265 of price error.")

# ------------------------------------------------------------------ 4 IQAE vs MC
with tabs[3]:
    st.subheader("Quadratic speedup in theory, in practice")
    sc = table("iqae_scaling_summary.csv")
    cA, cB = st.columns(2)
    n4 = cA.select_slider("n", options=cfg["n_circuit"], value=5, key="sn")
    c4 = cB.select_slider("c_approx", options=[0.1, 0.03, 0.01], value=0.03, key="sc")
    g = sc[(sc.n == n4) & (sc.c == c4) & (sc.shots == 100)].sort_values("eps_price")
    o4 = oracle(n4, c4)
    sd4 = payoff_std_exact(inp.S0, o4.K_grid, inp.r, inp.q, inp.sigma, inp.T)
    e = np.logspace(math.log10(0.05), math.log10(20), 50)
    floor = abs(o4.V_grid - bs_call(inp.S0, o4.K_grid, inp.r, inp.q, inp.sigma, inp.T)) + abs(o4.oracle_bias)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.loglog(g.eps_price, g.oracle_calls_mean, "o-", label="IQAE oracle calls (measured, 200 repeats)")
    ax.loglog(e, (Z95 * sd4 / e) ** 2, "k--", label="Monte Carlo samples (plain)")
    ax.axvline(floor, color="r", ls="-.", label=f"error floor ≈ ₹{floor:.2f} (disc.+trunc.+oracle)")
    ax.invert_xaxis(); ax.set_xlabel("guaranteed 95% half-width ε (₹)"); ax.set_ylabel("A-calls or samples"); ax.legend(fontsize=8)
    st.pyplot(fig); plt.close(fig)
    ratio = st.slider("Time per oracle call ÷ time per Monte Carlo sample", 1, 10**6, 10**4, step=1,
                      help="Realistic value is ~10⁴–10⁵ (an A-call is thousands of gate layers).")
    iq = g.set_index("eps_price").oracle_calls_mean
    t_iq = iq * ratio
    t_mc = pd.Series((Z95 * sd4 / iq.index.to_numpy()) ** 2, index=iq.index)
    win = (t_iq < t_mc)
    st.metric("Precisions (of 9) where IQAE is faster in total time", f"{int(win.sum())}/9", help="Left of the floor line this is meaningless")
    st.markdown("**Verdict.** IQAE scales as ε⁻¹ and Monte Carlo as ε⁻², so a crossover exists, but it always lies **below** the error "
                "floor. Past the floor extra precision no longer improves the price. Slide the ratio down to 1 to see how unrealistic "
                "the conditions would have to be for quantum to win on time.")
    X = table("crossover_floor_aware.csv")
    st.dataframe(X[X.c_label == "c_star"][["n", "c", "floor_total", "iqae_calls_measured", "mc_plain_samples", "count_ratio_mc_over_iqae",
                                          "eps_count_crossover", "time_ratio_iqae_over_mc"]].round(4), hide_index=True)
    st.caption("At the balanced c*, N*(n) is the oracle budget beyond which extra precision is wasted. count_ratio < 1 means Monte Carlo is cheaper.")

# ------------------------------------------------------------------ 5 noise
with tabs[4]:
    st.subheader("Noise: why Grover amplification dies first")
    Pk, Fit = table("noise_Pk_aer.csv"), table("noise_fits_kmax.csv")
    a_, b_ = st.columns(2)
    n5 = a_.select_slider("n", options=cfg["n_noisy"], value=3, key="nn")
    p5 = b_.select_slider("Two-qubit error rate p", options=cfg["noise"]["p_grid"], value=1e-4, format_func=lambda v: f"{v:g}")
    fr = Fit[(Fit.n == n5) & (Fit.p == p5) & (Fit.c == 0.03)].iloc[0]
    pk = Pk[(Pk.n == n5) & (Pk.p == p5) & (Pk.c == 0.03)].sort_values("k")
    o5 = oracle(n5, 0.03); th = math.asin(math.sqrt(o5.a_raw)); kk = np.arange(0, int(pk.k.max()) + 1)
    ideal = np.sin((2 * kk + 1) * th) ** 2
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(kk, ideal, "k-", lw=1, label="ideal sin²((2k+1)θ)")
    ax.plot(pk.k, pk.P_noisy, "o", label="Aer density-matrix, noisy")
    ax.plot(kk, fr.a_inf + (ideal - fr.a_inf) * np.exp(-fr.lam * (fr.G_A + kk * fr.G)), "--", label="fit")
    ax.axhline(0.5, color="gray", lw=0.6); ax.set_xlabel("Grover iterations k"); ax.set_ylabel("P(objective = 1)"); ax.legend(fontsize=8)
    st.pyplot(fig); plt.close(fig)
    q = st.columns(4)
    q[0].metric("CX per Grover iterate G", f"{fr.G:,.0f}"); q[1].metric("Decay λ / p", f"{fr.lam_over_p:.2f}")
    q[2].metric("k_max = 1/(λG)", f"{fr.k_max_fit:.2f}"); q[3].metric("k needed for ₹1", "≈ 10⁴")
    nz = table("noise_iqae_vnoisy.csv")
    z = nz[(nz.n == n5) & (nz.p == p5) & (nz.eps_price == 1.0) & (nz.k_cap == "uncapped")].iloc[0]
    st.error(f"IQAE run against this noisy device (ε=₹1, 200 runs): median price error **₹{z.median_err:,.1f}**, median CI half-width "
             f"₹{z.ci_halfwidth_median:.2f}, coverage {z.coverage_failure_penalized:.0%}. Noise does not make IQAE fail loudly. It returns a "
             "confident, wrong answer, because depolarizing noise pushes the objective qubit to ½, which the payoff map reads as B/2.")

# ------------------------------------------------------------------ 6 distribution and circuits
with tabs[5]:
    st.subheader("The distribution that gets loaded, and what the circuits cost")
    n6 = st.select_slider("n", options=cfg["n_circuit"], value=5, key="dn")
    S_, p_, K_ = grid_for_n(n6)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].bar(S_, p_, width=(S_[1] - S_[0]) * 0.8); ax[0].axvline(K_, color="r", ls="--", label=f"strike node {K_:,.0f}")
    ax[0].set_title(f"Loaded probabilities (2^{n6} = {2**n6} grid points)"); ax[0].set_xlabel("NIFTY at expiry"); ax[0].legend(fontsize=8)
    ax[1].plot(S_, np.maximum(S_ - K_, 0), "C1-"); ax[1].set_title("Call payoff max(S−K, 0) on the grid"); ax[1].set_xlabel("NIFTY at expiry")
    st.pyplot(fig); plt.close(fig)
    st.caption(f"Strike snapped by {abs(K_ - inp.K_market):.1f} index points from the market strike 25,150. At n=3, 5, 6 this snap alone moves the price by ₹25–161.")
    R = table("resource_scaling.csv")
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.semilogy(R.n, R.loader_cx, "o-", label="state loader"); ax.semilogy(R.n, R.payoff_cx, "s-", label="payoff oracle")
    ax.semilogy(R.n, R.Q_cx, "^-", label="Grover iterate"); ax.set_xlabel("n"); ax.set_ylabel("two-qubit gates (CX)"); ax.legend()
    st.pyplot(fig); plt.close(fig)
    st.markdown("**Loading is not the bottleneck here.** The loader is 1–2% of the cost; the payoff oracle dominates because Qiskit builds its "
                "integer comparator from ~2^(n−1) multi-controlled gates. That is a synthesis artifact, and a better comparator would change this picture.")
    st.dataframe(R[["n", "qubits", "loader_cx", "payoff_cx", "A_cx", "Q_cx", "Q_depth", "loader_share_of_A"]].round(3), hide_index=True)

# ------------------------------------------------------------------ 7 verification
with tabs[6]:
    st.subheader("Independent verification and hypotheses")
    A = table("audit_checks.csv")
    k = st.columns(3)
    k[0].metric("Checks passed", int((A.status == "PASS").sum())); k[1].metric("Checks failed", int((A.status == "FAIL").sum()))
    k[2].metric("Informational findings", int((A.status == "INFO").sum()))
    st.dataframe(A[["group", "check", "status", "observed", "note"]], hide_index=True, height=420)
    st.markdown("#### Hypotheses")
    st.table(pd.DataFrame([
        ["H1", "Model/input error > discretization, loader, IQAE", "Supported after tuning c; false at delivered c=0.1"],
        ["H2", "Floor falls ×4 per qubit", "Confirmed (4.00–4.29); truncation is a separate flat ₹0.114"],
        ["H3", "IQAE ∝ 1/ε, Monte Carlo ∝ 1/ε²", "Confirmed: slope −1.00…−1.04 vs −0.49"],
        ["H4", "Loader ~2ⁿ; MPS cheaper", "Loader ×2.26/qubit confirmed; MPS not attempted"],
        ["H5", "k_max ≈ 1/(pG)", "Confirmed for p ≤ 10⁻⁴ (ratio 1.13–1.17)"]], columns=["", "Hypothesis", "Verdict"]))
