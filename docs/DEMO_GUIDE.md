# Demo guide: Error-Aware Quantum Risk Engine

An interactive web app that runs on your laptop. It reads the tables your pipeline already produced and runs the project's **real IQAE code live**. Nothing in it is mocked or hard-coded.

## 1. Where to put it

Put the file here, at the repository root level:

```text
Error-Aware-Quantum-Risk-Engine/
├── demo/
│   └── app.py          <-- the demo
├── person1_market_data/
├── person2_quantum_engine/
├── person3_analysis/
├── results/person3/    <-- the demo reads these tables, so they must be present
└── docs/
    └── DEMO_GUIDE.md   <-- this file
```

The app finds the repo from its own location (`demo/app.py` → parent folder), so it works from any directory as long as `demo/` sits directly inside the repo root.

**It needs these to exist** (you already have them from `run_all`):
- `results/person3/tables/*.csv`
- `results/person3/cache/*.json` (cached oracle summaries; keep these committed for the demo, so it starts instantly)
- `data/final/person1/*` (Person A's frozen inputs)

## 2. How to run it

From the repository root, with your project environment active:

```powershell
pip install streamlit matplotlib
streamlit run demo/app.py
```

A browser tab opens at `http://localhost:8501`. If it doesn't, open that address yourself. Stop it with `Ctrl+C` in the terminal.

Add `streamlit` to `requirements.txt` (use the version `pip` installed for you). I tested the app with Streamlit 1.68.0.

**Before your evaluation:** run it once on the machine you'll present from, so the first load isn't a surprise. Opening the app takes a few seconds and every slider response after that is near-instant.

## 3. How to understand it, tab by tab

Think of the app as the project's argument in seven steps. The question it answers is: **which error source dominates when you price a NIFTY call with IQAE, and when does extra quantum precision stop helping?**

| Tab | What you see | The one-sentence point |
|---|---|---|
| **1 · Live pricing** | Pick n, `c_approx`, ε. IQAE runs; the confidence interval shrinks round by round toward the price. | IQAE converges to what the *circuit encodes* (V_orc), which is not exactly the closed-form price. |
| **2 · Error ladder** | Bars for each error source at a chosen n and setting. | The rungs add up exactly to the total error. At the delivered setting the payoff oracle dominates; after tuning, model/input uncertainty does. |
| **3 · Oracle trade-off** | Bias vs `c_approx` and sensitivity vs `c_approx`. | Bias grows as c², sensitivity as 1/c, so you can't make the oracle both accurate and easy to estimate. |
| **4 · IQAE vs Monte Carlo** | Oracle calls vs precision, against Monte Carlo samples. A slider for relative call speed. | IQAE scales better (ε⁻¹ vs ε⁻²), but the crossover lies below the error floor, so it never pays off. |
| **5 · Noise** | Aer-simulated measurement probability vs Grover iterations, for a chosen error rate. | Noise kills Grover amplification at tiny k, and IQAE then returns a confident wrong answer. |
| **6 · Distribution & circuits** | The probability grid being loaded, the payoff, and gate counts. | Loading is cheap; the payoff oracle is the expensive part. |
| **7 · Verification** | 28 independent checks and the hypothesis table. | The upstream work was audited, and every hypothesis result is stated, including the negatives. |

### Key terms in plain words

- **ε (epsilon):** the guaranteed 95% half-width of the price estimate, in rupees. "ε = ₹1" means the true oracle price lies within ±₹1 with 95% confidence.
- **V_orc:** the price encoded by the quantum circuit. IQAE can only converge to this.
- **V_grid:** the exact expected payoff on the 2ⁿ-point price grid. V_orc differs from it by the oracle bias.
- **V_BS:** the closed-form Black-Scholes price at the same (snapped) strike.
- **`c_approx`:** the scaling of the payoff rotation. 0.1 was the delivered value; 0.03 is the tuned value.
- **Floor:** the error that no amount of extra IQAE precision can remove (truncation + discretization + oracle bias).
- **Rounds / k:** IQAE runs in rounds. Each round applies the Grover operator k times and narrows the interval.

## 4. A five-minute walkthrough for the evaluator

1. **Open on the header** (20 s). "We price a NIFTY call with real market inputs. The question is not whether quantum is faster, but which error source actually limits the price."
2. **Tab 1, default settings** (90 s). Point at the shrinking band. "This is the real IQAE algorithm. It converges to V_orc. Notice V_orc is not V_BS: the gap is discretization plus the oracle's own bias." Drag ε down to ₹0.1 and show the interval tightening while the gap to V_BS stays put. *"Tighter precision doesn't help beyond this floor. That's our stopping rule."*
3. **Press "Run 200 repeats"** (30 s). "Coverage is above the 95% we promised; the typical error is about a tenth of ε. The rare large misses are the allowed ≤5%."
4. **Set `c_approx` to 0.1** (30 s). "This was the delivered value. The oracle bias jumps to about ₹6, larger than the discretization error. That's why the sweep mattered."
5. **Tab 2** (60 s). Compare "As delivered" with "Tuned". "The rungs sum exactly. The strike-snap bar is an artifact of putting the strike on a grid node, not an estimation error."
6. **Tab 4** (60 s). "IQAE's slope is −1, Monte Carlo's is −2, so IQAE should win eventually. It does, but only to the left of the red floor line, where extra precision is meaningless."
7. **Tab 5** (40 s). "At realistic gate errors the useful Grover power is below 3. Noise doesn't make IQAE fail loudly; it returns a confident wrong answer."

Close with: **"We make no quantum-advantage claim. The contribution is knowing exactly where the error comes from."**

## 5. Questions you should expect

- **"Is this simulated?"** Yes. IQAE runs against an analytic model of the circuit's measurement statistics (sin²((2k+1)θ) plus real binomial shot noise). We proved it matches Person B's circuit-based IQAE bit-for-bit (`tests/test_person3_analytic_iqae.py`) and matches Aer to 1e-9. The noise tab uses real Aer density-matrix simulation.
- **"Why not run the full circuit live?"** At price-level precision IQAE needs Grover powers around 10⁴, far beyond what circuit simulation can reach. That's why the project uses an analytic simulator validated against circuits at small k.
- **"Why doesn't IQAE land on the Black-Scholes price?"** The circuit encodes a discretized, truncated distribution with an approximate payoff rotation. The ladder in Tab 2 splits the gap into its parts.
- **"Why does Monte Carlo win?"** At the error floor it needs fewer samples than IQAE needs oracle calls, and each oracle call costs thousands of gate layers.
- **"What would change that?"** A floor below about ₹0.05 (more qubits, wider truncation, smaller `c_approx`), oracle calls nearly as cheap as Monte Carlo samples, and error rates near 10⁻⁸. None of these exists today.
- **"Is the market price reliable?"** No. It comes from a thinly traded contract, and the call implied by the put through put-call parity differs by about ₹66. The app says so in Tab 2.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit: command not found` | `pip install streamlit`, or run `python -m streamlit run demo/app.py` |
| `ModuleNotFoundError: person3_analysis` | Run the command from the repository root, and check that `demo/` sits directly inside it |
| `FileNotFoundError ... results/person3/tables` | Run `python -m person3_analysis.run_all` once, or restore the committed tables |
| First load is slow | Normal; later interactions are fast. Keep `results/person3/cache/` so oracle summaries aren't rebuilt |
| A run shows an "empty feasible set" warning | Expected for 1–4% of seeds. It is the allowed failure rate. Change the seed |
| Port busy | `streamlit run demo/app.py --server.port 8502` |

## 7. Honest limits to state yourself

- IQAE in the demo uses the ideal circuit model; the noise tab is the only place noise enters.
- The app displays pre-computed results for the ladder, scaling and noise tabs (from fixed seeds), and runs IQAE and Monte Carlo live only in Tab 1.
- The time-ratio slider is an assumption you control, not a measurement.
