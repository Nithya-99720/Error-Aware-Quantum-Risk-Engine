# Verification of Person A and Person B deliverables (by Person C)

Environment: Python 3.12, qiskit 2.5.1, qiskit-aer 0.17.2, qiskit-algorithms 0.4.0 (as pinned in `requirements.txt`).
Reproduce: `python -m person3_analysis.run_00_audit` → `results/person3/tables/audit_checks.csv`.

## Verdict
**Both upstream pipelines are correct.** 25/25 existing tests pass on a clean install, and 28/28 independent
recomputations pass (inputs, grid, probabilities, floors, loader, oracle, Aer-vs-analytic). Nothing was changed in
Person A or Person B code. The issues below are *design-level*: they do not make numbers wrong, but they change what
the numbers mean and must be reported.

## Independently reproduced (all PASS)
| Item | Result |
|---|---|
| S0 = last official NSE close; σ(90/180/250d) from raw closes; r from 91-day yield; T=32/365; F | match to ≤1e-8 |
| V_BS at K=25150 | 372.1436 (matches) |
| Grid probabilities n=3..8 (independent re-implementation) | max diff 0.0 |
| V_grid and discretization floor (independent 400k-point quadrature) | match (floor to 5e-5) |
| K_grid is an exact node for every n | yes |
| Loader max probability error | ≤1e-9 all n (≈1e-11 reported by A) |
| Exact-oracle price == A's V_grid | match 1e-9 |
| Aer statevector vs sin²((2k+1)θ), n=3, k∈{0,1,4,7} | <1e-9 |
| H2 (floor falls ×4 per qubit) | ratios 4.04–4.6, confirmed |

## Findings that change the interpretation (ordered by importance)
1. **Every Person B IQAE experiment ran at ε = 0.01 on the raw amplitude. At the delivered `c_approx = 0.1` that is ≈ ₹265–280 of price error (~60–70 % of the option price).** Those results validate the algorithm, not a price. Price-relevant precision (₹1) needs ε_raw ≈ 4×10⁻⁵. No amplitude→price conversion existed; Person C added it (`common.OraclePoint.price`).
2. **The payoff oracle carries a fixed bias of ₹5.8–6.0 at c = 0.1** (larger than the discretization floor for every n ≥ 4 and 2.7× the market-vs-model gap). Bias ∝ c² (fitted slope 2.00) and price sensitivity ∝ 1/c (slope −1.00), so c is a genuine cost/accuracy knob. The plan's "c_approx sweep" had not been done.
3. **Payoff oracle, not loader, dominates circuit cost.** Loader is 1.3–2.4 % of A's CX (n=8: 247 vs 18,850). Cause: Qiskit synthesizes `IntegerComparator` with ~2^(n−1) ancilla-free multi-controlled gates, so oracle cost grows ×2.55 per qubit (loader ×2.26, consistent with H4). This is a synthesis artifact; an ancilla-based O(n) comparator (the plan anticipated ≈n ancillas) would change the resource story. The plan's viva line "loading dominates" is **not** supported by our measurements.
4. **IQAE stall.** When two θ-branches survive, B's rule re-selects the same k forever (the hull never changes) and burns all rounds (1.6 % of runs overall, 0–3 % depending on ε). Invisible at ε=0.01. An opt-in guard (`run_iqae_fast(stall_guard=True)`) removes it without affecting validity (every round still uses an exact Clopper-Pearson interval with the same α_t). Default behaviour reproduces B bit-for-bit.
5. **B's 96.2 % coverage / 1.6 % "failures" are exactly what theory predicts**, not an anomaly: the α_t=α/(t(t+1)) union bound guarantees P(any round's interval misses) ≤ 5 %; observed 2–4.5 %.
6. **`shots=2000` per round (as delivered) costs ≈11× more oracle calls than 100 shots** at equal ε (7.9×10⁷ vs 7.0×10⁶ at n=5, c=0.03, ε=₹1), buying 0 % failures and ~40 % smaller median error. 50 shots is ~32 % cheaper than 100 with 4 % failures; 20 shots fails 40 %. Shots per round is a cost/robustness knob, not a constant.
7. **Strike snapping moves the strike by 51–297 index points at n = 3, 5, 6** (V_BS changes by up to ₹161), so V_mkt is not comparable to V_grid at those n. Handled by adding a "strike snap" rung to the ladder; A's same-strike comparison is the right one.
8. **Market reference is weak.** The call has 38 contracts traded. The call implied by the *put* through GBM parity is ₹435.7 vs observed ₹369.95 (₹65.8 inconsistency), 30× the "model error" (₹2.19). The parity-implied dividend yield (4.4 %) contradicts NSE's 1.41 %. The model-vs-market gap is therefore not statistically resolvable. A flagged most of this; the numbers are now quantified.
9. **Truncation (k = 4σ) is a second floor of ₹0.1145 that does not shrink with n** (A noted this). Total floor at n = 8 is therefore ~₹0.13, not 0.016.
10. Minor: CX counts are compiler-dependent. A at n=3 is 172 CX in the group's Qiskit build, 144 in an independent environment, 166 in B's committed table (≤19 % spread). Resource scaling uses B's committed numbers; the noise study uses the circuits transpiled on the machine that runs it. All classical/IQAE tables reproduced across the two machines to ≤1.4×10⁻⁴ relative (identical seeds).
11. Minor: repository shows ~38k modified lines in `git diff` — CRLF line endings only (symmetric add/delete). Add `* text=auto` to `.gitattributes` to stop this.

## Not verified (state as unverified in the report)
NSE close cross-check of ~10 values, the five missing T-bill dates, and the exact NSE Div Yield definition require external sources I could not access; A's source-notes files document them.
