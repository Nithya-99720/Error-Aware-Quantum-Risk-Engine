# Member 2 Technical Report and Handoff

## Error-Aware Quantum Risk Engine — NIFTY Options Using IQAE

**Role:** Member 2 — Quantum Estimation Engine
**Project:** Error-Aware Quantum Risk Engine
**Primary implementation:** Custom Iterative Quantum Amplitude Estimation (IQAE)

---

# 1. Executive Summary

Member 2 was responsible for developing and validating the quantum amplitude-estimation component of the Error-Aware Quantum Risk Engine.

The objective was to implement a quantum-inspired pricing workflow using a payoff oracle, Grover amplification, and a custom Iterative Quantum Amplitude Estimation (IQAE) algorithm to estimate the expected payoff of a European call option on NIFTY 50.

The implementation includes:

- Payoff oracle construction using Qiskit's `LinearAmplitudeFunctionGate`.
- Grover operator construction.
- Ideal probability sampling.
- A custom interval-based adaptive IQAE implementation.
- Statistical coverage experiments over 1,000 trials.
- Comparison with Qiskit's built-in IQAE.
- Circuit-resource analysis for different register sizes.
- IQAE scaling experiments.
- Independent testing of the probability-inversion procedure.
- Independent Aer statevector validation of actual Grover circuits.

The most important validation results are:

| Experiment                         | Main result                                                       |
| ---------------------------------- | ----------------------------------------------------------------- |
| Payoff oracle tests                | 2/2 passed                                                        |
| Grover operator tests              | 7/7 passed                                                        |
| Sampling tests                     | 5/5 passed                                                        |
| Custom IQAE tests                  | Passed                                                            |
| Statistical coverage               | 96.2% failure-penalized coverage-like rate over 1,000 trials      |
| Independent inversion validation   | 4,608/4,608 passed with numerical tolerance in the test intervals |
| Aer circuit validation             | All tested circuits passed for n = 3, 4, 5                        |
| Maximum Aer probability difference | Approximately 6.07 × 10⁻¹³                                        |

The implementation is functionally validated under the tested ideal simulation conditions. However, the empirical experiments do not establish a formal confidence-coverage guarantee, practical quantum advantage, or hardware performance.

---

# 2. Project Objective and Mathematical Foundation

## 2.1 Overall pricing objective

For a European call option, the payoff at maturity is:

[
f(S_T)=\max(S_T-K,0)
]

where:

- (S_T) is the underlying price at maturity.
- (K) is the strike price.

The risk-neutral expected payoff is:

[
E[f(S_T)] = \sum_i p_i f(S_i)
]

where (S_i) represents a discretized future price and (p_i) its corresponding risk-neutral probability.

The discounted option price is:

[
C_0=e^{-rT}E[f(S_T)]
]

The quantum estimation engine estimates the expected payoff through amplitude estimation.

## 2.2 Amplitude encoding

The discretized probability distribution is prepared as:

[
|\psi\rangle=\sum_i\sqrt{p_i}|i\rangle
]

The payoff is normalized using a scaling bound (B):

[
g_i=\frac{f(S_i)}{B}
]

so that:

[
0\leq g_i\leq1
]

An objective rotation encodes this scaled payoff into an objective qubit.

The resulting good-state probability is:

[
a=\sum_i p_i g_i
]

Therefore:

[
E[f(S_T)]=Ba
]

and:

[
C_0=e^{-rT}Ba
]

Member 2's responsibility begins with the state-preparation output supplied by Member A and covers the payoff encoding, amplitude amplification, and amplitude estimation.

## 2.3 Grover amplification

The prepared state can be expressed as:

[
|\Psi\rangle=
\sqrt{1-a}|bad\rangle+
\sqrt a|good\rangle
]

Define:

[
a=\sin^2\theta
]

After (k) Grover iterations:

[
P_k=\sin^2((2k+1)\theta)
]

This analytical expression is the foundation of the Grover and Aer validation experiments.

---

# 3. Development Environment

**Repository:**

`D:\Error-Aware-Quantum-Risk-Engine`

**Environment:**

- Python 3.12.5
- Qiskit 2.5.1
- Qiskit Aer 0.17.2
- Qiskit Algorithms 0.4.0
- NumPy 2.4.6
- SciPy 1.17.1
- Pandas 3.1.1
- scikit-learn installed

The project uses a local virtual environment:

`.venv`

Commands are executed from the project root using PowerShell:

```powershell
python -m experiments.<experiment_name>
```

The C: drive had very little available space, so package cache and temporary-file handling were redirected or cleaned where possible. The project and virtual environment were maintained on D:.

---

# 4. Implementation Files and Their Responsibilities

## 4.1 Existing Member A dependency

### `person2_quantum_engine/state_prep_loader.py`

This file loads the state-preparation information produced by Member A.

It provides the discretized state and associated information required to construct the payoff oracle.

**Important:** This is an integration dependency. Member 2 did not replace Member A's state-preparation pipeline.

The existing loader tests for n = 3 through n = 8 passed.

## 4.2 Payoff oracle

### `person2_quantum_engine/payoff_oracle.py`

This file converts the discretized call payoff into an objective-qubit probability.

It uses Qiskit's `LinearAmplitudeFunctionGate`.

The circuit contains:

- n state-register qubits.
- One objective qubit.
- One comparator ancilla qubit.

Total:

[
n+2
]

qubits.

The implementation also computes exact and approximate payoff diagnostics.

The `PayoffOracleResult` includes:

- State-register size.
- Strike and payoff scale.
- Payoff gate and circuit.
- Exact node payoffs.
- Exact scaled payoffs.
- Gate-approximated scaled payoffs.
- Exact expected scaled payoff.
- Gate expected scaled payoff.
- Raw expected objective probability.
- Maximum node payoff error.
- Weighted node payoff error.
- Expected payoff error.

An optional full-circuit statevector verification is also supported.

**Approximation parameter:** `c_approx = 0.1`.

For n = 3 through n = 8, the observed maximum node error was approximately 0.0020536.

The weighted node error was approximately 0.00135–0.00146.

The expected payoff error was approximately 5.8–6.0 payoff units.

The relative difference in expected scaled payoff was approximately 1.58% for n = 8.

These are approximation diagnostics, not IQAE sampling errors. They must be kept separate in the final error analysis.

### `tests/test_person2_payoff_oracle.py`

Tests the payoff oracle implementation.

**Result: 2/2 passed.**

## 4.3 Grover operator

### `person2_quantum_engine/grover_operator.py`

Constructs the Grover operator:

[
Q=AS_0A^\dagger S_f
]

The circuit applies the operations in execution order:

1. Objective-state phase flip.
2. Inverse preparation operation.
3. Zero-state reflection.
4. State preparation operation.

The zero-state reflection is implemented using:

[
I-2|0\rangle\langle0|
]

which differs from the alternative convention

[
2|0\rangle\langle0|-I
]

only by a global phase.

The file provides:

- `GroverOperatorResult`
- Grover operator construction.
- Initial circuit.
- Raw objective probability.
- Amplified circuit construction.

### `tests/test_person2_grover.py`

Checks the Grover implementation against:

[
P_k=\sin^2((2k+1)\theta)
]

**Result: 7/7 passed.**

This established agreement between the circuit construction and the analytical Grover probability for the tested cases.

## 4.4 Ideal sampling

### `person2_quantum_engine/iqae_sampling.py`

This file samples the good-state probability for a specified number of Grover iterations.

The implementation uses:

- Qiskit Statevector.
- NumPy's random binomial sampler.

The ideal probability is calculated from the amplified circuit. The number of good observations is then sampled as:

[
X\sim\operatorname{Binomial}(N,P_k)
]

where N is the number of shots.

The returned `SamplingResult` includes:

- Iteration count.
- Number of shots.
- Good counts.
- Bad counts.
- Estimated probability.

### `tests/test_person2_iqae_sampling.py`

**Result: 5/5 passed.**

**Important distinction:** This is ideal statistical sampling from a simulated statevector. It is not physical quantum measurement and does not establish quantum speedup.

Aer is retained for independent circuit validation and later noise experiments.

## 4.5 Custom IQAE

### `person2_quantum_engine/iqae.py`

This is the central implementation delivered by Member 2.

It implements a custom adaptive, interval-based IQAE estimator rather than relying entirely on Qiskit's built-in algorithm.

The implementation includes:

**Clopper–Pearson confidence interval**

The observed good counts are converted into a binomial probability confidence interval using:

```python
scipy.stats.beta.ppf
```

**Probability inversion**

The observed amplified probability is inverted through:

[
P_k=\sin^2((2k+1)\theta)
]

Since this function is periodic and non-monotonic over the full domain, the implementation retains all feasible inverse branches.

**Interval intersection**

New theta intervals are intersected with previously feasible intervals.

**Adaptive Grover iteration selection**

The next Grover iteration count is selected using the width of the current theta interval.

**Alpha spending**

The confidence budget is allocated across rounds:

[
\alpha_t=\frac{\alpha}{t(t+1)}
]

This allocation satisfies:

[
\sum\_{t=1}^{\infty}\alpha_t=\alpha
]

**Stopping criterion**

The algorithm stops when:

[
\text{amplitude CI width}\leq2\epsilon
]

The principal output classes are:

- `IQAEError`
- `IQAERoundResult`
- `IQAEResult`

The result records:

- Estimated amplitude.
- Confidence interval.
- Confidence level.
- Epsilon.
- Convergence status.
- Number of completed rounds.
- Total shots.
- Total oracle queries.
- Total Grover iterations.
- Per-round results.

An empty feasible interval raises `IQAEError`, including failure details. The implementation does not silently force an estimate after an inconsistent interval update.

### `tests/test_person2_iqae.py`

Tests the custom IQAE implementation.

The custom estimator was also tested through repeated-trial experiments, which are described later.

---

# 5. Experimentation and Results

## Experiment 1 — Single-run custom IQAE

### File

`experiments/run_iqae_coverage.py` contains the repeated-trial workflow; the initial single-run experiment was executed directly using the implementation.

### Configuration

- State qubits: n = 3
- Epsilon: 0.01
- Alpha: 0.05
- Shots per round: 2,000
- Maximum rounds: 20
- Seed: 42

### Results

True amplitude:

[
a\_{\text{true}}=0.439930817116
]

Estimated amplitude:

[
a\_{\text{estimated}}=0.440153646703
]

Confidence interval:

[
[0.439627931970,;0.440679361435]
]

Absolute error:

[
0.00022283
]

Convergence: True

Rounds completed: 3

Total shots: 6,000

Total oracle queries: 154,000

### Round-level results

| Round | Grover k | Observed probability | Amplitude CI         |
| ----- | -------: | -------------------: | -------------------- |
| 1     |        0 |              0.42750 | [0.402609, 0.452661] |
| 2     |       15 |              0.23800 | [0.407129, 0.441535] |
| 3     |       22 |              0.88150 | [0.439628, 0.440679] |

The observed probabilities are not expected to increase monotonically because of the periodic sine-squared Grover expression.

**Interpretation:** The custom IQAE converged successfully in this run and produced a narrow interval containing the true amplitude.

However, one successful run is not sufficient evidence of statistical coverage.

---

## Experiment 2 — Repeated-trial statistical coverage

### File

`experiments/run_iqae_coverage.py`

### Purpose

Evaluate the reliability of the custom IQAE estimator over many independent trials.

A single confidence interval cannot establish whether a nominal 95% confidence procedure performs reliably.

Therefore, the experiment was repeated over 1,000 trials.

### Configuration

- n = 3
- Trials = 1,000
- Nominal confidence = 95%
- Epsilon = 0.01
- Alpha = 0.05
- Shots = 2,000 per round
- Base seed as configured in the experiment.

### Output files

`results/raw/iqae_coverage_n3_1000_complete.csv`

`results/raw/iqae_coverage_rounds_n3_1000_complete.csv`

`results/raw/iqae_failed_trials_n3_1000_complete.csv`

`results/metrics/iqae_coverage_diagnostics_n3_1000_complete.csv`

### Results

| Metric                                     |    Result |
| ------------------------------------------ | --------: |
| Total trials                               |     1,000 |
| Completed trials                           |       984 |
| Failed trials                              |        16 |
| Estimator success rate                     |     98.4% |
| Failure-penalized coverage-like rate       |     96.2% |
| Coverage among completed trials            |  97.7642% |
| Nominal confidence                         |       95% |
| Convergence rate across all trials         |     98.4% |
| Mean absolute error among completed trials | 0.0005324 |
| Median absolute error                      | 0.0001960 |
| Mean CI width                              | 0.0017200 |
| Mean rounds                                |    2.2764 |
| Mean shots                                 |  4,552.85 |
| Mean oracle queries                        |  89,544.7 |

### Failure analysis

There were 16 failed trials.

All failures were caused by an empty feasible theta interval.

- 13 failures occurred in Round 2.
- 3 failures occurred in Round 3.

The important observation was that all 16 failures had already excluded the true theta from the previous feasible interval set.

The probability confidence interval in the failed round still contained the true amplified probability in all 16 cases.

This indicates that the failure was associated with an earlier statistical exclusion rather than simply a numerical failure in the final probability inversion.

### Important interpretation

The 96.2% result is a failure-penalized coverage-like rate. It is not conventional confidence-interval coverage because failed trials do not produce a final interval.

The 97.7642% result is the conditional coverage among completed trials.

Neither number alone proves a formal 95% coverage guarantee.

---

## Experiment 3 — Failure diagnosis

### File

`experiments/diagnose_iqae_failures.py`

### Purpose

Investigate the 16 failed trials from the 1,000-trial experiment.

The script re-ran the exact failed seeds and examined:

- Previous theta intervals.
- True theta inclusion.
- Probability confidence interval.
- Observed probability.
- Failed round.
- Failure reason.

### Result

All 16 failed trials had:

- `true_theta_in_previous_intervals = False`
- `true_probability_in_probability_ci = True`

This established that the failed update was not the first point at which the true theta had been excluded.

The earlier interval update had already lost the true theta.

### Significance

This diagnosis helped separate two different issues:

1. Statistical confidence intervals can occasionally exclude the true value.
2. Once the true value is excluded, later interval intersections may become empty.

The estimator correctly reports the inconsistency instead of hiding it.

---

## Experiment 4 — Adaptive-round audit

### File

`experiments/analyze_iqae_adaptive_rounds.py`

### Purpose

Study how the estimator's feasible theta intervals behave across adaptive rounds.

### Results

| Metric                             | Round 1 | Round 2 | Round 3 |
| ---------------------------------- | ------: | ------: | ------: |
| Trials reaching round              |   1,000 |   1,000 |     275 |
| Completed updates                  |   1,000 |     987 |     272 |
| Failed updates                     |       0 |      13 |       3 |
| Mean nominal confidence            |   97.5% | 99.167% | 99.583% |
| Probability CI coverage            |   97.5% |   98.7% | 99.636% |
| Previous theta set contained truth |   1,000 |     975 |     268 |

Additional conditional results:

- Round 2 probability CI coverage given that the previous theta set contained truth: 963/975 = 98.769%.
- Round 3 probability CI coverage given that the previous theta set contained truth: 267/268 = 99.627%.

### Interpretation

The first-round empirical probability coverage matched its nominal 97.5% confidence level.

Later rounds had smaller sample sizes and different conditional populations.

The audit is useful evidence about the estimator's behavior, but it does not independently prove the formal validity of the adaptive confidence procedure.

---

## Experiment 5 — Initial-shot sensitivity

### File

`experiments/run_iqae_initial_shots.py`

### Purpose

Investigate whether increasing the number of shots in the first IQAE round reduces statistical exclusions and improves reliability.

### Configuration

- 200 trials per configuration.
- Base seed: 20271000.
- Epsilon: 0.01.
- Alpha: 0.05.
- Later-round shots: 2,000.
- Initial shots: 2,000, 4,000, and 8,000.

### Results

| Metric                               | 2,000 initial | 4,000 initial | 8,000 initial |
| ------------------------------------ | ------------: | ------------: | ------------: |
| Completed trials                     |           199 |           198 |           200 |
| Failed trials                        |             1 |             2 |             0 |
| Success rate                         |         99.5% |           99% |          100% |
| Conditional coverage                 |       98.492% |       98.990% |           98% |
| Failure-penalized coverage-like rate |           98% |           98% |           98% |
| First-round exclusions               |             4 |             4 |             4 |
| Mean absolute error                  |    0.00052768 |    0.00452318 |    0.00328983 |
| Mean rounds                          |        2.3166 |             2 |             2 |
| Mean total shots                     |      4,633.17 |         6,000 |        10,000 |
| Mean oracle queries                  |      93,316.6 |        90,000 |       130,000 |

### Interpretation

Increasing the initial shot count did not reduce the observed number of first-round exclusions in this 200-trial experiment.

The same four trial seeds experienced first-round exclusions across all three configurations.

Therefore, this experiment does not justify claiming that a larger initial shot count necessarily improves coverage.

It does show that simply increasing the first-round sampling budget is not a complete solution to the observed interval-exclusion issue.

---

## Experiment 6 — Round 1 statistical diagnostic

### File

`experiments/analyze_iqae_round1.py`

### Input

`results/raw/iqae_coverage_rounds_n3_1000_complete.csv`

### Output

`results/raw/iqae_round1_detailed_n3_1000.csv`

`results/metrics/iqae_round1_analysis_n3_1000.csv`

### Results

| Metric                    |         Result |
| ------------------------- | -------------: |
| Trials                    |          1,000 |
| Shots                     |          2,000 |
| Grover iterations         |              0 |
| Nominal confidence        |          97.5% |
| Covered trials            |            975 |
| Missed trials             |             25 |
| Observed coverage         |          97.5% |
| True amplitude            | 0.439930817116 |
| Expected good count       |       879.8616 |
| Mean observed good count  |        880.658 |
| Mean observed probability |       0.440329 |

The misses were:

- 13 above the true value.
- 12 below the true value.

The standardized observation had mean approximately 0.03587 and standard deviation approximately 0.98642.

### Interpretation

The first-round sampling behavior was close to the expected binomial behavior.

There was no obvious directional bias in the observed first-round errors.

This is encouraging evidence, but it is not a proof of correctness for every adaptive round.

---

## Experiment 7 — Qiskit built-in IQAE benchmark

### File

`experiments/run_iqae_benchmark.py`

### Purpose

Compare the custom IQAE implementation with Qiskit's built-in `IterativeAmplitudeEstimation`.

### Configuration

Both estimators use:

- n = 3.
- Epsilon = 0.01.
- Alpha = 0.05.
- 2,000 shots.
- Same underlying payoff problem.

Qiskit's implementation uses:

- `IterativeAmplitudeEstimation`
- `StatevectorSampler`
- `EstimationProblem`
- Beta confidence interval method.

### Single-run results

| Metric              | Custom IQAE | Qiskit IQAE |
| ------------------- | ----------: | ----------: |
| Estimated amplitude |  0.44015365 |  0.43877446 |
| Absolute error      |  0.00022283 |  0.00115635 |
| CI width            |  0.00105143 |  0.00863036 |
| Rounds              |           3 |           3 |
| Shots               |       6,000 |       6,000 |
| Runtime             |    1.5548 s |    0.1785 s |

Both intervals contained the true amplitude in this run.

### Interpretation

In this particular run:

- The custom estimator produced a narrower confidence interval.
- The custom estimator had a smaller absolute error.
- Qiskit's implementation ran faster.

These are single-run results, not a general performance guarantee.

### Query-accounting difference

The custom estimator reports expanded oracle invocations using:

[
N_i(2k_i+1)
]

Qiskit's API reports query counts using its own convention.

The two query counts should not be directly compared without standardizing the accounting convention.

The benchmark script was updated to distinguish Grover operator applications from expanded oracle invocations.

---

## Experiment 8 — Circuit-resource analysis

### File

`experiments/run_circuit_resources.py`

### Outputs

`results/circuit_resources/circuit_resource_metrics.csv`

`results/circuit_resources/circuit_resource_metadata.json`

### Purpose

Measure how circuit complexity increases as the state register grows.

The circuits are recursively decomposed and transpiled to the `u` and `cx` basis before measuring their resources.

This is important because undecomposed composite operations can make gate counts misleading.

### Grover circuit results

|  n | Total qubits |  Depth | Total gates | Two-qubit gates |
| -: | -----------: | -----: | ----------: | --------------: |
|  3 |            5 |    664 |         779 |             368 |
|  4 |            6 |  2,245 |       2,736 |           1,198 |
|  5 |            7 |  5,132 |       6,253 |           2,692 |
|  6 |            8 | 12,530 |      16,278 |           6,970 |
|  7 |            9 | 29,959 |      38,201 |          16,296 |
|  8 |           10 | 68,109 |      90,537 |          38,526 |

From n = 3 to n = 8:

- Total gates increased by approximately 116 times.
- Two-qubit gates increased by approximately 105 times.
- Circuit depth increased by approximately 103 times.

### Additional measurements

The experiment also measures the A operator and payoff gate.

At n = 8:

- A operator depth: 33,814.
- A operator gates: 44,916.
- A operator two-qubit gates: 19,097.
- Payoff gate depth: 33,320.
- Payoff gate gates: 44,415.
- Payoff gate two-qubit gates: 18,850.

**Important:** The A operator refers to the full preparation operator, including the payoff rotation. It should not be described as only the probability-distribution loader.

### Limitation

These are logical transpilation metrics.

They do not include:

- Hardware connectivity constraints.
- Physical routing overhead.
- Device calibration.
- Real hardware error rates.
- Actual execution times on quantum hardware.

---

## Experiment 9 — IQAE scaling experiment

### File

`experiments/run_iqae_scaling.py`

### Purpose

Compare custom IQAE and Qiskit IQAE across state-register sizes n = 3 through n = 8.

### Configuration

- Epsilon: 0.01.
- Alpha: 0.05.
- Shots: 2,000.
- Seed: 42.
- `c_approx = 0.1`.

### Results

|  n | Estimator | Absolute error | CI width | Rounds | Shots |   Runtime |
| -: | --------- | -------------: | -------: | -----: | ----: | --------: |
|  3 | Custom    |       0.000223 | 0.001051 |      3 | 6,000 |   6.389 s |
|  3 | Qiskit    |       0.001156 | 0.008630 |      3 | 6,000 |   0.618 s |
|  4 | Custom    |       0.000704 | 0.001911 |      2 | 4,000 |   7.312 s |
|  4 | Qiskit    |       0.000130 | 0.002405 |      3 | 6,000 |   6.028 s |
|  5 | Custom    |       0.000639 | 0.001908 |      2 | 4,000 |  26.795 s |
|  5 | Qiskit    |       0.001472 | 0.008629 |      3 | 6,000 |   8.304 s |
|  6 | Custom    |       0.000655 | 0.001909 |      2 | 4,000 |  35.721 s |
|  6 | Qiskit    |       0.000217 | 0.002406 |      3 | 6,000 |  23.727 s |
|  7 | Custom    |       0.000656 | 0.001909 |      2 | 4,000 |  85.405 s |
|  7 | Qiskit    |       0.000053 | 0.002405 |      3 | 6,000 |  71.914 s |
|  8 | Custom    |       0.000102 | 0.000769 |      3 | 6,000 | 837.267 s |
|  8 | Qiskit    |       0.000043 | 0.002405 |      3 | 6,000 | 208.690 s |

All 12 final confidence intervals contained their respective true amplitudes in this seeded experiment.

### Interpretation

The custom estimator produced narrower intervals in all six register sizes.

However, its absolute error was not consistently lower than Qiskit's.

The custom estimator also became considerably slower at larger register sizes.

For n = 8:

- Custom runtime: approximately 837 seconds.
- Qiskit runtime: approximately 209 seconds.

The custom estimator was approximately four times slower in this software simulation.

These runtimes measure the simulator and algorithm implementation, not physical quantum execution.

Also, each register size has a different discretized problem and therefore a different true amplitude.

The results should not be interpreted as a direct measurement of the quantum advantage of either algorithm.

---

## Experiment 10 — Independent probability-inversion validation

### File

`experiments/test_iqae_inversion.py`

### Purpose

Test the mathematical inversion of:

[
P_k=\sin^2((2k+1)\theta)
]

independently of the full IQAE experiment.

The experiment tests:

- Multiple Grover iteration values.
- Multiple theta values.
- Probability interval widths.
- Previous feasible interval widths.
- Multiple periodic inverse branches.

### Initial result

- Total tests: 4,608.
- Passed: 4,596.
- Failed: 12.
- Pass rate: 99.7396%.

All 12 failures occurred near:

[
\theta=\frac{\pi}{2}-10^{-8}
]

The issue was floating-point rounding when probabilities approached 1.0, particularly for zero-width test intervals.

### Resolution

A numerical tolerance of:

[
10^{-14}
]

was added to the probability intervals constructed by the independent test.

The estimator itself was not changed.

### Final result

- Total tests: 4,608.
- Passed: 4,608.
- Failed: 0.
- Pass rate: 100%.
- Maximum returned interval count: 26.

All tested probability intervals preserved the true theta, and returned intervals respected the previous feasible theta set.

**Qualification:** This validates the tested inversion cases with a numerical margin. It is not a formal proof of correctness or a confidence-coverage guarantee.

---

# 6. Aer Circuit Validation and the Major Windows Bottleneck

This was one of the most important debugging efforts in Member 2's implementation.

## 6.1 The problem

The initial Aer circuit validation repeatedly caused the Python process to terminate with:

`-1073741819`

This corresponds to Windows native access violation:

`0xC0000005`

It was not an ordinary Python exception.

The problem appeared when executing actual Grover circuits with one or more Grover iterations.

## 6.2 Debugging process

Several tests were performed:

1. The k = 0 circuit executed successfully.
2. The k = 1 circuit transpiled but crashed during Aer execution.
3. A minimal circuit containing MCX gates executed successfully.
4. Replacing probability saving with ordinary measurement did not fix the crash.
5. The original A operator executed successfully.
6. The inverse A operator caused the crash.
7. `LinFunction_dg` executed successfully by itself.
8. `state_preparation_dg` caused the crash.
9. One-level decomposition converted the problematic inverse preparation into `isometry_to_uncompute` and multiplexer instructions.
10. One-level decomposition still caused the crash.
11. Recursive decomposition eventually converted the problematic composite operations into elementary `u` and `cx` operations.

This isolated the issue to the handling of certain undecomposed composite inverse-preparation instructions in the Aer execution path.

## 6.3 Solution

A recursive decomposition procedure was introduced in the Aer experiment.

The procedure repeatedly applies:

```python
circuit = circuit.decompose()
```

until the circuit reaches a stable operation structure.

The problematic inverse state-preparation operations were decomposed into lower-level operations and eventually into elementary gates.

The resulting circuits executed successfully in Aer.

**Important:** This workaround was applied to the validation experiments. The original Grover and IQAE implementation was not modified to hide or bypass the issue.

---

# 7. Aer Validation Results

## 7.1 n = 3 validation

### File

`experiments/validate_aer_circuits.py`

### Output

`results/aer_validation/aer_circuit_validation.csv`

### Tested iterations

[
k\in{0,1,2,3,5}
]

### Results

|  k | Analytical probability | Aer probability |
| -: | ---------------------: | --------------: |
|  0 |         0.439930817116 |  0.439930817116 |
|  1 |         0.676739580060 |  0.676739580060 |
|  2 |         0.216793712630 |  0.216793712630 |
|  3 |         0.873322672226 |  0.873322672226 |
|  5 |         0.984938068410 |  0.984938068410 |

Maximum absolute difference:

[
7.8715\times10^{-14}
]

Result: PASSED.

## 7.2 n = 4 and n = 5 validation

### File

`experiments/validate_aer_scaling.py`

### Output

`results/aer_validation/aer_scaling_validation.csv`

### Tested iterations

[
k\in{0,1,2}
]

### Results

|  n |  k | Analytical probability | Aer probability | Absolute difference |
| -: | -: | ---------------------: | --------------: | ------------------: |
|  4 |  0 |         0.435776760606 |  0.435776760606 |        5.81 × 10⁻¹⁴ |
|  4 |  1 |         0.688431370258 |  0.688431370258 |        2.04 × 10⁻¹⁴ |
|  4 |  2 |         0.199795837154 |  0.199795837154 |        2.36 × 10⁻¹³ |
|  5 |  0 |         0.437698116543 |  0.437698116543 |        1.47 × 10⁻¹³ |
|  5 |  1 |         0.683036429597 |  0.683036429597 |        4.31 × 10⁻¹⁴ |
|  5 |  2 |         0.207596390971 |  0.207596390971 |        6.07 × 10⁻¹³ |

Maximum absolute difference:

[
6.0707\times10^{-13}
]

Result: ALL SIX CIRCUITS PASSED.

## 7.3 Combined Aer validation

| State qubits | Iterations tested | Result |
| -----------: | ----------------- | ------ |
|            3 | 0, 1, 2, 3, 5     | Passed |
|            4 | 0, 1, 2           | Passed |
|            5 | 0, 1, 2           | Passed |

These experiments independently validate the actual Grover circuit probabilities against the analytical expression.

The validation uses ideal Aer statevector simulation and saved objective-qubit probabilities. It is not a finite-shot sampling experiment.

It does not establish noisy-device performance or hardware feasibility.

---

# 8. Major Bottlenecks and How They Were Overcome

| Bottleneck                                  | Cause or observation                                                                  | Resolution                                                                                                     |
| ------------------------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Windows Aer crash                           | Native access violation during execution of actual circuits                           | Isolated problematic inverse state-preparation instructions and recursively decomposed circuits                |
| Aer failed despite successful transpilation | Some composite instructions remained in the circuit                                   | Continued decomposition until elementary operations were reached                                               |
| One-level decomposition was insufficient    | Multiplexer and isometry-related instructions remained                                | Used recursive decomposition rather than a single decomposition call                                           |
| Large circuit resource growth               | State preparation and payoff encoding become increasingly expensive                   | Measured transpiled depth and gate counts for n = 3–8                                                          |
| Adaptive IQAE interval failures             | Some confidence updates excluded the true theta, leading to empty intersections later | Added detailed failure diagnostics; retained explicit failure reporting rather than silently forcing estimates |
| Probability inversion near 0 or 1           | Floating-point precision near the boundaries                                          | Added a numerical margin to independent test intervals, without changing estimator behavior                    |
| Increasing simulation runtime               | Circuit sizes grow rapidly with register size                                         | Used bounded scaling experiments and separate ideal validation                                                 |
| Low C: disk space                           | Python environment and temporary-file usage                                           | Kept project on D:, cleaned pip cache, and redirected temporary/cache handling                                 |

---

# 9. Complete File and Output Inventory

The following is the Member 2 implementation and experiment inventory.

## Source implementation

| File                                          | Responsibility                         |
| --------------------------------------------- | -------------------------------------- |
| `person2_quantum_engine/state_prep_loader.py` | Member A state-preparation integration |
| `person2_quantum_engine/payoff_oracle.py`     | Payoff encoding and diagnostics        |
| `person2_quantum_engine/grover_operator.py`   | Grover operator and amplified circuit  |
| `person2_quantum_engine/iqae_sampling.py`     | Ideal probability sampling             |
| `person2_quantum_engine/iqae.py`              | Custom adaptive IQAE                   |

## Test files

| File                                  | Responsibility                   |
| ------------------------------------- | -------------------------------- |
| `tests/test_person2_payoff_oracle.py` | Payoff oracle tests              |
| `tests/test_person2_grover.py`        | Grover correctness tests         |
| `tests/test_person2_iqae_sampling.py` | Sampling tests                   |
| `tests/test_person2_iqae.py`          | Custom IQAE tests                |
| `tests/test_person2_state_prep.py`    | Existing state-preparation tests |
| `tests/test_person_a_pipeline.py`     | Member A integration tests       |

## Experiment scripts

| File                                          | Responsibility                             |
| --------------------------------------------- | ------------------------------------------ |
| `experiments/run_iqae_coverage.py`            | Repeated-trial IQAE coverage               |
| `experiments/diagnose_iqae_failures.py`       | Detailed analysis of failed trials         |
| `experiments/analyze_iqae_coverage.py`        | Coverage and first-exclusion analysis      |
| `experiments/analyze_iqae_adaptive_rounds.py` | Round-wise adaptive interval audit         |
| `experiments/run_iqae_initial_shots.py`       | Initial-shot sensitivity                   |
| `experiments/analyze_iqae_round1.py`          | First-round confidence-interval diagnostic |
| `experiments/run_iqae_benchmark.py`           | Custom versus Qiskit IQAE                  |
| `experiments/run_circuit_resources.py`        | Circuit resource measurements              |
| `experiments/run_iqae_scaling.py`             | IQAE scaling comparison                    |
| `experiments/test_iqae_inversion.py`          | Independent inversion tests                |
| `experiments/validate_aer_circuits.py`        | n = 3 Aer validation                       |
| `experiments/validate_aer_scaling.py`         | n = 4 and n = 5 Aer validation             |

## Results directories

| Directory                    | Contents                                       |
| ---------------------------- | ---------------------------------------------- |
| `results/raw/`               | Trial-level results and detailed round records |
| `results/metrics/`           | Coverage diagnostics and summary metrics       |
| `results/iqae_benchmark/`    | Custom and Qiskit benchmark outputs            |
| `results/circuit_resources/` | Transpiled resource metrics and metadata       |
| `results/aer_validation/`    | Aer circuit validation CSVs                    |

---

# 10. Resource Accounting Conventions

The project records several different quantities. They should not be treated as interchangeable.

## Shots

The number of measurement samples used in an estimation round.

## Grover operator applications

For a round with (N_i) shots and (k_i) Grover iterations:

[
N_i k_i
]

## Expanded oracle invocations

Under the custom estimator's accounting convention:

[
N_i(2k_i+1)
]

This counts the initial preparation and the preparation-related operations associated with each Grover iteration.

The reported 154,000 oracle queries in the n = 3 single-run example follow this convention:

[
2000(1)+2000(31)+2000(45)=154000
]

This accounting should be described as an implementation-level query convention, not automatically equated with Qiskit's API query count or a hardware gate count.

## Circuit gates and depth

These are obtained after recursive decomposition and transpilation.

They measure logical circuit complexity, not the number of IQAE sampling shots.

---

# 11. Limitations and Open Issues

The following limitations should remain explicit in the final project report.

1. **No quantum advantage claim:** The current experiments use classical statevector simulation and ideal binomial sampling. They do not establish a practical quantum speedup.

2. **Ideal sampling:** The custom sampling backend uses statevector probabilities and NumPy binomial sampling. It is not a noisy quantum measurement backend.

3. **Aer validation scope:** Actual circuits were validated for n = 3, 4, and 5 with the specified Grover iteration counts. This is not a complete validation of every register size or every iteration count.

4. **Adaptive confidence procedure:** Empirical coverage is encouraging, but formal confidence coverage under adaptive interval selection has not been proven.

5. **Failed IQAE trials:** Empty feasible intervals remain a documented failure mode. They should be reported rather than silently repaired.

6. **Approximation error:** The payoff oracle has approximation error that must be included in the overall error budget.

7. **Resource estimates:** Logical transpilation metrics do not include physical hardware connectivity, routing, noise, or calibration.

8. **Runtime comparison:** Software simulation runtimes should not be presented as hardware execution times.

9. **Scaling:** The custom IQAE simulation becomes expensive at larger register sizes, particularly at n = 8.

10. **Pricing integration:** The final project must combine Member 2's amplitude estimate with the distribution, market-price, Monte Carlo, Black–Scholes, and error-analysis outputs from the other members.

---

# 12. Handoff to Member 3

## 12.1 What Member 2 is handing over

Member 3 should receive the following:

**Quantum estimation implementation**

- Payoff oracle.
- Grover operator.
- Custom IQAE.
- Ideal sampling implementation.
- Qiskit IQAE benchmark.

**Validation evidence**

- Unit-test results.
- Repeated-trial coverage outputs.
- Failed-trial diagnostics.
- Initial-shot sensitivity results.
- Inversion validation.
- Aer circuit validation for n = 3, 4, 5.
- Circuit-resource metrics for n = 3–8.
- IQAE scaling comparison.

**Important implementation parameters**

- `c_approx = 0.1`
- `epsilon = 0.01`
- `alpha = 0.05`
- Standard shots = 2,000
- Initial IQAE seed = 42 in the single-run experiment.
- Main coverage experiment = 1,000 trials.
- Initial-shot sensitivity experiment = 200 trials per configuration.

Member 3 should use the actual saved CSVs and metadata when preparing combined results instead of manually retyping measurements.

## 12.2 Member 3's likely responsibilities

Member 3 owns the error analysis, noise experiments, Monte Carlo comparison, and resource/crossover evaluation.

The following tasks should be completed.

### A. Error ladder

Separate the total pricing error into meaningful components:

1. Market-data uncertainty.
2. Risk-neutral distribution approximation.
3. Price-grid discretization error.
4. Payoff-oracle approximation error.
5. IQAE estimation error.
6. Noise-induced estimation error, when simulated.

Do not combine all errors into one number without explaining their sources.

### B. Monte Carlo comparison

Compare the quantum-engine estimate against a classical Monte Carlo estimate.

Use the same:

- Market inputs.
- Strike.
- Maturity.
- Risk-free rate.
- Dividend yield.
- Volatility assumptions.
- Payoff definition.

Report confidence intervals and computational budgets clearly.

### C. Noise experiments

Investigate how amplitude estimation behaves under realistic noise assumptions.

Potential experiments include:

- Depolarizing noise.
- Readout error.
- Gate noise.
- Different noise strengths.
- Changes in estimation error and convergence.

Member 2's Aer validation currently establishes ideal circuit correctness. Member 3's noise work should build on that without confusing ideal statevector validation with noisy execution.

### D. Resource and crossover analysis

Combine:

- Circuit depth.
- Total gates.
- Two-qubit gates.
- Qubit requirements.
- IQAE shots.
- Grover iterations.
- Classical Monte Carlo sample counts.
- Runtime and computational costs.

The objective is to investigate whether any practical crossover exists under the tested assumptions.

Do not assume a quantum advantage before the results demonstrate one.

### E. Pricing comparison

Integrate:

- Market option price.
- Black–Scholes price.
- Classical Monte Carlo price.
- Discretized expected payoff.
- Quantum-engine estimated payoff.

Use the same financial inputs and distinguish the actual strike from the snapped grid strike.

For the previously used primary configuration:

- As-of date: 2026-11-06.
- Expiry: 2026-12-08.
- NIFTY spot: 25,030.35.
- Dividend yield: 0.0141.
- Risk-free rate: 0.05854071082141279.
- 90-day volatility: 0.12963390243844902.
- Time to maturity: 32/365.
- Forward price: 25,128.062775786286.
- Primary strike: 25,150.

The actual strike should be retained for market and Black–Scholes comparisons. The snapped grid strike should be used only when the comparison specifically concerns the discretized quantum grid.

## 12.3 Integration cautions

Member 3 should:

- Avoid modifying Member A's state-preparation implementation without coordination.
- Avoid changing Member 2's IQAE implementation without recording the change and rerunning validation.
- Keep raw experiment outputs separate from summary tables.
- Use identical financial inputs across comparisons.
- Report failed IQAE trials.
- Distinguish ideal simulation from noisy simulation.
- Distinguish oracle queries from Grover applications and transpiled gates.
- Avoid claiming quantum advantage based only on simulation results.

## 12.4 Suggested handoff package

The following should be shared with Member 3:

1. The complete `person2_quantum_engine/` directory.
2. Relevant `tests/` files.
3. All Member 2 scripts under `experiments/`.
4. The `results/raw/` directory.
5. The `results/metrics/` directory.
6. The `results/iqae_benchmark/` directory.
7. The `results/circuit_resources/` directory.
8. The `results/aer_validation/` directory.
9. This report.

Member 3 should preserve the raw CSV outputs so that the final combined analysis remains reproducible.

---

# 13. Suggested Final Project Claims

The following claims are supported by the current experiments:

- A custom interval-based IQAE implementation was developed.
- The payoff oracle and Grover operator passed their respective unit tests.
- The Grover amplification probabilities matched the analytical expression in the tested cases.
- The custom estimator was evaluated through 1,000 repeated trials.
- Its failure cases were diagnosed and documented.
- It was benchmarked against Qiskit's built-in IQAE.
- Circuit-resource growth was measured for n = 3–8.
- Independent probability-inversion tests passed 4,608/4,608 cases with numerical tolerance in the test intervals.
- Ideal Aer statevector probabilities matched analytical probabilities for tested n = 3, 4, and 5 circuits.
- Recursive decomposition resolved the Windows Aer execution crash encountered with composite inverse-preparation instructions.

The following claims are **not** established:

- Guaranteed 95% coverage for the custom adaptive IQAE.
- Quantum advantage over classical Monte Carlo.
- Practical speedup on quantum hardware.
- Robustness under hardware noise.
- Hardware feasibility at the measured circuit depths.

---

# 14. Final Status

Member 2 has completed the principal quantum estimation implementation and a substantial set of correctness, statistical, benchmarking, and resource experiments.

The most significant technical achievements are:

1. Implementing a custom adaptive IQAE estimator.
2. Diagnosing and documenting the estimator's interval-exclusion failures.
3. Building independent tests for periodic probability inversion.
4. Resolving the Windows Aer crash through recursive circuit decomposition.
5. Validating actual Grover circuit probabilities against analytical predictions for n = 3, 4, and 5.
6. Measuring circuit-resource growth through n = 8.
7. Comparing custom IQAE against Qiskit's built-in implementation.

The next stage is integration with Member 3's Monte Carlo, noise, error-ladder, and resource-crossover analysis.

**Overall conclusion:** The quantum estimation engine has a working implementation and encouraging ideal-simulation validation. Its statistical limitations, simulation costs, and hardware constraints remain part of the research findings rather than issues to conceal.
