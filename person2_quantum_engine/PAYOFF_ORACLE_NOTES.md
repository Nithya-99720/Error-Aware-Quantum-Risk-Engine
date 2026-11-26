# Member 2 — Payoff Oracle (Step 2)

## Purpose

For a European call option on the grid value `S_i` with grid strike `K_grid`,
encode the scaled payoff

`g_i = max(S_i - K_grid, 0) / B`,

where `B = max_i max(S_i - K_grid, 0)`.  This guarantees `g_i` is in `[0, 1]`.

The final qubit is the objective qubit.  The payoff gate implements

`|i>|0> -> sqrt(1-g_i)|i>|0> + sqrt(g_i)|i>|1>`.

The complete amplitude-estimation operator input circuit is

`A = payoff_rotation * state_preparation`.

Consequently, the probability of objective-qubit value 1 is

`a = sum_i p_i * g_i = E[g(S_T)]`.

The expected grid payoff is `B*a`; the discounted call value is
`exp(-r*T)*B*a`.

## Implementation

`payoff_oracle.py` uses `LinearAmplitudeFunctionGate` from Qiskit 2.5.1.
The call payoff is represented by two linear segments:

- below the strike: slope `0`, offset `0`;
- above the strike: slope `1`, offset `-K_grid`.

The domain is the supplied uniform price grid, the image is `[0, B]`, and
the breakpoint is `K_grid`.  `c_approx` is passed to Qiskit's
`rescaling_factor` argument.  It is an approximation control, not a financial
parameter.  Its impact must be measured empirically; do not assume that larger
values always reduce error.

The module evaluates the gate on each computational-basis index and compares
its objective probabilities with the exact scaled payoff.  It also prepares
the full `A` circuit and independently checks that its objective probability
matches the probability-weighted basis-state result.

## Important strike convention

Use `K_grid` from Member 1's grid, not the unsnapped market strike, for the
quantum payoff.  Keep the original market strike for the separate market and
Black–Scholes comparisons.  This prevents a strike-snapping difference from
being incorrectly attributed to the payoff oracle.

## Qiskit compatibility note

In Qiskit 2.5, `LinearAmplitudeFunction` is deprecated since 2.2 and is
scheduled for removal in Qiskit 3.0.  This implementation therefore uses its
recommended replacement, `LinearAmplitudeFunctionGate`, with the same
piecewise-linear parameters and `post_processing` capability.
