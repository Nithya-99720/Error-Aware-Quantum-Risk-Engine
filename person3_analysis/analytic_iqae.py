"""Level-1 'analytic simulator' from the project plan (Section 6).

P(good after k Grover iterations) = sin^2((2k+1) theta), with exact binomial
shot noise.  Optionally a noisy P_k can be supplied (from the Aer
density-matrix study) so IQAE is run against a noisy device model.

``run_iqae_fast`` is the SAME algorithm as Person B's ``run_iqae``:
Clopper-Pearson intervals, alpha_t = alpha/(t(t+1)), union-of-branches theta
set, identical iteration-selection rule, identical RNG stream
(default_rng(seed + round - 1).binomial). The only difference is that the
inversion visits only the monotone segments that can intersect the current
theta set, instead of all 2k+1 segments. That makes k ~ 1e5 affordable.
tests/test_person3_analytic_iqae.py proves bit-level agreement with Person B.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import numpy as np

import person2_quantum_engine.iqae as b_iqae
from person2_quantum_engine.iqae import (
    IQAEError,
    IQAERoundResult,
    IQAEResult,
    _amplitude_interval,
    _clopper_pearson_interval,
    _merge_intervals,
    _select_iterations,
)
from person2_quantum_engine.iqae_sampling import SamplingResult

HALF_PI = math.pi / 2.0


@dataclass(frozen=True)
class AnalyticProblem:
    """Duck-typed stand-in for GroverOperatorResult (only raw_probability is used)."""

    raw_probability: float
    pk_override: Callable[[int], float] | None = None  # noisy P_k(k), else ideal

    @property
    def theta(self) -> float:
        return math.asin(math.sqrt(self.raw_probability))

    def pk(self, k: int) -> float:
        if self.pk_override is not None:
            return float(min(1.0, max(0.0, self.pk_override(k))))
        return math.sin((2 * k + 1) * self.theta) ** 2


def analytic_sample(problem: AnalyticProblem, *, iterations=0, shots=1000, seed=42) -> SamplingResult:
    """Drop-in replacement for person2 sample_good_probability()."""
    rng = np.random.default_rng(seed)
    good = int(rng.binomial(shots, problem.pk(iterations)))
    return SamplingResult(iterations, shots, good, shots - good, good / shots)


@contextmanager
def analytic_backend():
    """Temporarily route Person B's run_iqae to the analytic sampler.

    Used only to prove equivalence; it restores the original function on exit.
    """
    original = b_iqae.sample_good_probability
    b_iqae.sample_good_probability = analytic_sample
    try:
        yield
    finally:
        b_iqae.sample_good_probability = original


def _invert_fast(probability_ci, iterations, current_intervals):
    """Same result as b_iqae._invert_amplified_probability, restricted to
    segments that can intersect the current theta set."""
    p_lower, p_upper = probability_ci
    m = 2 * iterations + 1
    angle_lower = math.asin(math.sqrt(p_lower))
    angle_upper = math.asin(math.sqrt(p_upper))
    hull_lo = min(i[0] for i in current_intervals)
    hull_hi = max(i[1] for i in current_intervals)
    s_lo = max(0, int(math.floor(m * hull_lo / HALF_PI)) - 2)
    s_hi = min(m - 1, int(math.ceil(m * hull_hi / HALF_PI)) + 2)
    updated = []
    for segment in range(s_lo, s_hi + 1):
        start = segment * HALF_PI
        if segment % 2 == 0:
            x_lo, x_hi = start + angle_lower, start + angle_upper
        else:
            x_lo, x_hi = start + HALF_PI - angle_upper, start + HALF_PI - angle_lower
        t_lo, t_hi = x_lo / m, x_hi / m
        for old_lo, old_hi in current_intervals:
            lo, hi = max(t_lo, old_lo), min(t_hi, old_hi)
            if lo <= hi:
                updated.append((max(0.0, lo), min(HALF_PI, hi)))
            elif lo - hi <= 1e-12:
                mid = min(HALF_PI, max(0.0, (lo + hi) / 2.0))
                updated.append((mid, mid))
    return _merge_intervals(updated)


def run_iqae_fast(
    problem: AnalyticProblem,
    *,
    epsilon: float = 0.01,
    alpha: float = 0.05,
    shots: int = 2000,
    initial_shots: int | None = None,
    max_rounds: int = 20,
    max_grover_iterations: int = 1000,
    seed: int | None = 42,
    stall_guard: bool = False,
) -> IQAEResult:
    """Person B's adaptive IQAE against the analytic sampler (fast inversion).

    stall_guard=False reproduces Person B exactly.  stall_guard=True is an
    OPT-IN remedy for a stall found by Person C: when two theta branches survive,
    B's rule keeps choosing the same k (the hull never changes), so the branches
    are never separated.  The guard shrinks k by 20% per consecutive repeat, so a
    different multiplier separates the branches.  Validity is unaffected: every
    round still uses an exact Clopper-Pearson interval with the same alpha_t, and
    k depends only on earlier rounds, so the union bound over rounds still holds.
    """
    theta_intervals = [(0.0, HALF_PI)]
    rounds = []
    tot_shots = tot_q = tot_g = 0
    converged = False
    repeats = 0
    for t in range(1, max_rounds + 1):
        k = _select_iterations(theta_intervals, max_grover_iterations)
        if stall_guard and rounds:
            if k == rounds[-1].iterations and k > 0:
                repeats += 1
                k = max(0, int(round(k * max(0.0, 1.0 - 0.2 * repeats))))
            else:
                repeats = 0
        round_shots = initial_shots if (t == 1 and initial_shots is not None) else shots
        round_alpha = alpha / (t * (t + 1))
        round_seed = None if seed is None else seed + t - 1
        s = analytic_sample(problem, iterations=k, shots=round_shots, seed=round_seed)
        p_ci = _clopper_pearson_interval(s.good_counts, round_shots, round_alpha)
        updated = _invert_fast(p_ci, k, theta_intervals)
        if not updated:
            raise IQAEError(
                f"Empty feasible set at round {t}",
                rounds=rounds,
                failure_details={"failed_round": t, "iterations": k, "seed": round_seed,
                                 "good_counts": s.good_counts, "probability_ci": p_ci},
            )
        theta_intervals = updated
        amp_ci = _amplitude_interval(theta_intervals)
        q = round_shots * (2 * k + 1)
        tot_shots += round_shots
        tot_q += q
        tot_g += round_shots * k
        rounds.append(IQAERoundResult(t, k, round_shots, s.good_counts, s.bad_counts,
                                      s.estimated_probability, p_ci, tuple(theta_intervals),
                                      amp_ci, round_alpha, q))
        if amp_ci[1] - amp_ci[0] <= 2.0 * epsilon:
            converged = True
            break
    final = rounds[-1].amplitude_ci
    return IQAEResult((final[0] + final[1]) / 2.0, final, 1.0 - alpha, epsilon, converged,
                      len(rounds), tot_shots, tot_q, tot_g, tuple(rounds))
