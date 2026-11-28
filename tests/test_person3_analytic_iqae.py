"""Person C: the fast analytic IQAE must reproduce Person B's run_iqae exactly."""
import math
import pytest

from person2_quantum_engine.iqae import IQAEError, run_iqae
from person3_analysis.analytic_iqae import (
    AnalyticProblem, analytic_backend, run_iqae_fast,
)

CASES = [(0.3, 0.01, 2000), (0.4399308, 0.01, 2000), (0.7, 0.005, 500), (0.05, 0.002, 300)]


@pytest.mark.parametrize("a,eps,shots", CASES)
def test_fast_matches_person_b_for_many_seeds(a, eps, shots):
    prob = AnalyticProblem(a)
    compared = 0
    for seed in range(100, 130):
        kw = dict(epsilon=eps, alpha=0.05, shots=shots, max_rounds=12,
                  max_grover_iterations=1000, seed=seed)
        with analytic_backend():
            try:
                ref = run_iqae(prob, **kw)
            except IQAEError as e:
                with pytest.raises(IQAEError):
                    run_iqae_fast(prob, **kw)
                compared += 1
                continue
        fast = run_iqae_fast(prob, **kw)
        assert fast.rounds_completed == ref.rounds_completed
        assert fast.total_oracle_queries == ref.total_oracle_queries
        assert [r.iterations for r in fast.rounds] == [r.iterations for r in ref.rounds]
        assert fast.confidence_interval == pytest.approx(ref.confidence_interval, abs=1e-13)
        assert fast.estimated_amplitude == pytest.approx(ref.estimated_amplitude, abs=1e-13)
        compared += 1
    assert compared == 30


def test_recovers_known_amplitude_inside_ci():
    """Plan test #6: own IQAE recovers a = 0.3 inside its confidence interval."""
    hits = 0
    for seed in range(200):
        try:
            r = run_iqae_fast(AnalyticProblem(0.3), epsilon=0.002, shots=200, seed=seed,
                              max_grover_iterations=10_000, max_rounds=30)
        except IQAEError:
            continue
        hits += r.confidence_interval[0] <= 0.3 <= r.confidence_interval[1]
    assert hits >= 0.93 * 200  # nominal 95% incl. failures


def test_pk_is_sin_squared():
    p = AnalyticProblem(0.3)
    th = math.asin(math.sqrt(0.3))
    assert p.pk(0) == pytest.approx(0.3)
    assert p.pk(7) == pytest.approx(math.sin(15 * th) ** 2)
