
"""Custom adaptive Iterative Quantum Amplitude Estimation (IQAE).

The implementation maintains a union of possible theta intervals and
updates it using exact binomial confidence intervals.

Amplitude:
    a = sin(theta)^2

Amplified probability:
    P_k = sin((2k + 1) * theta)^2

The implementation uses our own Grover operator and sampling backend.
It does not call Qiskit's built-in IQAE.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from scipy.stats import beta

from person2_quantum_engine.grover_operator import (
    GroverOperatorResult,
)
from person2_quantum_engine.iqae_sampling import (
    sample_good_probability,
)


class IQAEError(RuntimeError):
    """IQAE failure with optional partial execution diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        rounds=None,
        failure_details=None,
    ):
        super().__init__(message)
        self.rounds = list(rounds or [])
        self.failure_details = failure_details or {}


@dataclass(frozen=True)
class IQAERoundResult:
    """Results from one adaptive IQAE round."""

    round_number: int
    iterations: int
    shots: int
    good_counts: int
    bad_counts: int
    observed_probability: float
    probability_ci: tuple[float, float]
    theta_intervals: tuple[tuple[float, float], ...]
    amplitude_ci: tuple[float, float]
    confidence_spent: float
    oracle_queries: int


@dataclass(frozen=True)
class IQAEResult:
    """Final IQAE estimate and experiment diagnostics."""

    estimated_amplitude: float
    confidence_interval: tuple[float, float]
    confidence_level: float
    epsilon: float
    converged: bool
    rounds_completed: int
    total_shots: int
    total_oracle_queries: int
    total_grover_iterations: int
    rounds: tuple[IQAERoundResult, ...]


def _clopper_pearson_interval(
    successes: int,
    shots: int,
    alpha: float,
) -> tuple[float, float]:
    """Return a two-sided exact binomial confidence interval."""

    tail = alpha / 2.0

    if successes == 0:
        lower = 0.0
    else:
        lower = float(
            beta.ppf(
                tail,
                successes,
                shots - successes + 1,
            )
        )

    if successes == shots:
        upper = 1.0
    else:
        upper = float(
            beta.ppf(
                1.0 - tail,
                successes + 1,
                shots - successes,
            )
        )

    return lower, upper


def _merge_intervals(
    intervals: list[tuple[float, float]],
    tolerance: float = 1e-12,
) -> list[tuple[float, float]]:
    """Merge overlapping or numerically adjacent intervals."""

    if not intervals:
        return []

    intervals.sort(key=lambda item: item[0])

    merged = [intervals[0]]

    for lower, upper in intervals[1:]:
        previous_lower, previous_upper = merged[-1]

        if lower <= previous_upper + tolerance:
            merged[-1] = (
                previous_lower,
                max(previous_upper, upper),
            )
        else:
            merged.append((lower, upper))

    return merged


def _invert_amplified_probability(
    probability_ci: tuple[float, float],
    iterations: int,
    current_intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Invert sin^2((2k+1)*theta), retaining all possible branches."""

    p_lower, p_upper = probability_ci
    multiplier = 2 * iterations + 1

    # Convert probability bounds into angle bounds.
    angle_lower = math.asin(math.sqrt(p_lower))
    angle_upper = math.asin(math.sqrt(p_upper))

    updated = []

    # sin^2(x) is monotonic on each interval
    # [r*pi/2, (r+1)*pi/2].
    #
    # Since theta is in [0, pi/2], multiplier*theta is in
    # [0, multiplier*pi/2], giving exactly 'multiplier' segments.
    for segment in range(multiplier):
        segment_start = segment * math.pi / 2.0

        if segment % 2 == 0:
            # Increasing branch.
            x_lower = segment_start + angle_lower
            x_upper = segment_start + angle_upper
        else:
            # Decreasing branch.
            x_lower = (
                segment_start + math.pi / 2.0 - angle_upper
            )
            x_upper = (
                segment_start + math.pi / 2.0 - angle_lower
            )

        theta_lower = x_lower / multiplier
        theta_upper = x_upper / multiplier

        for old_lower, old_upper in current_intervals:
            intersection_lower = max(
                theta_lower,
                old_lower,
            )
            intersection_upper = min(
                theta_upper,
                old_upper,
            )

            if intersection_lower <= intersection_upper:
                updated.append(
                    (
                        max(0.0, intersection_lower),
                        min(math.pi / 2.0, intersection_upper),
                    )
                )

            elif intersection_lower - intersection_upper <= 1e-12:
                # Collapse a tiny floating-point gap to a single point.
                midpoint = (
                    intersection_lower + intersection_upper
                ) / 2.0

                midpoint = min(
                    math.pi / 2.0,
                    max(0.0, midpoint),
                )

                updated.append((midpoint, midpoint))

    return _merge_intervals(updated)


def _amplitude_interval(
    theta_intervals: list[tuple[float, float]],
) -> tuple[float, float]:
    """Convert the theta confidence set into an amplitude interval."""

    if not theta_intervals:
        raise IQAEError(
            "No feasible theta intervals remain after updating."
        )

    # theta is restricted to [0, pi/2], where sin^2(theta)
    # is monotonically increasing.
    theta_lower = min(item[0] for item in theta_intervals)
    theta_upper = max(item[1] for item in theta_intervals)

    return (
        math.sin(theta_lower) ** 2,
        math.sin(theta_upper) ** 2,
    )


def _select_iterations(
    theta_intervals: list[tuple[float, float]],
    max_grover_iterations: int,
) -> int:
    """Choose an adaptive Grover iteration count.

    The largest odd multiplier is selected such that its product
    with the current theta-interval hull width does not exceed pi/2.
    """

    if not theta_intervals:
        raise IQAEError(
            "Cannot select Grover iterations without theta intervals."
        )

    theta_lower = min(item[0] for item in theta_intervals)
    theta_upper = max(item[1] for item in theta_intervals)

    width = theta_upper - theta_lower

    if width <= 1e-14:
        return max_grover_iterations

    allowed_multiplier = int(
        math.floor((math.pi / 2.0) / width)
    )

    maximum_multiplier = 2 * max_grover_iterations + 1

    multiplier = min(
        allowed_multiplier,
        maximum_multiplier,
    )

    # The Grover multiplier must be odd.
    if multiplier % 2 == 0:
        multiplier -= 1

    # A multiplier of 1 corresponds to zero Grover iterations.
    multiplier = max(1, multiplier)

    return (multiplier - 1) // 2


def run_iqae(
    grover_result: GroverOperatorResult,
    *,
    epsilon: float = 0.01,
    alpha: float = 0.05,
    shots: int = 2000,
    initial_shots: int | None = None,
    max_rounds: int = 20,
    max_grover_iterations: int = 1000,
    seed: int | None = 42,
) -> IQAEResult:
    """Run custom adaptive IQAE.

    Parameters
    ----------
    grover_result:
        Grover operator and initial state circuit.

    epsilon:
        Desired maximum absolute error. The algorithm stops when
        the amplitude confidence interval width is <= 2*epsilon.

    alpha:
        Overall failure probability. Confidence budgets are allocated
        across rounds using alpha_t = alpha/(t*(t+1)).

    shots:
        Number of measurements in each round, except when overridden
        by initial_shots in the first round.

    initial_shots:
        Optional measurement count for the first round only.
        If None, the first round also uses shots.

    max_rounds:
        Maximum number of adaptive rounds.

    max_grover_iterations:
        Maximum permitted Grover iteration count.

    seed:
        Base random seed. Each round uses seed + round_index - 1.
    """

    # ---------------------------------------------------------
    # Input validation
    # ---------------------------------------------------------

    if not math.isfinite(epsilon) or not (0.0 < epsilon < 0.5):
        raise IQAEError(
            "epsilon must be finite and between 0 and 0.5."
        )

    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise IQAEError(
            "alpha must be finite and between 0 and 1."
        )

    if (
        isinstance(shots, bool)
        or not isinstance(shots, int)
        or shots <= 0
    ):
        raise IQAEError(
            "shots must be a positive integer."
        )

    if initial_shots is not None and (
        isinstance(initial_shots, bool)
        or not isinstance(initial_shots, int)
        or initial_shots <= 0
    ):
        raise IQAEError(
            "initial_shots must be a positive integer or None."
        )

    if (
        isinstance(max_rounds, bool)
        or not isinstance(max_rounds, int)
        or max_rounds <= 0
    ):
        raise IQAEError(
            "max_rounds must be a positive integer."
        )

    if (
        isinstance(max_grover_iterations, bool)
        or not isinstance(max_grover_iterations, int)
        or max_grover_iterations < 0
    ):
        raise IQAEError(
            "max_grover_iterations must be a nonnegative integer."
        )

    if seed is not None and (
        isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise IQAEError(
            "seed must be an integer or None."
        )

    # ---------------------------------------------------------
    # Initial state
    # ---------------------------------------------------------

    # Initially, every amplitude in [0, 1] is possible.
    theta_intervals = [
        (0.0, math.pi / 2.0)
    ]

    round_results = []

    total_shots = 0
    total_oracle_queries = 0
    total_grover_iterations = 0

    converged = False

    # ---------------------------------------------------------
    # Adaptive IQAE rounds
    # ---------------------------------------------------------

    for round_index in range(1, max_rounds + 1):

        # Use the custom adaptive iteration-selection strategy.
        iterations = _select_iterations(
            theta_intervals,
            max_grover_iterations,
        )

        # The first round may use a different shot count.
        # All subsequent rounds use the regular shots parameter.
        round_shots = (
            initial_shots
            if round_index == 1 and initial_shots is not None
            else shots
        )

        # Summable confidence allocation:
        #
        # alpha_t = alpha / (t * (t+1))
        #
        # The sum over all rounds is alpha.
        round_alpha = alpha / (
            round_index * (round_index + 1)
        )

        round_seed = (
            None
            if seed is None
            else seed + round_index - 1
        )

        # -----------------------------------------------------
        # Sampling
        # -----------------------------------------------------

        sampling = sample_good_probability(
            grover_result,
            iterations=iterations,
            shots=round_shots,
            seed=round_seed,
        )

        # -----------------------------------------------------
        # Exact binomial confidence interval
        # -----------------------------------------------------

        probability_ci = _clopper_pearson_interval(
            sampling.good_counts,
            round_shots,
            round_alpha,
        )

        # -----------------------------------------------------
        # Invert the amplified probability
        # -----------------------------------------------------

        updated_intervals = _invert_amplified_probability(
            probability_ci,
            iterations,
            theta_intervals,
        )

        # -----------------------------------------------------
        # Preserve diagnostics if the feasible set is empty
        # -----------------------------------------------------

        if not updated_intervals:

            failure_details = {
                "failed_round": round_index,
                "iterations": iterations,
                "shots": round_shots,
                "good_counts": sampling.good_counts,
                "bad_counts": sampling.bad_counts,
                "observed_probability": (
                    sampling.estimated_probability
                ),
                "probability_ci": probability_ci,
                "round_confidence_spent": round_alpha,
                "previous_theta_intervals": [
                    list(interval)
                    for interval in theta_intervals
                ],
                "seed": round_seed,
                "reason": (
                    "Empty feasible-set intersection"
                ),
            }

            error_message = (
                f"Empty feasible set at round {round_index}. "
                f"Grover iterations: {iterations}. "
                f"Shots: {round_shots}. "
                f"Observed probability: "
                f"{sampling.estimated_probability:.8f}. "
                f"Probability CI: {probability_ci}. "
                f"Previous theta intervals: {theta_intervals}"
            )

            raise IQAEError(
                error_message,
                rounds=round_results,
                failure_details=failure_details,
            )

        # -----------------------------------------------------
        # Update the feasible theta set
        # -----------------------------------------------------

        theta_intervals = updated_intervals

        amplitude_ci = _amplitude_interval(
            theta_intervals
        )

        # -----------------------------------------------------
        # Resource accounting
        # -----------------------------------------------------

        # Accounting convention:
        #
        # One shot at k Grover iterations is counted as:
        #   1 initial A + k(A-dagger) + k(A)
        #
        # Therefore, oracle invocations per shot = 2k + 1.
        #
        # This is an oracle-invocation convention, not a count
        # of individual quantum gates.

        oracle_queries_this_shot = (
            2 * iterations + 1
        )

        round_oracle_queries = (
            round_shots * oracle_queries_this_shot
        )

        round_grover_iterations = (
            round_shots * iterations
        )

        total_shots += round_shots
        total_oracle_queries += round_oracle_queries
        total_grover_iterations += round_grover_iterations

        # -----------------------------------------------------
        # Store round result
        # -----------------------------------------------------

        round_result = IQAERoundResult(
            round_number=round_index,
            iterations=iterations,
            shots=round_shots,
            good_counts=sampling.good_counts,
            bad_counts=sampling.bad_counts,
            observed_probability=sampling.estimated_probability,
            probability_ci=probability_ci,
            theta_intervals=tuple(theta_intervals),
            amplitude_ci=amplitude_ci,
            confidence_spent=round_alpha,
            oracle_queries=round_oracle_queries,
        )

        round_results.append(round_result)

        # -----------------------------------------------------
        # Stopping condition
        # -----------------------------------------------------

        amplitude_ci_width = (
            amplitude_ci[1] - amplitude_ci[0]
        )

        if amplitude_ci_width <= 2.0 * epsilon:
            converged = True
            break

    # ---------------------------------------------------------
    # Final result
    # ---------------------------------------------------------

    if not round_results:
        raise IQAEError(
            "IQAE finished without completing any rounds.",
            rounds=round_results,
        )

    final_ci = round_results[-1].amplitude_ci

    estimated_amplitude = (
        final_ci[0] + final_ci[1]
    ) / 2.0

    return IQAEResult(
        estimated_amplitude=estimated_amplitude,
        confidence_interval=final_ci,
        confidence_level=1.0 - alpha,
        epsilon=epsilon,
        converged=converged,
        rounds_completed=len(round_results),
        total_shots=total_shots,
        total_oracle_queries=total_oracle_queries,
        total_grover_iterations=total_grover_iterations,
        rounds=tuple(round_results),
    )
