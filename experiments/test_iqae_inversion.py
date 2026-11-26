
"""Independent mathematical validation of IQAE interval inversion.

Tests _invert_amplified_probability() without running IQAE.

Properties tested:
1. If the probability interval contains the true amplified
   probability, inversion must retain the true theta.
2. The result must respect the previous feasible theta set.
3. Multiple periodic branches must be handled correctly.
"""

from __future__ import annotations

import math
from pathlib import Path

from person2_quantum_engine.iqae import (
    _invert_amplified_probability,
)


PI = math.pi
THETA_MAX = PI / 2

TOLERANCE = 1e-9

GROVER_ITERATIONS = [
    0, 1, 2, 3, 5, 7, 10, 15, 22, 25, 50, 100
]

THETA_VALUES = [
    0.0,
    1e-8,
    0.01,
    0.05,
    0.1,
    0.2,
    0.3,
    0.5,
    0.7251835351670914,
    0.9,
    1.1,
    1.3,
    1.45,
    1.5,
    THETA_MAX - 1e-8,
    THETA_MAX,
]

PROBABILITY_HALF_WIDTHS = [
    0.0,
    1e-8,
    1e-5,
    0.001,
    0.02,
    0.1,
]

CURRENT_THETA_HALF_WIDTHS = [
    0.0,
    1e-6,
    0.01,
    0.1,
]


def contains(intervals, value):
    """Check whether a value belongs to an interval union."""

    return any(
        lower - TOLERANCE <= value <= upper + TOLERANCE
        for lower, upper in intervals
    )


def interval_intersection_is_valid(
    result,
    current_intervals,
):
    """Verify every returned interval lies inside the previous set."""

    for result_lower, result_upper in result:

        midpoint = (result_lower + result_upper) / 2

        if not contains(current_intervals, result_lower):
            return False

        if not contains(current_intervals, midpoint):
            return False

        if not contains(current_intervals, result_upper):
            return False

    return True


def probability(theta, iterations):
    multiplier = 2 * iterations + 1
    return math.sin(multiplier * theta) ** 2


def main():

    total_tests = 0
    passed_tests = 0
    failed_tests = []

    branch_counts = []

    for iterations in GROVER_ITERATIONS:

        for true_theta in THETA_VALUES:

            true_probability = probability(
                true_theta,
                iterations,
            )

            for probability_width in PROBABILITY_HALF_WIDTHS:

                probability_lower = max(
                    0.0,
                    true_probability - probability_width,
                )

                probability_upper = min(
                    1.0,
                    true_probability + probability_width,
                )

                # Account for floating-point precision when the true
# probability is extremely close to 0 or 1.
                NUMERICAL_PROBABILITY_TOLERANCE = 1e-14

                probability_ci = (
                    max(
                        0.0,
                        probability_lower - NUMERICAL_PROBABILITY_TOLERANCE,
                       ),
                    min(
                        1.0,
                        probability_upper + NUMERICAL_PROBABILITY_TOLERANCE,
                       ),
                    )

                for theta_width in CURRENT_THETA_HALF_WIDTHS:

                    current_lower = max(
                        0.0,
                        true_theta - theta_width,
                    )

                    current_upper = min(
                        THETA_MAX,
                        true_theta + theta_width,
                    )

                    current_intervals = [
                        (current_lower, current_upper)
                    ]

                    total_tests += 1

                    try:

                        result = _invert_amplified_probability(
                            probability_ci,
                            iterations,
                            current_intervals,
                        )

                        truth_preserved = contains(
                            result,
                            true_theta,
                        )

                        intersection_valid = (
                            interval_intersection_is_valid(
                                result,
                                current_intervals,
                            )
                        )

                        if truth_preserved and intersection_valid:

                            passed_tests += 1

                        else:

                            failed_tests.append({
                                "iterations": iterations,
                                "theta": true_theta,
                                "true_probability": true_probability,
                                "probability_ci": probability_ci,
                                "current_intervals": current_intervals,
                                "result": result,
                                "truth_preserved": truth_preserved,
                                "intersection_valid": intersection_valid,
                            })

                        branch_counts.append(len(result))

                    except Exception as error:

                        failed_tests.append({
                            "iterations": iterations,
                            "theta": true_theta,
                            "true_probability": true_probability,
                            "probability_ci": probability_ci,
                            "current_intervals": current_intervals,
                            "error": repr(error),
                        })

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    print("\n========== IQAE INVERSION VALIDATION ==========")

    print("\nTEST CONFIGURATION")
    print("Grover iteration values:", GROVER_ITERATIONS)
    print("Theta test values:", len(THETA_VALUES))
    print("Probability interval widths:", PROBABILITY_HALF_WIDTHS)
    print("Previous theta interval widths:", CURRENT_THETA_HALF_WIDTHS)

    print("\nOVERALL RESULTS")
    print("Total tests:", total_tests)
    print("Passed:", passed_tests)
    print("Failed:", len(failed_tests))

    print(
        "Pass rate:",
        f"{passed_tests / total_tests:.6%}",
    )

    print(
        "Maximum number of returned intervals:",
        max(branch_counts) if branch_counts else 0,
    )

    # --------------------------------------------------
    # Show failures
    # --------------------------------------------------

    if failed_tests:

        print("\n========== FAILURE DETAILS ==========")

        for index, failure in enumerate(
            failed_tests[:20],
            start=1,
        ):

            print(f"\nFailure {index}")
            print(failure)

        if len(failed_tests) > 20:
            print(
                "\nAdditional failures:",
                len(failed_tests) - 20,
            )

    else:

        print(
            "\nAll tested probability intervals preserved "
            "the true theta."
        )

        print(
            "All returned intervals respected the previous "
            "feasible theta set."
        )


if __name__ == "__main__":
    main()
