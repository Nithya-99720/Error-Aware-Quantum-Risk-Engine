
"""Reproduce the 16 historical IQAE failures with detailed round diagnostics."""

import json
import math
from pathlib import Path

import pandas as pd

from person2_quantum_engine.state_prep_loader import (
    load_state_preparation,
)
from person2_quantum_engine.payoff_oracle import (
    build_payoff_oracle,
)
from person2_quantum_engine.grover_operator import (
    build_grover_operator,
)
from person2_quantum_engine.iqae import (
    run_iqae,
    IQAEError,
)


FAILED_SEEDS = [
    20270061,
    20270165,
    20270173,
    20270178,
    20270285,
    20270350,
    20270518,
    20270522,
    20270532,
    20270552,
    20270566,
    20270594,
    20270606,
    20270712,
    20270781,
    20270853,
]

OUTPUT_DIR = Path("results") / "iqae_failure_diagnostics"


def serialize_round(round_result):
    """Convert one successful IQAE round into JSON-compatible data."""

    return {
        "round_number": round_result.round_number,
        "iterations": round_result.iterations,
        "shots": round_result.shots,
        "good_counts": round_result.good_counts,
        "bad_counts": round_result.bad_counts,
        "observed_probability": round_result.observed_probability,
        "probability_ci": list(round_result.probability_ci),
        "theta_intervals": [
            list(interval)
            for interval in round_result.theta_intervals
        ],
        "amplitude_ci": list(round_result.amplitude_ci),
        "confidence_spent": round_result.confidence_spent,
        "oracle_queries": round_result.oracle_queries,
    }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Building n=3 quantum estimation problem...")

    loaded = load_state_preparation(3)

    payoff = build_payoff_oracle(
        loaded,
        c_approx=0.1,
    )

    grover = build_grover_operator(payoff)

    true_amplitude = payoff.raw_expected_probability
    true_theta = math.asin(math.sqrt(true_amplitude))

    print(f"True amplitude: {true_amplitude:.12f}")
    print(f"True theta: {true_theta:.12f}")

    records = []
    summary_rows = []
    round_rows = []

    for index, seed in enumerate(FAILED_SEEDS, start=1):

        print(
            f"\n[{index}/{len(FAILED_SEEDS)}] "
            f"Reproducing seed {seed}"
        )

        try:

            result = run_iqae(
                grover,
                epsilon=0.01,
                alpha=0.05,
                shots=2000,
                max_rounds=20,
                max_grover_iterations=1000,
                seed=seed,
            )

            print(
                "Unexpectedly completed:",
                result.estimated_amplitude,
            )

            records.append({
                "seed": seed,
                "status": "completed",
                "estimated_amplitude": result.estimated_amplitude,
                "confidence_interval": list(
                    result.confidence_interval
                ),
                "rounds": [
                    serialize_round(r)
                    for r in result.rounds
                ],
                "failure_details": None,
            })

            summary_rows.append({
                "seed": seed,
                "status": "completed",
                "failed_round": None,
                "iterations": None,
                "observed_probability": None,
                "true_theta_in_previous_intervals": None,
                "true_probability_in_probability_ci": None,
            })

            continue

        except IQAEError as error:

            details = error.failure_details or {}

            iterations = details.get("iterations")
            probability_ci = details.get("probability_ci")
            previous_intervals = details.get(
                "previous_theta_intervals",
                [],
            )

            # Calculate the true amplified probability for the failed round.
            if iterations is not None:

                multiplier = 2 * iterations + 1

                true_amplified_probability = (
                    math.sin(multiplier * true_theta) ** 2
                )

            else:
                true_amplified_probability = None

            # Check whether the true theta survived previous updates.
            true_theta_in_previous_set = any(
                lower <= true_theta <= upper
                for lower, upper in previous_intervals
            )

            # Check whether the current probability CI contains
            # the mathematically correct amplified probability.
            true_probability_in_ci = (
                probability_ci is not None
                and true_amplified_probability is not None
                and probability_ci[0]
                <= true_amplified_probability
                <= probability_ci[1]
            )

            details.update({
                "true_amplitude": true_amplitude,
                "true_theta": true_theta,
                "true_amplified_probability": (
                    true_amplified_probability
                ),
                "true_theta_in_previous_intervals": (
                    true_theta_in_previous_set
                ),
                "true_probability_in_probability_ci": (
                    true_probability_in_ci
                ),
            })

            # Preserve all successful rounds before the failure.
            previous_rounds = [
                serialize_round(round_result)
                for round_result in error.rounds
            ]

            print("Failure reproduced.")
            print("Failed round:", details.get("failed_round"))
            print("Grover iterations:", iterations)
            print("Observed probability:", details.get(
                "observed_probability"
            ))
            print("Probability CI:", probability_ci)
            print(
                "True amplified probability:",
                true_amplified_probability,
            )
            print(
                "True theta in previous set:",
                true_theta_in_previous_set,
            )
            print(
                "True probability in new CI:",
                true_probability_in_ci,
            )

            # Print the successful rounds for THIS failed seed.
            print("Previous successful rounds:")

            if previous_rounds:

                for round_result in previous_rounds:

                    print(
                        f"  Round {round_result['round_number']}: "
                        f"k={round_result['iterations']}, "
                        f"shots={round_result['shots']}, "
                        f"good={round_result['good_counts']}, "
                        f"observed="
                        f"{round_result['observed_probability']:.6f}, "
                        f"probability_ci="
                        f"{round_result['probability_ci']}, "
                        f"theta_intervals="
                        f"{round_result['theta_intervals']}"
                    )

            else:
                print("  No successful rounds recorded.")

            records.append({
                "seed": seed,
                "status": "failed",
                "failure_details": details,
                "previous_successful_rounds": previous_rounds,
                "error_message": str(error),
            })

            summary_rows.append({
                "seed": seed,
                "status": "failed",
                "failed_round": details.get("failed_round"),
                "iterations": iterations,
                "shots": details.get("shots"),
                "good_counts": details.get("good_counts"),
                "observed_probability": details.get(
                    "observed_probability"
                ),
                "probability_ci": json.dumps(probability_ci),
                "true_amplified_probability": (
                    true_amplified_probability
                ),
                "true_theta_in_previous_intervals": (
                    true_theta_in_previous_set
                ),
                "true_probability_in_probability_ci": (
                    true_probability_in_ci
                ),
                "previous_theta_intervals": json.dumps(
                    previous_intervals
                ),
                "error_message": str(error),
            })

            # Store each successful round as a separate CSV row.
            for round_result in previous_rounds:

                round_rows.append({
                    "seed": seed,
                    **round_result,
                })

    # ---------------------------------------------------------
    # Save detailed JSON.
    # ---------------------------------------------------------

    json_path = (
        OUTPUT_DIR / "iqae_failure_diagnostics.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            records,
            file,
            indent=4,
        )

    # ---------------------------------------------------------
    # Save failure summary CSV.
    # ---------------------------------------------------------

    csv_path = (
        OUTPUT_DIR / "iqae_failure_diagnostics.csv"
    )

    pd.DataFrame(summary_rows).to_csv(
        csv_path,
        index=False,
    )

    # ---------------------------------------------------------
    # Save successful rounds preceding each failure.
    # ---------------------------------------------------------

    rounds_csv_path = (
        OUTPUT_DIR / "iqae_failure_previous_rounds.csv"
    )

    pd.DataFrame(round_rows).to_csv(
        rounds_csv_path,
        index=False,
    )

    print("\nDiagnostics completed.")
    print("JSON:", json_path)
    print("Failure summary CSV:", csv_path)
    print("Previous rounds CSV:", rounds_csv_path)


if __name__ == "__main__":
    main()
