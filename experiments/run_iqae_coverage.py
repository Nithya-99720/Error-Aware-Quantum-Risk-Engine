
"""Repeated-trial statistical validation of custom IQAE.

Records:
1. Final confidence-interval coverage.
2. First round in which the true theta leaves the tracked confidence set.
3. Estimator failures caused by an empty feasible confidence set.
4. Partial round history for failed trials.

The IQAE estimator itself is not modified.

Failed trials count as uncovered in the all-trials coverage metric.
Conditional coverage is also reported separately for successful trials.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, median

from person2_quantum_engine.state_prep_loader import (
    load_state_preparation,
)
from person2_quantum_engine.payoff_oracle import (
    build_payoff_oracle,
)
from person2_quantum_engine.grover_operator import (
    build_grover_operator,
)
from person2_quantum_engine.iqae import IQAEError, run_iqae


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

NUM_TRIALS = 1000
EPSILON = 0.01
ALPHA = 0.05
SHOTS = 2000
MAX_ROUNDS = 20
BASE_SEED = 20270000

OUTPUT_DIR = Path("results")
RAW_DIR = OUTPUT_DIR / "raw"
METRICS_DIR = OUTPUT_DIR / "metrics"

RAW_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CSV column definitions
# --------------------------------------------------

TRIAL_FIELDS = [
    "trial",
    "seed",
    "true_amplitude",
    "true_theta",
    "estimated_amplitude",
    "absolute_error",
    "ci_lower",
    "ci_upper",
    "ci_width",
    "covered",
    "converged",
    "rounds",
    "first_exclusion_round",
    "total_shots",
    "total_oracle_queries",
    "total_grover_iterations",
    "estimator_failed",
    "failure_round",
    "failure_reason",
]

ROUND_FIELDS = [
    "trial",
    "seed",
    "round",
    "round_status",
    "iterations",
    "shots",
    "good_counts",
    "observed_probability",
    "probability_ci_lower",
    "probability_ci_upper",
    "previous_theta_intervals",
    "theta_intervals",
    "amplitude_ci_lower",
    "amplitude_ci_upper",
    "true_theta_covered",
    "confidence_spent",
    "oracle_queries",
    "failure_reason",
]

FAILURE_FIELDS = [
    "trial",
    "seed",
    "failure_round",
    "iterations",
    "shots",
    "good_counts",
    "bad_counts",
    "observed_probability",
    "probability_ci_lower",
    "probability_ci_upper",
    "round_confidence_spent",
    "previous_theta_intervals",
    "true_theta_in_previous_intervals",
    "error",
]


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def theta_is_covered(theta, intervals):
    """Check whether theta belongs to at least one retained interval."""
    return any(
        lower <= theta <= upper
        for lower, upper in intervals
    )


def save_csv(path, records, fieldnames):
    """Save records using fixed columns, including for empty datasets."""
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(records)


def get_round_value(round_result, field, default=None):
    """Safely retrieve a field from a round result."""
    return getattr(round_result, field, default)


def append_successful_round_records(
    round_records,
    trial_number,
    seed,
    true_theta,
    rounds,
):
    """Save all successfully completed rounds and return first exclusion."""

    first_exclusion_round = None

    for round_result in rounds:

        theta_intervals = (
            round_result.theta_intervals
        )

        theta_covered = theta_is_covered(
            true_theta,
            theta_intervals,
        )

        if (
            not theta_covered
            and first_exclusion_round is None
        ):
            first_exclusion_round = (
                round_result.round_number
            )

        probability_ci = round_result.probability_ci
        amplitude_ci = round_result.amplitude_ci

        round_records.append({
            "trial": trial_number,
            "seed": seed,
            "round": round_result.round_number,
            "round_status": "completed",
            "iterations": round_result.iterations,
            "shots": round_result.shots,
            "good_counts": round_result.good_counts,
            "observed_probability": (
                round_result.observed_probability
            ),
            "probability_ci_lower": probability_ci[0],
            "probability_ci_upper": probability_ci[1],
            "previous_theta_intervals": None,
            "theta_intervals": json.dumps(
                theta_intervals
            ),
            "amplitude_ci_lower": amplitude_ci[0],
            "amplitude_ci_upper": amplitude_ci[1],
            "true_theta_covered": theta_covered,
            "confidence_spent": (
                round_result.confidence_spent
            ),
            "oracle_queries": round_result.oracle_queries,
            "failure_reason": None,
        })

    return first_exclusion_round


def append_failed_round_record(
    round_records,
    trial_number,
    seed,
    true_theta,
    failure_details,
    error_message,
):
    """Save the round whose confidence update raised IQAEError.

    The failed round has no valid updated theta set because its
    feasible intersection was empty. We therefore store an empty
    theta_intervals field and preserve the previous feasible set
    separately.
    """

    previous_intervals = failure_details.get(
        "previous_theta_intervals",
        [],
    )

    probability_ci = failure_details.get(
        "probability_ci",
        (None, None),
    )

    if probability_ci is None:
        probability_ci = (None, None)

    if len(probability_ci) < 2:
        probability_ci = (None, None)

    previous_covered = theta_is_covered(
        true_theta,
        previous_intervals,
    )

    round_records.append({
        "trial": trial_number,
        "seed": seed,
        "round": failure_details.get("failed_round"),
        "round_status": "failed_empty_intersection",
        "iterations": failure_details.get("iterations"),
        "shots": failure_details.get("shots"),
        "good_counts": failure_details.get("good_counts"),
        "observed_probability": (
            failure_details.get("observed_probability")
        ),
        "probability_ci_lower": probability_ci[0],
        "probability_ci_upper": probability_ci[1],
        "previous_theta_intervals": json.dumps(
            previous_intervals
        ),
        "theta_intervals": json.dumps([]),
        "amplitude_ci_lower": None,
        "amplitude_ci_upper": None,
        "true_theta_covered": False,
        "confidence_spent": (
            failure_details.get("round_confidence_spent")
        ),
        "oracle_queries": None,
        "failure_reason": error_message,
    })

    return previous_covered


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    # --------------------------------------------------
    # Build the quantum estimation problem once
    # --------------------------------------------------

    loaded = load_state_preparation(3)

    payoff = build_payoff_oracle(
        loaded,
        c_approx=0.1,
    )

    grover = build_grover_operator(payoff)

    true_amplitude = grover.raw_probability
    true_theta = math.asin(math.sqrt(true_amplitude))

    # --------------------------------------------------
    # Result storage
    # --------------------------------------------------

    trial_records = []
    round_records = []
    failed_trials = []
    successful_trial_records = []

    coverage_count = 0
    convergence_count = 0

    first_exclusion_count_completed = 0
    first_exclusion_count_all = 0

    print("Starting repeated IQAE validation")
    print("Number of trials:", NUM_TRIALS)
    print("True amplitude:", true_amplitude)
    print("True theta:", true_theta)

    # --------------------------------------------------
    # Repeated IQAE trials
    # --------------------------------------------------

    for trial in range(NUM_TRIALS):

        trial_number = trial + 1
        seed = BASE_SEED + trial

        try:
            result = run_iqae(
                grover,
                epsilon=EPSILON,
                alpha=ALPHA,
                shots=SHOTS,
                max_rounds=MAX_ROUNDS,
                seed=seed,
            )

        except IQAEError as error:

            print(
                f"\nIQAE FAILURE | Trial: {trial_number} "
                f"| Seed: {seed} | Error: {error}"
            )

            # The estimator retains previously completed rounds.
            partial_rounds = getattr(
                error,
                "rounds",
                [],
            ) or []

            failure_details = getattr(
                error,
                "failure_details",
                {},
            ) or {}

            # Save all completed rounds before the failure.
            first_exclusion_round = (
                append_successful_round_records(
                    round_records,
                    trial_number,
                    seed,
                    true_theta,
                    partial_rounds,
                )
            )

            # Save the failed round separately.
            previous_covered = (
                append_failed_round_record(
                    round_records,
                    trial_number,
                    seed,
                    true_theta,
                    failure_details,
                    str(error),
                )
            )

            failure_round = failure_details.get(
                "failed_round"
            )

            # If no earlier completed round excluded theta,
            # the empty intersection itself is the first exclusion.
            if first_exclusion_round is None:
                if not previous_covered:
                    first_exclusion_round = failure_round

            if first_exclusion_round is not None:
                first_exclusion_count_all += 1

            failed_record = {
                "trial": trial_number,
                "seed": seed,
                "failure_round": failure_round,
                "iterations": failure_details.get(
                    "iterations"
                ),
                "shots": failure_details.get("shots"),
                "good_counts": failure_details.get(
                    "good_counts"
                ),
                "bad_counts": failure_details.get(
                    "bad_counts"
                ),
                "observed_probability": (
                    failure_details.get(
                        "observed_probability"
                    )
                ),
                "probability_ci_lower": (
                    failure_details.get(
                        "probability_ci",
                        (None, None),
                    )[0]
                ),
                "probability_ci_upper": (
                    failure_details.get(
                        "probability_ci",
                        (None, None),
                    )[1]
                ),
                "round_confidence_spent": (
                    failure_details.get(
                        "round_confidence_spent"
                    )
                ),
                "previous_theta_intervals": json.dumps(
                    failure_details.get(
                        "previous_theta_intervals",
                        [],
                    )
                ),
                "true_theta_in_previous_intervals": (
                    previous_covered
                ),
                "error": str(error),
            }

            failed_trials.append(failed_record)

            trial_records.append({
                "trial": trial_number,
                "seed": seed,
                "true_amplitude": true_amplitude,
                "true_theta": true_theta,
                "estimated_amplitude": None,
                "absolute_error": None,
                "ci_lower": None,
                "ci_upper": None,
                "ci_width": None,
                "covered": False,
                "converged": False,
                "rounds": len(partial_rounds),
                "first_exclusion_round": (
                    first_exclusion_round
                ),
                "total_shots": None,
                "total_oracle_queries": None,
                "total_grover_iterations": None,
                "estimator_failed": True,
                "failure_round": failure_round,
                "failure_reason": str(error),
            })

            if trial_number % 100 == 0:
                print(
                    f"Processed {trial_number}/{NUM_TRIALS} trials"
                )

            continue

        # --------------------------------------------------
        # Successful trial: final estimate and CI
        # --------------------------------------------------

        lower, upper = result.confidence_interval

        absolute_error = abs(
            result.estimated_amplitude - true_amplitude
        )

        final_covered = (
            lower <= true_amplitude <= upper
        )

        coverage_count += int(final_covered)
        convergence_count += int(result.converged)

        # --------------------------------------------------
        # Inspect every completed round
        # --------------------------------------------------

        first_exclusion_round = (
            append_successful_round_records(
                round_records,
                trial_number,
                seed,
                true_theta,
                result.rounds,
            )
        )

        if first_exclusion_round is not None:
            first_exclusion_count_completed += 1
            first_exclusion_count_all += 1

        # --------------------------------------------------
        # Save successful trial
        # --------------------------------------------------

        trial_record = {
            "trial": trial_number,
            "seed": seed,
            "true_amplitude": true_amplitude,
            "true_theta": true_theta,
            "estimated_amplitude": result.estimated_amplitude,
            "absolute_error": absolute_error,
            "ci_lower": lower,
            "ci_upper": upper,
            "ci_width": upper - lower,
            "covered": final_covered,
            "converged": result.converged,
            "rounds": result.rounds_completed,
            "first_exclusion_round": first_exclusion_round,
            "total_shots": result.total_shots,
            "total_oracle_queries": (
                result.total_oracle_queries
            ),
            "total_grover_iterations": (
                result.total_grover_iterations
            ),
            "estimator_failed": False,
            "failure_round": None,
            "failure_reason": None,
        }

        trial_records.append(trial_record)
        successful_trial_records.append(trial_record)

        if trial_number % 100 == 0:
            print(
                f"Processed {trial_number}/{NUM_TRIALS} trials"
            )

    # --------------------------------------------------
    # Calculate aggregate metrics
    # --------------------------------------------------

    completed_trials = len(successful_trial_records)
    failed_trial_count = len(failed_trials)

    empirical_coverage_all_trials = (
        coverage_count / NUM_TRIALS
        if NUM_TRIALS > 0
        else 0.0
    )

    empirical_coverage_completed = (
        coverage_count / completed_trials
        if completed_trials > 0
        else None
    )

    convergence_rate_all_trials = (
        convergence_count / NUM_TRIALS
        if NUM_TRIALS > 0
        else 0.0
    )

    first_exclusion_rate_completed = (
        first_exclusion_count_completed / completed_trials
        if completed_trials > 0
        else None
    )

    first_exclusion_rate_all = (
        first_exclusion_count_all / NUM_TRIALS
        if NUM_TRIALS > 0
        else 0.0
    )

    def safe_mean(field):
        values = [
            row[field]
            for row in successful_trial_records
            if row[field] is not None
        ]
        return mean(values) if values else None

    absolute_errors = [
        row["absolute_error"]
        for row in successful_trial_records
    ]

    summary = {
        "num_trials": NUM_TRIALS,
        "completed_trials": completed_trials,
        "failed_trials": failed_trial_count,
        "estimator_success_rate": (
            completed_trials / NUM_TRIALS
            if NUM_TRIALS > 0
            else 0.0
        ),
        "true_amplitude": true_amplitude,
        "true_theta": true_theta,
        "empirical_coverage_all_trials": (
            empirical_coverage_all_trials
        ),
        "empirical_coverage_completed_trials": (
            empirical_coverage_completed
        ),
        "nominal_confidence": 1.0 - ALPHA,
        "convergence_rate_all_trials": (
            convergence_rate_all_trials
        ),
        "first_exclusion_count_completed_trials": (
            first_exclusion_count_completed
        ),
        "first_exclusion_rate_completed_trials": (
            first_exclusion_rate_completed
        ),
        "first_exclusion_count_all_trials": (
            first_exclusion_count_all
        ),
        "first_exclusion_rate_all_trials": (
            first_exclusion_rate_all
        ),
        "mean_absolute_error": (
            mean(absolute_errors)
            if absolute_errors
            else None
        ),
        "median_absolute_error": (
            median(absolute_errors)
            if absolute_errors
            else None
        ),
        "mean_ci_width": safe_mean("ci_width"),
        "mean_rounds": safe_mean("rounds"),
        "mean_oracle_queries": safe_mean(
            "total_oracle_queries"
        ),
        "mean_shots": safe_mean("total_shots"),
    }

    # --------------------------------------------------
    # Save to NEW filenames to preserve baseline results
    # --------------------------------------------------

    trial_path = (
        RAW_DIR / "iqae_coverage_n3_1000_complete.csv"
    )

    round_path = (
        RAW_DIR / "iqae_coverage_rounds_n3_1000_complete.csv"
    )

    failure_path = (
        RAW_DIR / "iqae_failed_trials_n3_1000_complete.csv"
    )

    summary_path = (
        METRICS_DIR
        / "iqae_coverage_diagnostics_n3_1000_complete.csv"
    )

    save_csv(
        trial_path,
        trial_records,
        TRIAL_FIELDS,
    )

    save_csv(
        round_path,
        round_records,
        ROUND_FIELDS,
    )

    save_csv(
        failure_path,
        failed_trials,
        FAILURE_FIELDS,
    )

    save_csv(
        summary_path,
        [summary],
        list(summary.keys()),
    )

    # --------------------------------------------------
    # Display summary
    # --------------------------------------------------

    print("\n--- STATISTICAL VALIDATION ---")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nSaved trial results:", trial_path)
    print("Saved round results:", round_path)
    print("Saved failed trials:", failure_path)
    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()
