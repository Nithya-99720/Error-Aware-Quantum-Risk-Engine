
"""Analyze the completed 1,000-trial IQAE coverage experiment.

Reads existing CSV outputs only.
Does not rerun IQAE or modify the estimator.

Classifies the first round in which the true theta is excluded,
including an empty feasible set at a failed update.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path


RAW_DIR = Path("../results/raw")
METRICS_DIR = Path("../results/metrics")

TRIAL_PATH = RAW_DIR / "iqae_coverage_n3_1000_complete.csv"
ROUND_PATH = RAW_DIR / "iqae_coverage_rounds_n3_1000_complete.csv"
FAILURE_PATH = RAW_DIR / "iqae_failed_trials_n3_1000_complete.csv"

OUTPUT_PATH = METRICS_DIR / "iqae_exclusion_analysis_n3_1000.csv"
TRIAL_ANALYSIS_PATH = RAW_DIR / "iqae_exclusion_trial_analysis_n3_1000.csv"


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def as_bool(value):
    return str(value).strip().lower() == "true"


def main():

    trials = read_csv(TRIAL_PATH)
    rounds = read_csv(ROUND_PATH)
    failures = read_csv(FAILURE_PATH)

    # --------------------------------------------------
    # Group round records by trial
    # --------------------------------------------------

    rounds_by_trial = defaultdict(list)

    for row in rounds:
        rounds_by_trial[int(row["trial"])].append(row)

    for trial_number in rounds_by_trial:
        rounds_by_trial[trial_number].sort(
            key=lambda row: int(row["round"])
        )

    failed_trial_numbers = {
        int(row["trial"])
        for row in failures
    }

    # --------------------------------------------------
    # Identify the first exclusion in every trial
    # --------------------------------------------------

    trial_analysis = []

    first_exclusion_round_counts = Counter()
    exclusion_categories = Counter()

    for trial in trials:

        trial_number = int(trial["trial"])
        trial_rounds = rounds_by_trial.get(
            trial_number,
            [],
        )

        first_exclusion_round = None
        first_exclusion_status = None

        for round_row in trial_rounds:

            theta_covered = as_bool(
                round_row["true_theta_covered"]
            )

            if not theta_covered:

                first_exclusion_round = int(
                    round_row["round"]
                )

                first_exclusion_status = (
                    round_row["round_status"]
                )

                break

        estimator_failed = as_bool(
            trial["estimator_failed"]
        )

        if first_exclusion_round is None:
            category = "no_exclusion"

        elif first_exclusion_round == 1:
            category = "round_1_exclusion"

        elif first_exclusion_status == "failed_empty_intersection":
            category = "exclusion_at_failed_update"

        else:
            category = "later_round_exclusion"

        exclusion_categories[category] += 1

        if first_exclusion_round is not None:
            first_exclusion_round_counts[
                first_exclusion_round
            ] += 1

        trial_analysis.append({
            "trial": trial_number,
            "seed": trial["seed"],
            "estimator_failed": estimator_failed,
            "failure_round": trial.get("failure_round", ""),
            "first_exclusion_round": (
                first_exclusion_round
                if first_exclusion_round is not None
                else ""
            ),
            "first_exclusion_status": (
                first_exclusion_status or ""
            ),
            "exclusion_category": category,
            "final_ci_covered": trial["covered"],
        })

    # --------------------------------------------------
    # Failure-specific analysis
    # --------------------------------------------------

    failures_after_previous_exclusion = 0
    failures_at_first_exclusion = 0

    for failure in failures:

        trial_number = int(failure["trial"])
        failure_round = int(failure["failure_round"])

        previous_covered = as_bool(
            failure["true_theta_in_previous_intervals"]
        )

        trial_rows = rounds_by_trial.get(
            trial_number,
            [],
        )

        earlier_exclusion = any(
            int(row["round"]) < failure_round
            and not as_bool(row["true_theta_covered"])
            for row in trial_rows
        )

        if earlier_exclusion:
            failures_after_previous_exclusion += 1

        elif not previous_covered:
            failures_after_previous_exclusion += 1

        else:
            # Previous set contained theta, but the failed update
            # produced an empty feasible set.
            failures_at_first_exclusion += 1

    # --------------------------------------------------
    # Final coverage analysis
    # --------------------------------------------------

    completed = [
        row for row in trials
        if not as_bool(row["estimator_failed"])
    ]

    final_covered_count = sum(
        as_bool(row["covered"])
        for row in completed
    )

    final_missed_count = (
        len(completed) - final_covered_count
    )

    failed_count = len(failures)
    total_trials = len(trials)

    any_exclusion_count = (
        total_trials - exclusion_categories["no_exclusion"]
    )

    # --------------------------------------------------
    # Reconciliation checks
    # --------------------------------------------------

    print("\n========== IQAE EXCLUSION ANALYSIS ==========")

    print("\nTRIAL COUNTS")
    print("Total trials:", total_trials)
    print("Completed trials:", len(completed))
    print("Failed trials:", failed_count)

    print("\nFIRST THETA EXCLUSION")
    print(
        "Round 1 exclusions:",
        exclusion_categories["round_1_exclusion"],
    )
    print(
        "Later completed-round exclusions:",
        exclusion_categories["later_round_exclusion"],
    )
    print(
        "Exclusions at failed update:",
        exclusion_categories["exclusion_at_failed_update"],
    )
    print(
        "Trials without exclusion:",
        exclusion_categories["no_exclusion"],
    )
    print("Total trials with exclusion:", any_exclusion_count)

    print("\nFIRST EXCLUSION ROUND DISTRIBUTION")

    for round_number in sorted(first_exclusion_round_counts):
        print(
            f"Round {round_number}: "
            f"{first_exclusion_round_counts[round_number]}"
        )

    print("\nFAILED TRIAL ANALYSIS")
    print(
        "Failures after an earlier exclusion:",
        failures_after_previous_exclusion,
    )
    print(
        "Failures where failed update was first exclusion:",
        failures_at_first_exclusion,
    )

    print("\nFINAL CONFIDENCE INTERVALS")
    print("Completed trials:", len(completed))
    print("Final intervals covering truth:", final_covered_count)
    print("Final intervals missing truth:", final_missed_count)

    print("\nRECONCILIATION")
    print(
        "Completed trials with exclusions:",
        sum(
            1
            for row in trial_analysis
            if (
                not row["estimator_failed"]
                and row["first_exclusion_round"] != ""
            )
        ),
    )
    print(
        "Total exclusions:",
        any_exclusion_count,
    )
    print(
        "Previously reported completed exclusions:",
        22,
    )
    print(
        "Previously reported failed trials:",
        failed_count,
    )

    # --------------------------------------------------
    # Save per-trial analysis
    # --------------------------------------------------

    with TRIAL_ANALYSIS_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        fieldnames = list(trial_analysis[0].keys())

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(trial_analysis)

    # --------------------------------------------------
    # Save summary metrics
    # --------------------------------------------------

    summary = {
        "total_trials": total_trials,
        "completed_trials": len(completed),
        "failed_trials": failed_count,
        "round_1_exclusions": (
            exclusion_categories["round_1_exclusion"]
        ),
        "later_round_exclusions": (
            exclusion_categories["later_round_exclusion"]
        ),
        "exclusions_at_failed_update": (
            exclusion_categories["exclusion_at_failed_update"]
        ),
        "trials_without_exclusion": (
            exclusion_categories["no_exclusion"]
        ),
        "total_trials_with_exclusion": any_exclusion_count,
        "failures_after_previous_exclusion": (
            failures_after_previous_exclusion
        ),
        "failures_at_first_exclusion": (
            failures_at_first_exclusion
        ),
        "final_ci_coverage_completed": (
            final_covered_count / len(completed)
            if completed else None
        ),
        "final_ci_misses_completed": final_missed_count,
        "empirical_coverage_failure_penalized": (
            final_covered_count / total_trials
            if total_trials else None
        ),
    }

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary.keys()),
        )

        writer.writeheader()
        writer.writerow(summary)

    print("\nSaved trial analysis:", TRIAL_ANALYSIS_PATH)
    print("Saved summary:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
