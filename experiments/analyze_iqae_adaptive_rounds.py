
"""Corrected adaptive-round statistical audit for custom IQAE.

Reconstructs previous theta intervals from the preceding
completed round of each trial.

Does not rerun IQAE or modify the estimator.
"""

from __future__ import annotations

import ast
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


INPUT_PATH = Path(
    "results/raw/iqae_coverage_rounds_n3_1000_complete.csv"
)

DETAIL_PATH = Path(
    "results/raw/iqae_adaptive_round_details_n3_1000.csv"
)

SUMMARY_PATH = Path(
    "results/metrics/iqae_adaptive_round_summary_n3_1000.csv"
)

TRUE_AMPLITUDE = 0.4399308171160638
TRUE_THETA = math.asin(math.sqrt(TRUE_AMPLITUDE))

NOMINAL_ALPHA = 0.05


def read_csv(path):
    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        return list(csv.DictReader(file))


def parse_intervals(value):
    if value is None:
        return []

    value = str(value).strip()

    if not value or value.lower() in {"none", "nan"}:
        return []

    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []

    intervals = []

    for item in parsed:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                intervals.append((
                    float(item[0]),
                    float(item[1]),
                ))
            except (TypeError, ValueError):
                continue

    return intervals


def contains(intervals, value):
    tolerance = 1e-12

    return any(
        lower - tolerance <= value <= upper + tolerance
        for lower, upper in intervals
    )


def main():

    records = read_csv(INPUT_PATH)

    if not records:
        raise RuntimeError("Input CSV is empty.")

    # Group rows by trial.
    trials = defaultdict(list)

    for row in records:
        trials[int(row["trial"])].append(row)

    details = []

    # Process each trial chronologically.
    for trial_number, trial_rows in sorted(trials.items()):

        trial_rows.sort(
            key=lambda row: int(row["round"])
        )

        # Initial feasible theta set before Round 1.
        previous_intervals = [
            (0.0, math.pi / 2)
        ]

        for row in trial_rows:

            round_number = int(row["round"])
            seed = int(row["seed"])
            iterations = int(row["iterations"])
            shots = int(row["shots"])
            good_counts = int(row["good_counts"])

            observed_probability = float(
                row["observed_probability"]
            )

            probability_lower = float(
                row["probability_ci_lower"]
            )

            probability_upper = float(
                row["probability_ci_upper"]
            )

            confidence_spent = float(
                row["confidence_spent"]
            )

            updated_intervals = parse_intervals(
                row.get("theta_intervals", "")
            )

            status = row.get(
                "round_status",
                "completed",
            ).strip().lower()

            failed = (
                status == "failed"
                or not updated_intervals
            )

            # The true amplified probability.
            multiplier = 2 * iterations + 1

            true_probability = math.sin(
                multiplier * TRUE_THETA
            ) ** 2

            probability_covered = (
                probability_lower
                <= true_probability
                <= probability_upper
            )

            # Reconstructed previous set.
            previous_covered = contains(
                previous_intervals,
                TRUE_THETA,
            )

            # A failed update has no new feasible set.
            updated_covered = (
                contains(
                    updated_intervals,
                    TRUE_THETA,
                )
                if not failed
                else False
            )

            if previous_covered and probability_covered:
                interpretation = (
                    "previous_truth_present_probability_CI_covers"
                )
            elif previous_covered and not probability_covered:
                interpretation = (
                    "new_probability_CI_excludes_truth"
                )
            elif not previous_covered and probability_covered:
                interpretation = (
                    "truth_already_lost_probability_CI_covers"
                )
            else:
                interpretation = (
                    "truth_already_lost_probability_CI_misses"
                )

            details.append({
                "trial": trial_number,
                "seed": seed,
                "round": round_number,
                "iterations": iterations,
                "shots": shots,
                "good_counts": good_counts,
                "observed_probability": observed_probability,
                "true_amplified_probability": true_probability,
                "probability_ci_lower": probability_lower,
                "probability_ci_upper": probability_upper,
                "probability_ci_covered_truth": probability_covered,
                "confidence_spent": confidence_spent,
                "nominal_round_confidence": (
                    1.0 - confidence_spent
                ),
                "previous_theta_covered_truth": previous_covered,
                "updated_theta_covered_truth": updated_covered,
                "round_status": (
                    "failed" if failed else "completed"
                ),
                "interpretation": interpretation,
            })

            # Advance the feasible set only after a successful update.
            if not failed:
                previous_intervals = updated_intervals

    # --------------------------------------------------
    # Aggregate by round
    # --------------------------------------------------

    grouped = defaultdict(list)

    for row in details:
        grouped[row["round"]].append(row)

    summaries = []

    print("\n========== CORRECTED ADAPTIVE IQAE AUDIT ==========")
    print("True amplitude:", TRUE_AMPLITUDE)
    print("True theta:", TRUE_THETA)

    for round_number in sorted(grouped):

        rows = grouped[round_number]

        completed = [
            row for row in rows
            if row["round_status"] == "completed"
        ]

        failed = [
            row for row in rows
            if row["round_status"] == "failed"
        ]

        previous_present = [
            row for row in rows
            if row["previous_theta_covered_truth"]
        ]

        previous_lost = [
            row for row in rows
            if not row["previous_theta_covered_truth"]
        ]

        probability_covered = [
            row for row in rows
            if row["probability_ci_covered_truth"]
        ]

        conditional_covered = [
            row for row in previous_present
            if row["probability_ci_covered_truth"]
        ]

        conditional_misses = (
            len(previous_present) - len(conditional_covered)
        )

        updated_covered = sum(
            row["updated_theta_covered_truth"]
            for row in completed
        )

        total = len(rows)

        nominal_confidence = (
            sum(
                row["nominal_round_confidence"]
                for row in rows
            ) / total
        )

        summary = {
            "round": round_number,
            "trials_reaching_round": total,
            "completed_updates": len(completed),
            "failed_updates": len(failed),
            "mean_nominal_confidence": nominal_confidence,
            "probability_ci_covered": len(probability_covered),
            "probability_ci_coverage": (
                len(probability_covered) / total
            ),
            "previous_theta_contained_truth": len(previous_present),
            "previous_theta_excluded_truth": len(previous_lost),
            "conditional_probability_ci_covered": len(conditional_covered),
            "conditional_probability_ci_missed": conditional_misses,
            "conditional_probability_ci_coverage": (
                len(conditional_covered) / len(previous_present)
                if previous_present else float("nan")
            ),
            "updated_theta_covered_completed": updated_covered,
            "updated_theta_coverage_completed": (
                updated_covered / len(completed)
                if completed else float("nan")
            ),
        }

        summaries.append(summary)

        print(f"\nROUND {round_number}")
        print("Trials reaching round:", total)
        print("Completed updates:", len(completed))
        print("Failed updates:", len(failed))
        print("Mean nominal confidence:", f"{nominal_confidence:.5f}")

        print(
            "Probability CI coverage:",
            f"{len(probability_covered)}/{total}",
            f"= {len(probability_covered) / total:.5f}",
        )

        print(
            "Previous theta set contained truth:",
            len(previous_present),
        )

        print(
            "Previous theta set had lost truth:",
            len(previous_lost),
        )

        print(
            "Probability CI coverage given previous truth:",
            f"{len(conditional_covered)}/{len(previous_present)}",
            (
                f"= {len(conditional_covered) / len(previous_present):.5f}"
                if previous_present else "= N/A"
            ),
        )

        print(
            "Updated theta coverage among completed:",
            f"{updated_covered}/{len(completed)}",
        )

    # --------------------------------------------------
    # Failure analysis
    # --------------------------------------------------

    failed_rows = [
        row for row in details
        if row["round_status"] == "failed"
    ]

    failures_after_exclusion = sum(
        not row["previous_theta_covered_truth"]
        for row in failed_rows
    )

    failed_probability_covered = sum(
        row["probability_ci_covered_truth"]
        for row in failed_rows
    )

    print("\n========== FAILED UPDATE ANALYSIS ==========")
    print("Failed updates:", len(failed_rows))
    print(
        "Failures after previous theta set lost truth:",
        failures_after_exclusion,
    )
    print(
        "Failed updates whose probability CI covered truth:",
        failed_probability_covered,
    )

    print("\n========== INTERPRETATION COUNTS ==========")

    counts = defaultdict(int)

    for row in details:
        counts[row["interpretation"]] += 1

    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")

    # --------------------------------------------------
    # Save outputs
    # --------------------------------------------------

    DETAIL_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    with DETAIL_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(details[0].keys()),
        )
        writer.writeheader()
        writer.writerows(details)

    with SUMMARY_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summaries[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summaries)

    print("\nSaved detailed results:", DETAIL_PATH)
    print("Saved round summary:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
