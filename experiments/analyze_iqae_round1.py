
"""Focused Round 1 statistical diagnostic for custom IQAE.

Uses existing 1,000-trial round-level CSV.
Does not rerun IQAE or modify the estimator.

Round 1 has k=0, so the measured good-state probability
is directly the underlying amplitude.
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, median, stdev

from scipy.stats import binomtest


RAW_DIR = Path("results/raw")
METRICS_DIR = Path("results/metrics")

INPUT_PATH = (
    RAW_DIR / "iqae_coverage_rounds_n3_1000_complete.csv"
)

DETAIL_PATH = (
    RAW_DIR / "iqae_round1_detailed_n3_1000.csv"
)

SUMMARY_PATH = (
    METRICS_DIR / "iqae_round1_analysis_n3_1000.csv"
)

TRUE_AMPLITUDE = 0.4399308171160638
NOMINAL_ALPHA = 0.05

# First-round alpha spending:
ROUND_NUMBER = 1
ROUND_ALPHA = NOMINAL_ALPHA / (
    ROUND_NUMBER * (ROUND_NUMBER + 1)
)

ROUND_CONFIDENCE = 1.0 - ROUND_ALPHA


def read_csv(path):
    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        return list(csv.DictReader(file))


def to_bool(value):
    return str(value).strip().lower() == "true"


def main():

    records = read_csv(INPUT_PATH)

    # --------------------------------------------------
    # Select all first-round observations
    # --------------------------------------------------

    round1 = [
        row for row in records
        if int(row["round"]) == 1
    ]

    if not round1:
        raise RuntimeError(
            "No Round 1 observations found in the input CSV."
        )

    detail_records = []

    good_counts = []
    standardized_deviations = []

    covered_count = 0
    lower_misses = 0
    upper_misses = 0

    p_values = []

    # --------------------------------------------------
    # Analyze each first-round observation
    # --------------------------------------------------

    for row in round1:

        trial = int(row["trial"])
        seed = int(row["seed"])

        shots = int(row["shots"])
        good = int(row["good_counts"])

        observed = float(row["observed_probability"])

        ci_lower = float(
            row["probability_ci_lower"]
        )

        ci_upper = float(
            row["probability_ci_upper"]
        )

        theta_covered = to_bool(
            row["true_theta_covered"]
        )

        # At k=0, expected probability equals amplitude.
        expected_probability = TRUE_AMPLITUDE

        expected_good_count = (
            shots * expected_probability
        )

        variance = (
            shots
            * expected_probability
            * (1.0 - expected_probability)
        )

        standard_deviation = variance ** 0.5

        z_score = (
            (good - expected_good_count)
            / standard_deviation
        )

        # Exact two-sided binomial test against the
        # known ideal probability.
        exact_p_value = binomtest(
            good,
            n=shots,
            p=TRUE_AMPLITUDE,
            alternative="two-sided",
        ).pvalue

        covered = (
            ci_lower <= TRUE_AMPLITUDE <= ci_upper
        )

        if covered:
            covered_count += 1
            direction = "covered"

        elif TRUE_AMPLITUDE < ci_lower:
            lower_misses += 1
            direction = "observed_too_high"

        else:
            upper_misses += 1
            direction = "observed_too_low"

        good_counts.append(good)
        standardized_deviations.append(z_score)
        p_values.append(exact_p_value)

        detail_records.append({
            "trial": trial,
            "seed": seed,
            "shots": shots,
            "good_counts": good,
            "observed_probability": observed,
            "expected_probability": expected_probability,
            "expected_good_count": expected_good_count,
            "count_difference": (
                good - expected_good_count
            ),
            "standardized_deviation": z_score,
            "exact_binomial_p_value": exact_p_value,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "true_amplitude_covered": covered,
            "miss_direction": direction,
        })

    # --------------------------------------------------
    # Aggregate statistics
    # --------------------------------------------------

    total = len(round1)

    observed_coverage = covered_count / total
    observed_miss_rate = (
        (lower_misses + upper_misses) / total
    )

    mean_good = mean(good_counts)
    median_good = median(good_counts)

    mean_observed_probability = (
        mean(row["observed_probability"] for row in detail_records)
    )

    mean_z = mean(standardized_deviations)

    std_z = (
        stdev(standardized_deviations)
        if len(standardized_deviations) > 1
        else 0.0
    )

    # --------------------------------------------------
    # Print results
    # --------------------------------------------------

    print("\n========== ROUND 1 DIAGNOSTIC ==========")

    print("\nCONFIGURATION")
    print("Trials:", total)
    print("True amplitude:", TRUE_AMPLITUDE)
    print("Shots per trial:", round1[0]["shots"])
    print("Grover iterations:", round1[0]["iterations"])
    print("Round alpha:", ROUND_ALPHA)
    print("Nominal interval confidence:", ROUND_CONFIDENCE)

    print("\nCONFIDENCE INTERVAL COVERAGE")
    print("Covered:", covered_count)
    print("Misses:", lower_misses + upper_misses)
    print("Observed coverage:", observed_coverage)
    print("Observed miss rate:", observed_miss_rate)
    print("Expected nominal miss rate:", ROUND_ALPHA)

    print("\nDIRECTION OF MISSES")
    print("Observed probability too high:", lower_misses)
    print("Observed probability too low:", upper_misses)

    print("\nGOOD-COUNT STATISTICS")
    print("Expected good count:", (
        int(round1[0]["shots"]) * TRUE_AMPLITUDE
    ))
    print("Mean observed good count:", mean_good)
    print("Median observed good count:", median_good)
    print("Mean observed probability:", mean_observed_probability)

    print("\nSTANDARDIZED DEVIATIONS")
    print("Mean z-score:", mean_z)
    print("Standard deviation of z-scores:", std_z)
    print("Minimum z-score:", min(standardized_deviations))
    print("Maximum z-score:", max(standardized_deviations))

    # --------------------------------------------------
    # Show the largest deviations
    # --------------------------------------------------

    detail_records.sort(
        key=lambda row: abs(
            row["standardized_deviation"]
        ),
        reverse=True,
    )

    print("\nLARGEST 10 STANDARDIZED DEVIATIONS")

    for row in detail_records[:10]:

        print(
            f"Trial {row['trial']:4d} | "
            f"Seed {row['seed']} | "
            f"Good {row['good_counts']} | "
            f"Observed {row['observed_probability']:.5f} | "
            f"z={row['standardized_deviation']:.3f} | "
            f"CI=({row['ci_lower']:.6f}, "
            f"{row['ci_upper']:.6f}) | "
            f"{row['miss_direction']}"
        )

    # --------------------------------------------------
    # Save detailed results
    # --------------------------------------------------

    detail_fields = list(detail_records[0].keys())

    with DETAIL_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=detail_fields,
        )

        writer.writeheader()
        writer.writerows(detail_records)

    # --------------------------------------------------
    # Save summary
    # --------------------------------------------------

    summary = {
        "round": 1,
        "num_trials": total,
        "true_amplitude": TRUE_AMPLITUDE,
        "shots_per_trial": int(round1[0]["shots"]),
        "round_alpha": ROUND_ALPHA,
        "nominal_interval_confidence": ROUND_CONFIDENCE,
        "covered_trials": covered_count,
        "missed_trials": lower_misses + upper_misses,
        "observed_coverage": observed_coverage,
        "observed_miss_rate": observed_miss_rate,
        "expected_nominal_miss_rate": ROUND_ALPHA,
        "observed_probability_too_high": lower_misses,
        "observed_probability_too_low": upper_misses,
        "expected_good_count": (
            int(round1[0]["shots"]) * TRUE_AMPLITUDE
        ),
        "mean_good_count": mean_good,
        "median_good_count": median_good,
        "mean_observed_probability": mean_observed_probability,
        "mean_z_score": mean_z,
        "std_z_score": std_z,
    }

    with SUMMARY_PATH.open(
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

    print("\nSaved detailed results:", DETAIL_PATH)
    print("Saved summary:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
