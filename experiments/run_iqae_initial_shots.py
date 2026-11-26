
"""Compare different first-round shot counts for custom IQAE."""

from pathlib import Path

import pandas as pd

from person2_quantum_engine.state_prep_loader import (
    load_state_preparation,
)
from person2_quantum_engine.payoff_oracle import build_payoff_oracle
from person2_quantum_engine.grover_operator import build_grover_operator
from person2_quantum_engine.iqae import run_iqae, IQAEError


TRIALS = 200
BASE_SEED = 20271000

INITIAL_SHOT_CONFIGS = [2000, 4000, 8000]

LATER_ROUND_SHOTS = 2000
EPSILON = 0.01
ALPHA = 0.05
MAX_ROUNDS = 20
MAX_GROVER_ITERATIONS = 1000


def interval_contains(interval, value):
    return interval[0] <= value <= interval[1]


def main():
    print("Building quantum estimation pipeline...")

    loaded = load_state_preparation(3)
    payoff = build_payoff_oracle(loaded, c_approx=0.1)
    grover = build_grover_operator(payoff)

    true_amplitude = payoff.raw_expected_probability

    print(f"True amplitude: {true_amplitude:.12f}")
    print(f"Trials per configuration: {TRIALS}")
    print(f"Later-round shots: {LATER_ROUND_SHOTS}")

    output_dir = Path("results") / "initial_shots"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []

    for initial_shots in INITIAL_SHOT_CONFIGS:
        print("\n" + "=" * 65)
        print(f"INITIAL SHOTS: {initial_shots}")
        print("=" * 65)

        records = []

        for trial in range(TRIALS):
            trial_seed = BASE_SEED + trial

            if (trial + 1) % 20 == 0:
                print(f"Completed {trial + 1}/{TRIALS} trials")

            try:
                result = run_iqae(
                    grover,
                    epsilon=EPSILON,
                    alpha=ALPHA,
                    shots=LATER_ROUND_SHOTS,
                    initial_shots=initial_shots,
                    max_rounds=MAX_ROUNDS,
                    max_grover_iterations=MAX_GROVER_ITERATIONS,
                    seed=trial_seed,
                )

                first_round = result.rounds[0]
                first_round_contains = interval_contains(
                    first_round.amplitude_ci,
                    true_amplitude,
                )

                final_contains = interval_contains(
                    result.confidence_interval,
                    true_amplitude,
                )

                records.append({
                    "configuration_initial_shots": initial_shots,
                    "trial": trial + 1,
                    "seed": trial_seed,
                    "status": "COMPLETED",
                    "estimate": result.estimated_amplitude,
                    "ci_lower": result.confidence_interval[0],
                    "ci_upper": result.confidence_interval[1],
                    "final_ci_contains_true": final_contains,
                    "absolute_error": abs(
                        result.estimated_amplitude - true_amplitude
                    ),
                    "converged": result.converged,
                    "rounds_completed": result.rounds_completed,
                    "total_shots": result.total_shots,
                    "total_oracle_queries": result.total_oracle_queries,
                    "first_round_ci_lower": first_round.amplitude_ci[0],
                    "first_round_ci_upper": first_round.amplitude_ci[1],
                    "first_round_contains_true": first_round_contains,
                    "failed_round": None,
                    "failure_reason": None,
                })

            except IQAEError as exc:
                completed_rounds = getattr(exc, "rounds", [])
                failure_details = getattr(
                    exc, "failure_details", {}
                )

                first_round = (
                    completed_rounds[0]
                    if completed_rounds
                    else None
                )

                first_round_contains = (
                    interval_contains(
                        first_round.amplitude_ci,
                        true_amplitude,
                    )
                    if first_round is not None
                    else None
                )

                records.append({
                    "configuration_initial_shots": initial_shots,
                    "trial": trial + 1,
                    "seed": trial_seed,
                    "status": "FAILED",
                    "estimate": None,
                    "ci_lower": None,
                    "ci_upper": None,
                    "final_ci_contains_true": False,
                    "absolute_error": None,
                    "converged": False,
                    "rounds_completed": len(completed_rounds),
                    "total_shots": sum(
                        r.shots for r in completed_rounds
                    ),
                    "total_oracle_queries": sum(
                        r.oracle_queries for r in completed_rounds
                    ),
                    "first_round_ci_lower": (
                        first_round.amplitude_ci[0]
                        if first_round is not None
                        else None
                    ),
                    "first_round_ci_upper": (
                        first_round.amplitude_ci[1]
                        if first_round is not None
                        else None
                    ),
                    "first_round_contains_true": first_round_contains,
                    "failed_round": failure_details.get("failed_round"),
                    "failure_reason": str(exc),
                })

        df = pd.DataFrame(records)

        raw_path = (
            output_dir
            / f"iqae_initial_shots_{initial_shots}.csv"
        )
        df.to_csv(raw_path, index=False)

        completed = df[df["status"] == "COMPLETED"]
        failed = df[df["status"] == "FAILED"]

        covered = int(
            completed["final_ci_contains_true"].sum()
        )

        first_round_observed = df[
            df["first_round_contains_true"].notna()
        ]

        first_round_exclusions = int(
            (~first_round_observed["first_round_contains_true"]).sum()
        )

        summary = {
            "initial_shots": initial_shots,
            "later_round_shots": LATER_ROUND_SHOTS,
            "num_trials": TRIALS,
            "completed_trials": len(completed),
            "failed_trials": len(failed),
            "estimator_success_rate": len(completed) / TRIALS,
            "coverage_completed_trials": (
                covered / len(completed)
                if len(completed) else None
            ),
            "coverage_all_trials_failure_penalized": covered / TRIALS,
            "first_round_exclusion_count": first_round_exclusions,
            "first_round_exclusion_rate": (
                first_round_exclusions / len(first_round_observed)
                if len(first_round_observed) else None
            ),
            "mean_absolute_error": (
                completed["absolute_error"].mean()
                if len(completed) else None
            ),
            "median_absolute_error": (
                completed["absolute_error"].median()
                if len(completed) else None
            ),
            "mean_rounds": (
                completed["rounds_completed"].mean()
                if len(completed) else None
            ),
            "mean_total_shots": (
                completed["total_shots"].mean()
                if len(completed) else None
            ),
            "mean_oracle_queries": (
                completed["total_oracle_queries"].mean()
                if len(completed) else None
            ),
        }

        all_summaries.append(summary)

        print("\nConfiguration summary")
        for key, value in summary.items():
            print(f"{key}: {value}")

        print(f"\nRaw results saved to: {raw_path}")

    summary_df = pd.DataFrame(all_summaries)

    summary_path = (
        output_dir / "iqae_initial_shots_summary.csv"
    )
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)
    print(summary_df.to_string(index=False))
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
