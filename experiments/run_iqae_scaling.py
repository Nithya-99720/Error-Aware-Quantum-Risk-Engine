
"""Compare custom IQAE and Qiskit IQAE across state-register sizes.

State-register sizes:
    n = 3, 4, 5, 6, 7, 8

Both estimators use the same:
- State preparation
- Payoff oracle
- Grover operator
- Target precision
- Confidence level
- Shots per round
- Random seed

The experiment records:
- Amplitude estimates and confidence intervals
- Absolute estimation errors
- Convergence and failure status
- Measurement shots
- Grover operator applications
- Expanded custom oracle invocations
- Runtime

Resource accounting:
- Grover applications = sum(shots * Grover power)
- Custom expanded oracle invocations =
  sum(shots * (2 * Grover power + 1))

The custom expanded count is not directly comparable to
Qiskit's reported oracle-query count.

This is an ideal finite-shot simulation experiment.
It does not establish quantum advantage.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import pandas as pd
import qiskit
import qiskit_algorithms

from qiskit.primitives import StatevectorSampler
from qiskit_algorithms import (
    EstimationProblem,
    IterativeAmplitudeEstimation,
)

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


# ---------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------

MIN_STATE_QUBITS = 3
MAX_STATE_QUBITS = 8

EPSILON = 0.01
ALPHA = 0.05

SHOTS = 2000
SEED = 42

C_APPROX = 0.1

MAX_ROUNDS = 20
MAX_GROVER_ITERATIONS = 1000

OUTPUT_DIR = Path("results") / "iqae_scaling"


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------

def as_float(value):
    """Convert scalar-like values into ordinary Python floats."""
    if value is None:
        return None

    return float(value)


def safe_int(value):
    """Convert values to int while preserving missing values."""
    if value is None:
        return None

    return int(value)


def json_safe(value):
    """Convert common NumPy/scalar values into JSON-compatible values."""
    if value is None:
        return None

    if hasattr(value, "tolist"):
        return value.tolist()

    if hasattr(value, "item"):
        return value.item()

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def interval_contains_true(lower, upper, true_value):
    """Check whether a confidence interval contains the true amplitude."""

    if lower is None or upper is None:
        return None

    return bool(
        lower <= true_value <= upper
    )


# ---------------------------------------------------------
# Custom IQAE experiment
# ---------------------------------------------------------

def run_custom_iqae(
    grover,
    true_amplitude: float,
    n: int,
):
    """Run custom IQAE and collect its resource metrics."""

    start = time.perf_counter()

    try:

        result = run_iqae(
            grover,
            epsilon=EPSILON,
            alpha=ALPHA,
            shots=SHOTS,
            initial_shots=None,
            max_rounds=MAX_ROUNDS,
            max_grover_iterations=MAX_GROVER_ITERATIONS,
            seed=SEED,
        )

        runtime = time.perf_counter() - start

        ci_lower = as_float(
            result.confidence_interval[0]
        )

        ci_upper = as_float(
            result.confidence_interval[1]
        )

        estimate = as_float(
            result.estimated_amplitude
        )

        powers = [
            int(round_result.iterations)
            for round_result in result.rounds
        ]

        total_shots = int(
            result.total_shots
        )

        grover_applications = sum(
            round_result.shots * round_result.iterations
            for round_result in result.rounds
        )

        expanded_oracle_invocations = sum(
            round_result.shots
            * (2 * round_result.iterations + 1)
            for round_result in result.rounds
        )

        return {
            "estimator": "custom",
            "state_qubits": n,
            "status": "success",
            "error_message": None,

            "true_amplitude": true_amplitude,
            "estimated_amplitude": estimate,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "ci_width": ci_upper - ci_lower,
            "absolute_error": abs(
                estimate - true_amplitude
            ),
            "ci_contains_true": interval_contains_true(
                ci_lower,
                ci_upper,
                true_amplitude,
            ),

            "converged": bool(result.converged),
            "rounds": result.rounds_completed,
            "total_shots": total_shots,
            "grover_powers": json.dumps(powers),
            "total_grover_iterations": (
                result.total_grover_iterations
            ),
            "grover_operator_applications": (
                grover_applications
            ),
            "expanded_oracle_invocations": (
                expanded_oracle_invocations
            ),
            "reported_oracle_queries": None,

            "runtime_seconds": runtime,
        }

    except IQAEError as error:

        runtime = time.perf_counter() - start

        failure_rounds = getattr(
            error,
            "rounds",
            [],
        )

        failure_shots = sum(
            round_result.shots
            for round_result in failure_rounds
        )

        failure_grover_applications = sum(
            round_result.shots * round_result.iterations
            for round_result in failure_rounds
        )

        failure_expanded_invocations = sum(
            round_result.shots
            * (2 * round_result.iterations + 1)
            for round_result in failure_rounds
        )

        failure_powers = [
            int(round_result.iterations)
            for round_result in failure_rounds
        ]

        return {
            "estimator": "custom",
            "state_qubits": n,
            "status": "failed",
            "error_message": str(error),

            "true_amplitude": true_amplitude,
            "estimated_amplitude": None,
            "ci_lower": None,
            "ci_upper": None,
            "ci_width": None,
            "absolute_error": None,
            "ci_contains_true": None,

            "converged": False,
            "rounds": len(failure_rounds),
            "total_shots": failure_shots,
            "grover_powers": json.dumps(failure_powers),
            "total_grover_iterations": sum(failure_powers),
            "grover_operator_applications": (
                failure_grover_applications
            ),
            "expanded_oracle_invocations": (
                failure_expanded_invocations
            ),
            "reported_oracle_queries": None,

            "runtime_seconds": runtime,
        }

    except Exception as error:

        runtime = time.perf_counter() - start

        return {
            "estimator": "custom",
            "state_qubits": n,
            "status": "failed",
            "error_message": (
                f"{type(error).__name__}: {error}"
            ),

            "true_amplitude": true_amplitude,
            "estimated_amplitude": None,
            "ci_lower": None,
            "ci_upper": None,
            "ci_width": None,
            "absolute_error": None,
            "ci_contains_true": None,

            "converged": False,
            "rounds": None,
            "total_shots": None,
            "grover_powers": None,
            "total_grover_iterations": None,
            "grover_operator_applications": None,
            "expanded_oracle_invocations": None,
            "reported_oracle_queries": None,

            "runtime_seconds": runtime,
        }


# ---------------------------------------------------------
# Qiskit built-in IQAE experiment
# ---------------------------------------------------------

def run_qiskit_iqae(
    estimation_problem,
    true_amplitude: float,
    n: int,
):
    """Run Qiskit's IQAE and collect its resource metrics."""

    start = time.perf_counter()

    try:

        sampler = StatevectorSampler(
            default_shots=SHOTS,
            seed=SEED,
        )

        estimator = IterativeAmplitudeEstimation(
            epsilon_target=EPSILON,
            alpha=ALPHA,
            confint_method="beta",
            sampler=sampler,
        )

        result = estimator.estimate(
            estimation_problem
        )

        runtime = time.perf_counter() - start

        estimate = as_float(
            result.estimation
        )

        ci_lower = as_float(
            result.confidence_interval[0]
        )

        ci_upper = as_float(
            result.confidence_interval[1]
        )

        powers = [
            int(power)
            for power in result.powers
        ]

        # One sampler job is executed per IQAE round.
        # The configured shots per job are known.
        calculated_total_shots = (
            len(powers) * SHOTS
        )

        # Shot-weighted Grover applications.
        grover_applications = sum(
            SHOTS * power
            for power in powers
        )

        reported_shots = safe_int(
            result.shots
        )

        reported_queries = safe_int(
            result.num_oracle_queries
        )

        epsilon_estimated = as_float(
            result.epsilon_estimated
        )

        return {
            "estimator": "qiskit",
            "state_qubits": n,
            "status": "success",
            "error_message": None,

            "true_amplitude": true_amplitude,
            "estimated_amplitude": estimate,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "ci_width": ci_upper - ci_lower,
            "absolute_error": abs(
                estimate - true_amplitude
            ),
            "ci_contains_true": interval_contains_true(
                ci_lower,
                ci_upper,
                true_amplitude,
            ),

            "converged": (
                epsilon_estimated is not None
                and epsilon_estimated <= EPSILON
            ),
            "rounds": len(powers),
            "total_shots": calculated_total_shots,
            "grover_powers": json.dumps(powers),
            "total_grover_iterations": sum(powers),
            "grover_operator_applications": (
                grover_applications
            ),
            "expanded_oracle_invocations": None,
            "reported_oracle_queries": reported_queries,

            "reported_shots": reported_shots,
            "epsilon_estimated": epsilon_estimated,

            "runtime_seconds": runtime,
        }

    except Exception as error:

        runtime = time.perf_counter() - start

        return {
            "estimator": "qiskit",
            "state_qubits": n,
            "status": "failed",
            "error_message": (
                f"{type(error).__name__}: {error}"
            ),

            "true_amplitude": true_amplitude,
            "estimated_amplitude": None,
            "ci_lower": None,
            "ci_upper": None,
            "ci_width": None,
            "absolute_error": None,
            "ci_contains_true": None,

            "converged": False,
            "rounds": None,
            "total_shots": None,
            "grover_powers": None,
            "total_grover_iterations": None,
            "grover_operator_applications": None,
            "expanded_oracle_invocations": None,
            "reported_oracle_queries": None,

            "reported_shots": None,
            "epsilon_estimated": None,

            "runtime_seconds": runtime,
        }


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 75)
    print("IQAE SCALING EXPERIMENT")
    print("=" * 75)

    print(f"Python version: {platform.python_version()}")
    print(f"Qiskit version: {qiskit.__version__}")
    print(
        "Qiskit Algorithms version:",
        qiskit_algorithms.__version__,
    )

    print("\nExperiment configuration")
    print(f"State qubits: {MIN_STATE_QUBITS} to {MAX_STATE_QUBITS}")
    print(f"Epsilon: {EPSILON}")
    print(f"Alpha: {ALPHA}")
    print(f"Shots per round: {SHOTS}")
    print(f"Seed: {SEED}")
    print(f"Payoff approximation: {C_APPROX}")

    all_results = []

    # -----------------------------------------------------
    # Run both estimators for each state-register size
    # -----------------------------------------------------

    for n in range(
        MIN_STATE_QUBITS,
        MAX_STATE_QUBITS + 1,
    ):

        print("\n" + "=" * 75)
        print(f"PROCESSING {n} STATE QUBITS")
        print("=" * 75)

        try:

            # ---------------------------------------------
            # Build shared quantum problem
            # ---------------------------------------------

            print("Loading state preparation...")

            loaded_state = load_state_preparation(n)

            print("Building payoff oracle...")

            payoff = build_payoff_oracle(
                loaded_state,
                c_approx=C_APPROX,
            )

            print("Building Grover operator...")

            grover = build_grover_operator(payoff)

            true_amplitude = payoff.raw_expected_probability

            print(f"True amplitude: {true_amplitude:.12f}")
            print(f"Total circuit qubits: {payoff.a_circuit.num_qubits}")

            estimation_problem = EstimationProblem(
                state_preparation=payoff.a_circuit,
                objective_qubits=[payoff.n],
                grover_operator=grover.grover_operator,
            )

        except Exception as error:

            message = (
                f"{type(error).__name__}: {error}"
            )

            print("Problem construction failed:", message)

            for estimator_name in ["custom", "qiskit"]:

                all_results.append({
                    "estimator": estimator_name,
                    "state_qubits": n,
                    "status": "construction_failed",
                    "error_message": message,
                })

            continue

        # ---------------------------------------------
        # Custom IQAE
        # ---------------------------------------------

        print("\nRunning custom IQAE...")

        custom_metrics = run_custom_iqae(
            grover,
            true_amplitude,
            n,
        )

        all_results.append(custom_metrics)

        print("Status:", custom_metrics["status"])

        if custom_metrics["status"] == "success":

            print(
                "Estimated amplitude:",
                f"{custom_metrics['estimated_amplitude']:.12f}",
            )

            print(
                "Absolute error:",
                f"{custom_metrics['absolute_error']:.12f}",
            )

            print(
                "Confidence interval:",
                (
                    custom_metrics["ci_lower"],
                    custom_metrics["ci_upper"],
                ),
            )

            print(
                "Rounds:",
                custom_metrics["rounds"],
            )

            print(
                "Total shots:",
                custom_metrics["total_shots"],
            )

            print(
                "Grover operator applications:",
                custom_metrics["grover_operator_applications"],
            )

        else:

            print(
                "Failure:",
                custom_metrics["error_message"],
            )

        # ---------------------------------------------
        # Qiskit built-in IQAE
        # ---------------------------------------------

        print("\nRunning Qiskit built-in IQAE...")

        qiskit_metrics = run_qiskit_iqae(
            estimation_problem,
            true_amplitude,
            n,
        )

        all_results.append(qiskit_metrics)

        print("Status:", qiskit_metrics["status"])

        if qiskit_metrics["status"] == "success":

            print(
                "Estimated amplitude:",
                f"{qiskit_metrics['estimated_amplitude']:.12f}",
            )

            print(
                "Absolute error:",
                f"{qiskit_metrics['absolute_error']:.12f}",
            )

            print(
                "Confidence interval:",
                (
                    qiskit_metrics["ci_lower"],
                    qiskit_metrics["ci_upper"],
                ),
            )

            print(
                "Rounds:",
                qiskit_metrics["rounds"],
            )

            print(
                "Total shots:",
                qiskit_metrics["total_shots"],
            )

            print(
                "Grover operator applications:",
                qiskit_metrics["grover_operator_applications"],
            )

        else:

            print(
                "Failure:",
                qiskit_metrics["error_message"],
            )

    # -----------------------------------------------------
    # Save detailed results
    # -----------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    results_path = (
        OUTPUT_DIR / "iqae_scaling_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    # -----------------------------------------------------
    # Save successful and failed trial records separately
    # -----------------------------------------------------

    if "status" in results_df.columns:

        successful_df = results_df[
            results_df["status"] == "success"
        ].copy()

        failed_df = results_df[
            results_df["status"] != "success"
        ].copy()

    else:

        successful_df = pd.DataFrame()
        failed_df = pd.DataFrame()

    successful_path = (
        OUTPUT_DIR / "iqae_scaling_successful.csv"
    )

    failed_path = (
        OUTPUT_DIR / "iqae_scaling_failures.csv"
    )

    successful_df.to_csv(
        successful_path,
        index=False,
    )

    failed_df.to_csv(
        failed_path,
        index=False,
    )

    # -----------------------------------------------------
    # Save metadata
    # -----------------------------------------------------

    metadata = {
        "python_version": platform.python_version(),
        "qiskit_version": qiskit.__version__,
        "qiskit_algorithms_version": (
            qiskit_algorithms.__version__
        ),
        "minimum_state_qubits": MIN_STATE_QUBITS,
        "maximum_state_qubits": MAX_STATE_QUBITS,
        "epsilon": EPSILON,
        "alpha": ALPHA,
        "shots_per_round": SHOTS,
        "seed": SEED,
        "c_approx": C_APPROX,
        "max_rounds": MAX_ROUNDS,
        "max_grover_iterations": MAX_GROVER_ITERATIONS,
        "estimators": [
            "custom",
            "qiskit",
        ],
        "resource_accounting": {
            "total_shots": (
                "Sum of measurement shots across all rounds."
            ),
            "grover_operator_applications": (
                "Sum of shots multiplied by Grover power "
                "for each round."
            ),
            "custom_expanded_oracle_invocations": (
                "Sum of shots multiplied by (2*k + 1). "
                "This is a broader custom accounting convention."
            ),
            "qiskit_reported_oracle_queries": (
                "Preserved from Qiskit result.num_oracle_queries. "
                "Not assumed equivalent to custom expanded invocations."
            ),
        },
        "notes": [
            "Both estimators use the same shared estimation problem.",
            "Both use ideal finite-shot sampling.",
            "Each state-register size is tested with the same configured seed.",
            "Failures are recorded rather than silently discarded.",
            "Convergence means the estimator met its stopping criterion.",
            "Convergence does not guarantee confidence interval coverage.",
            "This experiment does not establish quantum advantage.",
        ],
    }

    metadata_path = (
        OUTPUT_DIR / "iqae_scaling_metadata.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=json_safe,
        )

    # -----------------------------------------------------
    # Print final summary
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL IQAE SCALING SUMMARY")
    print("=" * 75)

    display_columns = [
        "state_qubits",
        "estimator",
        "status",
        "estimated_amplitude",
        "absolute_error",
        "ci_width",
        "ci_contains_true",
        "rounds",
        "total_shots",
        "grover_operator_applications",
        "runtime_seconds",
    ]

    available_columns = [
        column
        for column in display_columns
        if column in results_df.columns
    ]

    print(
        results_df[available_columns].to_string(
            index=False
        )
    )

    print("\nOutput files")
    print(results_path)
    print(successful_path)
    print(failed_path)
    print(metadata_path)

    print("\nIQAE scaling experiment completed.")


if __name__ == "__main__":
    main()
