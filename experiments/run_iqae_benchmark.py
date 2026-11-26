
"""Compare custom IQAE against Qiskit's built-in IQAE.

Both estimators use the same:
- State-preparation circuit
- Payoff oracle
- Objective qubit
- Grover operator
- Target precision
- Confidence level
- Ideal finite-shot sampling

The benchmark estimates the raw objective-qubit probability.

Resource accounting:
1. total_shots:
   Number of measurement shots across all rounds.

2. grover_operator_applications:
   Sum(shots_per_round * Grover iterations in that round).

3. expanded_oracle_invocations:
   Custom estimator's broader accounting:
   Sum(shots_per_round * (2 * Grover iterations + 1)).
   This includes the initial state preparation and the
   A/A-dagger operations associated with Grover iterations.

4. qiskit_reported_oracle_queries:
   The value returned by Qiskit's result object.
   Qiskit's convention is not assumed to match the custom
   expanded-oracle accounting.

Qiskit's result.shots may be None. We preserve that API
value separately and calculate total shots from the known
StatevectorSampler configuration and number of rounds.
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
from person2_quantum_engine.iqae import run_iqae


# ---------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------

N_STATE_QUBITS = 3

EPSILON = 0.01
ALPHA = 0.05
SHOTS = 2000
SEED = 42

C_APPROX = 0.1

OUTPUT_DIR = Path("results") / "iqae_benchmark"


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------

def as_float(value):
    """Convert scalar-like values into ordinary Python floats."""
    return float(value)


def safe_int(value):
    """Convert a value to int while preserving missing values."""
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


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("CUSTOM IQAE VS QISKIT BUILT-IN IQAE")
    print("=" * 70)

    print(f"Python version: {platform.python_version()}")
    print(f"Qiskit version: {qiskit.__version__}")
    print(
        "Qiskit Algorithms version:",
        qiskit_algorithms.__version__,
    )

    print("\nExperiment configuration")
    print(f"State qubits: {N_STATE_QUBITS}")
    print(f"Epsilon: {EPSILON}")
    print(f"Alpha: {ALPHA}")
    print(f"Shots per round: {SHOTS}")
    print(f"Seed: {SEED}")

    # -----------------------------------------------------
    # 1. Build the shared estimation problem
    # -----------------------------------------------------

    print("\nBuilding shared estimation problem...")

    loaded_state = load_state_preparation(
        N_STATE_QUBITS
    )

    payoff = build_payoff_oracle(
        loaded_state,
        c_approx=C_APPROX,
    )

    grover = build_grover_operator(payoff)

    true_amplitude = payoff.raw_expected_probability

    print(f"True amplitude: {true_amplitude:.12f}")
    print(f"Objective qubit: {payoff.n}")
    print(
        f"Total circuit qubits: "
        f"{payoff.a_circuit.num_qubits}"
    )

    estimation_problem = EstimationProblem(
        state_preparation=payoff.a_circuit,
        objective_qubits=[payoff.n],
        grover_operator=grover.grover_operator,
    )

    # -----------------------------------------------------
    # 2. Run custom IQAE
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("RUNNING CUSTOM IQAE")
    print("=" * 70)

    custom_start = time.perf_counter()

    custom_result = run_iqae(
        grover,
        epsilon=EPSILON,
        alpha=ALPHA,
        shots=SHOTS,
        initial_shots=None,
        max_rounds=20,
        max_grover_iterations=1000,
        seed=SEED,
    )

    custom_runtime = time.perf_counter() - custom_start

    custom_ci_lower = as_float(
        custom_result.confidence_interval[0]
    )

    custom_ci_upper = as_float(
        custom_result.confidence_interval[1]
    )

    custom_estimate = as_float(
        custom_result.estimated_amplitude
    )

    custom_absolute_error = abs(
        custom_estimate - true_amplitude
    )

    # Custom resource accounting.
    custom_total_shots = int(
        custom_result.total_shots
    )

    custom_grover_applications = sum(
        round_result.shots * round_result.iterations
        for round_result in custom_result.rounds
    )

    custom_expanded_oracle_invocations = sum(
        round_result.shots * (2 * round_result.iterations + 1)
        for round_result in custom_result.rounds
    )

    print(f"Estimated amplitude: {custom_estimate:.12f}")
    print(
        f"Confidence interval: "
        f"({custom_ci_lower:.12f}, {custom_ci_upper:.12f})"
    )
    print(f"Absolute error: {custom_absolute_error:.12f}")
    print(f"Converged: {custom_result.converged}")
    print(f"Rounds: {custom_result.rounds_completed}")
    print(f"Total shots: {custom_total_shots}")
    print(
        "Grover operator applications:",
        custom_grover_applications,
    )
    print(
        "Expanded oracle invocations:",
        custom_expanded_oracle_invocations,
    )
    print(f"Runtime: {custom_runtime:.6f} seconds")

    # -----------------------------------------------------
    # 3. Run Qiskit's built-in IQAE
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("RUNNING QISKIT BUILT-IN IQAE")
    print("=" * 70)

    sampler = StatevectorSampler(
        default_shots=SHOTS,
        seed=SEED,
    )

    qiskit_iqae = IterativeAmplitudeEstimation(
        epsilon_target=EPSILON,
        alpha=ALPHA,
        confint_method="beta",
        sampler=sampler,
    )

    qiskit_start = time.perf_counter()

    qiskit_result = qiskit_iqae.estimate(
        estimation_problem
    )

    qiskit_runtime = time.perf_counter() - qiskit_start

    # -----------------------------------------------------
    # 3A. Inspect Qiskit's result safely
    # -----------------------------------------------------

    print("\nQISKIT RESULT DIAGNOSTICS")
    print("-" * 60)

    print("Result representation:")
    print(repr(qiskit_result))

    print("\nImportant result fields:")
    print("Estimated amplitude:", qiskit_result.estimation)
    print("Confidence interval:", qiskit_result.confidence_interval)
    print("Powers:", qiskit_result.powers)
    print("Shots:", qiskit_result.shots)
    print("Oracle queries:", qiskit_result.num_oracle_queries)
    print("Estimated epsilon:", qiskit_result.epsilon_estimated)

    # -----------------------------------------------------
    # 3B. Extract Qiskit results
    # -----------------------------------------------------

    qiskit_estimate = as_float(
        qiskit_result.estimation
    )

    qiskit_ci_lower = as_float(
        qiskit_result.confidence_interval[0]
    )

    qiskit_ci_upper = as_float(
        qiskit_result.confidence_interval[1]
    )

    qiskit_absolute_error = abs(
        qiskit_estimate - true_amplitude
    )

    qiskit_powers = [
        int(power)
        for power in qiskit_result.powers
    ]

    # Each Qiskit IQAE round executes one sampler job.
    # StatevectorSampler uses SHOTS measurements per job.
    #
    # In this benchmark, the sampler configuration and number
    # of rounds are known, so total shots can be calculated.
    # This is separate from qiskit_result.shots, which may be None.

    qiskit_total_shots = (
        len(qiskit_powers) * SHOTS
    )

    # Shot-weighted Grover operator applications.
    qiskit_grover_applications = sum(
        SHOTS * power
        for power in qiskit_powers
    )

    # Preserve the actual values exposed by Qiskit's API.
    qiskit_reported_shots = safe_int(
        qiskit_result.shots
    )

    qiskit_reported_queries = safe_int(
        qiskit_result.num_oracle_queries
    )

    qiskit_epsilon_estimated = (
        qiskit_result.epsilon_estimated
    )

    if qiskit_epsilon_estimated is not None:
        qiskit_epsilon_estimated = as_float(
            qiskit_epsilon_estimated
        )

    print("\nCalculated resource metrics:")
    print("Calculated total shots:", qiskit_total_shots)
    print(
        "Calculated Grover operator applications:",
        qiskit_grover_applications,
    )

    print("\nQISKIT IQAE RESULTS")
    print("-" * 60)

    print(f"Estimated amplitude: {qiskit_estimate:.12f}")

    print(
        f"Confidence interval: "
        f"({qiskit_ci_lower:.12f}, {qiskit_ci_upper:.12f})"
    )

    print(f"Absolute error: {qiskit_absolute_error:.12f}")

    if qiskit_epsilon_estimated is not None:
        print(
            f"Estimated half-width: "
            f"{qiskit_epsilon_estimated:.12f}"
        )
    else:
        print("Estimated half-width: unavailable")

    print(f"Grover powers: {qiskit_powers}")
    print(f"Number of rounds: {len(qiskit_powers)}")
    print(f"Calculated total shots: {qiskit_total_shots}")
    print(f"Reported shots: {qiskit_reported_shots}")
    print(f"Reported oracle queries: {qiskit_reported_queries}")
    print(
        "Calculated Grover operator applications:",
        qiskit_grover_applications,
    )
    print(f"Runtime: {qiskit_runtime:.6f} seconds")

    # -----------------------------------------------------
    # 3C. Save complete Qiskit diagnostics
    # -----------------------------------------------------

    qiskit_diagnostics = {
        "result_repr": repr(qiskit_result),
        "estimation": qiskit_estimate,
        "confidence_interval": [
            qiskit_ci_lower,
            qiskit_ci_upper,
        ],
        "powers": qiskit_powers,
        "number_of_rounds": len(qiskit_powers),
        "reported_shots": qiskit_reported_shots,
        "calculated_total_shots": qiskit_total_shots,
        "reported_num_oracle_queries": qiskit_reported_queries,
        "calculated_grover_operator_applications": (
            qiskit_grover_applications
        ),
        "epsilon_estimated": qiskit_epsilon_estimated,
        "runtime_seconds": qiskit_runtime,
        "shots_per_round_configuration": SHOTS,
    }

    diagnostics_path = (
        OUTPUT_DIR / "qiskit_iqae_diagnostics.json"
    )

    with diagnostics_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            qiskit_diagnostics,
            file,
            indent=4,
            default=json_safe,
        )

    # -----------------------------------------------------
    # 4. Calculate coverage and comparison metrics
    # -----------------------------------------------------

    custom_contains_true = (
        custom_ci_lower
        <= true_amplitude
        <= custom_ci_upper
    )

    qiskit_contains_true = (
        qiskit_ci_lower
        <= true_amplitude
        <= qiskit_ci_upper
    )

    custom_powers = [
        round_result.iterations
        for round_result in custom_result.rounds
    ]

    custom_round_records = []

    for round_result in custom_result.rounds:

        custom_round_records.append({
            "estimator": "custom",
            "round": round_result.round_number,
            "grover_iterations": round_result.iterations,
            "shots": round_result.shots,
            "good_counts": round_result.good_counts,
            "bad_counts": round_result.bad_counts,
            "observed_probability": (
                round_result.observed_probability
            ),
            "probability_ci_lower": (
                round_result.probability_ci[0]
            ),
            "probability_ci_upper": (
                round_result.probability_ci[1]
            ),
            "amplitude_ci_lower": (
                round_result.amplitude_ci[0]
            ),
            "amplitude_ci_upper": (
                round_result.amplitude_ci[1]
            ),
            "grover_operator_applications": (
                round_result.shots * round_result.iterations
            ),
            "expanded_oracle_invocations": (
                round_result.oracle_queries
            ),
        })

    # Qiskit's public result exposes Grover powers, but does
    # not expose round-level measurement counts in this format.
    # The sampler configuration gives us the shots per round.

    for round_number, power in enumerate(
        qiskit_powers,
        start=1,
    ):

        custom_round_records.append({
            "estimator": "qiskit",
            "round": round_number,
            "grover_iterations": power,
            "shots": SHOTS,
            "good_counts": None,
            "bad_counts": None,
            "observed_probability": None,
            "probability_ci_lower": None,
            "probability_ci_upper": None,
            "amplitude_ci_lower": None,
            "amplitude_ci_upper": None,
            "grover_operator_applications": (
                SHOTS * power
            ),
            "expanded_oracle_invocations": None,
        })

    # -----------------------------------------------------
    # 5. Save comparison results
    # -----------------------------------------------------

    comparison = [
        {
            "estimator": "custom",
            "true_amplitude": true_amplitude,
            "estimated_amplitude": custom_estimate,
            "ci_lower": custom_ci_lower,
            "ci_upper": custom_ci_upper,
            "absolute_error": custom_absolute_error,
            "ci_width": custom_ci_upper - custom_ci_lower,
            "ci_contains_true": custom_contains_true,
            "converged": custom_result.converged,
            "rounds": custom_result.rounds_completed,
            "total_shots": custom_total_shots,
            "grover_powers": json.dumps(custom_powers),
            "total_grover_iterations": (
                custom_result.total_grover_iterations
            ),
            "grover_operator_applications": (
                custom_grover_applications
            ),
            "expanded_oracle_invocations": (
                custom_expanded_oracle_invocations
            ),
            "reported_oracle_queries": None,
            "runtime_seconds": custom_runtime,
        },
        {
            "estimator": "qiskit",
            "true_amplitude": true_amplitude,
            "estimated_amplitude": qiskit_estimate,
            "ci_lower": qiskit_ci_lower,
            "ci_upper": qiskit_ci_upper,
            "absolute_error": qiskit_absolute_error,
            "ci_width": qiskit_ci_upper - qiskit_ci_lower,
            "ci_contains_true": qiskit_contains_true,
            "converged": (
                qiskit_epsilon_estimated is not None
                and qiskit_epsilon_estimated <= EPSILON
            ),
            "rounds": len(qiskit_powers),
            "total_shots": qiskit_total_shots,
            "grover_powers": json.dumps(qiskit_powers),
            "total_grover_iterations": sum(qiskit_powers),
            "grover_operator_applications": (
                qiskit_grover_applications
            ),
            "expanded_oracle_invocations": None,
            "reported_oracle_queries": qiskit_reported_queries,
            "runtime_seconds": qiskit_runtime,
        },
    ]

    comparison_df = pd.DataFrame(comparison)

    comparison_path = (
        OUTPUT_DIR / "iqae_benchmark_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
    )

    rounds_df = pd.DataFrame(
        custom_round_records
    )

    rounds_path = (
        OUTPUT_DIR / "iqae_benchmark_rounds.csv"
    )

    rounds_df.to_csv(
        rounds_path,
        index=False,
    )

    # -----------------------------------------------------
    # 5A. Save experiment metadata
    # -----------------------------------------------------

    metadata = {
        "python_version": platform.python_version(),
        "qiskit_version": qiskit.__version__,
        "qiskit_algorithms_version": (
            qiskit_algorithms.__version__
        ),
        "state_qubits": N_STATE_QUBITS,
        "epsilon": EPSILON,
        "alpha": ALPHA,
        "shots_per_round": SHOTS,
        "seed": SEED,
        "c_approx": C_APPROX,
        "true_amplitude": true_amplitude,
        "objective_qubit": payoff.n,
        "total_circuit_qubits": payoff.a_circuit.num_qubits,
        "custom_grover_powers": custom_powers,
        "qiskit_grover_powers": qiskit_powers,
        "custom_total_shots": custom_total_shots,
        "qiskit_calculated_total_shots": qiskit_total_shots,
        "custom_grover_operator_applications": (
            custom_grover_applications
        ),
        "qiskit_grover_operator_applications": (
            qiskit_grover_applications
        ),
        "custom_expanded_oracle_invocations": (
            custom_expanded_oracle_invocations
        ),
        "qiskit_reported_shots": qiskit_reported_shots,
        "qiskit_reported_oracle_queries": qiskit_reported_queries,
        "resource_accounting_notes": {
            "total_shots": (
                "Measurement shots summed over all IQAE rounds."
            ),
            "grover_operator_applications": (
                "Sum of shots multiplied by Grover iterations "
                "for each round."
            ),
            "custom_expanded_oracle_invocations": (
                "Custom convention: sum of shots multiplied by "
                "(2 * Grover iterations + 1). Includes initial "
                "state preparation and A/A-dagger operations."
            ),
            "qiskit_reported_oracle_queries": (
                "Preserved from Qiskit's result.num_oracle_queries. "
                "Do not compare directly with the custom expanded "
                "oracle-invocation count."
            ),
            "qiskit_total_shots": (
                "Calculated as number of returned Grover powers "
                "multiplied by configured StatevectorSampler shots "
                "per round. The result.shots property is preserved "
                "separately and may be None."
            ),
        },
    }

    metadata_path = (
        OUTPUT_DIR / "iqae_benchmark_metadata.json"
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
    # 6. Print final comparison
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL BENCHMARK COMPARISON")
    print("=" * 70)

    display_columns = [
        "estimator",
        "estimated_amplitude",
        "absolute_error",
        "ci_width",
        "ci_contains_true",
        "rounds",
        "total_shots",
        "grover_operator_applications",
        "expanded_oracle_invocations",
        "reported_oracle_queries",
        "runtime_seconds",
    ]

    print(
        comparison_df[display_columns].to_string(
            index=False
        )
    )

    print("\nGrover iteration sequences")
    print(f"Custom IQAE: {custom_powers}")
    print(f"Qiskit IQAE: {qiskit_powers}")

    print("\nOutput files")
    print(comparison_path)
    print(rounds_path)
    print(metadata_path)
    print(diagnostics_path)

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
