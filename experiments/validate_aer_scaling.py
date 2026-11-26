
"""Validate Aer Grover circuits for increasing state-register sizes.

Tests n=4 and n=5 using exact Aer statevector probabilities.
Composite instructions are recursively decomposed before execution.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from qiskit import transpile
from qiskit_aer import AerSimulator

from person2_quantum_engine.state_prep_loader import (
    load_state_preparation,
)
from person2_quantum_engine.payoff_oracle import (
    build_payoff_oracle,
)
from person2_quantum_engine.grover_operator import (
    build_grover_operator,
    build_amplified_circuit,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

STATE_QUBIT_CONFIGS = {
    4: [0, 1, 2],
    5: [0, 1, 2],
}

C_APPROX = 0.1
SEED = 42
MAX_DECOMPOSITION_LEVELS = 10

OUTPUT_DIR = Path("results/aer_validation")
OUTPUT_FILE = OUTPUT_DIR / "aer_scaling_validation.csv"


# ---------------------------------------------------------
# Recursive decomposition
# ---------------------------------------------------------

def recursively_decompose(circuit):

    for level in range(MAX_DECOMPOSITION_LEVELS):

        before = circuit.count_ops()
        circuit = circuit.decompose()
        after = circuit.count_ops()

        print(
            f"    Decomposition level {level + 1}: "
            f"{sum(after.values())} operations",
            flush=True,
        )

        if before == after:
            break

    return circuit


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def main():

    print("=" * 75)
    print("AER GROVER CIRCUIT SCALING VALIDATION")
    print("=" * 75)

    simulator = AerSimulator(
        method="statevector",
        max_parallel_threads=1,
        max_parallel_experiments=1,
    )

    all_results = []

    for n, iteration_values in STATE_QUBIT_CONFIGS.items():

        print("\n" + "=" * 75)
        print(f"STATE REGISTER: n={n}")
        print("=" * 75)

        # -------------------------------------------------
        # Build circuits
        # -------------------------------------------------

        loaded_state = load_state_preparation(n)

        payoff = build_payoff_oracle(
            loaded_state,
            c_approx=C_APPROX,
        )

        grover = build_grover_operator(payoff)

        amplitude = payoff.raw_expected_probability
        theta = math.asin(math.sqrt(amplitude))

        print(f"Total qubits: {grover.num_qubits}")
        print(f"True amplitude: {amplitude:.12f}")
        print(f"True theta: {theta:.12f}")

        # -------------------------------------------------
        # Test different Grover iteration counts
        # -------------------------------------------------

        for k in iteration_values:

            print(
                f"\nTesting n={n}, k={k}...",
                flush=True,
            )

            circuit = build_amplified_circuit(
                grover,
                iterations=k,
            )

            analytic_probability = math.sin(
                (2 * k + 1) * theta
            ) ** 2

            circuit.save_probabilities(
                [n],
                label="objective_probabilities",
            )

            print("  Recursively decomposing...", flush=True)

            circuit = recursively_decompose(circuit)

            print("  Transpiling...", flush=True)

            compiled = transpile(
                circuit,
                simulator,
                optimization_level=0,
                seed_transpiler=SEED,
            )

            gate_counts = compiled.count_ops()

            print(
                f"  Final gate count: {sum(gate_counts.values())}",
                flush=True,
            )

            print("  Executing Aer...", flush=True)

            aer_result = simulator.run(
                compiled,
                shots=1,
                seed_simulator=SEED + k + n,
            ).result()

            probabilities = aer_result.data(0)[
                "objective_probabilities"
            ]

            aer_probability = float(probabilities[1])

            difference = abs(
                aer_probability - analytic_probability
            )

            row = {
                "n": n,
                "total_qubits": grover.num_qubits,
                "iterations": k,
                "true_amplitude": amplitude,
                "analytic_probability": analytic_probability,
                "aer_probability": aer_probability,
                "absolute_difference": difference,
                "transpiled_depth": compiled.depth(),
                "total_gates": sum(
                    gate_counts.values()
                ) - 1,
                "two_qubit_gates": gate_counts.get("cx", 0),
            }

            all_results.append(row)

            print(
                f"  Analytic: {analytic_probability:.12f}",
                flush=True,
            )

            print(
                f"  Aer:      {aer_probability:.12f}",
                flush=True,
            )

            print(
                f"  Difference: {difference:.12e}",
                flush=True,
            )

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(all_results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(all_results)

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    differences = [
        row["absolute_difference"]
        for row in all_results
    ]

    max_difference = max(differences)

    passed = all(
        difference < 1e-10
        for difference in differences
    )

    print("\n" + "=" * 75)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 75)

    print(f"Circuits tested: {len(all_results)}")
    print(f"Maximum absolute difference: {max_difference:.12e}")

    print("\nRESULTS BY CIRCUIT")

    print(
        f"{'n':>4} {'k':>4} "
        f"{'Analytic':>18} "
        f"{'Aer':>18} "
        f"{'Difference':>16}"
    )

    for row in all_results:

        print(
            f"{row['n']:>4} "
            f"{row['iterations']:>4} "
            f"{row['analytic_probability']:>18.12f} "
            f"{row['aer_probability']:>18.12f} "
            f"{row['absolute_difference']:>16.3e}"
        )

    if passed:
        print("\nRESULT: ALL CIRCUITS PASSED")
    else:
        print("\nRESULT: SOME CIRCUITS NEED INVESTIGATION")

    print(f"\nCSV saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
