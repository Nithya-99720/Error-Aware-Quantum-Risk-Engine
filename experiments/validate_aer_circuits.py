
"""Validate actual Grover circuits using Aer statevector simulation.

Composite instructions are recursively decomposed before Aer execution
to avoid the Windows native crash observed with inverse StatePreparation.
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


N = 3
C_APPROX = 0.1

GROVER_ITERATIONS = [0, 1, 2, 3, 5]

SEED = 42

OUTPUT_DIR = Path("results/aer_validation")
OUTPUT_FILE = OUTPUT_DIR / "aer_circuit_validation.csv"


def recursively_decompose(circuit, max_levels=10):

    for level in range(max_levels):

        before = circuit.count_ops()

        circuit = circuit.decompose()

        after = circuit.count_ops()

        print(
            f"    Decomposition level {level + 1}: {after}",
            flush=True,
        )

        if before == after:
            break

    return circuit


def main():

    print("=" * 70)
    print("AER STATEVECTOR CIRCUIT VALIDATION")
    print("=" * 70)

    loaded_state = load_state_preparation(N)

    payoff = build_payoff_oracle(
        loaded_state,
        c_approx=C_APPROX,
    )

    grover = build_grover_operator(payoff)

    amplitude = payoff.raw_expected_probability
    theta = math.asin(math.sqrt(amplitude))

    print("\nPROJECT CONFIGURATION")
    print(f"State qubits: {N}")
    print(f"Total circuit qubits: {grover.num_qubits}")
    print(f"True amplitude: {amplitude:.12f}")
    print(f"True theta: {theta:.12f}")

    simulator = AerSimulator(
        method="statevector",
        max_parallel_threads=1,
        max_parallel_experiments=1,
    )

    results = []

    print("\nPROBABILITY COMPARISON")
    print("-" * 85)

    print(
        f"{'k':>4} "
        f"{'Analytic':>18} "
        f"{'Aer':>18} "
        f"{'Absolute diff':>18}"
    )

    for k in GROVER_ITERATIONS:

        print(f"\nSimulating k={k}...", flush=True)

        circuit = build_amplified_circuit(
            grover,
            iterations=k,
        )

        analytic_probability = math.sin(
            (2 * k + 1) * theta
        ) ** 2

        print("  Adding probability save...", flush=True)

        circuit.save_probabilities(
            [N],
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

        print(
            "  Final operations:",
            compiled.count_ops(),
            flush=True,
        )

        print("  Running Aer...", flush=True)

        result = simulator.run(
            compiled,
            shots=1,
            seed_simulator=SEED + k,
        ).result()

        probabilities = result.data(0)[
            "objective_probabilities"
        ]

        aer_probability = float(probabilities[1])

        difference = abs(
            aer_probability - analytic_probability
        )

        results.append(
            {
                "n": N,
                "iterations": k,
                "analytic_probability": analytic_probability,
                "aer_probability": aer_probability,
                "absolute_difference": difference,
            }
        )

        print(
            f"{k:>4} "
            f"{analytic_probability:>18.12f} "
            f"{aer_probability:>18.12f} "
            f"{difference:>18.12f}",
            flush=True,
        )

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
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    differences = [
        row["absolute_difference"]
        for row in results
    ]

    max_difference = max(differences)

    print("\nVALIDATION SUMMARY")
    print("-" * 70)
    print(f"Circuits tested: {len(results)}")
    print(f"Maximum absolute difference: {max_difference:.12e}")

    if max_difference < 1e-10:
        print("RESULT: CIRCUIT VALIDATION PASSED")
    else:
        print("RESULT: CIRCUIT VALIDATION NEEDS INVESTIGATION")

    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
