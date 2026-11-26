
"""Measure circuit resources for the quantum risk engine.

For each state-register size n = 3,...,8, this experiment
measures:

1. State-preparation circuit A
2. Payoff oracle
3. Grover operator Q

Both original and transpiled circuit metrics are recorded.

Transpilation basis:
    u, cx

This is an ideal logical-circuit resource experiment.
It does not simulate hardware noise or claim quantum advantage.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import pandas as pd
import qiskit

from qiskit import QuantumCircuit, transpile

from person2_quantum_engine.state_prep_loader import (
    load_state_preparation,
)

from person2_quantum_engine.payoff_oracle import (
    build_payoff_oracle,
)

from person2_quantum_engine.grover_operator import (
    build_grover_operator,
)


# ---------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------

MIN_STATE_QUBITS = 3
MAX_STATE_QUBITS = 8

C_APPROX = 0.1

BASIS_GATES = ["u", "cx"]
OPTIMIZATION_LEVEL = 1
TRANSPILE_SEED = 42

OUTPUT_DIR = Path("results") / "circuit_resources"


# ---------------------------------------------------------
# Circuit construction
# ---------------------------------------------------------

def make_circuit(component, name: str) -> QuantumCircuit:
    """Convert a QuantumCircuit or gate into a circuit."""

    if isinstance(component, QuantumCircuit):
        circuit = component.copy()
        circuit.name = name
        return circuit

    num_qubits = component.num_qubits

    circuit = QuantumCircuit(
        num_qubits,
        name=name,
    )

    circuit.append(
        component,
        list(range(num_qubits)),
    )

    return circuit


# ---------------------------------------------------------
# Resource measurement
# ---------------------------------------------------------

def measure_circuit_resources(
    circuit: QuantumCircuit,
    component_name: str,
    state_qubits: int,
) -> dict:
    """Measure original and transpiled circuit resources."""

    original_ops = circuit.count_ops()

    original_total_gates = sum(
        original_ops.values()
    )

    original_single_qubit_gates = sum(
        instruction.operation.num_qubits == 1
        for instruction in circuit.data
    )

    original_two_qubit_gates = sum(
        instruction.operation.num_qubits == 2
        for instruction in circuit.data
    )

    # -----------------------------------------------------
    # Transpile into a common gate basis
    # -----------------------------------------------------

    transpiled_circuit = transpile(
        circuit,
        basis_gates=BASIS_GATES,
        optimization_level=OPTIMIZATION_LEVEL,
        seed_transpiler=TRANSPILE_SEED,
    )

    transpiled_ops = transpiled_circuit.count_ops()

    transpiled_total_gates = sum(
        transpiled_ops.values()
    )

    transpiled_single_qubit_gates = sum(
        instruction.operation.num_qubits == 1
        for instruction in transpiled_circuit.data
    )

    transpiled_two_qubit_gates = sum(
        instruction.operation.num_qubits == 2
        for instruction in transpiled_circuit.data
    )

    return {
        "state_qubits": state_qubits,
        "component": component_name,

        # Original circuit
        "num_qubits": circuit.num_qubits,
        "original_depth": circuit.depth(),
        "original_total_gates": original_total_gates,
        "original_single_qubit_gates": (
            original_single_qubit_gates
        ),
        "original_two_qubit_gates": (
            original_two_qubit_gates
        ),
        "original_gate_counts": json.dumps({
            str(name): int(count)
            for name, count in original_ops.items()
        }),

        # Transpiled circuit
        "transpiled_depth": transpiled_circuit.depth(),
        "transpiled_total_gates": (
            transpiled_total_gates
        ),
        "transpiled_single_qubit_gates": (
            transpiled_single_qubit_gates
        ),
        "transpiled_two_qubit_gates": (
            transpiled_two_qubit_gates
        ),
        "transpiled_gate_counts": json.dumps({
            str(name): int(count)
            for name, count in transpiled_ops.items()
        }),

        # Transpilation configuration
        "basis_gates": ",".join(BASIS_GATES),
        "optimization_level": OPTIMIZATION_LEVEL,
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
    print("QUANTUM CIRCUIT RESOURCE ANALYSIS")
    print("=" * 75)

    print(f"Python version: {platform.python_version()}")
    print(f"Qiskit version: {qiskit.__version__}")

    print("\nExperiment configuration")
    print(
        f"State qubits: "
        f"{MIN_STATE_QUBITS} to {MAX_STATE_QUBITS}"
    )
    print(f"Payoff approximation c: {C_APPROX}")
    print(f"Transpilation basis: {BASIS_GATES}")
    print(f"Optimization level: {OPTIMIZATION_LEVEL}")
    print(f"Transpiler seed: {TRANSPILE_SEED}")

    all_results = []

    # -----------------------------------------------------
    # Run for each state-register size
    # -----------------------------------------------------

    for n in range(
        MIN_STATE_QUBITS,
        MAX_STATE_QUBITS + 1,
    ):

        print("\n" + "=" * 75)
        print(f"PROCESSING {n} STATE QUBITS")
        print("=" * 75)

        # -------------------------------------------------
        # 1. Load state preparation
        # -------------------------------------------------

        loaded_state = load_state_preparation(n)

        # -------------------------------------------------
        # 2. Build payoff oracle
        # -------------------------------------------------

        payoff = build_payoff_oracle(
            loaded_state,
            c_approx=C_APPROX,
        )

        # -------------------------------------------------
        # 3. Build Grover operator
        # -------------------------------------------------

        grover = build_grover_operator(payoff)

        # -------------------------------------------------
        # 4. Prepare component circuits
        # -------------------------------------------------

        components = {
            "state_preparation": make_circuit(
                payoff.a_circuit,
                "state_preparation",
            ),

            "payoff_oracle": make_circuit(
                payoff.payoff_gate,
                "payoff_oracle",
            ),

            "grover_operator": make_circuit(
                grover.grover_operator,
                "grover_operator",
            ),
        }

        # -------------------------------------------------
        # 5. Measure resources for each component
        # -------------------------------------------------

        for component_name, circuit in components.items():

            print(f"\nComponent: {component_name}")

            metrics = measure_circuit_resources(
                circuit,
                component_name,
                n,
            )

            all_results.append(metrics)

            print(
                f"Qubits: "
                f"{metrics['num_qubits']}"
            )

            print(
                f"Original depth: "
                f"{metrics['original_depth']}"
            )

            print(
                f"Original gates: "
                f"{metrics['original_total_gates']}"
            )

            print(
                f"Original two-qubit gates: "
                f"{metrics['original_two_qubit_gates']}"
            )

            print(
                f"Transpiled depth: "
                f"{metrics['transpiled_depth']}"
            )

            print(
                f"Transpiled gates: "
                f"{metrics['transpiled_total_gates']}"
            )

            print(
                f"Transpiled two-qubit gates: "
                f"{metrics['transpiled_two_qubit_gates']}"
            )

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    results_df = pd.DataFrame(all_results)

    csv_path = (
        OUTPUT_DIR / "circuit_resource_metrics.csv"
    )

    results_df.to_csv(
        csv_path,
        index=False,
    )

    # -----------------------------------------------------
    # Save metadata
    # -----------------------------------------------------

    metadata = {
        "python_version": platform.python_version(),
        "qiskit_version": qiskit.__version__,
        "minimum_state_qubits": MIN_STATE_QUBITS,
        "maximum_state_qubits": MAX_STATE_QUBITS,
        "c_approx": C_APPROX,
        "basis_gates": BASIS_GATES,
        "optimization_level": OPTIMIZATION_LEVEL,
        "transpile_seed": TRANSPILE_SEED,
        "components": [
            "state_preparation",
            "payoff_oracle",
            "grover_operator",
        ],
        "notes": [
            "Ideal logical-circuit resource measurements.",
            "No hardware noise is simulated.",
            "Transpiled metrics use the same basis for every circuit.",
            "Two-qubit gate counts are used as a logical entangling-gate metric.",
            "These measurements do not establish quantum advantage.",
        ],
    }

    metadata_path = (
        OUTPUT_DIR / "circuit_resource_metadata.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    # -----------------------------------------------------
    # Display summary
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL CIRCUIT RESOURCE SUMMARY")
    print("=" * 75)

    display_columns = [
        "state_qubits",
        "component",
        "num_qubits",
        "original_depth",
        "original_total_gates",
        "original_two_qubit_gates",
        "transpiled_depth",
        "transpiled_total_gates",
        "transpiled_two_qubit_gates",
    ]

    print(
        results_df[display_columns].to_string(
            index=False
        )
    )

    print("\nOutput files")
    print(csv_path)
    print(metadata_path)

    print("\nCircuit resource experiment completed.")


if __name__ == "__main__":
    main()
