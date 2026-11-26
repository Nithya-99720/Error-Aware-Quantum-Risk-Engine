
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from person2_quantum_engine.state_prep_loader import (
    load_state_preparation,
)
from person2_quantum_engine.payoff_oracle import (
    build_payoff_oracle,
)


N = 3


def main():

    print("Building project circuits...", flush=True)

    loaded = load_state_preparation(N)
    payoff = build_payoff_oracle(
        loaded,
        c_approx=0.1,
    )

    A = payoff.a_circuit
    A_dagger = A.inverse(annotated=False)

    simulator = AerSimulator(
        method="statevector",
        max_parallel_threads=1,
        max_parallel_experiments=1,
    )

    for instruction_data in A_dagger.data:

        operation = instruction_data.operation
        name = operation.name

        print(
            f"\n========== Testing {name} ==========",
            flush=True,
        )

        test_circuit = QuantumCircuit(A.num_qubits)

        mapped_qubits = [
            test_circuit.qubits[
                A_dagger.find_bit(q).index
            ]
            for q in instruction_data.qubits
        ]

        decomposition = operation.definition

        if decomposition is None:
            raise RuntimeError(
                f"No decomposition available for {name}"
            )

        test_circuit.compose(
            decomposition,
            qubits=mapped_qubits,
            inplace=True,
        )

        print(
            "Initial decomposed operations:",
            test_circuit.count_ops(),
            flush=True,
        )

        # Recursively decompose composite instructions.
        print("Recursively decomposing...", flush=True)

        for level in range(10):

            before = test_circuit.count_ops()

            test_circuit = test_circuit.decompose()

            after = test_circuit.count_ops()

            print(
                f"Level {level + 1}: {after}",
                flush=True,
            )

            # Stop when decomposition no longer changes
            # the circuit's operation structure.
            if before == after:
                break

        test_circuit.measure_all()

        print("Transpiling...", flush=True)

        compiled = transpile(
            test_circuit,
            simulator,
            optimization_level=0,
        )

        print(
            "Final transpiled operations:",
            compiled.count_ops(),
            flush=True,
        )

        print("Running Aer...", flush=True)

        result = simulator.run(
            compiled,
            shots=100,
            seed_simulator=42,
        ).result()

        print("Aer execution completed.", flush=True)
        print("Counts:", result.get_counts(), flush=True)

    print("\nAll tests completed.", flush=True)


if __name__ == "__main__":
    main()
