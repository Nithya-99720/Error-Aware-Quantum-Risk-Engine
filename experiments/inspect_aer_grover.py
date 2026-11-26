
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

print("Building project circuits...", flush=True)

loaded = load_state_preparation(N)
payoff = build_payoff_oracle(loaded, c_approx=0.1)
grover = build_grover_operator(payoff)

simulator = AerSimulator(
    method="statevector",
    max_parallel_threads=1,
    max_parallel_experiments=1,
)

for k in [0, 1]:

    print(f"\n========== k={k} ==========", flush=True)

    circuit = build_amplified_circuit(
        grover,
        iterations=k,
    )

    print("Original circuit:", flush=True)
    print("Qubits:", circuit.num_qubits, flush=True)
    print("Depth:", circuit.depth(), flush=True)
    print("Operations:", circuit.count_ops(), flush=True)

    circuit.save_statevector()

    print("Transpiling...", flush=True)

    compiled = transpile(
        circuit,
        simulator,
        optimization_level=0,
    )

    print("Transpiled circuit:", flush=True)
    print("Depth:", compiled.depth(), flush=True)
    print("Operations:", compiled.count_ops(), flush=True)
    print("Qubits:", compiled.num_qubits, flush=True)

    print("Inspection completed.", flush=True)

