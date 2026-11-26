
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

loaded = load_state_preparation(N)
payoff = build_payoff_oracle(loaded, c_approx=0.1)
grover = build_grover_operator(payoff)

simulator = AerSimulator(
    method="statevector",
    max_parallel_threads=1,
    max_parallel_experiments=1,
)

for k in [0, 1]:

    print(f"\n========== Testing k={k} ==========", flush=True)

    circuit = build_amplified_circuit(
        grover,
        iterations=k,
    )

    # Measure only the objective qubit.
    circuit.measure_all()

    print("Transpiling...", flush=True)

    compiled = transpile(
        circuit,
        simulator,
        optimization_level=0,
    )

    print("Running Aer...", flush=True)

    result = simulator.run(
        compiled,
        shots=1000,
        seed_simulator=42 + k,
    ).result()

    print("Aer execution completed.", flush=True)

    counts = result.get_counts()

    print("Counts:", counts, flush=True)

