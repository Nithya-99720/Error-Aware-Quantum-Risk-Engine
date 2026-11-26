
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

print("Creating minimal Grover-like circuit...", flush=True)

qc = QuantumCircuit(5)

# Apply Hadamard gates to create a superposition.
qc.h([0, 1, 2])

# Simple multi-controlled phase operation.
qc.h(4)
qc.mcx([0, 1, 2, 3], 4)
qc.h(4)

qc.save_statevector()

print("Circuit created.", flush=True)

simulator = AerSimulator(
    method="statevector",
    max_parallel_threads=1,
    max_parallel_experiments=1,
)

print("Transpiling...", flush=True)

compiled = transpile(
    qc,
    simulator,
    optimization_level=0,
)

print("Running Aer...", flush=True)

result = simulator.run(compiled, shots=1).result()

print("Aer completed successfully.", flush=True)
print("Statevector size:", len(result.get_statevector()))

