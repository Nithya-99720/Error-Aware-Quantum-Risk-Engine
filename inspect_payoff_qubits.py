
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from person2_quantum_engine.state_prep_loader import load_state_preparation
from person2_quantum_engine.payoff_oracle import build_payoff_oracle

n = 8
loaded = load_state_preparation(n)
result = build_payoff_oracle(loaded, c_approx=0.1)

gate = result.payoff_gate
print("Gate qubit count:", gate.num_qubits)
print("Circuit qubit count:", result.a_circuit.num_qubits)

indices = [0, 64, 127, 128, 192, 255]

print("\nIndex | Exact payoff | q[n] probability | q[n+1] probability")

for index in indices:
    circuit = QuantumCircuit(n + 2)

    for q in range(n):
        if (index >> q) & 1:
            circuit.x(q)

    circuit.append(gate, range(n + 2))
    state = Statevector.from_instruction(circuit)
    probs = np.abs(state.data) ** 2

    basis = np.arange(len(probs), dtype=np.uint64)

    qn = probs[((basis >> n) & 1).astype(bool)].sum()
    qextra = probs[((basis >> (n + 1)) & 1).astype(bool)].sum()

    exact = result.exact_scaled_payoffs[index]

    print(
        f"{index:5d} | {exact:.8f} | "
        f"{qn:.8f} | {qextra:.8f}"
    )
