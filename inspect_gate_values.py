
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import LinearAmplitudeFunctionGate
from qiskit.quantum_info import Statevector

from person2_quantum_engine.state_prep_loader import load_state_preparation

n = 8
loaded = load_state_preparation(n)

prices = np.asarray(loaded.grid_prices, dtype=float)
strike = float(loaded.strike)
scale = float(np.max(np.maximum(prices - strike, 0)))

gate = LinearAmplitudeFunctionGate(
    num_state_qubits=n,
    slope=[0.0, 1.0],
    offset=[0.0, float(prices[0] - strike)],
    domain=(float(prices[0]), float(prices[-1])),
    image=(0.0, scale),
    rescaling_factor=0.1,
    breakpoints=[strike],
)

print("Index | Price | Exact scaled payoff | Raw probability | Postprocessed payoff")

for index in [0, 64, 127, 128, 192, 255]:
    circuit = QuantumCircuit(n + 2)

    for q in range(n):
        if (index >> q) & 1:
            circuit.x(q)

    circuit.append(gate, range(n + 2))

    state = Statevector.from_instruction(circuit)
    probs = np.abs(state.data) ** 2
    basis = np.arange(len(probs), dtype=np.uint64)

    raw = float(probs[((basis >> n) & 1).astype(bool)].sum())
    processed = float(gate.post_processing(raw))

    exact = max(prices[index] - strike, 0.0)

    print(
        f"{index:5d} | {prices[index]:10.3f} | "
        f"{exact / scale:.8f} | {raw:.8f} | {processed:.4f}"
    )
