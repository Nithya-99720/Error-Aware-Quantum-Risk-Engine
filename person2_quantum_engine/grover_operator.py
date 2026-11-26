
"""Grover operator and amplitude-amplification circuits.

For the NIFTY quantum risk-engine project.

Qubit layout:
    q[0] ... q[n-1] : price-grid state register
    q[n]             : objective qubit
    q[n+1]           : comparator ancilla

The Grover operator is:

    Q = A S0 A† Sf

where:
    A  : complete state preparation and payoff rotation
    Sf : phase flip of the objective-qubit good subspace
    S0 : reflection about the all-zero computational basis state
"""

from __future__ import annotations

from dataclasses import dataclass

from qiskit import QuantumCircuit

from person2_quantum_engine.payoff_oracle import PayoffOracleResult


class GroverOperatorValidationError(ValueError):
    """Raised when an invalid Grover operator is requested."""


@dataclass(frozen=True)
class GroverOperatorResult:
    """Grover operator and its associated amplitude information."""

    n: int
    num_qubits: int
    grover_operator: QuantumCircuit
    initial_circuit: QuantumCircuit
    raw_probability: float


def _apply_good_state_phase_flip(
    circuit: QuantumCircuit,
    objective_qubit: int,
) -> None:
    """Apply Sf: multiply states with objective qubit = 1 by -1."""

    circuit.z(objective_qubit)


def _apply_zero_state_reflection(
    circuit: QuantumCircuit,
    num_qubits: int,
) -> None:
    """Apply a phase flip to the all-zero computational basis state.

    This implements I - 2|0><0|. It differs from
    2|0><0| - I only by a global phase, which does not
    affect measurement probabilities.
    """

    # Convert the all-zero state into the all-one state.
    circuit.x(range(num_qubits))

    # Apply a multi-controlled Z using the final qubit as target.
    target = num_qubits - 1
    controls = list(range(num_qubits - 1))

    circuit.h(target)
    circuit.mcx(controls, target)
    circuit.h(target)

    # Restore the original computational basis.
    circuit.x(range(num_qubits))


def build_grover_operator(
    payoff_result: PayoffOracleResult,
) -> GroverOperatorResult:
    """Construct one Grover amplitude-amplification iteration.

    The circuit implements Q = A S0 A† Sf.

    QuantumCircuit instructions are appended in execution order:
        1. Sf
        2. A†
        3. S0
        4. A

    Parameters
    ----------
    payoff_result:
        Result returned by build_payoff_oracle().

    Returns
    -------
    GroverOperatorResult
        Grover operator and associated raw probability.
    """

    n = int(payoff_result.n)
    num_qubits = n + 2

    if payoff_result.a_circuit.num_qubits != num_qubits:
        raise GroverOperatorValidationError(
            "The A circuit must contain n + 2 qubits."
        )

    raw_probability = float(
        payoff_result.raw_expected_probability
    )

    if (
        not 0.0 <= raw_probability <= 1.0
    ):
        raise GroverOperatorValidationError(
            "Raw expected probability must lie in [0, 1]."
        )

    objective_qubit = n

    # Construct Q = A S0 A† Sf.
    grover = QuantumCircuit(
        num_qubits,
        name=f"Q_grover_n{n}",
    )

    # 1. Mark the good subspace.
    _apply_good_state_phase_flip(
        grover,
        objective_qubit,
    )

    # 2. Apply inverse state preparation and payoff rotation.
    inverse_a = payoff_result.a_circuit.inverse(
        annotated=False
    )

    grover.compose(
        inverse_a,
        inplace=True,
    )

    # 3. Reflect about the all-zero state.
    _apply_zero_state_reflection(
        grover,
        num_qubits,
    )

    # 4. Apply A again.
    grover.compose(
        payoff_result.a_circuit,
        inplace=True,
    )

    # The initial state is A|0...0>.
    initial_circuit = payoff_result.a_circuit.copy()

    return GroverOperatorResult(
        n=n,
        num_qubits=num_qubits,
        grover_operator=grover,
        initial_circuit=initial_circuit,
        raw_probability=raw_probability,
    )


def build_amplified_circuit(
    grover_result: GroverOperatorResult,
    iterations: int,
) -> QuantumCircuit:
    """Build A|0> followed by the requested number of Grover iterations.

    Parameters
    ----------
    grover_result:
        Result returned by build_grover_operator().

    iterations:
        Nonnegative number of Grover iterations.

    Returns
    -------
    QuantumCircuit
        Circuit preparing Q^iterations A|0>.
    """

    if (
        isinstance(iterations, bool)
        or not isinstance(iterations, int)
        or iterations < 0
    ):
        raise GroverOperatorValidationError(
            "iterations must be a nonnegative integer."
        )

    circuit = grover_result.initial_circuit.copy()

    for _ in range(iterations):
        circuit.compose(
            grover_result.grover_operator,
            inplace=True,
        )

    circuit.name = (
        f"amplified_n{grover_result.n}_k{iterations}"
    )

    return circuit
