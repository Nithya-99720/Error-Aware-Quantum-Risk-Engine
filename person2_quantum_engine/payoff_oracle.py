
"""European-call payoff amplitude oracle for the NIFTY risk-engine project.

Qubit layout:
    q[0] ... q[n-1] : price-grid state register
    q[n]             : objective qubit
    q[n+1]           : comparator ancilla

The objective-qubit probability is the raw amplitude probability.
Qiskit's post_processing() converts it into the approximated payoff.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import LinearAmplitudeFunctionGate
from qiskit.quantum_info import Statevector


class PayoffOracleValidationError(ValueError):
    """Raised when grid data cannot define a valid payoff amplitude oracle."""


@dataclass(frozen=True)
class PayoffOracleResult:
    """Payoff oracle and diagnostics for one state-preparation configuration."""

    n: int
    strike: float
    payoff_scale: float
    c_approx: float
    payoff_gate: Any
    a_circuit: QuantumCircuit
    exact_payoffs: np.ndarray
    exact_scaled_payoffs: np.ndarray
    gate_scaled_payoffs: np.ndarray
    exact_expected_scaled_payoff: float
    gate_expected_scaled_payoff: float
    raw_expected_probability: float
    statevector_good_probability: float | None
    max_node_payoff_error: float
    weighted_node_payoff_error: float
    expected_payoff_error: float


def _objective_probability(
    statevector: Statevector,
    objective_qubit: int,
) -> float:
    """Return probability that the selected qubit is measured as 1."""

    probabilities = np.abs(statevector.data) ** 2

    basis_indices = np.arange(
        probabilities.size,
        dtype=np.uint64,
    )

    good = (
        (basis_indices >> objective_qubit) & 1
    ).astype(bool)

    return float(probabilities[good].sum())


def _probabilities_for_all_basis_indices(
    gate: Any,
    n: int,
) -> np.ndarray:
    """Evaluate objective probabilities for all basis inputs in one simulation."""

    num_states = 2**n
    circuit = QuantumCircuit(n + 2)

    # Prepare an equal superposition of all price-grid indices.
    for qubit in range(n):
        circuit.h(qubit)

    circuit.append(
        gate,
        list(range(n + 2)),
    )

    state = Statevector.from_instruction(circuit)
    probabilities = np.abs(state.data) ** 2

    # Qiskit uses little-endian qubit indexing.
    basis_indices = np.arange(
        probabilities.size,
        dtype=np.uint64,
    )

    objective_is_one = (
        (basis_indices >> n) & 1
    ).astype(bool)

    # Retain probabilities where the objective qubit is 1.
    state_indices = basis_indices & (num_states - 1)

    good_probabilities = np.bincount(
        state_indices[objective_is_one],
        weights=probabilities[objective_is_one],
        minlength=num_states,
    )

    # Each input basis state initially has probability 1 / num_states.
    return good_probabilities * num_states


def build_payoff_oracle(
    loaded_state: Any,
    *,
    c_approx: float = 0.1,
    verify_full_circuit: bool = False,
) -> PayoffOracleResult:
    """Build A = payoff-rotation after state preparation.

    Parameters
    ----------
    loaded_state:
        LoadedStatePreparation returned by load_state_preparation().

    c_approx:
        Positive Taylor rescaling factor passed to Qiskit's
        LinearAmplitudeFunctionGate.

    verify_full_circuit:
        If True, simulate the complete A circuit and verify its
        objective-qubit probability against the weighted raw probability.
        Disabled by default to avoid unnecessary simulation cost.

    Returns
    -------
    PayoffOracleResult
        Complete A circuit and payoff approximation diagnostics.
    """

    # ---------------------------------------------------------
    # 1. Validate approximation factor
    # ---------------------------------------------------------

    if not np.isfinite(c_approx) or c_approx <= 0:
        raise PayoffOracleValidationError(
            "c_approx must be a finite positive number."
        )

    # ---------------------------------------------------------
    # 2. Extract state-preparation information
    # ---------------------------------------------------------

    n = int(loaded_state.n)

    prices = np.asarray(
        loaded_state.grid_prices,
        dtype=float,
    )

    probabilities = np.asarray(
        loaded_state.target_probabilities,
        dtype=float,
    )

    strike = float(loaded_state.strike)

    expected_size = 2**n

    if prices.ndim != 1 or prices.size != expected_size:
        raise PayoffOracleValidationError(
            f"Expected {expected_size} one-dimensional grid prices for n={n}."
        )

    if probabilities.ndim != 1 or probabilities.size != expected_size:
        raise PayoffOracleValidationError(
            f"Expected {expected_size} one-dimensional probabilities for n={n}."
        )

    if (
        not np.all(np.isfinite(prices))
        or not np.all(np.isfinite(probabilities))
    ):
        raise PayoffOracleValidationError(
            "Grid prices and probabilities must be finite."
        )

    if np.any(np.diff(prices) <= 0):
        raise PayoffOracleValidationError(
            "Grid prices must be strictly increasing."
        )

    if (
        np.any(probabilities < 0)
        or not np.isclose(probabilities.sum(), 1.0, atol=1e-9)
    ):
        raise PayoffOracleValidationError(
            "Probabilities must be nonnegative and sum to 1."
        )

    if not (prices[0] < strike < prices[-1]):
        raise PayoffOracleValidationError(
            "Strike must lie strictly inside the price grid."
        )

    # ---------------------------------------------------------
    # 3. Validate uniform grid spacing
    # ---------------------------------------------------------

    increments = np.diff(prices)

    if not np.allclose(
        increments,
        increments[0],
        rtol=1e-9,
        atol=1e-8,
    ):
        raise PayoffOracleValidationError(
            "LinearAmplitudeFunctionGate requires a uniformly "
            "spaced price grid."
        )

    # ---------------------------------------------------------
    # 4. Calculate exact European-call payoffs
    # ---------------------------------------------------------

    payoffs = np.maximum(
        prices - strike,
        0.0,
    )

    payoff_scale = float(payoffs.max())

    if not np.isfinite(payoff_scale) or payoff_scale <= 0:
        raise PayoffOracleValidationError(
            "Payoff scale must be positive."
        )

    scaled_payoffs = payoffs / payoff_scale

    # ---------------------------------------------------------
    # 5. Construct piecewise-linear payoff amplitude gate
    # ---------------------------------------------------------

    # Segment 1:
    #     f(S) = 0
    #
    # Segment 2:
    #     f(S) = 1 * (S - strike) + 0
    #
    # The second segment starts at the strike breakpoint.
    # Its local offset is therefore zero.

    payoff_gate = LinearAmplitudeFunctionGate(
        num_state_qubits=n,
        slope=[0.0, 1.0],
        offset=[0.0, 0.0],
        domain=(
            float(prices[0]),
            float(prices[-1]),
        ),
        image=(
            0.0,
            payoff_scale,
        ),
        rescaling_factor=float(c_approx),
        breakpoints=[strike],
        label="CallPayoff",
    )

    # ---------------------------------------------------------
    # 6. Evaluate raw objective probabilities
    # ---------------------------------------------------------

    # One simulation evaluates all 2**n basis-state inputs.
    raw_gate_probabilities = (
        _probabilities_for_all_basis_indices(
            payoff_gate,
            n,
        )
    )

    # ---------------------------------------------------------
    # 7. Apply Qiskit's post-processing
    # ---------------------------------------------------------

    # The raw objective probability is not the payoff itself.
    # Qiskit's post_processing() converts it into the
    # approximated piecewise-linear payoff value.

    gate_payoffs = np.asarray(
        [
            payoff_gate.post_processing(float(p))
            for p in raw_gate_probabilities
        ],
        dtype=float,
    )

    gate_scaled_payoffs = gate_payoffs / payoff_scale

    # ---------------------------------------------------------
    # 8. Construct complete A circuit
    # ---------------------------------------------------------

    a_circuit = QuantumCircuit(
        n + 2,
        name=f"A_call_n{n}",
    )

    a_circuit.compose(
        loaded_state.circuit,
        qubits=list(range(n)),
        inplace=True,
    )

    a_circuit.append(
        payoff_gate,
        list(range(n + 2)),
    )

    # ---------------------------------------------------------
    # 9. Calculate weighted raw probability
    # ---------------------------------------------------------

    raw_expected_probability = float(
        np.dot(
            probabilities,
            raw_gate_probabilities,
        )
    )

    # Full-circuit verification is optional because it requires
    # another Statevector simulation.

    statevector_good_probability = None

    if verify_full_circuit:
        full_state = Statevector.from_instruction(a_circuit)

        statevector_good_probability = _objective_probability(
            full_state,
            n,
        )

        if not np.isclose(
            statevector_good_probability,
            raw_expected_probability,
            rtol=0.0,
            atol=1e-9,
        ):
            raise PayoffOracleValidationError(
                "Complete A-circuit probability does not match "
                "the probability-weighted raw payoff-gate probability. "
                f"Statevector={statevector_good_probability:.12e}, "
                f"weighted raw probability={raw_expected_probability:.12e}"
            )

    # ---------------------------------------------------------
    # 10. Calculate numerical approximation diagnostics
    # ---------------------------------------------------------

    exact_expected = float(
        np.dot(
            probabilities,
            scaled_payoffs,
        )
    )

    gate_expected = float(
        np.dot(
            probabilities,
            gate_scaled_payoffs,
        )
    )

    max_node_error = float(
        np.max(
            np.abs(
                gate_scaled_payoffs - scaled_payoffs
            )
        )
    )

    weighted_node_error = float(
        np.dot(
            probabilities,
            np.abs(
                gate_scaled_payoffs - scaled_payoffs
            ),
        )
    )

    expected_error = float(
        abs(
            gate_expected - exact_expected
        ) * payoff_scale
    )

    # ---------------------------------------------------------
    # 11. Return result and diagnostics
    # ---------------------------------------------------------

    return PayoffOracleResult(
    n=n,
    strike=strike,
    payoff_scale=payoff_scale,
    c_approx=float(c_approx),
    payoff_gate=payoff_gate,
    a_circuit=a_circuit,
    exact_payoffs=payoffs,
    exact_scaled_payoffs=scaled_payoffs,
    gate_scaled_payoffs=gate_scaled_payoffs,
    exact_expected_scaled_payoff=exact_expected,
    gate_expected_scaled_payoff=gate_expected,
    raw_expected_probability=raw_expected_probability,
    statevector_good_probability=statevector_good_probability,
    max_node_payoff_error=max_node_error,
    weighted_node_payoff_error=weighted_node_error,
    expected_payoff_error=expected_error,
)
