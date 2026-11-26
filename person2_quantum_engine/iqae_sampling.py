
"""Shot-based measurement utilities for IQAE.

Uses Qiskit's Statevector simulator to calculate ideal probabilities
and NumPy to generate finite-shot measurement outcomes.

This avoids requiring Qiskit Aer for ideal IQAE sampling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit.quantum_info import Statevector

from person2_quantum_engine.grover_operator import (
    GroverOperatorResult,
    build_amplified_circuit,
)


class IQAESamplingError(ValueError):
    """Raised for invalid IQAE sampling parameters."""


@dataclass(frozen=True)
class SamplingResult:
    """Measurement statistics for one Grover iteration count."""

    iterations: int
    shots: int
    good_counts: int
    bad_counts: int
    estimated_probability: float


def sample_good_probability(
    grover_result: GroverOperatorResult,
    *,
    iterations: int = 0,
    shots: int = 1000,
    seed: int | None = 42,
) -> SamplingResult:
    """Estimate objective-qubit probability using ideal shot sampling."""

    if (
        isinstance(iterations, bool)
        or not isinstance(iterations, int)
        or iterations < 0
    ):
        raise IQAESamplingError(
            "iterations must be a nonnegative integer."
        )

    if (
        isinstance(shots, bool)
        or not isinstance(shots, int)
        or shots <= 0
    ):
        raise IQAESamplingError(
            "shots must be a positive integer."
        )

    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int)
    ):
        raise IQAESamplingError(
            "seed must be an integer or None."
        )

    # Construct A|0> followed by k Grover iterations.
    circuit = build_amplified_circuit(
        grover_result,
        iterations=iterations,
    )

    # Simulate the complete ideal quantum circuit.
    statevector = Statevector.from_instruction(circuit)

    # Obtain the marginal probabilities of the objective qubit.
    objective_qubit = grover_result.n

    probabilities = statevector.probabilities(
        qargs=[objective_qubit]
    )

    ideal_probability = float(probabilities[1])

    # Generate finite-shot measurement outcomes.
    rng = np.random.default_rng(seed)

    good_counts = int(
        rng.binomial(shots, ideal_probability)
    )

    bad_counts = shots - good_counts

    estimated_probability = good_counts / shots

    return SamplingResult(
        iterations=iterations,
        shots=shots,
        good_counts=good_counts,
        bad_counts=bad_counts,
        estimated_probability=estimated_probability,
    )
