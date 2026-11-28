"""Noisy circuit simulation (Aer density matrix) for the Grover-amplified payoff circuits.

Noise model: depolarizing error with parameter p on every two-qubit gate (cx) of the
circuit transpiled to {u, cx}; single-qubit gates and readout are noiseless, so the
study isolates the two-qubit-gate error rate that the plan (H5, Section 11) is about.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from person2_quantum_engine.grover_operator import build_amplified_circuit, build_grover_operator
from person2_quantum_engine.payoff_oracle import build_payoff_oracle
from person2_quantum_engine.state_prep_loader import load_state_preparation


def _decompose_fully(qc, max_levels=12):
    for _ in range(max_levels):
        before = dict(qc.count_ops())
        qc = qc.decompose()
        if dict(qc.count_ops()) == before:
            break
    return qc


@dataclass
class NoisyCircuits:
    n: int
    c: float
    a_raw: float
    cx_by_k: dict          # k -> CX count of the transpiled amplified circuit
    circuits: dict         # k -> transpiled circuit (with save_probabilities)

    @property
    def G_A(self) -> int:
        return self.cx_by_k[0]

    @property
    def G(self) -> float:
        ks = sorted(k for k in self.cx_by_k if k > 0)
        k1 = ks[0]
        return (self.cx_by_k[k1] - self.cx_by_k[0]) / k1


def build_noisy_circuits(n: int, c: float, ks) -> NoisyCircuits:
    ls = load_state_preparation(n)
    po = build_payoff_oracle(ls, c_approx=c)
    gr = build_grover_operator(po)
    circuits, cx = {}, {}
    for k in ks:
        qc = _decompose_fully(build_amplified_circuit(gr, k))
        t = transpile(qc, basis_gates=["u", "cx"], optimization_level=0, seed_transpiler=1)
        cx[k] = int(t.count_ops().get("cx", 0))
        t.save_probabilities([n], label="p")   # Aer instruction, appended after transpilation
        circuits[k] = t
    return NoisyCircuits(n, c, float(po.raw_expected_probability), cx, circuits)


def noisy_probability(circuit, p: float) -> float:
    nm = NoiseModel()
    if p > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cx"])
    sim = AerSimulator(method="density_matrix", noise_model=nm)
    res = sim.run(circuit, shots=1).result()
    return float(res.data(0)["p"][1])
