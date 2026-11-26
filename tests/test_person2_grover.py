
import unittest
import numpy as np

from qiskit.quantum_info import Statevector

from person2_quantum_engine.state_prep_loader import (
    load_state_preparation,
)
from person2_quantum_engine.payoff_oracle import (
    build_payoff_oracle,
)
from person2_quantum_engine.grover_operator import (
    GroverOperatorValidationError,
    build_grover_operator,
    build_amplified_circuit,
)


class TestGroverOperator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        loaded = load_state_preparation(3)

        cls.payoff_result = build_payoff_oracle(
            loaded,
            c_approx=0.1,
        )

        cls.grover_result = build_grover_operator(
            cls.payoff_result
        )

    def test_grover_operator_dimensions(self):
        result = self.grover_result

        self.assertEqual(
            result.num_qubits,
            result.n + 2,
        )

        self.assertEqual(
            result.grover_operator.num_qubits,
            result.n + 2,
        )

        self.assertEqual(
            result.initial_circuit.num_qubits,
            result.n + 2,
        )

    def test_raw_probability_is_preserved(self):
        self.assertAlmostEqual(
            self.grover_result.raw_probability,
            self.payoff_result.raw_expected_probability,
            places=12,
        )

    def test_zero_iteration_circuit(self):
        circuit = build_amplified_circuit(
            self.grover_result,
            iterations=0,
        )

        self.assertEqual(
            circuit.num_qubits,
            self.grover_result.num_qubits,
        )

        self.assertEqual(
            circuit.count_ops(),
            self.grover_result.initial_circuit.count_ops(),
        )

    def test_positive_iteration_circuit(self):
        circuit = build_amplified_circuit(
            self.grover_result,
            iterations=2,
        )

        self.assertEqual(
            circuit.num_qubits,
            self.grover_result.num_qubits,
        )

        self.assertGreater(
            circuit.size(),
            self.grover_result.initial_circuit.size(),
        )

    def test_negative_iterations_are_rejected(self):
        with self.assertRaises(GroverOperatorValidationError):
            build_amplified_circuit(
                self.grover_result,
                iterations=-1,
            )

    def test_non_integer_iterations_are_rejected(self):
        with self.assertRaises(GroverOperatorValidationError):
            build_amplified_circuit(
                self.grover_result,
                iterations=1.5,
            )

    def test_amplified_probabilities_follow_grover_formula(self):
        """Verify simulated probabilities against the analytical formula."""

        n = self.grover_result.n
        objective_qubit = n

        a = self.grover_result.raw_probability

        theta = np.arcsin(np.sqrt(a))

        for k in range(4):
            with self.subTest(iterations=k):

                circuit = build_amplified_circuit(
                    self.grover_result,
                    iterations=k,
                )

                state = Statevector.from_instruction(circuit)

                probabilities = np.abs(state.data) ** 2

                basis_indices = np.arange(
                    probabilities.size,
                    dtype=np.uint64,
                )

                objective_is_one = (
                    (basis_indices >> objective_qubit) & 1
                ).astype(bool)

                simulated_probability = float(
                    probabilities[objective_is_one].sum()
                )

                expected_probability = float(
                    np.sin((2 * k + 1) * theta) ** 2
                )

                self.assertAlmostEqual(
                    simulated_probability,
                    expected_probability,
                    places=8,
                    msg=(
                        f"Mismatch at k={k}: "
                        f"simulated={simulated_probability}, "
                        f"expected={expected_probability}"
                    ),
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
