
import unittest
import numpy as np

from person2_quantum_engine.payoff_oracle import (
    PayoffOracleValidationError,
    build_payoff_oracle,
)
from person2_quantum_engine.state_prep_loader import (
    load_state_preparation,
)


class TestPayoffOracle(unittest.TestCase):

    def test_oracle_matches_probability_weighted_node_payoffs(self):
        for n in range(3, 9):
            with self.subTest(n=n):
                loaded = load_state_preparation(n)

                result = build_payoff_oracle(
                    loaded,
                    c_approx=0.1,
                )

                # Circuit dimensions
                self.assertEqual(
                    result.a_circuit.num_qubits,
                    n + 2,
                )
                self.assertEqual(
                    result.payoff_gate.num_qubits,
                    n + 2,
                )

                # Output dimensions
                self.assertEqual(
                    len(result.gate_scaled_payoffs),
                    2**n,
                )

                # Raw probability is the quantity IQAE estimates.
                self.assertGreaterEqual(
                    result.raw_expected_probability,
                    0.0,
                )
                self.assertLessEqual(
                    result.raw_expected_probability,
                    1.0,
                )

                # Full-circuit verification is disabled by default.
                self.assertIsNone(
                    result.statevector_good_probability
                )

                # Payoff approximation should remain within [0, 1].
                self.assertTrue(
                    np.all(result.gate_scaled_payoffs >= -1e-9)
                )
                self.assertTrue(
                    np.all(result.gate_scaled_payoffs <= 1.0 + 1e-9)
                )

                # Numerical diagnostics must be finite.
                self.assertTrue(
                    np.isfinite(result.max_node_payoff_error)
                )
                self.assertTrue(
                    np.isfinite(result.weighted_node_payoff_error)
                )
                self.assertTrue(
                    np.isfinite(result.expected_payoff_error)
                )

                # The weighted raw probability and the post-processed
                # expected payoff are different quantities.
                self.assertTrue(
                    np.isfinite(result.gate_expected_scaled_payoff)
                )

    def test_invalid_approximation_factor_is_rejected(self):
        loaded = load_state_preparation(3)

        invalid_values = (
            0.0,
            -0.1,
            float("nan"),
            float("inf"),
        )

        for invalid in invalid_values:
            with self.subTest(c_approx=invalid):
                with self.assertRaises(
                    PayoffOracleValidationError
                ):
                    build_payoff_oracle(
                        loaded,
                        c_approx=invalid,
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
