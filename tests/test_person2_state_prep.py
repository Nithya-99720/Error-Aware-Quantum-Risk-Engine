"""Integration tests for Person 2's read-only Person 1 state-prep loader."""

import unittest

import numpy as np

from person2_quantum_engine.state_prep_loader import load_state_preparation


class TestPerson1StatePreparationIntegration(unittest.TestCase):

    def test_all_six_configurations_load_and_match_target(self):
        for n in range(3, 9):
            with self.subTest(n=n):
                loaded = load_state_preparation(n)
                self.assertEqual(loaded.circuit.num_qubits, n)
                self.assertEqual(len(loaded.grid_prices), 2**n)
                self.assertEqual(len(loaded.target_probabilities), 2**n)
                self.assertAlmostEqual(
                    float(loaded.target_probabilities.sum()), 1.0, places=10
                )
                np.testing.assert_allclose(
                    loaded.simulated_probabilities,
                    loaded.target_probabilities,
                    rtol=0.0,
                    atol=1e-9,
                )
                np.testing.assert_allclose(
                    loaded.loader_recorded_probabilities,
                    loaded.target_probabilities,
                    rtol=0.0,
                    atol=1e-9,
                )
                self.assertLessEqual(loaded.max_probability_error, 1e-9)

    def test_strike_metadata_is_consistent(self):
        for n in range(3, 9):
            with self.subTest(n=n):
                loaded = load_state_preparation(n)
                self.assertGreaterEqual(loaded.strike_index, 0)
                self.assertLess(loaded.strike_index, 2**n)
                self.assertAlmostEqual(
                    loaded.grid_prices[loaded.strike_index], loaded.strike, places=8
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
