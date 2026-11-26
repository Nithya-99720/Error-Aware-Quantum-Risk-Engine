
import unittest

from person2_quantum_engine.state_prep_loader import (
    load_state_preparation,
)
from person2_quantum_engine.payoff_oracle import (
    build_payoff_oracle,
)
from person2_quantum_engine.grover_operator import (
    build_grover_operator,
)
from person2_quantum_engine.iqae_sampling import (
    IQAESamplingError,
    sample_good_probability,
)


class TestIQAESampling(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        loaded = load_state_preparation(3)

        payoff = build_payoff_oracle(
            loaded,
            c_approx=0.1,
        )

        cls.grover = build_grover_operator(payoff)

    def test_measurement_counts_sum_to_shots(self):
        result = sample_good_probability(
            self.grover,
            iterations=0,
            shots=1000,
            seed=42,
        )

        self.assertEqual(
            result.good_counts + result.bad_counts,
            1000,
        )

        self.assertEqual(result.shots, 1000)

    def test_estimated_probability_is_valid(self):
        result = sample_good_probability(
            self.grover,
            iterations=1,
            shots=1000,
            seed=42,
        )

        self.assertGreaterEqual(
            result.estimated_probability,
            0.0,
        )

        self.assertLessEqual(
            result.estimated_probability,
            1.0,
        )

    def test_measurement_agrees_with_ideal_probability(self):
        result = sample_good_probability(
            self.grover,
            iterations=0,
            shots=10000,
            seed=42,
        )

        expected = self.grover.raw_probability

        # Allow statistical sampling variation.
        self.assertLess(
            abs(result.estimated_probability - expected),
            0.03,
        )

    def test_invalid_shots_are_rejected(self):
        for shots in (0, -1, 1.5, True):
            with self.subTest(shots=shots):
                with self.assertRaises(IQAESamplingError):
                    sample_good_probability(
                        self.grover,
                        shots=shots,
                    )

    def test_invalid_iterations_are_rejected(self):
        for iterations in (-1, 1.5, True):
            with self.subTest(iterations=iterations):
                with self.assertRaises(IQAESamplingError):
                    sample_good_probability(
                        self.grover,
                        iterations=iterations,
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
