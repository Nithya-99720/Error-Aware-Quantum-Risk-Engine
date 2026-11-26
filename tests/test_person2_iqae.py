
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
from person2_quantum_engine.iqae import (
    IQAEError,
    run_iqae,
)


class TestCustomIQAE(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        loaded = load_state_preparation(3)

        payoff = build_payoff_oracle(
            loaded,
            c_approx=0.1,
        )

        cls.grover = build_grover_operator(payoff)

    def test_estimate_and_interval_are_valid(self):
        result = run_iqae(
            self.grover,
            epsilon=0.05,
            shots=3000,
            max_rounds=10,
            seed=42,
        )

        lower, upper = result.confidence_interval

        self.assertGreaterEqual(lower, 0.0)
        self.assertLessEqual(upper, 1.0)
        self.assertLessEqual(lower, upper)

        self.assertGreaterEqual(
            result.estimated_amplitude,
            lower,
        )
        self.assertLessEqual(
            result.estimated_amplitude,
            upper,
        )

    def test_interval_contains_known_ideal_amplitude(self):
        result = run_iqae(
            self.grover,
            epsilon=0.05,
            shots=3000,
            max_rounds=10,
            seed=42,
        )

        true_amplitude = self.grover.raw_probability
        lower, upper = result.confidence_interval

        self.assertLessEqual(
            lower,
            true_amplitude,
        )
        self.assertGreaterEqual(
            upper,
            true_amplitude,
        )

    def test_oracle_query_accounting(self):
        result = run_iqae(
            self.grover,
            epsilon=0.05,
            shots=1000,
            max_rounds=5,
            seed=42,
        )

        expected_queries = sum(
            round_result.shots
            * (2 * round_result.iterations + 1)
            for round_result in result.rounds
        )

        self.assertEqual(
            result.total_oracle_queries,
            expected_queries,
        )

        self.assertEqual(
            result.total_shots,
            sum(item.shots for item in result.rounds),
        )

    def test_confidence_level_is_preserved(self):
        result = run_iqae(
            self.grover,
            epsilon=0.05,
            shots=1000,
            max_rounds=5,
            seed=42,
        )

        self.assertAlmostEqual(
            result.confidence_level,
            0.95,
        )

    def test_invalid_parameters_are_rejected(self):
        invalid_cases = [
            {"epsilon": 0},
            {"epsilon": -0.1},
            {"epsilon": 0.5},
            {"alpha": 0},
            {"alpha": 1},
            {"shots": 0},
            {"shots": -1},
            {"shots": True},
            {"max_rounds": 0},
            {"max_grover_iterations": -1},
        ]

        for parameters in invalid_cases:
            with self.subTest(parameters=parameters):
                with self.assertRaises(IQAEError):
                    run_iqae(
                        self.grover,
                        **parameters,
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
