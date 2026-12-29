import unittest

from kaprekar.arithmetic import (
    kaprekar_sequence_arithmetic,
    kaprekar_step_arithmetic,
)
from kaprekar.memoised import kaprekar_iterations_remaining
from kaprekar.reference import (
    KAPREKARS_CONSTANT,
    kaprekar_iterations,
    kaprekar_sequence,
    kaprekar_step,
)


class ArithmeticEquivalenceTests(unittest.TestCase):
    def test_arithmetic_step_equivalence(self):
        for value in range(10000):
            with self.subTest(value=value):
                self.assertEqual(
                    kaprekar_step_arithmetic(value),
                    kaprekar_step(value),
                )

    def test_arithmetic_sequence_equivalence_for_all_eligible_starts(self):
        for value in range(1000, 10000):
            if len(set(str(value))) == 1:
                continue
            with self.subTest(value=value):
                self.assertEqual(
                    kaprekar_sequence_arithmetic(value), kaprekar_sequence(value)
                )

    def test_arithmetic_sequence_known_cases(self):
        for value, expected in [
            (6174, [6174]),
            (3524, [3524, 3087, 8352, 6174]),
            (1000, [1000, 999, 8991, 8082, 8532, 6174]),
        ]:
            with self.subTest(value=value):
                self.assertEqual(kaprekar_sequence_arithmetic(value), expected)

    def test_arithmetic_sequence_rejects_invalid_starts(self):
        for value, exception in [
            (999, ValueError),
            (10000, ValueError),
            (1111, ValueError),
            (1234.5, TypeError),
            ("1234", TypeError),
            (None, TypeError),
            (True, TypeError),
        ]:
            with self.subTest(value=value):
                with self.assertRaises(exception):
                    kaprekar_sequence_arithmetic(value)


class MemoisedEquivalenceTests(unittest.TestCase):
    def test_memoised_iterations_equivalence_for_all_eligible_starts(self):
        cache = {KAPREKARS_CONSTANT: 0}

        for value in range(1000, 10000):
            if len(set(str(value))) == 1:
                continue
            with self.subTest(value=value):
                self.assertEqual(
                    kaprekar_iterations_remaining(value, cache),
                    kaprekar_iterations(kaprekar_sequence(value)),
                )
