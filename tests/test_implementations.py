import unittest
from unittest.mock import patch

import numpy as np

from kaprekar.arithmetic import (
    kaprekar_iterations_arithmetic,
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
    def test_arithmetic_iteration_counts_for_all_eligible_starts(self):
        for value in range(1000, 10000):
            if len(set(str(value))) == 1:
                continue
            with self.subTest(value=value):
                self.assertEqual(
                    kaprekar_iterations_arithmetic(value),
                    kaprekar_iterations(kaprekar_sequence(value)),
                )

    def test_arithmetic_iteration_counts_reject_invalid_starts(self):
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
                    kaprekar_iterations_arithmetic(value)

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

    def test_invalid_seed_is_rejected_without_mutating_cache(self):
        invalid_caches = [
            {},
            {3524: 3},
            {KAPREKARS_CONSTANT: 1},
            {KAPREKARS_CONSTANT: -1},
            {KAPREKARS_CONSTANT: False},
            {KAPREKARS_CONSTANT: True},
            {KAPREKARS_CONSTANT: 0.0},
            {KAPREKARS_CONSTANT: "0"},
            {KAPREKARS_CONSTANT: None},
        ]

        for cache in invalid_caches:
            for value in [3524, KAPREKARS_CONSTANT]:
                with self.subTest(cache=cache, value=value):
                    original = cache.copy()

                    with self.assertRaisesRegex(ValueError, "fixed-point seed"):
                        kaprekar_iterations_remaining(value, cache)

                    self.assertEqual(cache, original)

    def test_python_and_numpy_integer_zero_seeds_are_accepted(self):
        for seed in [0, np.int64(0)]:
            with self.subTest(seed_type=type(seed).__name__):
                cache = {KAPREKARS_CONSTANT: seed}
                self.assertEqual(kaprekar_iterations_remaining(3524, cache), 3)
                self.assertEqual(cache[KAPREKARS_CONSTANT], 0)

    def test_fresh_cache_equivalence_for_all_eligible_starts(self):
        for value in range(1000, 10000):
            if len(set(str(value))) == 1:
                continue
            with self.subTest(value=value):
                cache = {KAPREKARS_CONSTANT: 0}
                self.assertEqual(
                    kaprekar_iterations_remaining(value, cache),
                    kaprekar_iterations(kaprekar_sequence(value)),
                )

    def test_reverse_order_cache_population(self):
        cache = {KAPREKARS_CONSTANT: 0}

        for value in range(9999, 999, -1):
            if len(set(str(value))) == 1:
                continue
            with self.subTest(value=value):
                self.assertEqual(
                    kaprekar_iterations_remaining(value, cache),
                    kaprekar_iterations(kaprekar_sequence(value)),
                )

    def test_populated_cache_invariants_and_repeated_hits(self):
        starts = [n for n in range(1000, 10000) if len(set(str(n))) > 1]
        expected = {
            n: kaprekar_iterations(kaprekar_sequence(n)) for n in starts
        }
        cache = {KAPREKARS_CONSTANT: 0}

        for value in starts:
            self.assertEqual(
                kaprekar_iterations_remaining(value, cache), expected[value]
            )

        self.assertEqual(set(cache), set(starts) | {999})
        self.assertEqual(len(cache), 8992)
        self.assertEqual(cache[KAPREKARS_CONSTANT], 0)
        self.assertEqual(cache[999], 4)

        for state, count in cache.items():
            with self.subTest(state=state):
                self.assertIsInstance(count, int)
                if state != KAPREKARS_CONSTANT:
                    self.assertEqual(count, 1 + cache[kaprekar_step(state)])

        original = cache.copy()
        with patch("kaprekar.memoised.kaprekar_step_arithmetic") as step:
            for value in reversed(starts):
                self.assertEqual(
                    kaprekar_iterations_remaining(value, cache), expected[value]
                )
            step.assert_not_called()
        self.assertEqual(cache, original)

    def test_known_counts_and_fixed_point_exception(self):
        for value, expected in [(6174, 0), (7641, 1), (3524, 3), (1000, 5)]:
            with self.subTest(value=value):
                self.assertEqual(
                    kaprekar_iterations_remaining(value, {KAPREKARS_CONSTANT: 0}),
                    expected,
                )

    def test_invalid_start_does_not_mutate_or_bypass_cache(self):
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
                cache = {KAPREKARS_CONSTANT: 0, 999: 4, 1111: 1}
                original = cache.copy()

                with self.assertRaises(exception):
                    kaprekar_iterations_remaining(value, cache)

                self.assertEqual(cache, original)
