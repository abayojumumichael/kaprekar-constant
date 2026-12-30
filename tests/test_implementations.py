import unittest
from unittest.mock import patch

import numpy as np

from kaprekar.arithmetic import (
    digit_differences,
    kaprekar_iterations_arithmetic,
    kaprekar_sequence_arithmetic,
    kaprekar_step_arithmetic,
)
from kaprekar.lookup import build_lookup_table, kaprekar_iterations_lookup
from kaprekar.memoised import kaprekar_iterations_remaining
from kaprekar.reference import (
    KAPREKARS_CONSTANT,
    kaprekar_iterations,
    kaprekar_iterations_reference,
    kaprekar_sequence,
    kaprekar_step,
)
from kaprekar.vectorised import (
    build_lookup_array,
    kaprekar_iterations_vectorised,
)


class ReferenceEquivalenceTests(unittest.TestCase):
    def test_reference_counts_match_sequences_for_all_eligible_starts(self):
        for value in range(1000, 10000):
            if len(set(str(value))) == 1:
                continue
            with self.subTest(value=value):
                self.assertEqual(
                    kaprekar_iterations_reference(value),
                    kaprekar_iterations(kaprekar_sequence(value)),
                )

    def test_all_count_implementations_match_reference_exhaustively(self):
        starts = [n for n in range(1000, 10000) if len(set(str(n))) > 1]
        expected = [kaprekar_iterations_reference(n) for n in starts]
        cache = {KAPREKARS_CONSTANT: 0}
        table = build_lookup_table()
        lookup_array = build_lookup_array()

        results = {
            "Arithmetic": [kaprekar_iterations_arithmetic(n) for n in starts],
            "Memoised": [kaprekar_iterations_remaining(n, cache) for n in starts],
            "Lookup": [kaprekar_iterations_lookup(n, table) for n in starts],
            "Vectorised": kaprekar_iterations_vectorised(
                np.array(starts, dtype=np.int64), lookup_array
            ).tolist(),
        }
        for name, actual in results.items():
            with self.subTest(implementation=name):
                self.assertEqual(actual, expected)

    def test_known_counts_and_numpy_integer_input(self):
        for value, expected in [
            (6174, 0), (1234, 3), (3524, 3), (1000, 5), (7641, 1),
            (1004, 7), (np.int64(3524), 3),
        ]:
            with self.subTest(value=value):
                actual = kaprekar_iterations_reference(value)
                self.assertEqual(actual, expected)
                self.assertIs(type(actual), int)

    def test_validation_errors_are_consistent_across_implementations(self):
        cache = {KAPREKARS_CONSTANT: 0}
        table = build_lookup_table()
        lookup_array = build_lookup_array()
        implementations = {
            "Reference": kaprekar_iterations_reference,
            "Arithmetic": kaprekar_iterations_arithmetic,
            "Memoised": lambda n: kaprekar_iterations_remaining(n, cache),
            "Lookup": lambda n: kaprekar_iterations_lookup(n, table),
            "Vectorised": lambda n: kaprekar_iterations_vectorised(
                np.array([n]), lookup_array
            ),
        }
        invalid_cases = [
            (n, ValueError) for n in [-1, 0, 999, 10000]
        ]
        invalid_cases.extend((1111 * digit, ValueError) for digit in range(1, 10))
        invalid_cases.extend(
            (n, TypeError) for n in [1234.0, 1234.5, "1234", None, True, False]
        )
        for value, exception in invalid_cases:
            for name, implementation in implementations.items():
                with self.subTest(value=value, implementation=name):
                    with self.assertRaises(exception):
                        implementation(value)

    def test_reference_counter_uses_step_without_sequence_or_cache(self):
        with (
            patch(
                "kaprekar.reference.kaprekar_sequence",
                side_effect=AssertionError("counter must not construct a sequence"),
            ),
            patch("kaprekar.reference.kaprekar_step", wraps=kaprekar_step) as step,
        ):
            for _ in range(2):
                self.assertEqual(kaprekar_iterations_reference(3524), 3)
            self.assertEqual(step.call_count, 6)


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


class LookupEquivalenceTests(unittest.TestCase):
    def test_lookup_iterations_equivalence_for_all_eligible_starts(self):
        table = build_lookup_table()
        original = table.copy()

        for value in range(1000, 10000):
            if len(set(str(value))) == 1:
                continue
            with self.subTest(value=value):
                self.assertEqual(
                    kaprekar_iterations_lookup(value, table),
                    kaprekar_iterations(kaprekar_sequence(value)),
                )

        self.assertEqual(table, original)

    def test_table_covers_reachable_pairs_with_correct_counts(self):
        table = build_lookup_table()
        expected_pairs = {
            digit_differences(n)
            for n in range(1000, 10000)
            if len(set(str(n))) > 1
        }
        self.assertEqual(len(table), 54)
        self.assertEqual(set(table), expected_pairs)
        self.assertNotIn((0, 0), table)

        for (outer, inner), count in table.items():
            with self.subTest(outer=outer, inner=inner):
                # Digits (outer, inner, 0, 0) realise this difference pair.
                representative = 1000 * outer + 100 * inner
                self.assertEqual(
                    count, kaprekar_iterations(kaprekar_sequence(representative))
                )

    def test_fixed_point_exception_for_shared_digit_differences(self):
        table = build_lookup_table()
        self.assertEqual(table[(6, 2)], 1)

        for value, expected in [(6174, 0), (7641, 1), (6200, 1)]:
            with self.subTest(value=value):
                self.assertEqual(digit_differences(value), (6, 2))
                self.assertEqual(kaprekar_iterations_lookup(value, table), expected)

        # The fixed point requires no lookup, even if its table entry is absent.
        self.assertEqual(kaprekar_iterations_lookup(6174, {}), 0)

    def test_known_counts_with_zero_padding_and_worst_case(self):
        table = build_lookup_table()
        for value, expected in [(1000, 5), (3524, 3), (1004, 7)]:
            with self.subTest(value=value):
                self.assertEqual(kaprekar_iterations_lookup(value, table), expected)

    def test_numpy_integer_starts_match_reference_counts(self):
        table = build_lookup_table()
        for value in [1000, 3524, 6174, 7641, 9998]:
            with self.subTest(value=value):
                self.assertEqual(
                    kaprekar_iterations_lookup(np.int64(value), table),
                    kaprekar_iterations(kaprekar_sequence(value)),
                )

    def test_invalid_starts_are_rejected_without_mutating_table(self):
        table = build_lookup_table()
        original = table.copy()
        invalid_cases = [
            (value, ValueError) for value in [-1, 0, 999, 10000]
        ]
        invalid_cases.extend(
            (1111 * digit, ValueError) for digit in range(1, 10)
        )
        invalid_cases.extend(
            (value, TypeError)
            for value in [1234.0, 1234.5, "1234", None, True, False]
        )

        for value, exception in invalid_cases:
            with self.subTest(value=value, value_type=type(value).__name__):
                with self.assertRaises(exception):
                    kaprekar_iterations_lookup(value, table)
                self.assertEqual(table, original)

    def test_missing_pair_raises_without_mutating_table(self):
        table = build_lookup_table()
        pair = digit_differences(3524)
        del table[pair]
        original = table.copy()

        with self.assertRaises(KeyError) as raised:
            kaprekar_iterations_lookup(3524, table)

        self.assertEqual(raised.exception.args, (pair,))
        self.assertEqual(table, original)


class VectorisedEquivalenceTests(unittest.TestCase):
    def test_vectorised_equivalence(self):
        valid_inputs = [
            n for n in range(1000, 10000)
            if len(set(str(n))) > 1
        ]

        numbers = np.array(valid_inputs)
        table = build_lookup_array()
        expected = [kaprekar_iterations_arithmetic(n) for n in valid_inputs]

        actual = kaprekar_iterations_vectorised(numbers, table)

        np.testing.assert_array_equal(actual, expected)

    def test_known_counts_include_fixed_point(self):
        numbers = np.array([1234, 6174])
        table = build_lookup_array()

        actual = kaprekar_iterations_vectorised(numbers, table)

        np.testing.assert_array_equal(actual, [3, 0])

    def test_rejects_repeated_digit_value_in_batch(self):
        numbers = np.array([1234, 1111])
        table = build_lookup_array()

        with self.assertRaises(ValueError):
            kaprekar_iterations_vectorised(numbers, table)

    def test_rejects_numbers_below_four_digit_range(self):
        numbers = np.array([999])
        table = build_lookup_array()

        with self.assertRaises(ValueError):
            kaprekar_iterations_vectorised(numbers, table)

    def test_rejects_numbers_above_four_digit_range(self):
        numbers = np.array([10000])
        table = build_lookup_array()

        with self.assertRaises(ValueError):
            kaprekar_iterations_vectorised(numbers, table)

    def test_rejects_non_integer_dtype(self):
        numbers = np.array([1234.5])
        table = build_lookup_array()

        with self.assertRaises(TypeError):
            kaprekar_iterations_vectorised(numbers, table)

    def test_rejects_multidimensional_input(self):
        numbers = np.array([[1234, 5678]])
        table = build_lookup_array()

        with self.assertRaises(ValueError):
            kaprekar_iterations_vectorised(numbers, table)
