"""Regression tests for the core routines and complete starting population."""

import unittest

import numpy as np

from kaprekar.reference import (
    KAPREKARS_CONSTANT,
    generate_dataset,
    kaprekar_iterations,
    kaprekar_sequence,
    kaprekar_step,
    validate_input,
)


class ValidateInputTests(unittest.TestCase):
    def test_accepts_eligible_starting_integers(self):
        for value in [1000, 1001, 3524, 6174, 9998, np.int64(3524)]:
            with self.subTest(value=value):
                self.assertIsNone(validate_input(value))

    def test_rejects_non_integer_types_and_booleans(self):
        for value in [1234.0, 1234.5, "1234", None, True, False]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "Input must be an integer"):
                    validate_input(value)

    def test_rejects_out_of_range_integers(self):
        for value in [-1, 0, 999, 10000]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "four-digit number"):
                    validate_input(value)

    def test_rejects_all_repeated_digit_starting_integers(self):
        for value in [1111 * digit for digit in range(1, 10)]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "two distinct digits"):
                    validate_input(value)


class KaprekarStepTests(unittest.TestCase):
    def test_known_subtractions(self):
        for value, expected in [(3524, 3087), (3087, 8352), (8352, 6174)]:
            with self.subTest(value=value):
                self.assertEqual(kaprekar_step(value), expected)

    def test_fixed_point(self):
        self.assertEqual(kaprekar_step(KAPREKARS_CONSTANT), KAPREKARS_CONSTANT)

    def test_zero_pads_intermediate_values(self):
        self.assertEqual(kaprekar_step(1000), 999)
        self.assertEqual(kaprekar_step(999), 8991)

    def test_step_accepts_repeated_digits_and_zero(self):
        # Starting-value restrictions do not apply to the single-step primitive.
        self.assertEqual(kaprekar_step(1111), 0)
        self.assertEqual(kaprekar_step(0), 0)


class KaprekarSequenceTests(unittest.TestCase):
    def test_known_convergence_sequence(self):
        self.assertEqual(kaprekar_sequence(3524), [3524, 3087, 8352, 6174])

    def test_fixed_point_has_no_transitions(self):
        self.assertEqual(kaprekar_sequence(KAPREKARS_CONSTANT), [6174])

    def test_sequence_with_leading_zero_intermediate(self):
        self.assertEqual(
            kaprekar_sequence(1000), [1000, 999, 8991, 8082, 8532, 6174]
        )

    def test_accepts_numpy_integer(self):
        self.assertEqual(kaprekar_sequence(np.int64(3524)), [3524, 3087, 8352, 6174])

    def test_rejects_invalid_starting_values(self):
        invalid_cases = [
            (999, ValueError),
            (10000, ValueError),
            (1111, ValueError),
            (9999, ValueError),
            (1234.5, TypeError),
            ("1234", TypeError),
            (None, TypeError),
            (True, TypeError),
        ]
        for value, exception in invalid_cases:
            with self.subTest(value=value):
                with self.assertRaises(exception):
                    kaprekar_sequence(value)


class KaprekarIterationsTests(unittest.TestCase):
    def test_counts_transitions_including_zero_step_case(self):
        for sequence, expected in [
            ([6174], 0),
            ([3524, 3087, 8352, 6174], 3),
            ([1000, 999, 8991, 8082, 8532, 6174], 5),
        ]:
            with self.subTest(sequence=sequence):
                self.assertEqual(kaprekar_iterations(sequence), expected)


class GenerateDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_dataset()

    def test_columns(self):
        self.assertEqual(
            list(self.df.columns), ["initial_number", "sequence", "iterations"]
        )

    def test_complete_population_in_ascending_order(self):
        expected = set(range(1000, 10000)) - {
            1111 * digit for digit in range(1, 10)
        }
        self.assertEqual(len(self.df), 8991)
        self.assertTrue(self.df["initial_number"].is_unique)
        self.assertEqual(self.df["initial_number"].tolist(), sorted(expected))

    def test_stored_sequences_and_transition_counts(self):
        for row in self.df.itertuples(index=False):
            with self.subTest(initial_number=row.initial_number):
                self.assertEqual(row.sequence[0], row.initial_number)
                self.assertEqual(row.sequence[-1], KAPREKARS_CONSTANT)
                self.assertEqual(row.iterations, len(row.sequence) - 1)
                for current, successor in zip(row.sequence[:-1], row.sequence[1:]):
                    self.assertEqual(kaprekar_step(current), successor)

    def test_iteration_bounds(self):
        self.assertEqual(self.df["iterations"].min(), 0)
        self.assertEqual(self.df["iterations"].max(), 7)
        self.assertTrue(self.df["iterations"].between(0, 7).all())

    def test_iteration_frequency_regression(self):
        self.assertEqual(
            self.df["iterations"].value_counts().sort_index().to_dict(),
            {0: 1, 1: 356, 2: 519, 3: 2124, 4: 1124, 5: 1379, 6: 1508, 7: 1980},
        )


if __name__ == "__main__":
    unittest.main()
