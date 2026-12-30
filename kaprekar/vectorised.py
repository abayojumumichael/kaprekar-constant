"""Batch iteration counts using NumPy digit extraction and dense-array lookup."""

import numpy as np

from .reference import KAPREKARS_CONSTANT
from .lookup import build_lookup_table

def extract_digits(numbers: np.ndarray) -> np.ndarray:
    """Return an (N, 4) array of digits in thousands-to-units order.

    Assumes a one-dimensional integer array of shape (N,) with values in
    [0, 9999]. Broadcasting supplies leading zeros, so 999 yields [0, 9, 9, 9].
    No validation or dtype normalisation is performed; the public counter
    supplies int64 inputs. The input array is not modified.
    """
    divisors = np.array([1000, 100, 10, 1])

    return (numbers[:, np.newaxis] // divisors) % 10


def vectorised_digit_differences(
        numbers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return outer and inner sorted-digit differences as two (N,) arrays.

    For each row's digits sorted as a >= b >= c >= d, return u = a - d
    and v = b - c. Each pair satisfies 0 <= v <= u <= 9; identical padded
    digits give (0, 0).

    Assumes a one-dimensional integer array with values in [0, 9999];
    no input validation is performed. The input array is not modified.
    """
    digits = extract_digits(numbers)
    sorted_digits = np.sort(digits, axis=1)
    outer_differences = sorted_digits[:, 3] - sorted_digits[:, 0]
    inner_differences = sorted_digits[:, 2] - sorted_digits[:, 1]
    return (outer_differences, inner_differences)


def build_lookup_array() -> np.ndarray:
    """Build a reusable (10, 10) int8 array indexed by digit differences.

    Copy the 54 counts from build_lookup_table() into entries [u, v] for
    1 <= u <= 9 and 0 <= v <= u. These counts include the first transition
    to 999 * u + 90 * v and fit in int8. Unused entries retain sentinel -1.

    Entry [6, 2] is 1; the public counter handles the initial fixed point
    6174 separately because it requires zero transitions. Construction
    builds the dictionary-backed table first; reuse the array across batches
    to avoid repeating preparation.
    """
    table = np.full((10, 10), -1, dtype=np.int8)
    lookup = build_lookup_table()

    for (u, v), iterations in lookup.items():
        table[u, v] = iterations

    return table


def kaprekar_iterations_vectorised(
        numbers: np.ndarray,
        table: np.ndarray,
) -> np.ndarray:
    """Return transitions to 6174 for a batch of eligible starting integers.

    Args:
        numbers: One-dimensional NumPy array of integer dtype, excluding
            booleans. Each value must be in [1000, 9999] and contain at least
            two distinct digits. An empty integer array is accepted.
        table: Complete (10, 10) count array from build_lookup_array(). Its
            shape, dtype and contents are trusted rather than validated.

    Returns:
        A new (N,) array in input order, with the table's dtype (normally int8).
        Starting at 6174 returns zero. An empty input produces an empty result.
        Neither the input array nor the lookup table is modified.

    Validation applies to the entire batch before lookup. Accepted values
    are converted to int64 for digit arithmetic, reusing the input storage
    where possible. Advanced indexing creates the result, so the fixed-point
    override does not change the reusable table.

    Raises:
        TypeError: If numbers has a non-integer dtype, including boolean.
        ValueError: If numbers is not one-dimensional, or any value is outside
            [1000, 9999] or has four identical digits.
    """
    if numbers.ndim != 1:
        raise ValueError("Input must be a one-dimensional array")
    if not np.issubdtype(numbers.dtype, np.integer):
        raise TypeError("Input must contain integers")
    if np.any((numbers < 1000) | (numbers > 9999)):
        raise ValueError("Input must contain four-digit numbers")

    numbers = numbers.astype(np.int64, copy=False)
    outer_difference, inner_difference = vectorised_digit_differences(numbers)

    if not np.all(outer_difference > 0):
        raise ValueError("Input must contain at least two distinct digits")

    iteration_counts = table[outer_difference, inner_difference]
    iteration_counts[numbers == KAPREKARS_CONSTANT] = 0

    return iteration_counts
