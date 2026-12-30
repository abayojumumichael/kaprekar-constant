import numpy as np

from .reference import KAPREKARS_CONSTANT
from .lookup import build_lookup_table

def extract_digits(numbers: np.ndarray) -> np.ndarray:
    divisors = np.array([1000, 100, 10, 1])

    return (numbers[:, np.newaxis] // divisors) % 10


def vectorised_digit_differences(
        numbers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    digits = extract_digits(numbers)
    sorted_digits = np.sort(digits, axis=1)
    outer_differences = sorted_digits[:, 3] - sorted_digits[:, 0]
    inner_differences = sorted_digits[:, 2] - sorted_digits[:, 1]
    return (outer_differences, inner_differences)


def build_lookup_array() -> np.ndarray:
    table = np.full((10, 10), -1, dtype=np.int8)
    lookup = build_lookup_table()

    for (u, v), iterations in lookup.items():
        table[u, v] = iterations

    return table


def kaprekar_iterations_vectorised(
        numbers: np.ndarray,
        table: np.ndarray,
) -> np.ndarray:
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
