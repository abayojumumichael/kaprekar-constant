"""Core four-digit Kaprekar routines and exhaustive dataset generation."""

from numbers import Integral

import pandas as pd

KAPREKARS_CONSTANT = 6174


def validate_input(n: int) -> None:
    """Validate a four-digit starting integer.

    Raises:
        TypeError: If n is not an integer or is a boolean.
        ValueError: If n is outside [1000, 9999] or has only one distinct digit.
    """
    if isinstance(n, bool) or not isinstance(n, Integral):
        raise TypeError("Input must be an integer")

    if not 1000 <= n <= 9999:
        raise ValueError("Input must be a four-digit number")

    if len(set(str(n))) == 1:
        raise ValueError("Input must contain at least two distinct digits")


def kaprekar_step(n: int) -> int:
    """Apply one step of Kaprekar's routine using four-digit zero padding.

    Assumes an integer between 0 and 9999 inclusive.
    Starting-value restrictions are checked by validate_input.
    """
    digits = sorted(f"{n:04d}")

    ascending = int("".join(digits))
    descending = int("".join(reversed(digits)))

    return descending - ascending


def kaprekar_sequence(n: int) -> list[int]:
    """Return the convergence sequence, including the start and 6174.

    Starting at 6174 returns [6174], representing zero transitions.

    Raises:
        TypeError: If n is not an integer or is a boolean.
        ValueError: If n is outside [1000, 9999] or has only one distinct digit.
    """
    validate_input(n)

    sequence = [n]
    successor = n

    while successor != KAPREKARS_CONSTANT:
        successor = kaprekar_step(successor)
        sequence.append(successor)

    return sequence


def kaprekar_iterations(sequence: list[int]) -> int:
    """Return the number of transitions in a non-empty sequence.

    Assumes the sequence includes its starting value.
    """
    return len(sequence) - 1


def kaprekar_iterations_reference(n: int) -> int:
    """Count transitions using the string-based step, without storing a sequence.

    No counts are memoised. Starting at 6174 returns zero, and each other
    eligible start is processed until it reaches the fixed point.

    Raises:
        TypeError: If n is not an integer or is a boolean.
        ValueError: If n is outside [1000, 9999] or has only one distinct digit.
    """
    validate_input(n)

    iterations = 0
    successor = n

    while successor != KAPREKARS_CONSTANT:
        successor = kaprekar_step(successor)
        iterations += 1

    return iterations


def generate_dataset() -> pd.DataFrame:
    """Return one row per eligible four-digit starting integer.

    Columns contain the starting integer, its complete sequence,
    and the number of transitions required to reach 6174.
    """
    rows = []

    for initial_number in range(1000, 10000):
        if len(set(str(initial_number))) == 1:
            continue

        sequence = kaprekar_sequence(initial_number)

        rows.append(
            {
                "initial_number": initial_number,
                "sequence": sequence,
                "iterations": kaprekar_iterations(sequence),
            }
        )

    return pd.DataFrame(rows)
