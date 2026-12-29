"""Arithmetic digit extraction and convergence for four-digit Kaprekar states."""

from kaprekar.reference import KAPREKARS_CONSTANT, validate_input


def digit_differences(n: int) -> tuple[int, int]:
    digits = []

    for _ in range(4):
        n, digit = divmod(n, 10)
        digits.append(digit)

    digits.sort()

    d, c, b, a = digits

    return a - d, b - c



def kaprekar_step_arithmetic(n: int) -> int:
    """Apply one step to an integer in [0, 9999], without input validation.

    Exactly four digits are extracted, implicitly padding shorter values with
    leading zeros. Zero and repeated-digit states are valid for this primitive.
    For sorted digits a >= b >= c >= d, the subtraction is
    999 * (a - d) + 90 * (b - c).

    Callers must satisfy the input contract. Values outside this range are
    unsupported; starting-value restrictions belong to the sequence function.
    """
    u, v = digit_differences(n)
    return 999 * u + 90 * v


def kaprekar_sequence_arithmetic(n: int) -> list[int]:
    """Return the full convergence sequence using the arithmetic step.

    The starting value and terminal 6174 are included; starting at 6174
    therefore requires zero transitions. Validation and sequence construction
    follow the reference implementation, with only the step function changed.

    Raises:
        TypeError: If n is not an integer or is a boolean.
        ValueError: If n is outside [1000, 9999] or has only one distinct digit.
    """
    validate_input(n)

    sequence = [n]
    successor = n

    while successor != KAPREKARS_CONSTANT:
        successor = kaprekar_step_arithmetic(successor)
        sequence.append(successor)

    return sequence


def kaprekar_iterations_arithmetic(n: int) -> int:
    """Count transitions without storing a sequence; validate n as a starting value.

    Starting at 6174 returns zero. Invalid inputs raise TypeError or ValueError
    through the same validation used by the reference sequence implementation.
    """
    validate_input(n)

    iterations = 0
    successor = n

    while successor != KAPREKARS_CONSTANT:
        successor = kaprekar_step_arithmetic(successor)
        iterations += 1

    return iterations