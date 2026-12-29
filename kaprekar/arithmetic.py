"""Shared digit differences and arithmetic steps, sequences and iteration counts."""

from kaprekar.reference import KAPREKARS_CONSTANT, validate_input


def digit_differences(n: int) -> tuple[int, int]:
    """Return outer and inner differences from four zero-padded digits.

    For digits sorted as a >= b >= c >= d, return (a - d, b - c).
    The returned pair (u, v) satisfies 0 <= v <= u <= 9. States whose
    four padded digits are identical return (0, 0).

    Assumes an integer in [0, 9999]; no input validation is performed.
    Exactly four divmod operations implicitly supply leading zeros, so
    intermediate 999 is interpreted as 0999. Values outside the input
    contract are unsupported. Starting-value restrictions are checked by
    the public sequence, iteration-count and lookup functions.
    """
    digits = []

    for _ in range(4):
        n, digit = divmod(n, 10)
        digits.append(digit)

    digits.sort()

    d, c, b, a = digits

    return a - d, b - c

def kaprekar_step_arithmetic(n: int) -> int:
    """Apply one step to an integer in [0, 9999], without input validation.

    The shared digit_differences helper supplies (u, v) = (a - d, b - c)
    for sorted digits a >= b >= c >= d, using four-digit zero padding.
    Descending minus ascending is therefore 999 * u + 90 * v.
    Zero and repeated-digit states are valid for this primitive.

    Callers must satisfy the input contract. Values outside this range are
    unsupported. Public sequence and iteration-count functions validate starts.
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
