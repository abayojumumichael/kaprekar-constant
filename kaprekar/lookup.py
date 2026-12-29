"""Iteration counts indexed by outer and inner sorted-digit differences.

For sorted digits a >= b >= c >= d, set u = a - d and v = b - c.
The next state is 999 * u + 90 * v. The 54 admissible pairs satisfy
1 <= u <= 9 and 0 <= v <= u, covering states with at least two distinct digits.
Their table entries include the first transition; the initial fixed point
6174 is handled separately because it requires zero transitions.
"""

from .arithmetic import digit_differences
from .memoised import _iterations_remaining
from .reference import KAPREKARS_CONSTANT, validate_input


def build_lookup_table() -> dict[tuple[int, int], int]:
    """Build the 54-entry table of transition counts for non-fixed-point starts.

    Each entry is one plus the remaining count from 999 * u + 90 * v.
    A shared memoised cache, seeded with {6174: 0}, avoids recomputing paths.
    The internal helper accepts intermediate states below 1000, including 0999,
    which are not eligible starting integers for the public counting functions.

    Entry (6, 2) is 1, including for other permutations of 6174's digits.
    The lookup function overrides that entry only when the start is 6174 itself.
    Build the table once and reuse it across queries.
    """
    table = {}
    cache = {KAPREKARS_CONSTANT: 0}

    for u in range(1, 10):
        for v in range(u + 1):
            successor = 999 * u + 90 * v
            table[(u, v)] = _iterations_remaining(successor, cache) + 1

    return table


def kaprekar_iterations_lookup(
    n: int,
    table: dict[tuple[int, int], int],
) -> int:
    """Return transitions to 6174 for an eligible four-digit starting integer.

    Expects a complete table of correct counts, as returned by build_lookup_table.
    Entries are trusted rather than validated, and queries do not modify the table.
    Starting at 6174 returns zero without consulting its digit-difference entry.

    Raises:
        TypeError: If n is not an integer or is a boolean.
        ValueError: If n is outside [1000, 9999] or has only one distinct digit.
        KeyError: If the required digit-difference pair is missing from the table.
    """
    validate_input(n)

    if n == KAPREKARS_CONSTANT:
        return 0

    return table[digit_differences(n)]
