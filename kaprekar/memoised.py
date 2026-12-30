"""Memoised transition counts using arithmetic steps and shared convergence paths.

The caller owns and reuses a cache seeded with {6174: 0}. Recursive evaluation
stores remaining counts for visited states, including intermediate values
below 1000. The public counter validates starting values and the fixed-point
seed; other cached counts are trusted.
"""

from numbers import Integral

from kaprekar.arithmetic import kaprekar_step_arithmetic
from kaprekar.reference import KAPREKARS_CONSTANT, validate_input

def _iterations_remaining(n: int, cache: dict[int, int]) -> int:
    """Compute and cache counts for reachable states; assume a valid seed."""
    if n in cache:
        return cache[n]

    successor = kaprekar_step_arithmetic(n)
    cache[n] = _iterations_remaining(successor, cache) + 1
    return cache[n]


def kaprekar_iterations_remaining(n: int, cache: dict[int, int]) -> int:
    """Return the number of transitions required to reach 6174.

    The caller-owned cache must contain {6174: 0}, with an integer-zero
    seed excluding booleans. Invalid seeds are rejected rather than repaired.

    Newly computed counts, including intermediate states, are stored in
    the same dictionary. Existing cached counts are trusted to be correct;
    checking the seed does not validate the entire cache.

    Invalid starting values or seeds leave the cache unchanged.

    Raises:
        TypeError: If n is not an integer or is a boolean.
        ValueError: If n is not an eligible four-digit start, or the
            fixed-point seed is missing or invalid.
    """
    validate_input(n)

    seed = cache.get(KAPREKARS_CONSTANT)

    if (
        isinstance(seed, bool)
        or not isinstance(seed, Integral)
        or seed != 0
    ):
        raise ValueError("cache must contain the fixed-point seed {6174: 0}")

    return _iterations_remaining(n, cache)
