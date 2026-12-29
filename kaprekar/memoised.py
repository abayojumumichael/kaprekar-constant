from kaprekar.arithmetic import kaprekar_step_arithmetic
from kaprekar.reference import validate_input


def iterations_remaining(
    n: int,
    cache: dict[int, int]
) -> int:
    if n in cache:
        return cache[n]

    successor = kaprekar_step_arithmetic(n)
    cache[n] = iterations_remaining(successor, cache) + 1
    return cache[n]


def kaprekar_iterations_remaining(
    n: int,
    cache: dict[int, int]
) -> int:
    validate_input(n)
    return iterations_remaining(n, cache)
    