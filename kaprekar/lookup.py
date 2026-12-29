from .reference import KAPREKARS_CONSTANT, validate_input
from .memoised import _iterations_remaining
from .arithmetic import digit_differences

def build_lookup_table() -> dict[tuple[int, int], int]:
    table = {}
    cache = {KAPREKARS_CONSTANT: 0}

    for u in range(1, 10):
        for v in range(u + 1):
            successor = 999 * u + 90 * v
            table[(u, v)] = _iterations_remaining(successor, cache) + 1

    return table


def kaprekar_iterations_lookup(
        n: int,
        table: dict[tuple[int, int], int]
) -> int:
    validate_input(n)

    if n == KAPREKARS_CONSTANT: return 0

    return table[digit_differences(n)]