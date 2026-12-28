import timeit
from statistics import mean, stdev
from collections.abc import Callable

from kaprekar.reference import kaprekar_step
from kaprekar.arithmetic import kaprekar_step_arithmetic


implementations = {
    "Reference": kaprekar_step,
    "Arithmetic": kaprekar_step_arithmetic
}


def measure(
    operation: Callable[[], object],
    number: int,
    repeat: int = 7
) -> tuple[float, float]:

    timings = timeit.repeat(
        stmt=operation,
        number=number,
        repeat=repeat
    )

    timings_per_call = [
        duration / number
        for duration in timings
    ]

    return mean(timings_per_call), stdev(timings_per_call)


def benchmark_single_step():
    for name, step in implementations.items():
        average, deviation = measure(
            operation=lambda: step(1234),
            number=1_000_000
        )

        print(
            f"{name}: "
            f"{average * 1e9:.2f} ns "
            f"± {deviation * 1e9:.2f} ns"
        )

def benchmark_batch():
    valid_inputs = [
        n for n in range(1000, 10000)
        if len(set(str(n))) > 1
    ]

    for name, step in implementations.items():
        average, deviation = measure(
            operation=lambda: [step(n) for n in valid_inputs],
            number=100
        )

        print(
            f"{name}: "
            f"{average * 1e3:.2f} ms "
            f"± {deviation * 1e3:.2f} ms"
        )

if __name__=="__main__" :
    benchmark_single_step()
    benchmark_batch()