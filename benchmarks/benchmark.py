"""Compare reference and arithmetic steps using two fixed workloads."""

import platform
import timeit
from collections.abc import Callable
from statistics import mean, stdev

from kaprekar.arithmetic import kaprekar_step_arithmetic
from kaprekar.reference import kaprekar_step


IMPLEMENTATIONS = {
    "Reference": kaprekar_step,
    "Arithmetic": kaprekar_step_arithmetic,
}


def measure(
    operation: Callable[[], object],
    number: int,
    repeat: int = 7,
) -> tuple[float, float]:
    """Return mean and sample SD of per-operation times, in seconds.

    Each repeat times ``number`` operations. The SD describes variation
    between repeat averages, not variation between individual operations.
    """
    timings = timeit.repeat(stmt=operation, number=number, repeat=repeat)
    timings_per_call = [duration / number for duration in timings]

    return mean(timings_per_call), stdev(timings_per_call)


def _print_results(
    results: dict[str, tuple[float, float]], *, unit: str, scale: float
) -> None:
    reference_average = results["Reference"][0]
    print(
        f"{'Implementation':<16} {'Mean (' + unit + ')':>18} "
        f"{'SD (' + unit + ')':>18} {'Speedup':>12}"
    )
    print("-" * 67)

    for name, (average, deviation) in results.items():
        speedup = reference_average / average
        print(
            f"{name:<16} {average * scale:>18,.2f} "
            f"{deviation * scale:>18,.2f} {speedup:>11.2f}x"
        )


def benchmark_single_step() -> None:
    number, repeat = 1_000_000, 7
    print("\nSingle step: n = 1234")
    print(f"{repeat} repeats; {number:,} step calls per repeat")

    results = {}
    for name, step in IMPLEMENTATIONS.items():
        results[name] = measure(
            operation=lambda: step(1234), number=number, repeat=repeat
        )

    _print_results(results, unit="ns/step", scale=1e9)


def benchmark_batch() -> None:
    valid_inputs = [n for n in range(1000, 10000) if len(set(str(n))) > 1]
    number, repeat = 100, 7
    print(f"\nBatch: one step for each of {len(valid_inputs):,} eligible starts")
    print(f"{repeat} repeats; {number:,} batches per repeat")
    print("Includes iteration over the inputs and construction of the output list.")

    results = {}
    for name, step in IMPLEMENTATIONS.items():
        results[name] = measure(
            operation=lambda: [step(n) for n in valid_inputs],
            number=number,
            repeat=repeat,
        )

    _print_results(results, unit="ms/batch", scale=1e3)


if __name__ == "__main__":
    print("Kaprekar step benchmarks")
    print(f"Python: {platform.python_implementation()} {platform.python_version()}")
    print(f"System: {platform.system()} {platform.release()} ({platform.machine()})")
    print("Mean and sample SD are calculated across repeat averages.")
    print("Speedup = reference mean / implementation mean; greater than 1 is faster.")
    print(
        "timeit disables garbage collection during timing; "
        "callable overhead is included."
    )

    benchmark_single_step()
    benchmark_batch()
