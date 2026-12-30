"""Compare single-step and full-population iteration-count implementations."""

import csv
import platform
import timeit
from collections.abc import Callable
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from kaprekar.arithmetic import (
    kaprekar_iterations_arithmetic,
    kaprekar_step_arithmetic,
)
from kaprekar.lookup import build_lookup_table, kaprekar_iterations_lookup
from kaprekar.memoised import kaprekar_iterations_remaining
from kaprekar.reference import (
    KAPREKARS_CONSTANT,
    kaprekar_iterations_reference,
    kaprekar_step,
)
from kaprekar.vectorised import build_lookup_array, kaprekar_iterations_vectorised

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
    results: dict[str, tuple[float, float]],
    *,
    unit: str,
    scale: float,
    baseline: str = "Reference",
) -> None:
    baseline_average = results[baseline][0]
    label_width = max(16, max(len(name) for name in results))

    print(f"Speedup baseline: {baseline}")
    print(
        f"{'Implementation':<{label_width}} {'Mean (' + unit + ')':>18} "
        f"{'SD (' + unit + ')':>18} {'Speedup':>12}"
    )
    print("-" * (label_width + 51))

    for name, (average, deviation) in results.items():
        speedup = baseline_average / average
        print(
            f"{name:<{label_width}} {average * scale:>18,.4f} "
            f"{deviation * scale:>18,.4f} {speedup:>11.2f}x"
        )


def _export_iteration_counts(
    results: dict[str, tuple[float, float]],
    *,
    batch_size: int,
    output_path: Path,
) -> None:
    """Write measured means and sample SDs to CSV, replacing the previous file.

    Input timings are seconds per batch; exported timings are milliseconds
    per batch. Numeric values retain full precision rather than display rounding.
    """
    reference_average = results["Reference"][0]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "implementation", "cache_state", "batch_size", "mean_ms", "std_ms",
            "speedup",
        ])
        writer.writeheader()

        for label, (average, deviation) in results.items():
            if label.endswith(" (cold)"):
                implementation = label.removesuffix(" (cold)")
                cache_state = "cold"
            elif label.endswith(" (warm)"):
                implementation = label.removesuffix(" (warm)")
                cache_state = "warm"
            else:
                implementation = label
                cache_state = "not applicable"

            writer.writerow({
                "implementation": implementation,
                "cache_state": cache_state,
                "batch_size": batch_size,
                "mean_ms": average * 1e3,
                "std_ms": deviation * 1e3,
                "speedup": reference_average / average,
            })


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


def benchmark_iteration_counts() -> None:
    valid_inputs = [n for n in range(1000, 10000) if len(set(str(n))) > 1]
    input_array = np.array(valid_inputs, dtype=np.int64)

    number, repeat = 100, 7

    def reference_batch():
        return [kaprekar_iterations_reference(n) for n in valid_inputs]

    def arithmetic_batch():
        return [kaprekar_iterations_arithmetic(n) for n in valid_inputs]

    def cold_cache_batch():
        cache = {KAPREKARS_CONSTANT: 0}

        return [kaprekar_iterations_remaining(n, cache) for n in valid_inputs]

    warm_cache = {KAPREKARS_CONSTANT: 0}

    def warm_cache_batch():
        return [kaprekar_iterations_remaining(n, warm_cache) for n in valid_inputs]

    def cold_lookup_batch():
        table = build_lookup_table()
        return [kaprekar_iterations_lookup(n, table) for n in valid_inputs]

    warm_table = build_lookup_table()

    def warm_lookup_batch():
        return [kaprekar_iterations_lookup(n, warm_table) for n in valid_inputs]

    def cold_vectorised_batch():
        lookup_array = build_lookup_array()
        return kaprekar_iterations_vectorised(input_array, lookup_array).tolist()

    warm_lookup_array = build_lookup_array()

    def warm_vectorised_batch():
        return kaprekar_iterations_vectorised(input_array, warm_lookup_array).tolist()

    print(f"\nIteration counts: {len(valid_inputs):,} eligible starting integers")
    print(f"{repeat} repeats; {number:,} population batches per repeat")
    print(
        "Every implementation returns a count list; "
        "validation and conversion are timed."
    )
    print("Inputs, including the NumPy array, are prepared outside timing.")
    print(
        "Memoised cold: fresh seeded cache per batch; "
        "warm: prepopulated cache reused."
    )
    print("Lookup/vectorised cold: table built per batch; warm: prebuilt table reused.")

    workloads = {
        "Reference": reference_batch,
        "Arithmetic": arithmetic_batch,
        "Memoised (cold)": cold_cache_batch,
        "Memoised (warm)": warm_cache_batch,
        "Lookup (cold)": cold_lookup_batch,
        "Lookup (warm)": warm_lookup_batch,
        "Vectorised (cold)": cold_vectorised_batch,
        "Vectorised (warm)": warm_vectorised_batch,
    }

    # Reference counts avoid sequence-list allocation. This untimed preflight
    # checks every variant and fully populates the warm cache, even under -O.
    expected = reference_batch()
    for name, operation in workloads.items():
        if name != "Reference" and operation() != expected:
            raise RuntimeError(f"{name} iteration counts differ from the reference")
    if len(warm_cache) != 8992:
        raise RuntimeError("warm memoised cache is not fully populated")

    results = {}
    for name, operation in workloads.items():
        results[name] = measure(
            operation=operation,
            number=number,
            repeat=repeat,
        )

    _print_results(
        results,
        unit="ms/batch",
        scale=1e3,
        baseline="Reference",
    )
    output_path = Path(__file__).resolve().parent / "results" / "iteration_counts.csv"
    _export_iteration_counts(
        results, batch_size=len(valid_inputs), output_path=output_path
    )
    print(f"\nSaved iteration-count results: {output_path}")


if __name__ == "__main__":
    print("Kaprekar step and iteration-count benchmarks")
    print(f"Python: {platform.python_implementation()} {platform.python_version()}")
    print(f"System: {platform.system()} {platform.release()} ({platform.machine()})")
    print("Mean and sample SD are calculated across repeat averages.")
    print(
        "Speedup = named baseline mean / implementation mean; "
        "greater than 1 is faster."
    )
    print(
        "timeit disables garbage collection during timing; "
        "callable overhead is included."
    )

    benchmark_single_step()
    benchmark_batch()
    benchmark_iteration_counts()
