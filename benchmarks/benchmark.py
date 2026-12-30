"""Compare single-step and full-population iteration-count implementations."""

import csv
import hashlib
import json
import os
import platform
import subprocess
import timeit
from collections.abc import Callable
from datetime import UTC, datetime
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
) -> tuple[float, float, list[float]]:
    """Return per-operation mean and sample SD, plus raw repeat durations.

    All times are seconds. Each raw duration covers ``number`` operations;
    the mean and SD use durations divided by ``number``. The SD describes
    variation between repeat averages, not individual operations.
    """
    if number < 1 or repeat < 2:
        raise ValueError("number must be positive and repeat must be at least 2")

    timings = timeit.repeat(stmt=operation, number=number, repeat=repeat)
    timings_per_call = [duration / number for duration in timings]

    return mean(timings_per_call), stdev(timings_per_call), timings


def _print_results(
    results: dict[str, tuple[float, float, list[float]]],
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

    for name, (average, deviation, _) in results.items():
        speedup = baseline_average / average
        print(
            f"{name:<{label_width}} {average * scale:>18,.4f} "
            f"{deviation * scale:>18,.4f} {speedup:>11.2f}x"
        )


def _hardware_details() -> dict[str, object]:
    """Return available hardware details, using null for unavailable values."""
    processor = platform.processor() or None
    if platform.system() == "Darwin":
        try:
            processor = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=True, capture_output=True, text=True, timeout=5,
            ).stdout.strip() or processor
        except (OSError, subprocess.SubprocessError):
            pass
    elif platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                key, separator, value = line.partition(":")
                if separator and key.strip() in ("model name", "Hardware"):
                    processor = value.strip() or processor
                    break
        except OSError:
            pass

    memory_bytes = None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            memory_bytes = pages * page_size
    except (AttributeError, OSError, ValueError):
        pass

    return {
        "architecture": platform.machine() or None,
        "processor": processor,
        "logical_cpu_count": os.cpu_count(),
        "physical_memory_bytes": memory_bytes,
    }


def _collect_metadata() -> dict[str, object]:
    """Capture the environment and Git state before timing starts."""
    commit_sha = None
    working_tree_dirty = None
    repository = Path(__file__).resolve().parent.parent
    try:
        commit_sha = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "--verify", "HEAD"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip() or None
        status = subprocess.run(
            ["git", "-C", str(repository), "status", "--porcelain"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        working_tree_dirty = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass

    return {
        "schema_version": 1,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "git": {
            "commit_sha": commit_sha,
            "working_tree_dirty": working_tree_dirty,
        },
        "environment": {
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "operating_system": {
                "system": platform.system(),
                "release": platform.release(),
                "version": platform.version(),
            },
            "hardware": _hardware_details(),
        },
    }


def _export_iteration_counts(
    results: dict[str, tuple[float, float, list[float]]],
    *,
    batch_size: int,
    number: int,
    repeat: int,
    metadata: dict[str, object],
    output_path: Path,
) -> None:
    """Write summary CSV, individual-repeat CSV and run-metadata JSON.

    Preserve the existing summary schema. Raw durations cover ``number``
    batches; normalised repeat and summary timings are milliseconds per batch.
    Replace all three files and bind the CSVs to metadata with SHA-256 hashes.
    """
    if any(len(timings) != repeat for _, _, timings in results.values()):
        raise ValueError("repeat count does not match the recorded measurements")

    reference_average = results["Reference"][0]
    repeats_path = output_path.with_name(f"{output_path.stem}_repeats.csv")
    metadata_path = output_path.with_name(f"{output_path.stem}_metadata.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        output_path.open("w", newline="", encoding="utf-8") as stream,
        repeats_path.open("w", newline="", encoding="utf-8") as repeats_stream,
    ):
        writer = csv.DictWriter(stream, fieldnames=[
            "implementation", "cache_state", "batch_size", "mean_ms", "std_ms",
            "speedup",
        ])
        writer.writeheader()
        repeats_writer = csv.DictWriter(repeats_stream, fieldnames=[
            "implementation", "cache_state", "batch_size", "repeat_index",
            "batches_per_repeat", "elapsed_s", "ms_per_batch",
        ])
        repeats_writer.writeheader()

        for label, (average, deviation, timings) in results.items():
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

            for repeat_index, elapsed in enumerate(timings, start=1):
                repeats_writer.writerow({
                    "implementation": implementation,
                    "cache_state": cache_state,
                    "batch_size": batch_size,
                    "repeat_index": repeat_index,
                    "batches_per_repeat": number,
                    "elapsed_s": elapsed,
                    "ms_per_batch": elapsed / number * 1e3,
                })

    run_metadata = {
        **metadata,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "benchmark": {
            "workload": "iteration_counts",
            "batch_size": batch_size,
            "repeat_count": repeat,
            "batches_per_repeat": number,
            "baseline": "Reference",
            "implementation_order": list(results),
            "timer": timeit.default_timer.__name__,
            "garbage_collection_enabled_during_timing": False,
            "input_preparation_timed": False,
            "output_format": "Python list",
        },
        "files": {
            "summary_csv": {
                "name": output_path.name,
                "sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
            },
            "repeats_csv": {
                "name": repeats_path.name,
                "sha256": hashlib.sha256(repeats_path.read_bytes()).hexdigest(),
            },
        },
    }
    metadata_path.write_text(
        json.dumps(run_metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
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


def benchmark_iteration_counts(
    *,
    number: int = 100,
    repeat: int = 7,
    output_path: Path | None = None,
) -> None:
    """Compare and export all count workloads; allow smaller verification runs."""
    valid_inputs = [n for n in range(1000, 10000) if len(set(str(n))) > 1]
    input_array = np.array(valid_inputs, dtype=np.int64)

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

    metadata = _collect_metadata()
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
    if output_path is None:
        output_path = Path(__file__).resolve().parent / "results" / "iteration_counts.csv"
    _export_iteration_counts(
        results,
        batch_size=len(valid_inputs),
        number=number,
        repeat=repeat,
        metadata=metadata,
        output_path=output_path,
    )
    print(f"\nSaved iteration-count results: {output_path}")
    print(f"Saved individual repeats: {output_path.stem}_repeats.csv")
    print(f"Saved run metadata: {output_path.stem}_metadata.json")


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
