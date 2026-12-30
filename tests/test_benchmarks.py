import csv
import hashlib
import io
import json
import tempfile
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

from benchmarks.benchmark import (
    _collect_metadata,
    _export_iteration_counts,
    benchmark_iteration_counts,
    measure,
)


class BenchmarkMeasurementTests(unittest.TestCase):
    def test_measure_preserves_raw_durations_and_normalises_statistics(self):
        durations = [0.02, 0.04, 0.06]
        with patch("benchmarks.benchmark.timeit.repeat", return_value=durations):
            average, deviation, raw = measure(lambda: None, number=10, repeat=3)

        self.assertAlmostEqual(average, 0.004)
        self.assertAlmostEqual(deviation, 0.002)
        self.assertEqual(raw, durations)

    def test_measure_rejects_invalid_batch_or_repeat_counts(self):
        for number, repeat in [(0, 7), (-1, 7), (100, 0), (100, 1)]:
            with self.subTest(number=number, repeat=repeat):
                with self.assertRaises(ValueError):
                    measure(lambda: None, number=number, repeat=repeat)


class BenchmarkExportTests(unittest.TestCase):
    def test_exports_round_trip_measurements_settings_and_file_hashes(self):
        # Synthetic durations make unit conversion and sample SD independently
        # checkable without relying on noisy wall-clock measurements.
        results = {
            "Reference": (0.3, 0.1, [0.4, 0.6, 0.8]),
            "Arithmetic": (0.15, 0.05, [0.2, 0.3, 0.4]),
            "Memoised (cold)": (0.1, 0.025, [0.15, 0.2, 0.25]),
            "Memoised (warm)": (0.05, 0.0125, [0.075, 0.1, 0.125]),
        }
        metadata = _collect_metadata()

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "results" / "iteration_counts.csv"
            _export_iteration_counts(
                results, batch_size=8991, number=2, repeat=3,
                metadata=metadata, output_path=output_path,
            )
            with output_path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, [
                    "implementation", "cache_state", "batch_size", "mean_ms",
                    "std_ms", "speedup",
                ])
                summaries = list(reader)
            repeats_path = output_path.with_name("iteration_counts_repeats.csv")
            with repeats_path.open(newline="") as stream:
                repeats = list(csv.DictReader(stream))
            saved = json.loads(
                output_path.with_name("iteration_counts_metadata.json").read_text()
            )

            grouped = defaultdict(list)
            for row in repeats:
                key = (row["implementation"], row["cache_state"])
                grouped[key].append(row)
                self.assertEqual(int(row["batch_size"]), 8991)
                self.assertEqual(int(row["batches_per_repeat"]), 2)
                self.assertAlmostEqual(
                    float(row["ms_per_batch"]), float(row["elapsed_s"]) / 2 * 1e3
                )

            self.assertEqual(len(summaries), 4)
            self.assertEqual(len(repeats), 12)
            for row in summaries:
                samples = grouped[(row["implementation"], row["cache_state"])]
                self.assertEqual([int(r["repeat_index"]) for r in samples], [1, 2, 3])
                times = [float(r["ms_per_batch"]) for r in samples]
                self.assertAlmostEqual(float(row["mean_ms"]), mean(times))
                self.assertAlmostEqual(float(row["std_ms"]), stdev(times))
                self.assertAlmostEqual(float(row["speedup"]), 300 / mean(times))
            self.assertEqual(
                [row["cache_state"] for row in summaries],
                ["not applicable", "not applicable", "cold", "warm"],
            )
            for key, value in metadata.items():
                self.assertEqual(saved[key], value)
            self.assertEqual(saved["benchmark"]["repeat_count"], 3)
            self.assertEqual(saved["benchmark"]["batches_per_repeat"], 2)
            self.assertEqual(saved["benchmark"]["batch_size"], 8991)
            self.assertEqual(saved["benchmark"]["implementation_order"], list(results))
            self.assertLessEqual(
                datetime.fromisoformat(saved["started_at_utc"]),
                datetime.fromisoformat(saved["completed_at_utc"]),
            )
            self.assertEqual(
                datetime.fromisoformat(saved["completed_at_utc"]).tzinfo, UTC
            )
            for details in saved["files"].values():
                data = (output_path.parent / details["name"]).read_bytes()
                self.assertEqual(details["sha256"], hashlib.sha256(data).hexdigest())

    def test_export_rejects_missing_repetitions_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "iteration_counts.csv"
            with self.assertRaisesRegex(ValueError, "repeat count"):
                _export_iteration_counts(
                    {"Reference": (1.0, 0.1, [1.0])},
                    batch_size=8991, number=1, repeat=2,
                    metadata={}, output_path=output_path,
                )
            self.assertFalse(output_path.exists())

    def test_metadata_records_unknown_git_state_when_git_is_unavailable(self):
        with patch("benchmarks.benchmark.subprocess.run", side_effect=FileNotFoundError):
            metadata = _collect_metadata()

        self.assertIsNone(metadata["git"]["commit_sha"])
        self.assertIsNone(metadata["git"]["working_tree_dirty"])
        self.assertEqual(datetime.fromisoformat(metadata["started_at_utc"]).tzinfo, UTC)
        self.assertIn("python_version", metadata["environment"])
        self.assertIn("numpy_version", metadata["environment"])
        self.assertIn("operating_system", metadata["environment"])
        self.assertIn("hardware", metadata["environment"])

    def test_runner_exports_every_workload_with_actual_repeat_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "iteration_counts.csv"
            with redirect_stdout(io.StringIO()):
                benchmark_iteration_counts(number=2, repeat=2, output_path=output_path)
            with output_path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            repeats_path = output_path.with_name("iteration_counts_repeats.csv")
            with repeats_path.open(newline="") as stream:
                repetitions = list(csv.DictReader(stream))
            metadata = json.loads(
                output_path.with_name("iteration_counts_metadata.json").read_text()
            )

        self.assertEqual(
            [(row["implementation"], row["cache_state"]) for row in rows],
            [
                ("Reference", "not applicable"), ("Arithmetic", "not applicable"),
                ("Memoised", "cold"), ("Memoised", "warm"),
                ("Lookup", "cold"), ("Lookup", "warm"),
                ("Vectorised", "cold"), ("Vectorised", "warm"),
            ],
        )
        self.assertEqual(len(repetitions), 16)
        self.assertEqual(metadata["benchmark"]["repeat_count"], 2)
        self.assertEqual(metadata["benchmark"]["batches_per_repeat"], 2)
        self.assertTrue(all(int(row["batch_size"]) == 8991 for row in rows))
