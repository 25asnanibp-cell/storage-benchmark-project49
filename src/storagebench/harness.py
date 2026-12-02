
"""
Benchmark harness for Project 49.

Measures storage performance across:
CSV, Parquet, NumPy Memmap and HDF5.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backends import (
    CSVAdapter,
    ParquetAdapter,
    MemmapAdapter,
    HDF5Adapter,
)

from .layout import validate_records


class BenchmarkHarness:
    """
    Coordinates storage backend benchmarking.

    Measures:
    - Write latency
    - Read latency
    - Throughput
    - File size
    - Compression ratio
    - Sequential scan
    - Random slice access
    """

    def __init__(self, output_dir="results/benchmarks", warmup_runs=1):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if warmup_runs < 0:
            raise ValueError("warmup_runs cannot be negative.")

        self.warmup_runs = warmup_runs

        self.backends = {
            "CSV": (CSVAdapter(), ".csv"),
            "Parquet": (ParquetAdapter(), ".parquet"),
            "Memmap": (MemmapAdapter(), ".dat"),
            "HDF5": (HDF5Adapter(), ".h5"),
        }

        self.results = []

    @staticmethod
    def _measure_time(function):
        """Execute a function and return its result and elapsed time."""

        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start

        return result, elapsed

    @staticmethod
    def _throughput(size_bytes, elapsed_seconds):
        """Calculate throughput in MB/s."""

        if elapsed_seconds <= 0:
            return 0.0

        size_mb = size_bytes / (1024 * 1024)

        return size_mb / elapsed_seconds

    def benchmark_backend(self, name, backend, extension, records):
        """Benchmark one storage backend."""

        validate_records(records)

        file_path = self.output_dir / f"benchmark_data{extension}"

        original_size = records.nbytes

        print(f"\nBenchmarking {name}...")

        # Warm-up writes, if configured.
        for _ in range(self.warmup_runs):
            backend.write(file_path, records)

        # Measure write operation.
        _, write_time = self._measure_time(
            lambda: backend.write(file_path, records)
        )

        file_size = file_path.stat().st_size

        # First read measurement.
        loaded_records, first_read_time = self._measure_time(
            lambda: backend.read(file_path)
        )

        # Validate the loaded data.
        if not np.array_equal(records, loaded_records):
            raise ValueError(
                f"{name} failed data integrity validation."
            )

        # Repeated reads: useful for observing warm-cache behavior.
        repeated_times = []

        for _ in range(3):
            _, elapsed = self._measure_time(
                lambda: backend.read(file_path)
            )
            repeated_times.append(elapsed)

        warm_read_time = float(np.mean(repeated_times))

        # Sequential scan.
        sequential_result, sequential_time = self._measure_time(
            lambda: np.count_nonzero(
                loaded_records["value"] < 0.1
            )
        )

        # Random slice access.
        rng = np.random.default_rng(42)

        number_of_samples = min(1000, len(loaded_records))

        indices = rng.integers(
            0,
            len(loaded_records),
            size=number_of_samples,
        )

        random_result, random_time = self._measure_time(
            lambda: loaded_records[indices]
        )

        # Calculate metrics.
        write_throughput = self._throughput(
            original_size, write_time
        )

        read_throughput = self._throughput(
            original_size, first_read_time
        )

        compression_ratio = (
            original_size / file_size
            if file_size > 0
            else 0.0
        )

        result = {
            "backend": name,
            "records": len(records),
            "data_size_bytes": original_size,
            "file_size_bytes": file_size,
            "write_time_seconds": write_time,
            "first_read_seconds": first_read_time,
            "warm_read_seconds": warm_read_time,
            "write_throughput_MB_s": write_throughput,
            "read_throughput_MB_s": read_throughput,
            "compression_ratio": compression_ratio,
            "sequential_scan_seconds": sequential_time,
            "sequential_matches": int(sequential_result),
            "random_slice_seconds": random_time,
            "random_records_read": len(random_result),
        }

        self.results.append(result)

        print(f"Write time: {write_time:.6f} seconds")
        print(f"Read time: {first_read_time:.6f} seconds")
        print(f"File size: {file_size:,} bytes")
        print(f"Write throughput: {write_throughput:.2f} MB/s")
        print(f"Read throughput: {read_throughput:.2f} MB/s")
        print(f"Compression ratio: {compression_ratio:.3f}")

        return result

    def run(self, records):
        """Benchmark all available storage backends."""

        validate_records(records)

        self.results = []

        print("=" * 55)
        print("PROJECT 49 - STORAGE ENGINE BENCHMARK")
        print("=" * 55)

        for name, (backend, extension) in self.backends.items():
            self.benchmark_backend(
                name,
                backend,
                extension,
                records,
            )

        return self.get_results()

    def get_results(self):
        """
        Return benchmark results as a Pandas DataFrame.

        Uses a Pandas method chain to derive additional metrics.
        """

        if not self.results:
            raise ValueError(
                "No benchmark results available. Run the benchmark first."
            )

        return (
            pd.DataFrame(self.results)
            .assign(
                size_reduction_percent=lambda df: (
                    1 - df["file_size_bytes"] /
                    df["data_size_bytes"]
                ) * 100
            )
            .sort_values(
                by="read_throughput_MB_s",
                ascending=False,
            )
            .reset_index(drop=True)
        )

    def save_results(self, filename="benchmark_results.csv"):
        """Save benchmark results to CSV."""

        results = self.get_results()

        output_path = self.output_dir / filename

        results.to_csv(output_path, index=False)

        print(f"\nResults saved to: {output_path}")

        return output_path
