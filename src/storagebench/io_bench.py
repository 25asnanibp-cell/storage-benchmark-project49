
"""Phase IV: Random and sequential I/O benchmarks."""

import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .synth import RECORD_DTYPE


def benchmark_io(
    memmap_path="results/layout/records_50m.dat",
    hdf5_path="results/layout/records_50m.h5",
    slice_rows=100_000,
    random_reads=10,
    repetitions=3,
):
    memmap_path = Path(memmap_path)
    hdf5_path = Path(hdf5_path)

    if not memmap_path.exists() or not hdf5_path.exists():
        raise FileNotFoundError("Required storage dataset is missing.")

    total_rows = memmap_path.stat().st_size // RECORD_DTYPE.itemsize

    print("=" * 65)
    print("PROJECT 49 - RANDOM AND SEQUENTIAL I/O BENCHMARK")
    print("=" * 65)
    print("Total records:", total_rows)
    print("Slice size:", slice_rows)
    print("Random reads:", random_reads)

    rng = np.random.default_rng(42)
    offsets = rng.integers(
        0,
        total_rows - slice_rows + 1,
        size=random_reads,
    )

    results = []

    # Memory-mapped storage.
    mm = np.memmap(
        memmap_path,
        dtype=RECORD_DTYPE,
        mode="r",
        shape=(total_rows,),
    )

    # HDF5 storage.
    h5_file = h5py.File(hdf5_path, "r")
    h5_data = h5_file["records"]

    backends = {
        "Memmap": lambda start: mm[start:start + slice_rows],
        "HDF5": lambda start: h5_data[start:start + slice_rows],
    }

    try:
        for backend_name, reader in backends.items():
            print(f"\nTesting {backend_name}...")

            # First-read measurement (not guaranteed to be cold cache).
            start = time.perf_counter()
            first_data = reader(int(offsets[0]))
            first_sum = int(first_data["id"].sum())
            first_time = time.perf_counter() - start

            # Warm random-slice measurements.
            random_times = []

            for _ in range(repetitions):
                start = time.perf_counter()
                checksum = 0

                for offset in offsets:
                    data = reader(int(offset))
                    checksum += int(data["id"].sum())

                random_times.append(time.perf_counter() - start)

            # Sequential scan.
            sequential_times = []

            for _ in range(repetitions):
                start = time.perf_counter()
                total = 0

                for offset in range(0, total_rows, 1_000_000):
                    data = reader_sequential(
                        backend_name, mm, h5_data, offset, total_rows
                    )
                    total += int(data["id"].sum())

                sequential_times.append(time.perf_counter() - start)

            result = {
                "backend": backend_name,
                "first_read_seconds": first_time,
                "first_read_checksum": first_sum,
                "random_read_median_seconds": float(
                    np.median(random_times)
                ),
                "sequential_scan_median_seconds": float(
                    np.median(sequential_times)
                ),
                "random_reads": random_reads,
                "slice_rows": slice_rows,
            }

            results.append(result)

            print(f"First read: {first_time:.6f}s")
            print(
                "Random reads:",
                f"{np.median(random_times):.6f}s",
            )
            print(
                "Sequential scan:",
                f"{np.median(sequential_times):.6f}s",
            )

    finally:
        h5_file.close()
        del mm

    output_dir = Path("results/io")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "io_benchmark_results.csv"
    pd.DataFrame(results).to_csv(output_file, index=False)

    print("\nResults saved to:", output_file)
    print(pd.DataFrame(results).to_string(index=False))

    return pd.DataFrame(results)


def reader_sequential(backend_name, mm, h5_data, offset, total_rows):
    end = min(offset + 1_000_000, total_rows)

    if backend_name == "Memmap":
        return mm[offset:end]

    return h5_data[offset:end]
