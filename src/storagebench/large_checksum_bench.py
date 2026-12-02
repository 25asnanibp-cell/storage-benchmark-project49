
"""Large-scale checksum benchmark for Project 49."""

import time
from pathlib import Path

import numpy as np

from .synth import RECORD_DTYPE
from .kernels import crc32_numba, fletcher32_numba


def benchmark_large_checksums(
    path="results/layout/records_50m.dat",
    chunk_rows=1_000_000,
):
    path = Path(path)
    total_rows = path.stat().st_size // RECORD_DTYPE.itemsize

    if path.stat().st_size % RECORD_DTYPE.itemsize != 0:
        raise ValueError("File size is not divisible by record size.")

    print("=" * 60)
    print("PROJECT 49 - LARGE DATASET CHECKSUM BENCHMARK")
    print("=" * 60)
    print("Records:", total_rows)
    print("File size:", path.stat().st_size, "bytes")
    print("Chunk rows:", chunk_rows)

    mm = np.memmap(
        path,
        dtype=RECORD_DTYPE,
        mode="r",
        shape=(total_rows,),
    )

    # Compile and warm up Numba before timing.
    warmup = np.array(mm[:min(chunk_rows, total_rows)]["id"])
    crc32_numba(warmup)
    fletcher32_numba(warmup)

    results = []

    for name, function in [
        ("CRC32", crc32_numba),
        ("Fletcher32", fletcher32_numba),
    ]:
        start = time.perf_counter()
        checksum = 0

        for offset in range(0, total_rows, chunk_rows):
            chunk = np.array(
                mm[offset:offset + chunk_rows]["id"],
                dtype=np.int64,
            )
            checksum ^= int(function(chunk))

        elapsed = time.perf_counter() - start
        throughput = path.stat().st_size / elapsed / (1024 ** 2)

        results.append({
            "algorithm": name,
            "checksum": checksum,
            "seconds": elapsed,
            "throughput_MB_per_second": throughput,
        })

        print(f"\n{name}")
        print("Checksum:", checksum)
        print(f"Time: {elapsed:.4f} seconds")
        print(f"Throughput: {throughput:.2f} MB/s")

    del mm

    output_dir = Path("results/checksum")
    output_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    output_file = output_dir / "large_checksum_results.csv"
    pd.DataFrame(results).to_csv(output_file, index=False)

    print("\nResults saved to:", output_file)
    print("=" * 60)

    return results
