
"""
Phase III: Memory layout and serialization benchmarks.

Compares:
- C-contiguous arrays
- Fortran-contiguous arrays
- Sequential serialization
- Strided reads
- Structured-record memory layout
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .synth import generate_records, RECORD_DTYPE
from .layout import get_layout_info


def benchmark_memory_layout(
    rows=1_000_000,
    columns=6,
    output_dir="results/layout",
    repetitions=5,
):
    """
    Compare C and Fortran memory layouts.

    Uses a 2D float64 array for a meaningful
    row-major versus column-major comparison.
    """

    if rows < 1 or columns < 1 or repetitions < 1:
        raise ValueError(
            "rows, columns and repetitions must be positive."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PROJECT 49 - MEMORY LAYOUT BENCHMARK")
    print("=" * 60)

    # Generate one source array.
    source = np.random.default_rng(42).random(
        (rows, columns)
    )

    arrays = {
        "C": np.ascontiguousarray(source),
        "Fortran": np.asfortranarray(source),
    }

    results = []

    for layout_name, array in arrays.items():

        print(f"\nTesting {layout_name} layout...")

        # A normal 2D array does not have structured fields.
        # Use NumPy flags instead of the structured-record validator.
        info = {
            "shape": array.shape,
            "total_bytes": array.nbytes,
            "c_contiguous": array.flags.c_contiguous,
            "f_contiguous": array.flags.f_contiguous,
        }

        print("Array shape:", info["shape"])
        print("Total bytes:", info["total_bytes"])
        print("C contiguous:", info["c_contiguous"])
        print("Fortran contiguous:", info["f_contiguous"])

        # Measure sequential serialization.
        serialization_times = []

        for _ in range(repetitions):

            start = time.perf_counter()

            raw_bytes = array.tobytes(order="C")

            elapsed = time.perf_counter() - start

            serialization_times.append(elapsed)

            if len(raw_bytes) != array.nbytes:
                raise RuntimeError(
                    "Serialization size mismatch."
                )

        # Measure row-wise access.
        row_times = []

        for _ in range(repetitions):

            start = time.perf_counter()

            total = 0.0

            for row in range(rows):
                total += array[row, 0]

            elapsed = time.perf_counter() - start

            row_times.append(elapsed)

        # Measure strided column access.
        strided_times = []

        for _ in range(repetitions):

            start = time.perf_counter()

            total = float(np.sum(array[::2, 0]))

            elapsed = time.perf_counter() - start

            strided_times.append(elapsed)

        results.append({
            "layout": layout_name,
            "rows": rows,
            "columns": columns,
            "total_bytes": array.nbytes,
            "serialization_seconds": float(
                np.median(serialization_times)
            ),
            "row_access_seconds": float(
                np.median(row_times)
            ),
            "strided_read_seconds": float(
                np.median(strided_times)
            ),
        })

        print(
            "Serialization:",
            f"{np.median(serialization_times):.6f}s"
        )

        print(
            "Row access:",
            f"{np.median(row_times):.6f}s"
        )

        print(
            "Strided read:",
            f"{np.median(strided_times):.6f}s"
        )

    results_df = pd.DataFrame(results)

    output_file = output_dir / "layout_results.csv"

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 60)
    print("MEMORY LAYOUT BENCHMARK COMPLETED")
    print("=" * 60)

    print(results_df.to_string(index=False))
    print("\nSaved to:", output_file)

    return results_df


def benchmark_structured_records(
    n=100_000,
    output_dir="results/layout",
):
    """
    Generate structured records and inspect their layout.

    This is a small-scale test before generating 50 million
    records.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nSTRUCTURED RECORD VALIDATION")

    records = generate_records(n, seed=42)

    # This function is suitable for structured records.
    info = get_layout_info(records)

    expected_bytes = n * RECORD_DTYPE.itemsize

    print("Records:", n)
    print("Record size:", RECORD_DTYPE.itemsize)
    print("Expected bytes:", expected_bytes)
    print("Actual bytes:", records.nbytes)
    print("C contiguous:", info["c_contiguous"])
    print("Fortran contiguous:", info["f_contiguous"])

    if records.nbytes != expected_bytes:
        raise RuntimeError("Structured record size mismatch.")

    output_file = output_dir / "structured_records.dat"

    mapped = np.memmap(
        output_file,
        dtype=RECORD_DTYPE,
        mode="w+",
        shape=(n,),
    )

    mapped[:] = records
    mapped.flush()

    del mapped

    print("Structured records saved to:", output_file)

    return info
