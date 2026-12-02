
"""Phase IV: Prepare chunked HDF5 storage for large-scale I/O tests."""

from pathlib import Path

import h5py
import numpy as np

from .synth import RECORD_DTYPE


def create_hdf5_dataset(
    source_path="results/layout/records_50m.dat",
    output_path="results/layout/records_50m.h5",
    chunk_rows=500_000,
):
    source_path = Path(source_path)
    output_path = Path(output_path)

    if not source_path.exists():
        raise FileNotFoundError(source_path)

    if source_path.stat().st_size % RECORD_DTYPE.itemsize != 0:
        raise ValueError("Invalid source file size.")

    total_rows = source_path.stat().st_size // RECORD_DTYPE.itemsize

    print("=" * 60)
    print("PROJECT 49 - HDF5 DATASET CREATION")
    print("=" * 60)
    print("Total records:", total_rows)
    print("Chunk rows:", chunk_rows)

    source = np.memmap(
        source_path,
        dtype=RECORD_DTYPE,
        mode="r",
        shape=(total_rows,),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, "w") as h5_file:
        dataset = h5_file.create_dataset(
            "records",
            shape=(total_rows,),
            dtype=RECORD_DTYPE,
            chunks=(chunk_rows,),
            compression="gzip",
            compression_opts=4,
        )

        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            dataset[start:end] = source[start:end]

            print(
                f"Written {end:,} / {total_rows:,} records"
            )

    del source

    print("\nHDF5 creation completed.")
    print("Output:", output_path)
    print("HDF5 file size:", output_path.stat().st_size, "bytes")
    print("Raw file size:", total_rows * RECORD_DTYPE.itemsize, "bytes")

    return output_path
