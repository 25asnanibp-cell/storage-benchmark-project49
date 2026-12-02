
from pathlib import Path
import numpy as np

from storagebench.synth import generate_records
from storagebench.backends import (
    CSVAdapter,
    ParquetAdapter,
    MemmapAdapter,
    HDF5Adapter,
)


def test_storage_backends():
    records = generate_records(1000)

    output_dir = Path("results/backend_test")
    output_dir.mkdir(parents=True, exist_ok=True)

    adapters = {
        "CSV": (CSVAdapter(), output_dir / "records.csv"),
        "Parquet": (ParquetAdapter(), output_dir / "records.parquet"),
        "Memmap": (MemmapAdapter(), output_dir / "records.dat"),
        "HDF5": (HDF5Adapter(), output_dir / "records.h5"),
    }

    for name, (adapter, path) in adapters.items():
        print(f"\nTesting {name}...")

        adapter.write(path, records)
        loaded = adapter.read(path)

        print("Original shape:", records.shape)
        print("Loaded shape:", loaded.shape)
        print("Loaded dtype:", loaded.dtype)

        assert loaded.shape == records.shape
        assert loaded.dtype == records.dtype
        assert np.array_equal(loaded, records)

        print(f"{name}: PASSED")


if __name__ == "__main__":
    test_storage_backends()
