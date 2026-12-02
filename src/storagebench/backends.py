
"""
Storage backend adapters for Project 49.
CSV, Parquet, NumPy Memmap and HDF5.
"""

from abc import ABC, abstractmethod
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .synth import RECORD_DTYPE
from .layout import validate_records
from .exceptions import (
    StorageWriteError,
    StorageReadError,
    SchemaFidelityError,
)


def dataframe_to_records(df):
    """Convert a DataFrame into the exact project record schema."""

    expected_fields = RECORD_DTYPE.names

    if tuple(df.columns) != expected_fields:
        raise SchemaFidelityError(
            f"Expected columns {expected_fields}, "
            f"got {tuple(df.columns)}"
        )

    records = np.empty(len(df), dtype=RECORD_DTYPE)

    try:
        for field in expected_fields:
            field_dtype = RECORD_DTYPE.fields[field][0]

            records[field] = df[field].to_numpy(
                dtype=field_dtype
            )

    except (ValueError, TypeError, OverflowError) as exc:
        raise SchemaFidelityError(
            f"Unable to convert DataFrame to project schema: {exc}"
        ) from exc

    validate_records(records)
    return records


class StorageBackend(ABC):
    """Common interface for all storage adapters."""

    @abstractmethod
    def write(self, path, records):
        pass

    @abstractmethod
    def read(self, path):
        pass


class CSVAdapter(StorageBackend):
    """CSV storage adapter with round-trip float precision."""

    def write(self, path, records):
        path = Path(path)

        try:
            validate_records(records)
            path.parent.mkdir(parents=True, exist_ok=True)

            pd.DataFrame.from_records(records).to_csv(
                path,
                index=False,
                float_format="%.17g",
            )

            return path

        except Exception as exc:
            raise StorageWriteError(
                f"CSV write failed: {exc}"
            ) from exc

    def read(self, path):
        try:
            df = pd.read_csv(
                path,
                float_precision="round_trip",
            )

            return dataframe_to_records(df)

        except Exception as exc:
            raise StorageReadError(
                f"CSV read failed: {exc}"
            ) from exc


class ParquetAdapter(StorageBackend):
    """Parquet storage adapter using PyArrow and Snappy compression."""

    def write(self, path, records):
        path = Path(path)

        try:
            validate_records(records)
            path.parent.mkdir(parents=True, exist_ok=True)

            pd.DataFrame.from_records(records).to_parquet(
                path,
                index=False,
                engine="pyarrow",
                compression="snappy",
            )

            return path

        except Exception as exc:
            raise StorageWriteError(
                f"Parquet write failed: {exc}"
            ) from exc

    def read(self, path):
        try:
            df = pd.read_parquet(
                path,
                engine="pyarrow",
            )

            return dataframe_to_records(df)

        except Exception as exc:
            raise StorageReadError(
                f"Parquet read failed: {exc}"
            ) from exc


class MemmapAdapter(StorageBackend):
    """NumPy memory-mapped binary storage adapter."""

    def write(self, path, records):
        path = Path(path)

        try:
            validate_records(records)
            path.parent.mkdir(parents=True, exist_ok=True)

            mapped = np.memmap(
                path,
                dtype=RECORD_DTYPE,
                mode="w+",
                shape=records.shape,
            )

            try:
                mapped[:] = records
                mapped.flush()
            finally:
                del mapped

            return path

        except Exception as exc:
            raise StorageWriteError(
                f"Memmap write failed: {exc}"
            ) from exc

    def read(self, path):
        try:
            path = Path(path)

            if not path.exists():
                raise FileNotFoundError(path)

            file_size = path.stat().st_size

            if file_size % RECORD_DTYPE.itemsize != 0:
                raise SchemaFidelityError(
                    "Invalid memmap file size."
                )

            count = file_size // RECORD_DTYPE.itemsize

            if count == 0:
                return np.empty(0, dtype=RECORD_DTYPE)

            mapped = np.memmap(
                path,
                dtype=RECORD_DTYPE,
                mode="r",
                shape=(count,),
            )

            try:
                records = np.array(mapped, copy=True)
            finally:
                del mapped

            validate_records(records)
            return records

        except Exception as exc:
            raise StorageReadError(
                f"Memmap read failed: {exc}"
            ) from exc


class HDF5Adapter(StorageBackend):
    """HDF5 storage adapter with gzip compression."""

    def write(self, path, records):
        path = Path(path)

        try:
            validate_records(records)
            path.parent.mkdir(parents=True, exist_ok=True)

            with h5py.File(path, "w") as h5_file:
                if len(records) > 0:
                    h5_file.create_dataset(
                        "records",
                        data=records,
                        chunks=True,
                        compression="gzip",
                        compression_opts=4,
                    )
                else:
                    h5_file.create_dataset(
                        "records",
                        data=records,
                    )

            return path

        except Exception as exc:
            raise StorageWriteError(
                f"HDF5 write failed: {exc}"
            ) from exc

    def read(self, path):
        try:
            with h5py.File(path, "r") as h5_file:
                if "records" not in h5_file:
                    raise SchemaFidelityError(
                        "HDF5 file does not contain 'records' dataset."
                    )

                records = h5_file["records"][:]

            if records.dtype != RECORD_DTYPE:
                raise SchemaFidelityError(
                    f"Expected dtype {RECORD_DTYPE}, "
                    f"got {records.dtype}"
                )

            validate_records(records)
            return records

        except Exception as exc:
            raise StorageReadError(
                f"HDF5 read failed: {exc}"
            ) from exc
