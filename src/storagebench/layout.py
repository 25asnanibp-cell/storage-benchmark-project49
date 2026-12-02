
"""
Memory layout utilities for Project 49.

Handles structured NumPy arrays, memory order,
contiguity and stride information.
"""

import numpy as np

from .synth import RECORD_DTYPE
from .exceptions import SchemaFidelityError


def validate_records(records):
    """Validate the structured record schema."""

    if not isinstance(records, np.ndarray):
        raise SchemaFidelityError(
            "Input must be a NumPy ndarray."
        )

    if records.dtype.names != RECORD_DTYPE.names:
        raise SchemaFidelityError(
            f"Invalid fields: {records.dtype.names}"
        )

    if records.dtype.itemsize != RECORD_DTYPE.itemsize:
        raise SchemaFidelityError(
            "Record size does not match expected schema."
        )

    return True


def to_c_contiguous(records):
    """Return records in C-contiguous memory order."""

    validate_records(records)

    return np.ascontiguousarray(records)


def to_fortran_contiguous(records):
    """Return records in Fortran-contiguous memory order."""

    validate_records(records)

    return np.asfortranarray(records)


def get_layout_info(records):
    """Return useful memory layout information."""

    validate_records(records)

    return {
        "shape": records.shape,
        "dtype": str(records.dtype),
        "record_size": records.dtype.itemsize,
        "total_bytes": records.nbytes,
        "strides": records.strides,
        "c_contiguous": records.flags.c_contiguous,
        "f_contiguous": records.flags.f_contiguous,
        "writeable": records.flags.writeable,
        "aligned": records.flags.aligned,
    }


def get_strided_view(records, step=2):
    """Return a view containing every nth record."""

    validate_records(records)

    if not isinstance(step, int) or step <= 0:
        raise ValueError("Step must be a positive integer.")

    return records[::step]


def convert_memory_order(records):
    """Create C and Fortran order representations."""

    return {
        "c_order": to_c_contiguous(records),
        "f_order": to_fortran_contiguous(records),
    }
