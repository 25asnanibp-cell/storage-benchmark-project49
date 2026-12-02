
"""
Checksum utilities for Project 49.

Implements:
1. CRC32 checksum
2. Fletcher-32 checksum
3. Checksum verification
4. Data integrity validation
"""

import zlib
import numpy as np

from .exceptions import DataIntegrityError


def _as_bytes(data):
    """
    Convert supported input data into a contiguous byte sequence.

    Supports NumPy arrays, bytes, bytearray and memoryview.
    """

    if isinstance(data, bytes):
        return data

    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)

    if isinstance(data, np.ndarray):
        return np.ascontiguousarray(data).view(np.uint8).tobytes()

    raise TypeError(
        "Input must be a NumPy array or bytes-like object."
    )


def crc32_checksum(data):
    """
    Calculate CRC32 checksum.

    Returns an unsigned 32-bit integer.
    """

    raw_data = _as_bytes(data)

    return zlib.crc32(raw_data) & 0xFFFFFFFF


def fletcher32_checksum(data):
    """
    Calculate Fletcher-32 checksum.

    Processes data as 16-bit big-endian words.
    """

    raw_data = _as_bytes(data)

    sum1 = 0
    sum2 = 0

    # Add padding if the byte count is odd.
    if len(raw_data) % 2 != 0:
        raw_data += b"\x00"

    # Process two bytes at a time.
    for index in range(0, len(raw_data), 2):

        word = (
            (raw_data[index] << 8)
            | raw_data[index + 1]
        )

        sum1 += word
        sum2 += sum1

        # Periodically reduce sums to avoid excessive growth.
        if index % 720 == 718:
            sum1 %= 65535
            sum2 %= 65535

    sum1 %= 65535
    sum2 %= 65535

    return (sum2 << 16) | sum1


def calculate_checksum(data, algorithm="crc32"):
    """Calculate a checksum using the selected algorithm."""

    algorithm = algorithm.lower()

    if algorithm == "crc32":
        return crc32_checksum(data)

    if algorithm in ("fletcher32", "fletcher"):
        return fletcher32_checksum(data)

    raise ValueError(
        f"Unsupported checksum algorithm: {algorithm}"
    )


def verify_checksum(data, expected_checksum, algorithm="crc32"):
    """
    Compare calculated checksum with the expected checksum.

    Returns True if data is unchanged, otherwise False.
    """

    actual_checksum = calculate_checksum(data, algorithm)

    return actual_checksum == expected_checksum


def assert_integrity(data, expected_checksum, algorithm="crc32"):
    """
    Validate data integrity.

    Raises DataIntegrityError if the checksum does not match.
    """

    if not verify_checksum(
        data,
        expected_checksum,
        algorithm,
    ):
        actual = calculate_checksum(data, algorithm)

        raise DataIntegrityError(
            f"Data integrity check failed. "
            f"Expected: {expected_checksum}, "
            f"Actual: {actual}, "
            f"Algorithm: {algorithm}"
        )

    return True
