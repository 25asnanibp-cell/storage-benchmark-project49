
"""
Numba-accelerated computational kernels for Project 49.
"""

import numpy as np
from numba import njit, vectorize, uint32, uint8


@njit
def crc32_numba(data):
    """
    CRC32 calculation using the standard
    reflected CRC-32 polynomial.
    """

    crc = np.uint32(0xFFFFFFFF)

    for i in range(data.size):
        crc ^= np.uint32(data[i])

        for _ in range(8):
            if crc & np.uint32(1):
                crc = (
                    crc >> np.uint32(1)
                ) ^ np.uint32(0xEDB88320)
            else:
                crc >>= np.uint32(1)

    return np.uint32(crc ^ np.uint32(0xFFFFFFFF))


@njit
def fletcher32_numba(data):
    """
    Fletcher-32 checksum over big-endian 16-bit words.
    """

    sum1 = 0
    sum2 = 0

    for i in range(0, data.size, 2):

        high = int(data[i])

        if i + 1 < data.size:
            low = int(data[i + 1])
        else:
            low = 0

        word = (high << 8) | low

        sum1 += word
        sum2 += sum1

        if i % 720 == 718:
            sum1 %= 65535
            sum2 %= 65535

    sum1 %= 65535
    sum2 %= 65535

    return np.uint32((sum2 << 16) | sum1)


@vectorize([uint32(uint8)])
def byte_checksum(value):
    """
    Simple element-wise byte transformation.

    Demonstrates Numba @vectorize.
    This is not a complete CRC32 algorithm.
    """

    return uint32(value) * uint32(2654435761)


@njit
def sequential_sum(values):
    """Calculate the sum of an array using Numba."""

    total = 0.0

    for i in range(values.size):
        total += values[i]

    return total


@njit
def random_slice_sum(values, indices):
    """Sum values at selected indices."""

    total = 0.0

    for i in range(indices.size):
        total += values[indices[i]]

    return total


@njit
def sequential_scan_count(values, threshold):
    """Count values below a threshold."""

    count = 0

    for i in range(values.size):
        if values[i] < threshold:
            count += 1

    return count
