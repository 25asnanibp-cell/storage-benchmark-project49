
import numpy as np

from storagebench.synth import generate_records

from storagebench.checksum import (
    crc32_checksum,
    fletcher32_checksum,
)

from storagebench.kernels import (
    crc32_numba,
    fletcher32_numba,
    byte_checksum,
    sequential_sum,
    random_slice_sum,
    sequential_scan_count,
)


def test_numba_kernels():

    records = generate_records(1000)

    # Convert structured records to raw bytes.
    raw_data = np.ascontiguousarray(records).view(np.uint8)

    # Compare Python and Numba CRC32.
    python_crc = crc32_checksum(records)
    numba_crc = int(crc32_numba(raw_data))

    assert python_crc == numba_crc

    print("CRC32 Python vs Numba: PASSED")

    # Compare Python and Numba Fletcher32.
    python_fletcher = fletcher32_checksum(records)
    numba_fletcher = int(fletcher32_numba(raw_data))

    assert python_fletcher == numba_fletcher

    print("Fletcher32 Python vs Numba: PASSED")

    # Test vectorized operation.
    values = np.array([1, 2, 3, 4], dtype=np.uint8)
    result = byte_checksum(values)

    assert result.shape == values.shape

    print("Numba vectorize: PASSED")

    # Test sequential sum.
    numbers = np.array([1, 2, 3, 4, 5], dtype=np.float64)

    assert sequential_sum(numbers) == 15.0

    print("Sequential sum: PASSED")

    # Test random slice sum.
    indices = np.array([0, 2, 4], dtype=np.int64)

    assert random_slice_sum(numbers, indices) == 9.0

    print("Random slice sum: PASSED")

    # Test threshold scan.
    assert sequential_scan_count(numbers, 4.0) == 3

    print("Sequential scan: PASSED")


if __name__ == "__main__":

    test_numba_kernels()

    print("\nAll Numba kernel tests passed!")
