
"""
Tests for Project 49 checksum functions.
"""

import numpy as np

from storagebench.synth import generate_records

from storagebench.checksum import (
    crc32_checksum,
    fletcher32_checksum,
    calculate_checksum,
    verify_checksum,
    assert_integrity,
)

from storagebench.exceptions import DataIntegrityError


def test_checksum_algorithms():

    records = generate_records(1000)

    # Calculate checksums.
    crc = crc32_checksum(records)
    fletcher = fletcher32_checksum(records)

    print("CRC32:", crc)
    print("Fletcher32:", fletcher)

    # Verify original data.
    assert verify_checksum(records, crc, "crc32")
    assert verify_checksum(records, fletcher, "fletcher32")

    print("Original data verification: PASSED")

    # Test assert_integrity.
    assert assert_integrity(records, crc, "crc32")

    print("Integrity assertion: PASSED")

    # Change one value to simulate corruption.
    corrupted = records.copy()
    corrupted["value"][0] += 100

    # Corrupted data must fail verification.
    assert not verify_checksum(corrupted, crc, "crc32")
    assert not verify_checksum(corrupted, fletcher, "fletcher32")

    print("Corrupted data detection: PASSED")

    # Confirm the custom exception is raised.
    try:
        assert_integrity(corrupted, crc, "crc32")
        raise AssertionError("Expected DataIntegrityError was not raised")

    except DataIntegrityError:
        print("DataIntegrityError detection: PASSED")


def test_empty_data():

    empty_data = np.array([], dtype=np.uint8)

    crc = crc32_checksum(empty_data)
    fletcher = fletcher32_checksum(empty_data)

    assert verify_checksum(empty_data, crc, "crc32")
    assert verify_checksum(empty_data, fletcher, "fletcher32")

    print("Empty data test: PASSED")


if __name__ == "__main__":

    test_checksum_algorithms()
    test_empty_data()

    print("\nAll checksum tests passed!")
