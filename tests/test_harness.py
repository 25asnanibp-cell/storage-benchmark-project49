
"""
Tests for the Project 49 benchmark harness.
"""

from storagebench.synth import generate_records
from storagebench.harness import BenchmarkHarness


def test_benchmark_harness():

    # Generate a small dataset.
    records = generate_records(1000)

    print("\nGenerated records:", len(records))
    print("Record size:", records.dtype.itemsize, "bytes")

    # Initialize benchmark harness.
    harness = BenchmarkHarness(
        output_dir="results/harness_tests",
        warmup_runs=0,
    )

    # Benchmark all four storage formats.
    results = harness.run(records)

    # Display results.
    print("\nBENCHMARK RESULTS")
    print("=" * 80)

    print(
        results[
            [
                "backend",
                "write_time_seconds",
                "first_read_seconds",
                "write_throughput_MB_s",
                "read_throughput_MB_s",
                "compression_ratio",
            ]
        ].to_string(index=False)
    )

    # Check that all four backends were tested.
    assert len(results) == 4

    expected_backends = {
        "CSV",
        "Parquet",
        "Memmap",
        "HDF5",
    }

    assert set(results["backend"]) == expected_backends

    # Check that measurements are valid.
    assert (results["write_time_seconds"] >= 0).all()
    assert (results["first_read_seconds"] >= 0).all()
    assert (results["file_size_bytes"] > 0).all()

    # Save benchmark results.
    output_path = harness.save_results()

    assert output_path.exists()

    print("\nBenchmark harness tests: PASSED")


if __name__ == "__main__":
    test_benchmark_harness()
