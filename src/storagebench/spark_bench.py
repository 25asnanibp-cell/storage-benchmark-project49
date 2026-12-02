"""Spark CSV vs Parquet benchmark for Project 49."""

from pathlib import Path
import shutil
import time

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col


def create_spark_session():
    return (
        SparkSession.builder
        .appName("Project49_StorageBenchmark")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.parquet.filterPushdown", "true")
        .getOrCreate()
    )


def get_size_mb(path):
    path = Path(path)
    if path.is_file():
        total_bytes = path.stat().st_size
    else:
        total_bytes = sum(
            f.stat().st_size for f in path.rglob("*") if f.is_file()
        )
    return total_bytes / (1024 * 1024)


def read_dataset(spark, path, fmt):
    reader = spark.read
    if fmt == "csv":
        return (
            reader.option("header", True)
            .option("inferSchema", True)
            .csv(str(path))
        )
    return reader.format(fmt).load(str(path))


def benchmark_read(spark, path, fmt):
    start = time.perf_counter()
    df = read_dataset(spark, path, fmt)
    row_count = df.count()
    elapsed = time.perf_counter() - start

    size_mb = get_size_mb(path)

    return {
        "format": fmt,
        "operation": "read",
        "seconds": elapsed,
        "rows": row_count,
        "size_mb": size_mb,
        "throughput_MB_per_second": size_mb / elapsed if elapsed else 0,
    }


def benchmark_write(spark, df, output_path, fmt):
    output_path = Path(output_path)

    if output_path.exists():
        if output_path.is_dir():
            shutil.rmtree(output_path)
        else:
            output_path.unlink()

    start = time.perf_counter()
    df.write.mode("overwrite").format(fmt).save(str(output_path))
    elapsed = time.perf_counter() - start

    size_mb = get_size_mb(output_path)

    return {
        "format": fmt,
        "operation": "write",
        "seconds": elapsed,
        "rows": df.count(),
        "size_mb": size_mb,
        "throughput_MB_per_second": size_mb / elapsed if elapsed else 0,
    }


def run_spark_benchmarks(
    input_dir="results/spark",
    output_dir="results/spark/benchmark",
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("ERROR")

    results = []
    csv_df = None
    parquet_df = None

    try:
        csv_path = input_dir / "records_1m.csv"
        parquet_path = input_dir / "records_1m.parquet"

        print("\nPROJECT 49 - SPARK STORAGE BENCHMARK")
        print("=" * 55)

        print("\n1. CSV read benchmark")
        csv_df = read_dataset(spark, csv_path, "csv")
        csv_df.cache()
        csv_df.count()
        results.append(benchmark_read(spark, csv_path, "csv"))

        print("\n2. Parquet read benchmark")
        parquet_df = read_dataset(spark, parquet_path, "parquet")
        parquet_df.cache()
        parquet_df.count()
        results.append(benchmark_read(spark, parquet_path, "parquet"))

        print("\n3. CSV write benchmark")
        results.append(
            benchmark_write(spark, csv_df, output_dir / "csv_output", "csv")
        )

        print("\n4. Parquet write benchmark")
        results.append(
            benchmark_write(
                spark, parquet_df, output_dir / "parquet_output", "parquet"
            )
        )

        print("\n5. Partitioned Parquet write")
        partition_path = output_dir / "partitioned_parquet"

        if partition_path.exists():
            shutil.rmtree(partition_path)

        start = time.perf_counter()
        parquet_df.write.mode("overwrite").partitionBy(
            "category"
        ).parquet(str(partition_path))
        partition_seconds = time.perf_counter() - start

        partition_size = get_size_mb(partition_path)

        results.append({
            "format": "partitioned_parquet",
            "operation": "write",
            "seconds": partition_seconds,
            "rows": parquet_df.count(),
            "size_mb": partition_size,
            "throughput_MB_per_second": (
                partition_size / partition_seconds if partition_seconds else 0
            ),
        })

        # Remove cached DataFrames so Spark scans the source files.
        csv_df.unpersist()
        parquet_df.unpersist()
        spark.catalog.clearCache()

        print("\n6. CSV predicate filter (comparison)")
        # CSV does not support Parquet-style storage predicate pushdown.
        csv_filtered = read_dataset(spark, csv_path, "csv").filter(
            col("value") < 0.10
        )
        csv_filtered.explain(True)

        start = time.perf_counter()
        csv_matches = csv_filtered.count()
        csv_filter_seconds = time.perf_counter() - start

        results.append({
            "format": "csv",
            "operation": "predicate_filter",
            "seconds": csv_filter_seconds,
            "rows": csv_matches,
            "size_mb": None,
            "throughput_MB_per_second": None,
        })

        print("CSV matched rows:", csv_matches)
        print("CSV filter time:", round(csv_filter_seconds, 4), "seconds")

        print("\n7. Parquet predicate pushdown")
        # Fresh read: do not reuse the cached DataFrame for this test.
        parquet_filtered = spark.read.parquet(str(parquet_path)).filter(
            col("value") < 0.10
        )
        parquet_filtered.explain(True)

        start = time.perf_counter()
        parquet_matches = parquet_filtered.count()
        parquet_filter_seconds = time.perf_counter() - start

        results.append({
            "format": "parquet",
            "operation": "predicate_filter",
            "seconds": parquet_filter_seconds,
            "rows": parquet_matches,
            "size_mb": None,
            "throughput_MB_per_second": None,
        })

        print("Parquet matched rows:", parquet_matches)
        print("Parquet filter time:", round(parquet_filter_seconds, 4), "seconds")

        print("\n8. Partition pruning")
        partitioned = spark.read.parquet(str(partition_path)).filter(
            col("category") == 10
        )
        partitioned.explain(True)

        partition_rows = partitioned.count()
        print("Partition-filtered rows:", partition_rows)

        results_df = pd.DataFrame(results)
        results_path = output_dir / "spark_benchmark_results.csv"
        results_df.to_csv(results_path, index=False)

        print("\nBENCHMARK RESULTS")
        print(results_df.to_string(index=False))
        print("\nSaved:", results_path)

        return results_df

    finally:
        if csv_df is not None:
            csv_df.unpersist()
        if parquet_df is not None:
            parquet_df.unpersist()
        spark.stop()


if __name__ == "__main__":
    run_spark_benchmarks()

