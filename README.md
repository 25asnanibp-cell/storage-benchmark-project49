# Project 49: Empirical Storage Engine Benchmark

## Overview

This project benchmarks four storage formats — CSV, Parquet, NumPy Memmap, and HDF5 — to evaluate their performance in data storage, reading, writing, memory layout, and query operations.

It combines Python, statistical modeling, memory-layout experiments, Apache Spark, and PyTorch to study how different storage formats perform under different workloads.

## Objectives

- Implement an object-oriented storage benchmarking framework.
- Compare CSV, Parquet, Memmap, and HDF5 storage backends.
- Generate and benchmark large structured datasets containing up to 50 million records.
- Analyze C-contiguous and Fortran-contiguous memory layouts.
- Implement checksum operations using Numba.
- Perform statistical analysis using Statsmodels and Scikit-learn.
- Benchmark Spark read/write operations and predicate filtering.
- Train a PyTorch neural network to predict suitable storage backends.

## Technologies Used

- Python 3
- NumPy and Pandas
- PyArrow
- HDF5 / h5py
- Numba
- Statsmodels and Patsy
- Scikit-learn
- Apache Spark / PySpark
- PyTorch
- Matplotlib / Seaborn
- Pytest

## Project Structure

```text
storage-benchmark-project49/
│
├── src/
│   └── storagebench/
│       ├── backends.py
│       ├── checksum.py
│       ├── costmodel.py
│       ├── exceptions.py
│       ├── harness.py
│       ├── io_bench.py
│       ├── kernels.py
│       ├── layout.py
│       ├── layout_bench.py
│       ├── modeling.py
│       ├── synth.py
│       ├── spark_bench.py
│       ├── phase4_storage.py
│       └── viz.py
│
├── scripts/
│   └── spark_job.py
│
├── tests/
├── results/
├── dist/
├── pyproject.toml
└── README.md
```

## Storage Backends

| Backend | Description |
|---|---|
| CSV | Text-based storage |
| Parquet | Column-oriented storage |
| Memmap | Memory-mapped binary storage |
| HDF5 | Hierarchical storage with compression support |

## Major Experiments

### 1. Storage Benchmarking
Compared storage backends using read/write operations, latency, throughput, and data integrity checks.

### 2. Statistical Modeling
Used OLS regression, ANOVA, and Scikit-learn validation to analyze factors affecting query latency.

### 3. Memory Layout and Checksums
Generated 50 million structured records, compared C and Fortran memory layouts, and implemented Numba-accelerated checksum operations.

### 4. I/O Benchmarking
Compared Memmap and HDF5 using first-read, random-read, and sequential-scan measurements.

### 5. Apache Spark
Compared CSV and Parquet read/write performance, predicate filtering, and partitioned Parquet execution using local Spark.

### 6. Neural Cost Model
Implemented a PyTorch neural network to estimate query latency and recommend a storage backend for a given dataset size and selectivity.

## Selected Experimental Results

| Experiment | Result |
|---|---:|
| Generated structured records | 50 million |
| Raw dataset size | Approximately 1.65 GB |
| Compressed HDF5 dataset | Approximately 949 MB |
| Statistical model R² | 0.961 |
| Neural model test MAE | 0.001397 seconds |
| Spark CSV read | 1.111 seconds |
| Spark Parquet read | 0.196 seconds |
| Spark CSV output size | Approximately 51.81 MB |
| Spark Parquet output size | Approximately 20.14 MB |

*Results are specific to the machine and benchmark configuration used.*

## Installation

Clone the repository:

```bash
git clone https://github.com/25asnanibp-cell/storage-benchmark-project49.git
cd storage-benchmark-project49
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install the project:

```bash
python -m pip install -e .
```

Install development dependencies:

```bash
python -m pip install pytest build
```

Optional dependencies:

```bash
python -m pip install torch pyspark
```

## Run Tests

```bash
python -m pytest -q
```

## Build the Wheel

```bash
python -m build --wheel
```

The generated wheel is available in the `dist/` directory.

## Limitations

- Benchmark measurements depend on the hardware and operating system.
- The I/O benchmark does not explicitly clear the operating system cache; first-read measurements should not be interpreted as guaranteed cold-cache measurements.
- The checksum experiment currently operates on the ID field rather than every byte of each structured record.
- Spark experiments use local execution (`local[*]`), not a multi-node cluster.
- The neural cost model uses a relatively small experimental dataset and should be considered a prototype rather than a production prediction system.

## Conclusion

This project demonstrates how storage format, memory layout, compression, query operations, and execution environment influence data-processing performance. It also combines empirical benchmarking with statistical and machine-learning approaches to support storage-backend selection.

**Project:** 49 – Empirical Storage Engine Benchmark  
**Repository:** [GitHub – storage-benchmark-project49](https://github.com/25asnanibp-cell/storage-benchmark-project49)