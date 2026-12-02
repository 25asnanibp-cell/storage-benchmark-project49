
"""
Statistical modeling for Project 49.

Features:
- Real storage benchmark measurements
- Warm-up runs and repeated measurements
- Median query latency
- Patsy categorical contrasts and interaction effects
- Statsmodels OLS regression and Type II ANOVA
- Scikit-learn grouped validation
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from .synth import generate_records
from .backends import (
    CSVAdapter,
    ParquetAdapter,
    MemmapAdapter,
    HDF5Adapter,
)


# Keep the same formula for OLS and validation.
MODEL_FORMULA = (
    "log_query_latency ~ log_dataset_size + selectivity "
    "+ C(backend) "
    "+ log_dataset_size:C(backend) "
    "+ selectivity:C(backend)"
)


def generate_experimental_dataset(
    output_dir="results/modeling",
    dataset_sizes=(1000, 10000, 50000),
    selectivities=(0.01, 0.10, 0.50),
    repetitions=5,
    warmup_runs=1,
):
    """
    Collect real read-and-filter latency measurements.

    Each measurement includes:
    1. Reading records from the storage backend.
    2. Filtering records using the value field.

    Initial warm-up runs are discarded.
    The median of repeated measurements is used later
    to reduce the effect of unusually slow observations.
    """

    if repetitions < 1:
        raise ValueError("repetitions must be at least 1.")

    if warmup_runs < 0:
        raise ValueError("warmup_runs cannot be negative.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    backends = {
        "CSV": (CSVAdapter(), ".csv"),
        "Parquet": (ParquetAdapter(), ".parquet"),
        "Memmap": (MemmapAdapter(), ".dat"),
        "HDF5": (HDF5Adapter(), ".h5"),
    }

    results = []

    print("=" * 65)
    print("PROJECT 49 - EXPERIMENTAL DATA COLLECTION")
    print("=" * 65)

    for size in dataset_sizes:

        print(f"\nGenerating {size:,} records...")

        records = generate_records(size, seed=42)

        for backend_name, (backend, extension) in backends.items():

            file_path = (
                output_dir
                / f"records_{size}_{backend_name.lower()}{extension}"
            )

            print(f"\nBackend: {backend_name}")

            # Write the dataset before measuring query latency.
            backend.write(file_path, records)

            for selectivity in selectivities:

                threshold = selectivity

                def execute_query():
                    """Read the complete dataset and filter its records."""

                    loaded_records = backend.read(file_path)

                    matching_records = loaded_records[
                        loaded_records["value"] < threshold
                    ]

                    return len(matching_records)

                # Warm-up measurements are discarded.
                for _ in range(warmup_runs):
                    execute_query()

                measured_times = []
                matched_records = 0

                # Collect actual measurements.
                for repetition in range(repetitions):

                    start_time = time.perf_counter()

                    matched_records = execute_query()

                    elapsed = time.perf_counter() - start_time

                    measured_times.append(elapsed)

                median_latency = float(np.median(measured_times))
                mean_latency = float(np.mean(measured_times))
                std_latency = float(np.std(measured_times))

                results.append({
                    "backend": backend_name,
                    "dataset_size": size,
                    "selectivity": selectivity,
                    "query_latency": median_latency,
                    "mean_latency": mean_latency,
                    "std_latency": std_latency,
                    "repetitions": repetitions,
                    "matched_records": matched_records,
                })

                print(
                    f"Selectivity: {selectivity:.0%} | "
                    f"Median: {median_latency:.6f}s | "
                    f"Mean: {mean_latency:.6f}s"
                )

    results_df = pd.DataFrame(results)

    output_file = output_dir / "experimental_results.csv"

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("EXPERIMENTAL DATA COLLECTION COMPLETED")
    print("=" * 65)

    print(f"Total observations: {len(results_df)}")
    print(f"Saved to: {output_file}")

    return results_df


def prepare_model_data(data):
    """Validate and prepare benchmark data for regression."""

    required_columns = {
        "backend",
        "dataset_size",
        "selectivity",
        "query_latency",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    model_data = data.copy()

    model_data = model_data.dropna(
        subset=list(required_columns)
    )

    if len(model_data) < 10:
        raise ValueError(
            "At least 10 benchmark observations are required."
        )

    if (model_data["query_latency"] <= 0).any():
        raise ValueError(
            "Query latency must be positive."
        )

    if (model_data["dataset_size"] <= 0).any():
        raise ValueError(
            "Dataset size must be positive."
        )

    if not model_data["selectivity"].between(0, 1).all():
        raise ValueError(
            "Selectivity must be between 0 and 1."
        )

    model_data["backend"] = model_data["backend"].astype(
        "category"
    )

    # Log transformations help handle scale differences
    # and positively skewed latency measurements.
    model_data["log_dataset_size"] = np.log1p(
        model_data["dataset_size"]
    )

    model_data["log_query_latency"] = np.log(
        model_data["query_latency"]
    )

    return model_data


def fit_ols_model(data):
    """
    Fit an OLS regression model with backend interactions.

    The dependent variable is log-transformed query latency.
    Patsy C(backend) uses categorical treatment contrasts.
    """

    model_data = prepare_model_data(data)

    model = smf.ols(
        formula=MODEL_FORMULA,
        data=model_data,
    ).fit()

    return model


def perform_anova(model):
    """Perform Type II ANOVA on the fitted OLS model."""

    return sm.stats.anova_lm(
        model,
        typ=2,
    )


def validate_model(
    data,
    test_size=0.25,
    random_state=42,
):
    """
    Validate latency predictions using grouped train/test data.

    All repetitions belonging to the same experiment
    (backend, dataset size, selectivity) stay together.

    This prevents repeated measurements of the same
    experimental condition from leaking across the split.
    """

    model_data = prepare_model_data(data)

    # Create one group for each experimental condition.
    groups = (
        model_data["backend"].astype(str)
        + "_"
        + model_data["dataset_size"].astype(str)
        + "_"
        + model_data["selectivity"].astype(str)
    )

    if groups.nunique() < 4:
        raise ValueError(
            "At least four unique experimental conditions "
            "are required for grouped validation."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )

    train_indices, test_indices = next(
        splitter.split(
            model_data,
            groups=groups,
        )
    )

    train_data = model_data.iloc[train_indices]
    test_data = model_data.iloc[test_indices]

    # Fit the model only on training observations.
    model = smf.ols(
        formula=MODEL_FORMULA,
        data=train_data,
    ).fit()

    # Predict log latency and convert predictions back to seconds.
    log_predictions = model.predict(test_data)

    predictions = np.exp(log_predictions)

    actual = test_data["query_latency"]

    metrics = {
        "MAE_seconds": mean_absolute_error(
            actual,
            predictions,
        ),
        "RMSE_seconds": np.sqrt(
            mean_squared_error(
                actual,
                predictions,
            )
        ),
        "R2_seconds": r2_score(
            actual,
            predictions,
        ),
        "R2_log_scale": r2_score(
            test_data["log_query_latency"],
            log_predictions,
        ),
        "Training_observations": len(train_data),
        "Testing_observations": len(test_data),
        "Training_conditions": groups.iloc[
            train_indices
        ].nunique(),
        "Testing_conditions": groups.iloc[
            test_indices
        ].nunique(),
    }

    return model, metrics
