
"""Visualization utilities for Project 49."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_io_comparison(
    results_path="results/io/io_benchmark_results.csv",
    output_dir="results/plots",
):
    """Create multi-metric I/O comparison charts."""

    results_path = Path(results_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results_path.exists():
        raise FileNotFoundError(results_path)

    df = pd.read_csv(results_path)

    required = {
        "backend",
        "first_read_seconds",
        "random_read_median_seconds",
        "sequential_scan_median_seconds",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    sns.set_theme(style="whitegrid")

    metrics = [
        ("first_read_seconds", "First Read Time"),
        ("random_read_median_seconds", "Random Read Time"),
        ("sequential_scan_median_seconds", "Sequential Scan Time"),
    ]

    for column, title in metrics:
        plt.figure(figsize=(8, 5))

        sns.barplot(
            data=df,
            x="backend",
            y=column,
            errorbar=None,
        )

        plt.title(title)
        plt.xlabel("Storage Backend")
        plt.ylabel("Time (seconds)")
        plt.tight_layout()

        output_file = output_dir / f"{column}.png"
        plt.savefig(output_file, dpi=150)
        plt.close()

        print("Saved:", output_file)

    # Combined multi-metric comparison.
    long_df = df.melt(
        id_vars="backend",
        value_vars=[column for column, _ in metrics],
        var_name="metric",
        value_name="seconds",
    )

    plt.figure(figsize=(11, 6))

    sns.catplot(
        data=long_df,
        x="backend",
        y="seconds",
        hue="backend",
        col="metric",
        kind="bar",
        errorbar=None,
        sharey=False,
        height=4,
        aspect=0.9,
    )

    plt.tight_layout()
    output_file = output_dir / "io_multi_metric_comparison.png"
    plt.savefig(output_file, dpi=150)
    plt.close("all")

    print("Saved:", output_file)

    return long_df


def calculate_pareto_frontier(
    data,
    x_column,
    y_column,
):
    """
    Return rows that are not dominated when minimizing
    both x_column and y_column.
    """

    if data.empty:
        return data.copy()

    values = data[[x_column, y_column]].to_numpy()

    keep = []

    for i, (x, y) in enumerate(values):
        dominated = any(
            (other_x <= x and other_y <= y)
            and (other_x < x or other_y < y)
            for j, (other_x, other_y) in enumerate(values)
            if i != j
        )

        keep.append(not dominated)

    return data.loc[keep].sort_values(x_column)


def plot_pareto_frontier(
    results_path="results/io/io_benchmark_results.csv",
    output_dir="results/plots",
):
    """Plot storage performance against first-read latency."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_path)

    frontier = calculate_pareto_frontier(
        df,
        "first_read_seconds",
        "sequential_scan_median_seconds",
    )

    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x="first_read_seconds",
        y="sequential_scan_median_seconds",
        hue="backend",
        s=150,
    )

    sns.lineplot(
        data=frontier,
        x="first_read_seconds",
        y="sequential_scan_median_seconds",
        color="black",
        marker="o",
        linestyle="--",
        label="Pareto frontier",
    )

    plt.title("Storage Backend Pareto Frontier")
    plt.xlabel("First Read Time (seconds)")
    plt.ylabel("Sequential Scan Time (seconds)")
    plt.tight_layout()

    output_file = output_dir / "pareto_frontier.png"
    plt.savefig(output_file, dpi=150)
    plt.close()

    print("Saved:", output_file)

    return frontier
