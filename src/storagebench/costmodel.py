from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch import nn


BACKENDS = ["CSV", "Parquet", "Memmap", "HDF5"]
FEATURE_COUNT = 2 + len(BACKENDS)

torch.manual_seed(42)
np.random.seed(42)


class StorageCostNetwork(nn.Module):
    """Neural network that predicts storage query latency."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(FEATURE_COUNT, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        return self.network(x)


def prepare_features(df):
    """Convert workload and backend information into model inputs."""
    features = []

    for _, row in df.iterrows():
        backend = str(row["backend"])
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend: {backend}")

        one_hot = [1.0 if backend == b else 0.0 for b in BACKENDS]

        features.append([
            np.log10(max(float(row["dataset_size"]), 1)),
            float(row["selectivity"]),
            *one_hot
        ])

    return np.asarray(features, dtype=np.float32)


def train_cost_model(
    data_path="results/modeling/experimental_results.csv",
    output_dir="results/modeling"
):
    """Evaluate the network and save a final model trained on all data."""

    data = pd.read_csv(data_path)

    required = {"backend", "dataset_size", "selectivity", "query_latency"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    data = data.dropna(subset=list(required)).copy()
    data = data[data["query_latency"] > 0].reset_index(drop=True)

    if len(data) < 12:
        raise ValueError("At least 12 valid observations are required.")

    X = prepare_features(data)
    y = np.log(data["query_latency"].to_numpy(dtype=np.float32)).reshape(-1, 1)

    # Hold out 20% of observations for evaluation.
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(data))
    split = max(1, int(len(data) * 0.8))
    train_idx, test_idx = indices[:split], indices[split:]

    def fit_network(train_x, train_y, epochs=700):
        x_mean = train_x.mean(axis=0)
        x_std = train_x.std(axis=0)
        x_std[x_std < 1e-8] = 1.0

        y_mean = train_y.mean(axis=0)
        y_std = train_y.std(axis=0)
        y_std[y_std < 1e-8] = 1.0

        scaled_x = (train_x - x_mean) / x_std
        scaled_y = (train_y - y_mean) / y_std

        model = StorageCostNetwork()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        loss_fn = nn.MSELoss()

        tx = torch.tensor(scaled_x, dtype=torch.float32)
        ty = torch.tensor(scaled_y, dtype=torch.float32)

        model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            predictions = model(tx)
            loss = loss_fn(predictions, ty)
            loss.backward()
            optimizer.step()

        return model, x_mean, x_std, y_mean, y_std

    # First model: evaluate on observations not used for training.
    eval_model, xm, xs, ym, ys = fit_network(
        X[train_idx], y[train_idx]
    )

    eval_model.eval()
    with torch.no_grad():
        test_x = torch.tensor(
            (X[test_idx] - xm) / xs, dtype=torch.float32
        )
        predicted_log = (
            eval_model(test_x).numpy() * ys + ym
        ).flatten()

    actual_seconds = np.exp(y[test_idx].flatten())
    predicted_seconds = np.exp(predicted_log)

    mae = float(np.mean(np.abs(actual_seconds - predicted_seconds)))
    rmse = float(np.sqrt(np.mean(
        (actual_seconds - predicted_seconds) ** 2
    )))

    # Final model: retrain on all observations for future recommendations.
    final_model, xm, xs, ym, ys = fit_network(X, y, epochs=1000)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    model_path = output / "storage_cost_model.pt"
    torch.save({
        "model_state_dict": final_model.state_dict(),
        "x_mean": xm,
        "x_std": xs,
        "y_mean": ym,
        "y_std": ys,
        "backends": BACKENDS,
        "feature_count": FEATURE_COUNT
    }, model_path)

    metrics = {
        "observations": int(len(data)),
        "training_observations": int(len(train_idx)),
        "test_observations": int(len(test_idx)),
        "test_mae_seconds": mae,
        "test_rmse_seconds": rmse,
        "target": "query_latency",
        "model": "PyTorch StorageCostNetwork"
    }

    metrics_path = output / "cost_model_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=4))

    print("\n" + "=" * 55)
    print("PROJECT 49 - PYTORCH STORAGE COST MODEL")
    print("=" * 55)
    print(f"Observations: {len(data)}")
    print(f"Training observations: {len(train_idx)}")
    print(f"Test observations: {len(test_idx)}")
    print(f"Test MAE:  {mae:.6f} seconds")
    print(f"Test RMSE: {rmse:.6f} seconds")
    print(f"\nSaved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")

    return metrics


def recommend_backend(dataset_size, selectivity,
                     model_path="results/modeling/storage_cost_model.pt"):
    """Predict latency for every backend and recommend the lowest."""

    checkpoint = torch.load(
        model_path, map_location="cpu", weights_only=False
    )

    model = StorageCostNetwork()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results = []

    for backend in checkpoint["backends"]:
        one_hot = [
            1.0 if backend == candidate else 0.0
            for candidate in checkpoint["backends"]
        ]

        features = np.asarray([[
            np.log10(max(float(dataset_size), 1)),
            float(selectivity),
            *one_hot
        ]], dtype=np.float32)

        scaled = (
            features - checkpoint["x_mean"]
        ) / checkpoint["x_std"]

        with torch.no_grad():
            prediction = model(
                torch.tensor(scaled, dtype=torch.float32)
            ).item()

        latency = float(np.exp(
            prediction * checkpoint["y_std"][0]
            + checkpoint["y_mean"][0]
        ))

        results.append((backend, latency))

    results.sort(key=lambda item: item[1])

    print("\nPREDICTED STORAGE BACKEND PERFORMANCE")
    print("-" * 45)
    for backend, latency in results:
        print(f"{backend:10s} {latency:.6f} seconds")

    print(f"\nRecommended backend: {results[0][0]}")
    return results


if __name__ == "__main__":
    train_cost_model()

