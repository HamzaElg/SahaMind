"""Small reusable utilities for the SahaMind unsupervised experiments."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def clustering_metrics(X, labels, silhouette_sample_size=2000, random_state=42):
    """Return internal metrics, guarding against invalid one-cluster cases."""
    labels = np.asarray(labels)
    unique = np.unique(labels)
    non_noise = labels != -1
    valid_labels = labels[non_noise]
    metrics = {
        "n_clusters": int(len(np.unique(valid_labels))) if len(valid_labels) else 0,
        "noise_pct": float((~non_noise).mean() * 100),
    }
    if metrics["n_clusters"] >= 2 and len(valid_labels) > metrics["n_clusters"]:
        X_valid = np.asarray(X)[non_noise]
        sample = min(silhouette_sample_size, len(X_valid))
        metrics["silhouette"] = float(
            silhouette_score(X_valid, valid_labels, sample_size=sample, random_state=random_state)
        )
        metrics["davies_bouldin"] = float(davies_bouldin_score(X_valid, valid_labels))
        metrics["calinski_harabasz"] = float(calinski_harabasz_score(X_valid, valid_labels))
    else:
        metrics.update({"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan})
    return metrics


def cluster_sizes(labels):
    values, counts = np.unique(labels, return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def estimate_dense_memory(n_rows: int, n_features: int, dtype_bytes: int = 4) -> float:
    """Return the approximate dense matrix size in MiB."""
    return n_rows * n_features * dtype_bytes / (1024 ** 2)

