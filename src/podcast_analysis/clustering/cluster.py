"""Episode clustering using HDBSCAN and KMeans on text embeddings.

HDBSCAN provides density-based clustering that automatically determines the number
of clusters and identifies noise points. KMeans provides a forced k-partition view.
"""

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import silhouette_score

from podcast_analysis.config import CLUSTER_HDBSCAN_MIN_SIZE, CLUSTER_KMEANS_K


def cluster_hdbscan(embeddings: np.ndarray, min_cluster_size: int = CLUSTER_HDBSCAN_MIN_SIZE) -> dict:
    """Cluster episodes using HDBSCAN on pre-computed embeddings.

    HDBSCAN is preferred because it:
    - Auto-determines the number of clusters
    - Identifies noise/outlier episodes (label = -1)
    - Handles non-globular cluster shapes

    Args:
        embeddings: (n_episodes, embedding_dim) array.
        min_cluster_size: Minimum number of episodes to form a cluster.

    Returns:
        Dict with labels, n_clusters, n_noise, silhouette_score.
    """
    from hdbscan import HDBSCAN

    logger.info(f"Running HDBSCAN clustering (min_cluster_size={min_cluster_size})")

    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=5,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(embeddings)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()

    # Silhouette score (exclude noise points)
    mask = labels != -1
    sil_score = None
    if mask.sum() > 1 and n_clusters > 1:
        sil_score = silhouette_score(embeddings[mask], labels[mask])

    logger.info(f"HDBSCAN: {n_clusters} clusters, {n_noise} noise points, silhouette={sil_score:.3f}" if sil_score else f"HDBSCAN: {n_clusters} clusters, {n_noise} noise points")

    return {
        "labels": labels,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "silhouette_score": sil_score,
        "clusterer": clusterer,
    }


def cluster_kmeans(embeddings: np.ndarray, k: int = CLUSTER_KMEANS_K) -> dict:
    """Cluster episodes using KMeans for a forced k-partition view.

    Useful as a complement to HDBSCAN for comparing cluster assignments
    and for scenarios where a fixed number of groups is desired.

    Args:
        embeddings: (n_episodes, embedding_dim) array.
        k: Number of clusters.

    Returns:
        Dict with labels, n_clusters, silhouette_score.
    """
    from sklearn.cluster import KMeans

    logger.info(f"Running KMeans clustering (k={k})")

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)

    sil_score = silhouette_score(embeddings, labels)
    logger.info(f"KMeans: {k} clusters, silhouette={sil_score:.3f}")

    return {
        "labels": labels,
        "n_clusters": k,
        "silhouette_score": sil_score,
        "model": kmeans,
    }


def describe_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    label_col_name: str = "cluster",
) -> pd.DataFrame:
    """Generate descriptive statistics for each cluster.

    Args:
        df: Preprocessed episodes DataFrame.
        labels: Cluster labels array.
        label_col_name: Name for the label column.

    Returns:
        DataFrame with cluster summaries: size, avg duration, top guests, date range.
    """
    df = df.copy()
    df[label_col_name] = labels

    summaries = []
    for cluster_id in sorted(df[label_col_name].unique()):
        cluster_df = df[df[label_col_name] == cluster_id]
        top_guests = (
            cluster_df.explode("guests")
            .dropna(subset=["guests"])["guests"]
            .value_counts()
            .head(5)
            .index.tolist()
        )
        # Podcast distribution within this cluster (e.g. "jre: 120, toe: 30")
        podcast_dist = "N/A"
        if "podcast" in cluster_df.columns:
            counts = cluster_df["podcast"].value_counts()
            podcast_dist = ", ".join(f"{slug}: {cnt}" for slug, cnt in counts.items())

        summaries.append({
            "cluster": cluster_id,
            "size": len(cluster_df),
            "podcasts": podcast_dist,
            "avg_duration_min": cluster_df["duration_min"].mean(),
            "date_range": f"{cluster_df['release_date'].min().date()} → {cluster_df['release_date'].max().date()}",
            "top_guests": ", ".join(top_guests) if top_guests else "N/A",
            "dominant_type": cluster_df["episode_type"].mode().iloc[0] if not cluster_df["episode_type"].mode().empty else "N/A",
        })

    return pd.DataFrame(summaries)
