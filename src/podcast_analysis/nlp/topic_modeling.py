"""BERTopic-based topic discovery for podcast episode descriptions.

Uses pre-computed embeddings + UMAP + HDBSCAN + CountVectorizer to discover
latent topics across all loaded podcasts. Also supports topic evolution over time.
"""

import numpy as np
import pandas as pd
from loguru import logger

from podcast_analysis.config import (
    UMAP_N_NEIGHBORS,
    UMAP_N_COMPONENTS,
    UMAP_MIN_DIST,
    UMAP_METRIC,
    HDBSCAN_MIN_CLUSTER_SIZE,
    HDBSCAN_MIN_SAMPLES,
)


def build_topic_model():
    """Build a BERTopic model with configured UMAP and HDBSCAN parameters.

    Returns a BERTopic instance ready for fit_transform with pre-computed embeddings.
    """
    from bertopic import BERTopic
    from umap import UMAP
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer

    umap_model = UMAP(
        n_neighbors=UMAP_N_NEIGHBORS,
        n_components=UMAP_N_COMPONENTS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=42,
    )

    hdbscan_model = HDBSCAN(
        min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=HDBSCAN_MIN_SAMPLES,
        prediction_data=True,
    )

    # Stop words + minimum document frequency to filter noise
    vectorizer = CountVectorizer(
        stop_words="english",
        min_df=3,
        ngram_range=(1, 2),
    )

    model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        verbose=True,
    )

    return model


def run_topic_modeling(
    texts: list[str],
    embeddings: np.ndarray,
    dates: pd.Series | None = None,
) -> dict:
    """Run topic modeling on episode texts.

    Args:
        texts: List of text strings (text_for_embedding).
        embeddings: Pre-computed embeddings array.
        dates: Optional release dates for topic evolution analysis.

    Returns:
        Dict with keys: model, topics, topic_info, topic_evolution (if dates provided).
    """
    logger.info("Running BERTopic topic modeling...")

    model = build_topic_model()
    topics, probs = model.fit_transform(texts, embeddings)

    topic_info = model.get_topic_info()
    logger.info(f"Discovered {len(topic_info) - 1} topics (excluding outliers)")
    logger.info(f"  Outlier episodes: {(np.array(topics) == -1).sum()}")

    result = {
        "model": model,
        "topics": topics,
        "probs": probs,
        "topic_info": topic_info,
    }

    # Topic evolution over time
    if dates is not None:
        logger.info("Computing topic evolution over time...")
        timestamps = pd.to_datetime(dates).tolist()
        topics_over_time = model.topics_over_time(
            texts, timestamps, nr_bins=20
        )
        result["topics_over_time"] = topics_over_time

    return result
