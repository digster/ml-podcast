"""Sentence-transformer embedding generation with file caching.

Uses all-MiniLM-L6-v2 (384-dim) for fast, high-quality semantic embeddings.
Embeddings are cached to a .npy file so they only need to be computed once.
"""

import numpy as np
from loguru import logger

from podcast_analysis.config import EMBEDDING_MODEL, EMBEDDINGS_NPY


def generate_embeddings(
    texts: list[str],
    cache: bool = True,
    force: bool = False,
) -> np.ndarray:
    """Generate sentence embeddings for a list of texts.

    Args:
        texts: List of text strings to embed.
        cache: Whether to save/load from .npy cache.
        force: Force re-generation even if cache exists.

    Returns:
        numpy array of shape (n_texts, 384).
    """
    # Check cache
    if cache and not force and EMBEDDINGS_NPY.exists():
        logger.info(f"Loading cached embeddings from {EMBEDDINGS_NPY}")
        embeddings = np.load(EMBEDDINGS_NPY)
        if embeddings.shape[0] == len(texts):
            return embeddings
        logger.warning(
            f"Cache size mismatch ({embeddings.shape[0]} vs {len(texts)}), regenerating"
        )

    logger.info(f"Generating embeddings for {len(texts)} texts using {EMBEDDING_MODEL}")

    # Import here to avoid slow import at module level
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=64,
        normalize_embeddings=True,  # Pre-normalize for cosine similarity
    )

    # Cache to disk
    if cache:
        logger.info(f"Caching embeddings to {EMBEDDINGS_NPY}")
        np.save(EMBEDDINGS_NPY, embeddings)

    logger.info(f"Embeddings shape: {embeddings.shape}")
    return embeddings
