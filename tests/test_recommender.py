"""Tests for the content-based recommendation engine.

Verifies correct count, self-exclusion, similarity score range,
and filtering functionality.
"""

import numpy as np
import pandas as pd
import pytest

from podcast_analysis.recommender.content_based import EpisodeRecommender


@pytest.fixture
def sample_data():
    """Create a small synthetic dataset with two podcasts for testing."""
    np.random.seed(42)
    n = 20

    df = pd.DataFrame({
        "id": [f"ep_{i}" for i in range(n)],
        "name": [f"#{ i + 1} - Guest {i}" for i in range(n)],
        "primary_guest": [f"Guest {i}" for i in range(n)],
        "release_date": pd.date_range("2020-01-01", periods=n, freq="W"),
        "duration_min": np.random.uniform(60, 200, n),
        "episode_type": ["regular"] * 15 + ["mma"] * 5,
        "year": [2020] * 10 + [2021] * 10,
        "guests": [[f"Guest {i}"] for i in range(n)],
        "clean_description": [f"Description for episode {i}" for i in range(n)],
        "text_for_embedding": [f"Episode {i} about topic {i % 5}" for i in range(n)],
        "podcast": ["podcast_a"] * 10 + ["podcast_b"] * 10,
    })

    # Create embeddings with some structure (similar episodes should be nearby)
    embeddings = np.random.randn(n, 384).astype(np.float32)
    # Normalize for cosine similarity
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    return df, embeddings


@pytest.fixture
def recommender(sample_data):
    """Create a recommender instance."""
    df, embeddings = sample_data
    return EpisodeRecommender(df, embeddings)


class TestRecommender:
    """Test the EpisodeRecommender class."""

    def test_correct_count(self, recommender):
        """Should return the requested number of recommendations."""
        recs = recommender.recommend("ep_0", n=5)
        assert len(recs) == 5

    def test_self_exclusion(self, recommender):
        """Source episode should not appear in recommendations."""
        recs = recommender.recommend("ep_0", n=19)
        assert "ep_0" not in recs["id"].values

    def test_similarity_range(self, recommender):
        """Similarity scores should be in [-1, 1] range."""
        recs = recommender.recommend("ep_0", n=5)
        assert recs["similarity"].min() >= -1.0
        assert recs["similarity"].max() <= 1.0

    def test_sorted_by_similarity(self, recommender):
        """Results should be sorted by similarity descending."""
        recs = recommender.recommend("ep_0", n=10)
        sims = recs["similarity"].tolist()
        assert sims == sorted(sims, reverse=True)

    def test_type_filter(self, recommender):
        """Episode type filter should work."""
        recs = recommender.recommend("ep_0", n=10, episode_type="mma")
        assert all(recs["episode_type"] == "mma")

    def test_nonexistent_episode(self, recommender):
        """Should return empty DataFrame for unknown ID."""
        recs = recommender.recommend("nonexistent", n=5)
        assert recs.empty

    def test_recommend_by_name(self, recommender):
        """Should find episodes by partial name match."""
        recs = recommender.recommend_by_name("Guest 0", n=5)
        assert len(recs) == 5

    def test_find_similar_guests(self, recommender):
        """Should return guest similarity results."""
        results = recommender.find_similar_guests("Guest 0", n=5)
        assert len(results) <= 5
        assert "guest" in results.columns
        assert "similarity" in results.columns

    def test_dimension_mismatch_raises(self, sample_data):
        """Should raise if DataFrame and embeddings have different lengths."""
        df, embeddings = sample_data
        with pytest.raises(AssertionError):
            EpisodeRecommender(df.head(5), embeddings)

    def test_podcast_column_in_output(self, recommender):
        """Recommendations should include the podcast column."""
        recs = recommender.recommend("ep_0", n=5)
        assert "podcast" in recs.columns

    def test_podcast_filter_single(self, recommender):
        """Filtering by a single podcast slug should only return that podcast."""
        recs = recommender.recommend("ep_0", n=10, podcast="podcast_b")
        assert not recs.empty
        assert all(recs["podcast"] == "podcast_b")

    def test_podcast_filter_list(self, recommender):
        """Filtering by a list of podcast slugs should return only those podcasts."""
        recs = recommender.recommend("ep_0", n=10, podcast=["podcast_a", "podcast_b"])
        assert set(recs["podcast"].unique()).issubset({"podcast_a", "podcast_b"})

    def test_podcast_filter_no_match(self, recommender):
        """Filtering by a nonexistent podcast should return empty results."""
        recs = recommender.recommend("ep_0", n=10, podcast="nonexistent_podcast")
        assert recs.empty

    def test_recommend_by_name_podcast_filter(self, recommender):
        """recommend_by_name should respect podcast filter."""
        recs = recommender.recommend_by_name("Guest 0", n=5, podcast="podcast_b")
        assert not recs.empty
        assert all(recs["podcast"] == "podcast_b")
