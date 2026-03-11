"""Tests for clustering module — describe_clusters podcast distribution."""

import numpy as np
import pandas as pd
import pytest

from podcast_analysis.clustering.cluster import describe_clusters


@pytest.fixture
def cluster_data():
    """Create synthetic episode data with two podcasts and cluster labels."""
    np.random.seed(42)
    n = 30

    df = pd.DataFrame({
        "name": [f"Episode {i}" for i in range(n)],
        "release_date": pd.date_range("2020-01-01", periods=n, freq="W"),
        "duration_min": np.random.uniform(60, 200, n),
        "episode_type": ["regular"] * 20 + ["mma"] * 10,
        "guests": [[f"Guest {i % 5}"] for i in range(n)],
        "podcast": ["podcast_a"] * 15 + ["podcast_b"] * 15,
    })

    # 3 clusters: 0-9, 10-19, 20-29
    labels = np.array([0] * 10 + [1] * 10 + [2] * 10)

    return df, labels


class TestDescribeClusters:
    """Test describe_clusters with podcast distribution."""

    def test_podcasts_field_present(self, cluster_data):
        """Cluster summaries should include a 'podcasts' field."""
        df, labels = cluster_data
        result = describe_clusters(df, labels)
        assert "podcasts" in result.columns

    def test_podcasts_field_content(self, cluster_data):
        """Podcast distribution should list slug: count pairs."""
        df, labels = cluster_data
        result = describe_clusters(df, labels)

        # Cluster 0 has episodes 0-9, all podcast_a
        cluster_0 = result[result["cluster"] == 0].iloc[0]
        assert "podcast_a" in cluster_0["podcasts"]

        # Cluster 2 has episodes 20-29, all podcast_b
        cluster_2 = result[result["cluster"] == 2].iloc[0]
        assert "podcast_b" in cluster_2["podcasts"]

    def test_mixed_cluster_shows_both(self, cluster_data):
        """A cluster spanning both podcasts should list both slugs."""
        df, labels = cluster_data
        # Cluster 1 has episodes 10-19: 5 podcast_a + 5 podcast_b
        result = describe_clusters(df, labels)
        cluster_1 = result[result["cluster"] == 1].iloc[0]
        assert "podcast_a" in cluster_1["podcasts"]
        assert "podcast_b" in cluster_1["podcasts"]

    def test_no_podcast_column_fallback(self):
        """Should produce 'N/A' when podcast column is absent."""
        df = pd.DataFrame({
            "name": ["Ep 1", "Ep 2"],
            "release_date": pd.to_datetime(["2020-01-01", "2020-01-08"]),
            "duration_min": [100.0, 120.0],
            "episode_type": ["regular", "regular"],
            "guests": [["A"], ["B"]],
        })
        labels = np.array([0, 0])
        result = describe_clusters(df, labels)
        assert result.iloc[0]["podcasts"] == "N/A"
