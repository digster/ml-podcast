"""Tests for the auto-discovery loader.

Verifies discover_podcasts(), load_raw_episodes(), and load_all_podcasts().
"""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from podcast_analysis.config import CSV_DIR, discover_podcasts
from podcast_analysis.preprocessing.loader import load_raw_episodes, load_all_podcasts


class TestDiscoverPodcasts:
    """Test the CSV auto-discovery function."""

    def test_discovers_existing_csvs(self):
        """Should find at least the two known CSVs in csv/."""
        podcasts = discover_podcasts()
        assert len(podcasts) >= 2
        assert "joe_rogan_episodes" in podcasts
        assert "curt_jaimungal_episodes" in podcasts

    def test_slug_derived_from_filename(self):
        """Slugs should be filenames without .csv extension."""
        podcasts = discover_podcasts()
        for slug, path in podcasts.items():
            assert slug == path.stem

    def test_empty_dir_returns_empty(self, tmp_path):
        """Empty directory should return empty dict."""
        result = discover_podcasts(tmp_path)
        assert result == {}

    def test_ignores_non_csv_files(self, tmp_path):
        """Only .csv files should be discovered."""
        (tmp_path / "data.json").write_text("{}")
        (tmp_path / "notes.txt").write_text("hello")
        (tmp_path / "actual.csv").write_text("id,name\n1,test\n")
        result = discover_podcasts(tmp_path)
        assert len(result) == 1
        assert "actual" in result


class TestLoadRawEpisodes:
    """Test loading a single CSV with podcast tagging."""

    def test_podcast_column_added(self):
        """Loaded DataFrame should have a 'podcast' column."""
        podcasts = discover_podcasts()
        slug, path = next(iter(podcasts.items()))
        df = load_raw_episodes(path, slug=slug)
        assert "podcast" in df.columns
        assert (df["podcast"] == slug).all()

    def test_slug_derived_from_path(self):
        """When slug is None, it should be derived from filename."""
        podcasts = discover_podcasts()
        _, path = next(iter(podcasts.items()))
        df = load_raw_episodes(path)
        assert "podcast" in df.columns
        assert (df["podcast"] == path.stem).all()

    def test_temporal_features(self):
        """Should derive year, month, duration_min."""
        podcasts = discover_podcasts()
        _, path = next(iter(podcasts.items()))
        df = load_raw_episodes(path)
        assert "year" in df.columns
        assert "month" in df.columns
        assert "duration_min" in df.columns


class TestLoadAllPodcasts:
    """Test loading and concatenating all podcasts."""

    def test_combined_has_podcast_column(self):
        """Combined DataFrame should tag each row with its podcast slug."""
        df = load_all_podcasts()
        assert "podcast" in df.columns
        assert df["podcast"].nunique() >= 2

    def test_combined_row_count(self):
        """Combined row count should match sum of individual CSVs."""
        podcasts = discover_podcasts()
        expected = sum(len(pd.read_csv(p)) for p in podcasts.values())
        df = load_all_podcasts()
        assert len(df) == expected

    def test_sorted_by_date_descending(self):
        """Combined DataFrame should be sorted newest first."""
        df = load_all_podcasts()
        dates = df["release_date"].tolist()
        assert dates == sorted(dates, reverse=True)

    def test_empty_dir_raises(self, tmp_path):
        """Should raise FileNotFoundError for empty directory."""
        with pytest.raises(FileNotFoundError):
            load_all_podcasts(tmp_path)
