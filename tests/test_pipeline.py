"""Integration tests for the preprocessing pipeline.

Verifies that the full pipeline (CSV → preprocess → output DataFrame)
produces a valid schema with no critical NaN values.
"""

import pandas as pd
import pytest

from jre_analysis.preprocessing.pipeline import run_preprocessing
from jre_analysis.config import RAW_CSV


@pytest.fixture(scope="module")
def preprocessed_df():
    """Run preprocessing once for all tests in this module."""
    return run_preprocessing(force=True, cache=False)


class TestPipelineOutput:
    """Verify the preprocessed DataFrame schema and data quality."""

    def test_row_count(self, preprocessed_df):
        """Should have the same number of rows as the raw CSV."""
        raw = pd.read_csv(RAW_CSV)
        assert len(preprocessed_df) == len(raw)

    def test_required_columns_exist(self, preprocessed_df):
        """All derived columns should be present."""
        required = [
            "id", "name", "description", "release_date",
            "clean_description", "text_for_embedding",
            "episode_type", "episode_number", "guests",
            "primary_guest", "guest_count", "duration_min",
            "year", "month",
        ]
        for col in required:
            assert col in preprocessed_df.columns, f"Missing column: {col}"

    def test_no_nan_in_key_columns(self, preprocessed_df):
        """Critical columns should have no NaN values."""
        no_nan_cols = ["id", "name", "episode_type", "guest_count", "duration_min", "year"]
        for col in no_nan_cols:
            assert preprocessed_df[col].isna().sum() == 0, f"NaN found in {col}"

    def test_episode_types_valid(self, preprocessed_df):
        """All episode_type values should be from the expected set."""
        valid_types = {"regular", "mma", "fight_companion", "other"}
        actual_types = set(preprocessed_df["episode_type"].unique())
        assert actual_types.issubset(valid_types), f"Unexpected types: {actual_types - valid_types}"

    def test_clean_description_shorter(self, preprocessed_df):
        """Cleaned descriptions should generally be shorter than raw ones."""
        raw_len = preprocessed_df["description"].str.len().mean()
        clean_len = preprocessed_df["clean_description"].str.len().mean()
        assert clean_len < raw_len, "Cleaning should reduce average description length"

    def test_guests_is_list(self, preprocessed_df):
        """The guests column should contain lists."""
        sample = preprocessed_df["guests"].iloc[0]
        assert isinstance(sample, list), f"Expected list, got {type(sample)}"

    def test_duration_reasonable(self, preprocessed_df):
        """Duration should be in a reasonable range (1 min to 12 hours)."""
        assert preprocessed_df["duration_min"].min() > 0
        assert preprocessed_df["duration_min"].max() < 720  # 12 hours

    def test_year_range(self, preprocessed_df):
        """Years should span the known range."""
        assert preprocessed_df["year"].min() >= 2009
        assert preprocessed_df["year"].max() <= 2027  # Future-proof
