"""CSV loading with dtype enforcement and basic validation."""

import pandas as pd
from loguru import logger

from jre_analysis.config import RAW_CSV


def load_raw_episodes(path: str | None = None) -> pd.DataFrame:
    """Load the raw JRE episodes CSV with proper dtypes.

    Args:
        path: Optional override path. Defaults to RAW_CSV from config.

    Returns:
        DataFrame with enforced dtypes and sorted by release_date descending.
    """
    csv_path = path or RAW_CSV
    logger.info(f"Loading raw episodes from {csv_path}")

    df = pd.read_csv(
        csv_path,
        dtype={
            "id": str,
            "name": str,
            "description": str,
            "duration_ms": "Int64",
            "duration_str": str,
            "show_name": str,
            "explicit": str,
            "image_url": str,
            "uri": str,
            "url": str,
        },
        parse_dates=["release_date"],
    )

    # Convert duration to minutes for easier analysis
    df["duration_min"] = df["duration_ms"] / 60_000

    # Extract temporal features
    df["year"] = df["release_date"].dt.year
    df["month"] = df["release_date"].dt.month

    # Sort by date (newest first)
    df = df.sort_values("release_date", ascending=False).reset_index(drop=True)

    logger.info(f"Loaded {len(df)} episodes ({df['year'].min()}-{df['year'].max()})")
    return df
