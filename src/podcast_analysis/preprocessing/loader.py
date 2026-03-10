"""CSV loading with dtype enforcement, podcast tagging, and auto-discovery."""

from pathlib import Path

import pandas as pd
from loguru import logger

from podcast_analysis.config import CSV_DIR, discover_podcasts

# Shared dtypes for all podcast CSVs (11-column schema)
_CSV_DTYPES = {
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
}


def load_raw_episodes(path: str | Path, slug: str | None = None) -> pd.DataFrame:
    """Load a single podcast CSV with proper dtypes and a podcast tag.

    Args:
        path: Path to the CSV file.
        slug: Podcast identifier added as a 'podcast' column. Derived from filename if None.

    Returns:
        DataFrame with enforced dtypes, temporal features, and podcast column.
    """
    csv_path = Path(path)
    if slug is None:
        slug = csv_path.stem

    logger.info(f"Loading '{slug}' from {csv_path}")

    df = pd.read_csv(csv_path, dtype=_CSV_DTYPES, parse_dates=["release_date"])

    # Tag every row with the podcast slug
    df["podcast"] = slug

    # Convert duration to minutes for easier analysis
    df["duration_min"] = df["duration_ms"] / 60_000

    # Extract temporal features
    df["year"] = df["release_date"].dt.year
    df["month"] = df["release_date"].dt.month

    logger.info(f"  → {len(df)} episodes ({df['year'].min()}-{df['year'].max()})")
    return df


def load_all_podcasts(csv_dir: Path | None = None) -> pd.DataFrame:
    """Auto-discover and load all podcast CSVs, concatenated with a 'podcast' column.

    Scans csv_dir for *.csv files, loads each with proper dtypes, tags
    with a slug derived from filename, and concatenates into one DataFrame.

    Args:
        csv_dir: Directory to scan. Defaults to CSV_DIR from config.

    Returns:
        Combined DataFrame sorted by release_date descending.
    """
    podcasts = discover_podcasts(csv_dir)
    if not podcasts:
        raise FileNotFoundError(f"No CSV files found in {csv_dir or CSV_DIR}")

    frames = []
    for slug, csv_path in podcasts.items():
        frames.append(load_raw_episodes(csv_path, slug=slug))

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("release_date", ascending=False).reset_index(drop=True)

    logger.info(f"Combined dataset: {len(df)} episodes from {len(podcasts)} podcast(s)")
    return df
