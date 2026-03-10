"""Orchestrates the full preprocessing pipeline: auto-discover → load → clean → parse → derive features."""

from pathlib import Path

import pandas as pd
from loguru import logger

from podcast_analysis.config import CLEAN_PARQUET
from podcast_analysis.preprocessing.loader import load_all_podcasts
from podcast_analysis.preprocessing.text_cleaner import clean_descriptions_batch
from podcast_analysis.preprocessing.name_parser import parse_names_batch


def run_preprocessing(
    csv_dir: Path | None = None,
    cache: bool = True,
    force: bool = False,
) -> pd.DataFrame:
    """Run the full preprocessing pipeline with auto-discovery.

    Steps:
        1. Auto-discover and load all CSVs from csv/ (tagged with podcast slug)
        2. Clean descriptions (strip ads/sponsors/URLs using universal heuristics)
        3. Parse episode names (universal pattern pipeline)
        4. Derive additional features (text_for_embedding)
        5. Cache to parquet for fast reloading

    Args:
        csv_dir: Optional directory override for CSV discovery.
        cache: Whether to save/load from parquet cache.
        force: Force re-processing even if cache exists.

    Returns:
        Fully preprocessed DataFrame with 'podcast' column.
    """
    # Check cache first
    if cache and not force and CLEAN_PARQUET.exists():
        logger.info(f"Loading cached preprocessed data from {CLEAN_PARQUET}")
        return pd.read_parquet(CLEAN_PARQUET)

    # Step 1: Auto-discover and load all podcasts
    df = load_all_podcasts(csv_dir)

    # Step 2: Clean descriptions (universal — no podcast parameter needed)
    df["clean_description"] = clean_descriptions_batch(df["description"].fillna("").tolist())

    # Step 3: Parse episode names (universal pattern pipeline)
    parsed = parse_names_batch(df["name"].fillna("").tolist())
    parsed_df = pd.DataFrame(parsed)

    # Merge parsed fields into main dataframe
    for col in ["episode_type", "episode_number", "guests", "primary_guest", "guest_count", "part"]:
        df[col] = parsed_df[col].values

    # Step 4: Derive embedding text (title + cleaned description)
    df["text_for_embedding"] = (
        df["name"].fillna("") + ". " + df["clean_description"].fillna("")
    ).str.strip(". ")

    # Step 5: Cache to parquet
    if cache:
        logger.info(f"Caching preprocessed data to {CLEAN_PARQUET}")
        df.to_parquet(CLEAN_PARQUET, index=False)

    _log_summary(df)
    return df


def _log_summary(df: pd.DataFrame) -> None:
    """Log a summary of the preprocessed dataset with per-podcast breakdown."""
    logger.info("─── Preprocessing Summary ───")
    logger.info(f"  Total episodes: {len(df)}")
    logger.info(f"  Date range: {df['release_date'].min().date()} → {df['release_date'].max().date()}")
    logger.info(f"  Episode types: {df['episode_type'].value_counts().to_dict()}")
    logger.info(f"  Unique guests: {df['primary_guest'].nunique()}")
    logger.info(f"  Avg duration: {df['duration_min'].mean():.0f} min")

    # Per-podcast breakdown
    if "podcast" in df.columns:
        logger.info("  ─── Per-Podcast Breakdown ───")
        for podcast, group in df.groupby("podcast"):
            logger.info(
                f"    {podcast}: {len(group)} episodes "
                f"({group['release_date'].min().date()} → {group['release_date'].max().date()})"
            )

    empty_desc = (df["clean_description"] == "").sum()
    logger.info(f"  Empty descriptions after cleaning: {empty_desc}")
