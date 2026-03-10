"""Orchestrates the full preprocessing pipeline: load → clean → parse → derive features."""

import pandas as pd
from loguru import logger

from jre_analysis.config import CLEAN_PARQUET
from jre_analysis.preprocessing.loader import load_raw_episodes
from jre_analysis.preprocessing.text_cleaner import clean_descriptions_batch
from jre_analysis.preprocessing.name_parser import parse_names_batch


def run_preprocessing(
    csv_path: str | None = None,
    cache: bool = True,
    force: bool = False,
) -> pd.DataFrame:
    """Run the full preprocessing pipeline.

    Steps:
        1. Load raw CSV with dtype enforcement
        2. Clean descriptions (strip ads/sponsors/URLs)
        3. Parse episode names (extract type, number, guests)
        4. Derive additional features (text_for_embedding, duration, temporal)
        5. Cache to parquet for fast reloading

    Args:
        csv_path: Optional CSV path override.
        cache: Whether to save/load from parquet cache.
        force: Force re-processing even if cache exists.

    Returns:
        Fully preprocessed DataFrame.
    """
    # Check cache first
    if cache and not force and CLEAN_PARQUET.exists():
        logger.info(f"Loading cached preprocessed data from {CLEAN_PARQUET}")
        return pd.read_parquet(CLEAN_PARQUET)

    # Step 1: Load raw data
    df = load_raw_episodes(csv_path)

    # Step 2: Clean descriptions
    df["clean_description"] = clean_descriptions_batch(df["description"].fillna("").tolist())

    # Step 3: Parse episode names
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

    # Summary stats
    _log_summary(df)

    return df


def _log_summary(df: pd.DataFrame) -> None:
    """Log a summary of the preprocessed dataset."""
    logger.info("─── Preprocessing Summary ───")
    logger.info(f"  Total episodes: {len(df)}")
    logger.info(f"  Date range: {df['release_date'].min().date()} → {df['release_date'].max().date()}")
    logger.info(f"  Episode types: {df['episode_type'].value_counts().to_dict()}")
    logger.info(f"  Unique guests: {df['primary_guest'].nunique()}")
    logger.info(f"  Avg duration: {df['duration_min'].mean():.0f} min")
    empty_desc = (df["clean_description"] == "").sum()
    logger.info(f"  Empty descriptions after cleaning: {empty_desc}")
