"""KeyBERT keyword extraction for episode-level and aggregate keyword analysis."""

import pandas as pd
from loguru import logger

from podcast_analysis.config import EMBEDDING_MODEL, KEYPHRASE_NGRAM_RANGE, TOP_N_KEYWORDS


def extract_keywords_batch(
    texts: list[str],
    top_n: int = TOP_N_KEYWORDS,
) -> list[list[tuple[str, float]]]:
    """Extract top keywords for each text using KeyBERT.

    Args:
        texts: List of text strings.
        top_n: Number of keywords per text.

    Returns:
        List of lists of (keyword, score) tuples.
    """
    from keybert import KeyBERT

    logger.info(f"Extracting top-{top_n} keywords for {len(texts)} texts")

    kw_model = KeyBERT(model=EMBEDDING_MODEL)

    all_keywords = kw_model.extract_keywords(
        texts,
        keyphrase_ngram_range=KEYPHRASE_NGRAM_RANGE,
        stop_words="english",
        top_n=top_n,
        use_mmr=True,  # Maximal Marginal Relevance for diversity
        diversity=0.5,
    )

    # KeyBERT returns a flat list for single docs, list of lists for multiple
    if texts and isinstance(all_keywords[0], tuple):
        all_keywords = [all_keywords]

    logger.info("Keyword extraction complete")
    return all_keywords


def aggregate_keywords(
    keywords_per_episode: list[list[tuple[str, float]]],
    df: pd.DataFrame,
    group_col: str = "year",
) -> pd.DataFrame:
    """Aggregate keywords by a grouping column (e.g., year, episode_type).

    Args:
        keywords_per_episode: Output of extract_keywords_batch.
        df: DataFrame with the grouping column.
        group_col: Column to group by.

    Returns:
        DataFrame with group, keyword, total_score, count.
    """
    records = []
    for i, kw_list in enumerate(keywords_per_episode):
        if i >= len(df):
            break
        group_val = df.iloc[i][group_col]
        for keyword, score in kw_list:
            records.append({
                "group": group_val,
                "keyword": keyword,
                "score": score,
            })

    if not records:
        return pd.DataFrame(columns=["group", "keyword", "total_score", "count"])

    agg_df = (
        pd.DataFrame(records)
        .groupby(["group", "keyword"])
        .agg(total_score=("score", "sum"), count=("score", "count"))
        .reset_index()
        .sort_values(["group", "total_score"], ascending=[True, False])
    )

    return agg_df


def get_global_top_keywords(
    keywords_per_episode: list[list[tuple[str, float]]],
    top_n: int = 30,
) -> pd.DataFrame:
    """Get the most frequent/important keywords across all episodes."""
    all_kw = {}
    for kw_list in keywords_per_episode:
        for keyword, score in kw_list:
            if keyword not in all_kw:
                all_kw[keyword] = {"total_score": 0, "count": 0}
            all_kw[keyword]["total_score"] += score
            all_kw[keyword]["count"] += 1

    kw_df = (
        pd.DataFrame.from_dict(all_kw, orient="index")
        .reset_index()
        .rename(columns={"index": "keyword"})
        .sort_values("count", ascending=False)
        .head(top_n)
    )
    return kw_df
