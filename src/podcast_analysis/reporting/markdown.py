"""Generate a structured markdown analysis report with all findings."""

from datetime import datetime

import pandas as pd
from loguru import logger

from podcast_analysis.config import REPORTS_DIR


def generate_report(
    df: pd.DataFrame,
    topic_info: pd.DataFrame | None = None,
    hdbscan_result: dict | None = None,
    kmeans_result: dict | None = None,
    cluster_summaries: pd.DataFrame | None = None,
    global_keywords: pd.DataFrame | None = None,
    profession_dist: pd.DataFrame | None = None,
    guest_counts: pd.DataFrame | None = None,
    recommendations: dict | None = None,
) -> str:
    """Generate the full analysis report as markdown.

    All content is dynamically generated from the DataFrame — no hardcoded
    podcast names, episode counts, or date ranges.
    """
    logger.info("Generating analysis report...")

    sections = [
        _header(df),
        _dataset_overview(df),
        _podcast_breakdown(df),
        _temporal_trends(df),
        _guest_analysis(df, guest_counts, profession_dist),
        _topic_analysis(topic_info),
        _clustering_analysis(hdbscan_result, kmeans_result, cluster_summaries),
        _keyword_analysis(global_keywords),
        _recommendation_examples(recommendations),
        _methodology(),
    ]

    report = "\n\n".join(sections)

    report_path = REPORTS_DIR / "analysis_report.md"
    report_path.write_text(report, encoding="utf-8")
    logger.info(f"Report saved to {report_path}")

    return report


def _header(df: pd.DataFrame) -> str:
    n_podcasts = df["podcast"].nunique() if "podcast" in df.columns else 1
    podcast_label = f"{n_podcasts} podcast(s)" if n_podcasts > 1 else "a podcast"
    return f"""# Podcast Analysis Report

*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}*

This report presents findings from an NLP-driven analysis of **{len(df):,}** episodes across \
{podcast_label}, spanning {df['release_date'].min().date()} to {df['release_date'].max().date()}. \
The analysis covers topic discovery, guest profiling, episode clustering, and content-based recommendations."""


def _dataset_overview(df: pd.DataFrame) -> str:
    # Build episode type rows dynamically from data
    type_rows = ""
    for etype, count in df["episode_type"].value_counts().items():
        type_rows += f"\n| {etype} episodes | {count:,} |"

    return f"""## 1. Dataset Overview

| Metric | Value |
|--------|-------|
| Total episodes | {len(df):,} |
| Date range | {df['release_date'].min().date()} → {df['release_date'].max().date()} |{type_rows}
| Unique guests | {df['primary_guest'].nunique():,} |
| Avg duration | {df['duration_min'].mean():.0f} min |
| Median duration | {df['duration_min'].median():.0f} min |
| Longest episode | {df['duration_min'].max():.0f} min ({df.loc[df['duration_min'].idxmax(), 'name']}) |
| Shortest episode | {df['duration_min'].min():.0f} min ({df.loc[df['duration_min'].idxmin(), 'name']}) |"""


def _podcast_breakdown(df: pd.DataFrame) -> str:
    """Per-podcast breakdown table, auto-generated from the 'podcast' column."""
    if "podcast" not in df.columns or df["podcast"].nunique() < 2:
        return ""

    rows = []
    for podcast, group in df.groupby("podcast"):
        rows.append(
            f"| {podcast} | {len(group):,} | "
            f"{group['release_date'].min().date()} → {group['release_date'].max().date()} | "
            f"{group['duration_min'].mean():.0f} min | "
            f"{group['primary_guest'].nunique():,} |"
        )

    table = "\n".join(rows)
    return f"""## Per-Podcast Breakdown

| Podcast | Episodes | Date Range | Avg Duration | Unique Guests |
|---------|----------|------------|-------------|---------------|
{table}"""


def _temporal_trends(df: pd.DataFrame) -> str:
    yearly = df.groupby("year").agg(
        count=("id", "count"),
        avg_duration=("duration_min", "mean"),
    ).round(1)

    table_rows = "\n".join(
        f"| {int(year)} | {row['count']} | {row['avg_duration']:.0f} min |"
        for year, row in yearly.iterrows()
    )

    return f"""## 2. Temporal Trends

### Episodes per Year

| Year | Count | Avg Duration |
|------|-------|-------------|
{table_rows}

![Episodes Per Year](plots/episodes_per_year.png)

![Duration Trends](plots/duration_trends.png)

![Release Cadence](plots/release_cadence.png)"""


def _guest_analysis(df: pd.DataFrame, guest_counts: pd.DataFrame | None, profession_dist: pd.DataFrame | None) -> str:
    parts = ["## 3. Guest Analysis"]

    if guest_counts is not None:
        top_10 = guest_counts.head(10)
        table = "\n".join(
            f"| {row['guest']} | {row['appearances']} |"
            for _, row in top_10.iterrows()
        )
        parts.append(f"""### Top 10 Most Frequent Guests

| Guest | Appearances |
|-------|------------|
{table}

![Top Repeat Guests](plots/top_repeat_guests.png)""")

    if profession_dist is not None and not profession_dist.empty:
        top_profs = profession_dist.head(10)
        table = "\n".join(
            f"| {row['profession']} | {row['count']} |"
            for _, row in top_profs.iterrows()
        )
        parts.append(f"""### Guest Profession Distribution

| Profession | Count |
|------------|-------|
{table}""")

    # Multi-guest stats
    multi = df[df["guest_count"] > 1]
    if not multi.empty:
        parts.append(f"\n### Multi-Guest Episodes\n\n- Total multi-guest episodes: {len(multi)}")
        parts.append(f"- Average guests per multi-guest episode: {multi['guest_count'].mean():.1f}")

    return "\n\n".join(parts)


def _topic_analysis(topic_info: pd.DataFrame | None) -> str:
    if topic_info is None:
        return "## 4. Topic Analysis\n\n*Topic modeling not yet run.*"

    topics = topic_info[topic_info["Topic"] != -1].head(15)
    table = "\n".join(
        f"| {row['Topic']} | {row['Count']} | {row['Name']} |"
        for _, row in topics.iterrows()
    )

    return f"""## 4. Topic Analysis

BERTopic discovered **{len(topic_info) - 1}** topics from episode descriptions.

### Top 15 Topics

| Topic ID | Episodes | Representative Words |
|----------|----------|---------------------|
{table}

*Outlier episodes (not assigned to any topic): {topic_info.loc[topic_info['Topic'] == -1, 'Count'].iloc[0] if -1 in topic_info['Topic'].values else 0}*"""


def _clustering_analysis(hdbscan_result: dict | None, kmeans_result: dict | None, cluster_summaries: pd.DataFrame | None) -> str:
    parts = ["## 5. Episode Clustering"]

    if hdbscan_result:
        parts.append(f"""### HDBSCAN Clustering

- Clusters discovered: **{hdbscan_result['n_clusters']}**
- Noise/outlier episodes: **{hdbscan_result['n_noise']}**
- Silhouette score: **{hdbscan_result['silhouette_score']:.3f}**""" if hdbscan_result.get('silhouette_score') else f"""### HDBSCAN Clustering

- Clusters discovered: **{hdbscan_result['n_clusters']}**
- Noise/outlier episodes: **{hdbscan_result['n_noise']}**""")

    if kmeans_result:
        parts.append(f"""### KMeans Clustering (k={kmeans_result['n_clusters']})

- Silhouette score: **{kmeans_result['silhouette_score']:.3f}**""")

    if cluster_summaries is not None and not cluster_summaries.empty:
        table = "\n".join(
            f"| {row['cluster']} | {row['size']} | {row['avg_duration_min']:.0f} min | {row['dominant_type']} | {row['top_guests'][:50]} |"
            for _, row in cluster_summaries.iterrows()
        )
        parts.append(f"""### Cluster Summaries (HDBSCAN)

| Cluster | Size | Avg Duration | Dominant Type | Top Guests |
|---------|------|-------------|---------------|------------|
{table}""")

    parts.append("""
![HDBSCAN Clusters](plots/umap_hdbscan.png)

![KMeans Clusters](plots/umap_kmeans.png)

![By Episode Type](plots/umap_episode_type.png)

![By Year](plots/umap_year.png)""")

    return "\n\n".join(parts)


def _keyword_analysis(global_keywords: pd.DataFrame | None) -> str:
    if global_keywords is None:
        return "## 6. Keyword Analysis\n\n*Keyword extraction not yet run.*"

    top = global_keywords.head(20)
    table = "\n".join(
        f"| {row['keyword']} | {row['count']} | {row['total_score']:.2f} |"
        for _, row in top.iterrows()
    )

    return f"""## 6. Keyword Analysis

### Top 20 Global Keywords

| Keyword | Episode Count | Total Score |
|---------|--------------|-------------|
{table}"""


def _recommendation_examples(recommendations: dict | None) -> str:
    if not recommendations:
        return "## 7. Recommendation Examples\n\n*Recommendations not yet generated.*"

    parts = ["## 7. Recommendation Examples"]

    for source_name, recs_df in recommendations.items():
        table = "\n".join(
            f"| {row['name'][:50]} | {row['primary_guest'] or 'N/A'} | {row['similarity']:.3f} |"
            for _, row in recs_df.head(5).iterrows()
        )
        parts.append(f"""### Similar to: *{source_name}*

| Episode | Guest | Similarity |
|---------|-------|-----------|
{table}""")

    return "\n\n".join(parts)


def _methodology() -> str:
    return """## 8. Methodology

### Preprocessing
- **Auto-discovery**: Scans `csv/` for all podcast CSVs — zero config needed
- **Text cleaning**: Universal heuristic block detection + regex patterns strip ads/sponsors/URLs
- **Name parsing**: Universal pattern pipeline extracts episode type, number, and guest names from any podcast title format
- **Profession extraction**: Regex-based extraction from bio patterns with normalization to ~15 categories

### NLP Models
- **Embeddings**: `all-MiniLM-L6-v2` (384-dim, sentence-transformers) — pre-normalized for cosine similarity
- **Topic modeling**: BERTopic with UMAP (15 neighbors, 5 components) → HDBSCAN (min cluster 10) → CountVectorizer
- **Keywords**: KeyBERT with MMR diversity (ngram range 1-2)

### Clustering
- **HDBSCAN**: Density-based clustering (min cluster size 15) — auto-determines cluster count
- **KMeans**: Forced k=8 partition for comparison
- **Visualization**: UMAP projection to 2D with interactive Plotly scatter plots

### Recommendation
- **Cosine similarity** over pre-computed embeddings matrix
- Support for episode-based, text-query, and guest-profile similarity

---
*Analysis performed using Python with sentence-transformers, BERTopic, KeyBERT, HDBSCAN, UMAP, scikit-learn, and Plotly.*"""
