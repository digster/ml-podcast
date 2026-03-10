"""Main orchestrator: runs the full podcast analysis pipeline end-to-end.

Auto-discovers all CSVs in csv/, processes them, and generates a combined analysis.

Steps:
    1. Preprocessing (auto-discover CSVs, load, clean, parse)
    2. EDA (temporal analysis, guest analysis)
    3. Embeddings (generate or load cached)
    4. Topic modeling (BERTopic)
    5. Keyword extraction (KeyBERT)
    6. Profession classification
    7. Clustering (HDBSCAN + KMeans)
    8. Visualization (UMAP scatter plots)
    9. Recommendations (example queries)
    10. Report generation (markdown)
"""

import sys
from loguru import logger

# ── Logging setup ────────────────────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | {message}",
    level="INFO",
)
logger.add("reports/analysis.log", rotation="10 MB", level="DEBUG")


def main():
    """Execute the full analysis pipeline."""
    logger.info("═══ Podcast Analysis Pipeline ═══")

    # ── Step 1: Preprocessing ────────────────────────────────────────────
    logger.info("Step 1/10: Preprocessing...")
    from podcast_analysis.preprocessing.pipeline import run_preprocessing
    df = run_preprocessing(force=False)

    # ── Step 2: EDA ──────────────────────────────────────────────────────
    logger.info("Step 2/10: Exploratory Data Analysis...")
    from podcast_analysis.eda.temporal import run_temporal_analysis
    from podcast_analysis.eda.guest_analysis import run_guest_analysis

    temporal_figs = run_temporal_analysis(df)
    guest_results = run_guest_analysis(df)

    # ── Step 3: Embeddings ───────────────────────────────────────────────
    logger.info("Step 3/10: Generating embeddings...")
    from podcast_analysis.nlp.embeddings import generate_embeddings
    embeddings = generate_embeddings(df["text_for_embedding"].tolist())

    # ── Step 4: Topic modeling ───────────────────────────────────────────
    logger.info("Step 4/10: Topic modeling...")
    from podcast_analysis.nlp.topic_modeling import run_topic_modeling
    topic_result = run_topic_modeling(
        df["text_for_embedding"].tolist(),
        embeddings,
        dates=df["release_date"],
    )

    # Save topic assignments to dataframe
    df["topic"] = topic_result["topics"]

    # ── Step 5: Keyword extraction ───────────────────────────────────────
    logger.info("Step 5/10: Keyword extraction...")
    from podcast_analysis.nlp.keywords import extract_keywords_batch, get_global_top_keywords
    keywords = extract_keywords_batch(df["clean_description"].tolist())
    global_keywords = get_global_top_keywords(keywords)

    # ── Step 6: Profession classification ────────────────────────────────
    logger.info("Step 6/10: Profession classification...")
    from podcast_analysis.nlp.profession import extract_professions, profession_distribution
    professions = extract_professions(df["clean_description"].tolist())
    df["professions"] = professions
    profession_dist = profession_distribution(professions)

    # ── Step 7: Clustering ───────────────────────────────────────────────
    logger.info("Step 7/10: Clustering...")
    from podcast_analysis.clustering.cluster import cluster_hdbscan, cluster_kmeans, describe_clusters
    hdbscan_result = cluster_hdbscan(embeddings)
    kmeans_result = cluster_kmeans(embeddings)

    df["hdbscan_cluster"] = hdbscan_result["labels"]
    df["kmeans_cluster"] = kmeans_result["labels"]

    cluster_summaries = describe_clusters(df, hdbscan_result["labels"])

    # ── Step 8: Visualization ────────────────────────────────────────────
    logger.info("Step 8/10: Generating visualizations...")
    from podcast_analysis.clustering.visualize import visualize_clusters
    cluster_figs = visualize_clusters(
        embeddings, df, hdbscan_result["labels"], kmeans_result["labels"]
    )

    # ── Step 9: Recommendations ──────────────────────────────────────────
    logger.info("Step 9/10: Generating recommendation examples...")
    from podcast_analysis.recommender.content_based import EpisodeRecommender
    recommender = EpisodeRecommender(df, embeddings)

    # Dynamically pick sample queries from top guests across all podcasts
    recommendation_examples = {}
    top_guests = (
        df.explode("guests")
        .dropna(subset=["guests"])["guests"]
        .value_counts()
        .head(10)
        .index.tolist()
    )
    for guest in top_guests[:5]:
        recs = recommender.recommend_by_name(guest, n=5)
        if not recs.empty:
            source_name = df[df["name"].str.contains(guest, case=False, na=False)]["name"].iloc[0]
            recommendation_examples[source_name] = recs

    # ── Step 10: Report generation ───────────────────────────────────────
    logger.info("Step 10/10: Generating report...")
    from podcast_analysis.reporting.markdown import generate_report
    report = generate_report(
        df=df,
        topic_info=topic_result["topic_info"],
        hdbscan_result=hdbscan_result,
        kmeans_result=kmeans_result,
        cluster_summaries=cluster_summaries,
        global_keywords=global_keywords,
        profession_dist=profession_dist,
        guest_counts=guest_results["guest_counts"],
        recommendations=recommendation_examples,
    )

    logger.info("═══ Pipeline complete! ═══")
    logger.info(f"  Report: reports/analysis_report.md")
    logger.info(f"  Plots: reports/plots/")
    logger.info(f"  Cached data: data/processed/combined_clean.parquet")
    logger.info(f"  Cached embeddings: data/embeddings/combined_embeddings.npy")


if __name__ == "__main__":
    main()
