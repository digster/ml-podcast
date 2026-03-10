# Architecture — JRE Podcast ML Analysis

## Big Picture

A modular NLP pipeline that transforms raw Spotify podcast metadata into actionable insights through text embeddings, topic modeling, clustering, and content-based recommendations.

```
joe_rogan_episodes.csv
        │
        ▼
  ┌─────────────┐
  │ Preprocessing│  loader → text_cleaner → name_parser → pipeline
  └──────┬──────┘
         │  episodes_clean.parquet
         ▼
  ┌──────────┐     ┌──────────┐     ┌──────────────┐
  │   EDA    │     │   NLP    │     │  Clustering  │
  │temporal  │     │embeddings│────▶│  HDBSCAN     │
  │guests    │     │topics    │     │  KMeans      │
  │          │     │keywords  │     │  UMAP viz    │
  └──────────┘     │profession│     └──────────────┘
                   └────┬─────┘
                        │  episode_embeddings.npy
                        ▼
                ┌──────────────┐
                │ Recommender  │
                │ cosine sim   │
                │ query search │
                └──────┬───────┘
                       │
                       ▼
                ┌──────────────┐
                │   Reporting  │  → analysis_report.md + plots/
                └──────────────┘
```

## Data Flow

1. **Raw CSV** → `preprocessing/loader.py` loads with dtype enforcement, adds `duration_min`, `year`, `month`
2. **Text cleaning** → `preprocessing/text_cleaner.py` strips ads/sponsors using era-aware regex patterns
3. **Name parsing** → `preprocessing/name_parser.py` extracts episode type, number, guest names (handles suffix edge cases like "Jr.", "MD")
4. **Pipeline** → `preprocessing/pipeline.py` orchestrates steps 1-3, derives `text_for_embedding`, caches to parquet
5. **Embeddings** → `nlp/embeddings.py` encodes via `all-MiniLM-L6-v2`, caches to `.npy`
6. **Topic modeling** → `nlp/topic_modeling.py` runs BERTopic with pre-computed embeddings
7. **Clustering** → `clustering/cluster.py` runs HDBSCAN + KMeans, `clustering/visualize.py` creates UMAP plots
8. **Recommendations** → `recommender/content_based.py` pre-computes similarity matrix
9. **Report** → `reporting/markdown.py` generates structured markdown with all findings

## Key Design Decisions

- **Pre-computed embeddings**: Generated once, cached to `.npy`, shared across BERTopic, KeyBERT, clustering, and recommendations
- **Era-aware cleaning**: Three distinct regex strategies for 2009-2018, 2019-2023, 2024-2026 description formats
- **Suffix allowlist for name parsing**: Prevents incorrect guest splitting on commas in names like "Kennedy, Jr."
- **HDBSCAN primary, KMeans secondary**: HDBSCAN auto-determines cluster count; KMeans provides a forced-partition comparison
- **Normalized embeddings**: Pre-normalized at encoding time so cosine similarity = dot product (faster)

## Critical Paths

- `run_analysis.py` — Single entry point that runs all 10 pipeline steps sequentially
- `src/jre_analysis/config.py` — All paths, model names, and hyperparameters centralized here
- `src/jre_analysis/preprocessing/text_cleaner.py` — Most impactful module; directly affects all downstream NLP quality

## Testing Strategy

- Unit tests for text cleaning (era-specific) and name parsing (pattern-specific)
- Integration test for the full preprocessing pipeline (schema validation)
- Unit tests for recommender (count, self-exclusion, score range, filters)
- Run: `uv run pytest tests/ -v`
