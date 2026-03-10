# Architecture — Podcast ML Analysis

## Big Picture

A modular, multi-podcast NLP pipeline that auto-discovers podcast CSVs, transforms raw Spotify metadata into a combined dataset, and produces actionable insights through text embeddings, topic modeling, clustering, and content-based recommendations.

```
csv/*.csv  (auto-discovered)
        │
        ▼
  ┌─────────────────┐
  │  Auto-Discovery  │  config.discover_podcasts() scans csv/ for *.csv
  └────────┬────────┘
           │  load_all_podcasts() → combined DataFrame with 'podcast' column
           ▼
  ┌─────────────────┐
  │  Preprocessing   │  loader → text_cleaner → name_parser → pipeline
  └────────┬────────┘
           │  combined_clean.parquet
           ▼
  ┌──────────┐     ┌──────────┐     ┌──────────────┐
  │   EDA    │     │   NLP    │     │  Clustering  │
  │temporal  │     │embeddings│────▶│  HDBSCAN     │
  │guests    │     │topics    │     │  KMeans      │
  │          │     │keywords  │     │  UMAP viz    │
  └──────────┘     │profession│     └──────────────┘
                   └────┬─────┘
                        │  combined_embeddings.npy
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

1. **Auto-discovery** → `config.discover_podcasts()` scans `csv/` for all `*.csv` files, derives slugs from filenames
2. **Loading** → `preprocessing/loader.py` loads each CSV with dtype enforcement, adds `podcast` column, concatenates
3. **Text cleaning** → `preprocessing/text_cleaner.py` uses universal heuristic block detection + regex patterns (no podcast-specific dispatch)
4. **Name parsing** → `preprocessing/name_parser.py` universal pattern priority chain: numbered → lambda → colon → pipe → fallback
5. **Pipeline** → `preprocessing/pipeline.py` orchestrates steps 1-4, derives `text_for_embedding`, caches to parquet
6. **Embeddings** → `nlp/embeddings.py` encodes via `all-MiniLM-L6-v2`, caches to `.npy`
7. **Topic modeling** → `nlp/topic_modeling.py` runs BERTopic with pre-computed embeddings
8. **Clustering** → `clustering/cluster.py` runs HDBSCAN + KMeans, `clustering/visualize.py` creates UMAP plots
9. **Recommendations** → `recommender/content_based.py` pre-computes similarity matrix
10. **Report** → `reporting/markdown.py` generates dynamic report with per-podcast breakdown

## Key Design Decisions

- **Auto-discovery pattern**: Drop a CSV in `csv/`, the pipeline finds it — zero config. Slug derived from filename.
- **Universal name parser**: Pattern priority chain (most-specific → most-general) with a `_looks_like_person_name()` heuristic to distinguish "Roger Penrose" from "Why Physics Is Wrong". No podcast-specific patterns needed.
- **Universal text cleaner**: Layered approach — heuristic block detection (SPONSORS:, TIMESTAMPS:, etc.) + known ad patterns + URL/hashtag stripping. Works for any podcast without configuration.
- **Podcast column**: Every row tagged with its source podcast slug, enabling per-podcast breakdown in reports and filtering in the notebook.
- **Pre-computed embeddings**: Generated once, cached to `.npy`, shared across BERTopic, KeyBERT, clustering, and recommendations
- **Suffix allowlist for name parsing**: Prevents incorrect guest splitting on commas in names like "Kennedy, Jr."
- **HDBSCAN primary, KMeans secondary**: HDBSCAN auto-determines cluster count; KMeans provides a forced-partition comparison
- **Normalized embeddings**: Pre-normalized at encoding time so cosine similarity = dot product (faster)

## Critical Paths

- `run_analysis.py` — Single entry point that runs all 10 pipeline steps sequentially
- `src/podcast_analysis/config.py` — All paths, model names, hyperparameters, and `discover_podcasts()` centralized here
- `src/podcast_analysis/preprocessing/text_cleaner.py` — Most impactful module; directly affects all downstream NLP quality
- `src/podcast_analysis/preprocessing/name_parser.py` — Universal pattern chain; determines episode type and guest extraction quality
- `csv/` — Data directory; adding/removing CSVs here changes what the pipeline processes

## Testing Strategy

- **Unit tests**: Text cleaning (era-specific + heuristic blocks), name parsing (all pattern types + person-name heuristic)
- **Integration tests**: Full preprocessing pipeline (schema validation, podcast column, combined counts, per-podcast breakdown)
- **Loader tests**: Auto-discovery, CSV loading, podcast tagging, concatenation
- **Recommender tests**: Count, self-exclusion, score range, filters
- Run: `uv run python -m pytest tests/ -v`
