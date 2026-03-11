# Podcast ML Analysis

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/digster/ml-podcast/blob/main/notebooks/exploration.ipynb)

Multi-podcast NLP analysis, clustering, and recommendation pipeline. Drop any podcast CSV into `csv/` and run the pipeline — zero config needed.

## What This Does

- **Auto-Discovery**: Scans `csv/` for podcast CSVs — just drop a file and go
- **Text Preprocessing**: Universal heuristic cleaning strips ads, sponsors, timestamps, and URLs
- **Topic Discovery**: BERTopic identifies latent topics across episodes
- **Guest Profiling**: Extracts professions, identifies repeat guests, maps co-appearances
- **Episode Clustering**: HDBSCAN + KMeans on semantic embeddings with interactive UMAP visualizations
- **Keyword Analysis**: KeyBERT extracts trending topics by era
- **Recommendation Engine**: Find similar episodes by content, free-text query, or guest profile

## Quick Start

```bash
# Install dependencies
uv sync

# Run full analysis pipeline (auto-discovers all CSVs in csv/)
uv run python run_analysis.py

# Run tests
uv run python -m pytest tests/ -v
```

## Adding a New Podcast

1. Export your podcast data as a CSV with this 11-column schema:

   ```
   id, name, description, duration_ms, duration_str, release_date, show_name, explicit, image_url, uri, url
   ```

2. Drop the CSV into the `csv/` folder
3. Run the pipeline — it auto-discovers and includes the new podcast

That's it. No code changes needed.

## Notebook

An interactive Jupyter notebook is available at `notebooks/exploration.ipynb` for hands-on exploration of recommendations, UMAP clusters, and topic analysis.

```bash
# The notebook is self-contained — no need to run run_analysis.py first
uv run jupyter notebook notebooks/exploration.ipynb
```

## Output

- `reports/analysis_report.md` — Full analysis report with per-podcast breakdown
- `reports/plots/` — Interactive HTML + static PNG visualizations
- `data/processed/combined_clean.parquet` — Preprocessed data cache
- `data/embeddings/combined_embeddings.npy` — Cached sentence embeddings

## Project Structure

```
csv/                            # Drop podcast CSVs here (auto-discovered)
├── joe_rogan_episodes.csv
├── curt_jaimungal_episodes.csv
└── (any_podcast.csv)

src/podcast_analysis/
├── config.py                   # Paths, constants, auto-discovery
├── preprocessing/
│   ├── loader.py               # CSV loading with podcast tagging
│   ├── text_cleaner.py         # Universal ad/sponsor stripping
│   ├── name_parser.py          # Universal episode title parser
│   └── pipeline.py             # Orchestrates full preprocessing
├── eda/
│   ├── temporal.py             # Release frequency, duration trends
│   ├── guest_analysis.py       # Repeat guests, co-appearances
│   └── plots.py                # Plotting helpers
├── nlp/
│   ├── embeddings.py           # sentence-transformers embedding generation
│   ├── topic_modeling.py       # BERTopic topic discovery
│   ├── keywords.py             # KeyBERT keyword extraction
│   └── profession.py           # Guest profession classification
├── clustering/
│   ├── cluster.py              # HDBSCAN + KMeans clustering
│   └── visualize.py            # UMAP projection + plotly visualization
├── recommender/
│   └── content_based.py        # Cosine-similarity recommendation engine
└── reporting/
    └── markdown.py             # Markdown report generation
```

## Key Dependencies

| Library | Purpose |
|---------|---------|
| sentence-transformers | Text embeddings (all-MiniLM-L6-v2) |
| BERTopic | Topic modeling |
| KeyBERT | Keyword extraction |
| HDBSCAN | Density-based clustering |
| UMAP | Dimensionality reduction |
| scikit-learn | KMeans, cosine similarity |
| Plotly | Interactive visualizations |

## CSV Schema

All podcast CSVs must share this 11-column schema:

| Column | Type | Description |
|--------|------|-------------|
| id | str | Unique episode identifier |
| name | str | Episode title |
| description | str | Episode description/bio |
| duration_ms | int | Duration in milliseconds |
| duration_str | str | Human-readable duration |
| release_date | date | Release date |
| show_name | str | Show/podcast name |
| explicit | str | Explicit content flag |
| image_url | str | Episode artwork URL |
| uri | str | Platform URI |
| url | str | Episode URL |

## Data Source

Spotify podcast metadata. Currently includes Joe Rogan Experience and Theories of Everything (Curt Jaimungal).
