# JRE Podcast ML Analysis

NLP analysis, clustering, and recommendation system for **2,651 Joe Rogan Experience podcast episodes** (Dec 2009 – Mar 2026).

## What This Does

- **Text Preprocessing**: Strips ad/sponsor blocks from descriptions while preserving biographical content
- **Topic Discovery**: BERTopic identifies latent topics across episodes
- **Guest Profiling**: Extracts professions, identifies repeat guests, maps co-appearances
- **Episode Clustering**: HDBSCAN + KMeans on semantic embeddings with interactive UMAP visualizations
- **Keyword Analysis**: KeyBERT extracts trending topics by era
- **Recommendation Engine**: Find similar episodes by content, free-text query, or guest profile

## Quick Start

```bash
# Install dependencies
uv sync

# Run full analysis pipeline
uv run python run_analysis.py

# Run tests
uv run pytest tests/ -v
```

## Output

- `reports/analysis_report.md` — Full analysis report with tables and findings
- `reports/plots/` — Interactive HTML + static PNG visualizations
- `data/processed/episodes_clean.parquet` — Preprocessed data cache
- `data/embeddings/episode_embeddings.npy` — Cached sentence embeddings

## Project Structure

```
src/jre_analysis/
├── config.py                   # Paths, constants, model settings
├── preprocessing/
│   ├── loader.py               # CSV loading with dtype enforcement
│   ├── text_cleaner.py         # Ad/sponsor stripping (3 era-specific strategies)
│   ├── name_parser.py          # Guest name extraction, episode type classification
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

## Data Source

Spotify podcast metadata for the Joe Rogan Experience (`joe_rogan_episodes.csv`).
