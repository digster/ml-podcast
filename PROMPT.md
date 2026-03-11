# Prompts

## 2026-03-10

Implement the JRE Podcast ML Analysis plan: NLP analysis, clustering, and recommendation system for 2,651 Joe Rogan Experience podcast episodes. Includes preprocessing (ad stripping, name parsing), EDA (temporal trends, guest analysis), NLP (embeddings, BERTopic, KeyBERT, profession classification), clustering (HDBSCAN, KMeans, UMAP visualization), content-based recommendations, and automated report generation.

Add notebook instructions to README: add `jupyter` to pyproject.toml dependencies and add a "Notebook" section to README.md explaining how to run the interactive Jupyter notebook (`notebooks/exploration.ipynb`) with prerequisites.

### Multi-Podcast Support

Implement multi-podcast support plan: rename package `jre_analysis` → `podcast_analysis`, create `csv/` auto-discovery folder, universal name parser (pattern priority chain with person-name heuristic), universal text cleaner (heuristic block detection), combined pipeline with `podcast` column, downstream cosmetic updates (remove all JRE-specific references), self-contained notebook, comprehensive test updates (47 → 79 tests).

### Subset Podcast Selection

Support subset podcast selection: make notebook's `PODCAST` config accept a list of slugs (e.g., `["joe_rogan_episodes", "curt_jaimungal_episodes"]`) in addition to `"all"` and single-slug. Notebook-only change using `isinstance` + `isin()` filtering.

### Podcast Identification Across All Outputs

Add podcast identification across all multi-podcast outputs: add `podcast` column to recommender output + podcast filter parameter, add podcast distribution to cluster summaries, add podcast to visualization hover data + podcast-colored UMAP, add podcast breakdown to guest analysis (repeat guests, timeline, co-appearances), add guest analysis and clustering cells to notebook. 88 tests passing.

### Google Colab Support

Add Google Colab support: insert dual-environment setup cell at top of notebook (auto-detect Colab, clone repo, install deps), add "Open in Colab" badge to README. No source code changes needed — paths are already portable.
