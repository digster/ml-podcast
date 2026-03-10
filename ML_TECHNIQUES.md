# ML Techniques Reference — JRE Podcast Analysis

A comprehensive list of applicable ML techniques organized by category for analyzing the JRE podcast dataset.

> **Key data insight**: The `description` field is the richest signal source, containing guest bios mixed with ad copy. Three eras of description complexity exist: minimal (2009-2018), moderate (2019-2023), and heavy ads (2024-2026). The `name` field encodes episode type (regular, MMA, Fight Companion) and guest names.

---

## 1. NLP & Text Analysis

| Technique | Implementation | Status |
|-----------|---------------|--------|
| **Topic Modeling** (BERTopic) | UMAP + HDBSCAN + CountVectorizer on embeddings | ✅ Implemented |
| **Text Embeddings + Semantic Search** | `all-MiniLM-L6-v2` (384-dim) via sentence-transformers | ✅ Implemented |
| **Keyword/Trend Extraction** | KeyBERT with MMR diversity (1-2 ngrams) | ✅ Implemented |
| **Ad/Sponsor Extraction** | Regex-based pattern matching across three eras | ✅ Implemented |
| **Guest Profession Classification** | Regex extraction from bio patterns + taxonomy normalization | ✅ Implemented |
| Named Entity Recognition (NER) | spaCy/transformers for entity extraction from descriptions | 📋 Future |
| TF-IDF Analysis | Term frequency analysis by era, guest, topic | 📋 Future |
| YAKE Keyword Extraction | Unsupervised keyword extraction alternative to KeyBERT | 📋 Future |

## 2. Clustering & Segmentation

| Technique | Implementation | Status |
|-----------|---------------|--------|
| **HDBSCAN** on text embeddings | Density-based, auto-determines clusters | ✅ Implemented |
| **KMeans** (k=8) | Forced partition for comparison | ✅ Implemented |
| **UMAP visualization** | 384-dim → 2D interactive scatter plots | ✅ Implemented |
| Hierarchical clustering (dendrogram) | Agglomerative clustering of episode types | 📋 Future |
| Gaussian Mixture Models | Soft clustering with probability assignments | 📋 Future |

## 3. Time Series Analysis

| Technique | Implementation | Status |
|-----------|---------------|--------|
| Release frequency trends | Episodes per year, stacked by type | ✅ Implemented |
| Duration trends | Monthly mean/median duration over time | ✅ Implemented |
| Release cadence analysis | Days between consecutive releases | ✅ Implemented |
| Trend decomposition (STL) | Decompose duration/frequency into trend + seasonal + residual | 📋 Future |
| Change-point detection | Detect Spotify migration, COVID, etc. | 📋 Future |
| Release timing forecasting | Predict next episode release date | 📋 Future |

## 4. Predictive Modeling

| Technique | Implementation | Status |
|-----------|---------------|--------|
| Duration prediction from guest/topic | Regression: predict episode length | 📋 Future |
| Guest type prediction | Classify guests from description | 📋 Future |
| Episode popularity prediction | If Spotify API data available | 📋 Future |

## 5. Recommendation System

| Technique | Implementation | Status |
|-----------|---------------|--------|
| **Content-based filtering** | Cosine similarity on embeddings | ✅ Implemented |
| **Free-text semantic search** | Encode query → nearest episodes | ✅ Implemented |
| **Guest profile similarity** | Averaged embeddings per guest | ✅ Implemented |
| Embedding-based ANN (FAISS/Annoy) | Approximate nearest neighbors for scale | 📋 Future |
| Collaborative filtering | If user listening data available | 📋 Future |

## 6. Network/Graph Analysis

| Technique | Implementation | Status |
|-----------|---------------|--------|
| Guest co-appearance network | Multi-guest episodes → edge list | ✅ Partial |
| Topic co-occurrence graph | Episode-topic bipartite graph | 📋 Future |
| Guest influence centrality | PageRank/betweenness on co-appearance graph | 📋 Future |

## 7. Enrichment Possibilities

| Source | Signal | Status |
|--------|--------|--------|
| Spotify API | Listen counts, popularity scores | 📋 Future |
| YouTube comments/transcripts | Full episode text, sentiment | 📋 Future |
| Guest social media metrics | Follower counts, engagement | 📋 Future |
| Wikipedia | Structured guest bios | 📋 Future |
