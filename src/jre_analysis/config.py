"""Central configuration for paths, constants, and model settings."""

from pathlib import Path

# ── Project paths ────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
REPORTS_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"
RAW_CSV = PROJECT_ROOT / "joe_rogan_episodes.csv"

# Ensure output directories exist
for d in [PROCESSED_DIR, EMBEDDINGS_DIR, REPORTS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Processed data files ─────────────────────────────────────────────────
CLEAN_PARQUET = PROCESSED_DIR / "episodes_clean.parquet"
EMBEDDINGS_NPY = EMBEDDINGS_DIR / "episode_embeddings.npy"

# ── Embedding model ──────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# ── BERTopic parameters ──────────────────────────────────────────────────
UMAP_N_NEIGHBORS = 15
UMAP_N_COMPONENTS = 5
UMAP_MIN_DIST = 0.0
UMAP_METRIC = "cosine"
HDBSCAN_MIN_CLUSTER_SIZE = 10
HDBSCAN_MIN_SAMPLES = 5

# ── Clustering parameters ────────────────────────────────────────────────
CLUSTER_HDBSCAN_MIN_SIZE = 15
CLUSTER_KMEANS_K = 8

# ── KeyBERT parameters ───────────────────────────────────────────────────
KEYPHRASE_NGRAM_RANGE = (1, 2)
TOP_N_KEYWORDS = 5

# ── Episode types ─────────────────────────────────────────────────────────
EPISODE_TYPES = ["regular", "mma", "fight_companion", "other"]

# ── Logging ───────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
