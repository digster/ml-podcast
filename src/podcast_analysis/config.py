"""Central configuration for paths, constants, and model settings."""

from pathlib import Path

from loguru import logger

# ── Project paths ────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
REPORTS_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"
CSV_DIR = PROJECT_ROOT / "csv"

# Ensure output directories exist
for d in [PROCESSED_DIR, EMBEDDINGS_DIR, REPORTS_DIR, PLOTS_DIR, CSV_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Processed data files ─────────────────────────────────────────────────
CLEAN_PARQUET = PROCESSED_DIR / "combined_clean.parquet"
EMBEDDINGS_NPY = EMBEDDINGS_DIR / "combined_embeddings.npy"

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
EPISODE_TYPES = ["regular", "mma", "fight_companion", "interview", "solo", "other"]

# ── Logging ───────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"


def discover_podcasts(csv_dir: Path | None = None) -> dict[str, Path]:
    """Scan csv/ directory for all podcast CSV files.

    Derives a slug from the filename (e.g., joe_rogan_episodes.csv → "joe_rogan_episodes").

    Args:
        csv_dir: Directory to scan. Defaults to CSV_DIR.

    Returns:
        Dict mapping slug → CSV path.
    """
    scan_dir = csv_dir or CSV_DIR
    podcasts = {}
    for csv_path in sorted(scan_dir.glob("*.csv")):
        slug = csv_path.stem  # filename without extension
        podcasts[slug] = csv_path

    if not podcasts:
        logger.warning(f"No CSV files found in {scan_dir}")
    else:
        logger.info(f"Discovered {len(podcasts)} podcast(s): {list(podcasts.keys())}")

    return podcasts
