"""UMAP dimensionality reduction and interactive cluster visualization.

Projects high-dimensional embeddings (384-dim) to 2D for interactive scatter plots.
Supports coloring by cluster assignment, episode type, or year.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from loguru import logger

from podcast_analysis.config import PLOTS_DIR


def umap_reduce(embeddings: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Reduce embeddings to 2D using UMAP for visualization.

    Args:
        embeddings: (n_episodes, 384) array.
        n_components: Target dimensionality (2 for scatter, 3 for 3D).

    Returns:
        (n_episodes, n_components) reduced array.
    """
    from umap import UMAP

    logger.info(f"UMAP reduction: {embeddings.shape[1]}D → {n_components}D")

    reducer = UMAP(
        n_components=n_components,
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
    )
    reduced = reducer.fit_transform(embeddings)
    return reduced


def plot_clusters(
    reduced: np.ndarray,
    df: pd.DataFrame,
    color_col: str,
    title: str,
    filename: str,
) -> go.Figure:
    """Create an interactive scatter plot of episodes in UMAP space.

    Args:
        reduced: (n_episodes, 2) UMAP-reduced coordinates.
        df: Episodes DataFrame for hover data.
        color_col: Column to color points by (cluster, episode_type, year).
        title: Plot title.
        filename: Output filename (without extension).

    Returns:
        Plotly figure.
    """
    plot_df = pd.DataFrame({
        "x": reduced[:, 0],
        "y": reduced[:, 1],
        color_col: df[color_col].astype(str) if color_col in df.columns else "unknown",
        "name": df["name"].values,
        "guest": df["primary_guest"].fillna("N/A").values,
        "podcast": df["podcast"].values if "podcast" in df.columns else "unknown",
        "date": df["release_date"].dt.strftime("%Y-%m-%d").values,
        "duration": df["duration_min"].round(1).values,
    })

    fig = px.scatter(
        plot_df,
        x="x",
        y="y",
        color=color_col,
        hover_data=["name", "guest", "podcast", "date", "duration"],
        title=title,
        labels={"x": "UMAP 1", "y": "UMAP 2"},
    )
    fig.update_traces(marker=dict(size=5, opacity=0.7))
    fig.update_layout(
        template="plotly_white",
        width=1000,
        height=700,
        legend=dict(itemsizing="constant"),
    )

    fig.write_html(str(PLOTS_DIR / f"{filename}.html"))
    fig.write_image(str(PLOTS_DIR / f"{filename}.png"), scale=2)

    return fig


def visualize_clusters(
    embeddings: np.ndarray,
    df: pd.DataFrame,
    hdbscan_labels: np.ndarray,
    kmeans_labels: np.ndarray,
) -> dict[str, go.Figure]:
    """Generate all cluster visualization plots.

    Creates three views:
    1. HDBSCAN clusters
    2. KMeans clusters
    3. Episode type overlay
    4. Year overlay

    Returns:
        Dict of filename → figure.
    """
    logger.info("Generating cluster visualizations...")
    reduced = umap_reduce(embeddings)

    # Add cluster labels to dataframe for plotting
    df = df.copy()
    df["hdbscan_cluster"] = hdbscan_labels
    df["kmeans_cluster"] = kmeans_labels

    figures = {}

    figures["umap_hdbscan"] = plot_clusters(
        reduced, df, "hdbscan_cluster",
        "Episodes — HDBSCAN Clusters (UMAP Projection)",
        "umap_hdbscan",
    )

    figures["umap_kmeans"] = plot_clusters(
        reduced, df, "kmeans_cluster",
        "Episodes — KMeans Clusters (UMAP Projection)",
        "umap_kmeans",
    )

    figures["umap_type"] = plot_clusters(
        reduced, df, "episode_type",
        "Episodes — By Episode Type (UMAP Projection)",
        "umap_episode_type",
    )

    # Year as string for discrete coloring
    df["year_str"] = df["year"].astype(str)
    figures["umap_year"] = plot_clusters(
        reduced, df, "year_str",
        "Episodes — By Year (UMAP Projection)",
        "umap_year",
    )

    # Podcast-colored UMAP view (useful for multi-podcast datasets)
    if "podcast" in df.columns and df["podcast"].nunique() > 1:
        figures["umap_podcast"] = plot_clusters(
            reduced, df, "podcast",
            "Episodes — By Podcast (UMAP Projection)",
            "umap_podcast",
        )

    return figures
