"""Guest analysis: repeat guests, co-appearances, and guest statistics."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from loguru import logger

from podcast_analysis.config import PLOTS_DIR


def top_repeat_guests(df: pd.DataFrame, top_n: int = 30) -> tuple[pd.DataFrame, go.Figure]:
    """Identify the most frequent guests and create a bar chart.

    Returns:
        Tuple of (DataFrame with guest counts, plotly Figure).
    """
    logger.info(f"Analyzing top {top_n} repeat guests")

    # Explode guests list to get one row per guest appearance
    guests_exploded = df.explode("guests").dropna(subset=["guests"])

    # Total appearance counts
    total_counts = guests_exploded["guests"].value_counts().head(top_n)
    top_guest_names = total_counts.index.tolist()

    # Per-podcast breakdown for each top guest (e.g. "jre: 5, toe: 2")
    has_podcast = "podcast" in guests_exploded.columns
    if has_podcast:
        per_podcast = (
            guests_exploded[guests_exploded["guests"].isin(top_guest_names)]
            .groupby(["guests", "podcast"])
            .size()
            .reset_index(name="count")
        )
        breakdown_map = (
            per_podcast.groupby("guests")
            .apply(lambda g: ", ".join(f"{r['podcast']}: {r['count']}" for _, r in g.iterrows()))
            .to_dict()
        )

    guest_counts = total_counts.reset_index()
    guest_counts.columns = ["guest", "appearances"]
    if has_podcast:
        guest_counts["podcast_breakdown"] = guest_counts["guest"].map(breakdown_map)

    fig = px.bar(
        guest_counts,
        x="appearances",
        y="guest",
        orientation="h",
        title=f"Top {top_n} Most Frequent Guests",
        labels={"appearances": "Number of Appearances", "guest": "Guest"},
    )
    fig.update_layout(
        template="plotly_white",
        height=800,
        width=900,
        yaxis=dict(autorange="reversed"),
    )

    fig.write_html(str(PLOTS_DIR / "top_repeat_guests.html"))
    fig.write_image(str(PLOTS_DIR / "top_repeat_guests.png"), scale=2)

    return guest_counts, fig


def guest_timeline(df: pd.DataFrame, min_appearances: int = 5) -> go.Figure:
    """Timeline showing when repeat guests appeared on the show."""
    logger.info("Generating repeat guest timeline")

    # Get guests with enough appearances
    guests_exploded = df.explode("guests").dropna(subset=["guests"])
    freq_guests = (
        guests_exploded["guests"]
        .value_counts()
        .loc[lambda x: x >= min_appearances]
        .index.tolist()
    )

    # Filter to frequent guests and create timeline data
    cols = ["guests", "release_date", "name"]
    if "podcast" in guests_exploded.columns:
        cols.append("podcast")
    timeline_data = guests_exploded[guests_exploded["guests"].isin(freq_guests)][cols].copy()

    # Build hover_data list based on available columns
    hover_cols = ["name"]
    if "podcast" in timeline_data.columns:
        hover_cols.append("podcast")

    fig = px.strip(
        timeline_data,
        x="release_date",
        y="guests",
        hover_data=hover_cols,
        title=f"Guest Appearance Timeline (≥{min_appearances} appearances)",
        labels={"release_date": "Date", "guests": "Guest"},
    )
    fig.update_layout(
        template="plotly_white",
        height=max(600, len(freq_guests) * 25),
        width=1100,
    )

    fig.write_html(str(PLOTS_DIR / "guest_timeline.html"))
    fig.write_image(str(PLOTS_DIR / "guest_timeline.png"), scale=2)

    return fig


def multi_guest_network(df: pd.DataFrame) -> pd.DataFrame:
    """Identify co-appearances in multi-guest episodes.

    Returns:
        DataFrame of guest pairs that appeared together.
    """
    logger.info("Analyzing multi-guest co-appearances")

    multi = df[df["guest_count"] > 1].copy()
    pairs = []

    for _, row in multi.iterrows():
        guests = row["guests"]
        if not isinstance(guests, list) or len(guests) < 2:
            continue
        for i in range(len(guests)):
            for j in range(i + 1, len(guests)):
                pair = {
                    "guest_a": guests[i],
                    "guest_b": guests[j],
                    "episode": row["name"],
                    "date": row["release_date"],
                }
                if "podcast" in row.index:
                    pair["podcast"] = row["podcast"]
                pairs.append(pair)

    pairs_df = pd.DataFrame(pairs)
    if not pairs_df.empty:
        logger.info(f"Found {len(pairs_df)} co-appearance pairs across {len(multi)} multi-guest episodes")
    return pairs_df


def run_guest_analysis(df: pd.DataFrame) -> dict:
    """Run all guest analyses."""
    guest_counts, guests_fig = top_repeat_guests(df)
    timeline_fig = guest_timeline(df)
    co_appearances = multi_guest_network(df)

    return {
        "guest_counts": guest_counts,
        "guests_fig": guests_fig,
        "timeline_fig": timeline_fig,
        "co_appearances": co_appearances,
    }
