"""Temporal analysis: release frequency, duration trends, and cadence patterns."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from loguru import logger

from jre_analysis.config import PLOTS_DIR


def episodes_per_year(df: pd.DataFrame) -> go.Figure:
    """Stacked bar chart of episodes per year, colored by episode type."""
    logger.info("Generating episodes per year chart")

    counts = (
        df.groupby(["year", "episode_type"])
        .size()
        .reset_index(name="count")
    )

    fig = px.bar(
        counts,
        x="year",
        y="count",
        color="episode_type",
        title="JRE Episodes Per Year (by Type)",
        labels={"year": "Year", "count": "Episodes", "episode_type": "Type"},
        barmode="stack",
        color_discrete_map={
            "regular": "#1f77b4",
            "mma": "#ff7f0e",
            "fight_companion": "#2ca02c",
            "other": "#d62728",
        },
    )
    fig.update_layout(template="plotly_white", width=900, height=500)

    fig.write_html(str(PLOTS_DIR / "episodes_per_year.html"))
    fig.write_image(str(PLOTS_DIR / "episodes_per_year.png"), scale=2)
    return fig


def duration_trends(df: pd.DataFrame) -> go.Figure:
    """Line chart showing monthly average episode duration over time."""
    logger.info("Generating duration trends chart")

    # Monthly average duration
    monthly = (
        df.assign(month_dt=df["release_date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month_dt")["duration_min"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["month_dt"],
            y=monthly["mean"],
            mode="lines+markers",
            name="Mean Duration",
            marker=dict(size=4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["month_dt"],
            y=monthly["median"],
            mode="lines",
            name="Median Duration",
            line=dict(dash="dash"),
        )
    )
    fig.update_layout(
        title="Average Episode Duration Over Time",
        xaxis_title="Date",
        yaxis_title="Duration (minutes)",
        template="plotly_white",
        width=900,
        height=500,
    )

    fig.write_html(str(PLOTS_DIR / "duration_trends.html"))
    fig.write_image(str(PLOTS_DIR / "duration_trends.png"), scale=2)
    return fig


def release_cadence(df: pd.DataFrame) -> go.Figure:
    """Histogram of days between consecutive episode releases."""
    logger.info("Generating release cadence chart")

    sorted_dates = df["release_date"].sort_values()
    gaps = sorted_dates.diff().dt.days.dropna()

    fig = px.histogram(
        gaps,
        nbins=50,
        title="Days Between Consecutive Episode Releases",
        labels={"value": "Days Between Releases", "count": "Frequency"},
    )
    fig.update_layout(
        template="plotly_white",
        width=900,
        height=500,
        showlegend=False,
    )

    fig.write_html(str(PLOTS_DIR / "release_cadence.html"))
    fig.write_image(str(PLOTS_DIR / "release_cadence.png"), scale=2)
    return fig


def run_temporal_analysis(df: pd.DataFrame) -> dict[str, go.Figure]:
    """Run all temporal analyses and return figures."""
    return {
        "episodes_per_year": episodes_per_year(df),
        "duration_trends": duration_trends(df),
        "release_cadence": release_cadence(df),
    }
