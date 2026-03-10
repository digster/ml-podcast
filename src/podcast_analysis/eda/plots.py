"""Shared plotting helpers for consistent styling across all visualizations."""

import plotly.graph_objects as go
import plotly.io as pio

# ── Default plotly template ──────────────────────────────────────────────
PODCAST_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Inter, system-ui, sans-serif", size=13),
        title=dict(font=dict(size=18)),
        paper_bgcolor="white",
        plot_bgcolor="white",
        colorway=[
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        ],
    )
)
pio.templates["podcast"] = PODCAST_TEMPLATE
pio.templates.default = "plotly_white+podcast"


def save_figure(fig: go.Figure, name: str, plots_dir) -> None:
    """Save a figure as both HTML (interactive) and PNG (static)."""
    fig.write_html(str(plots_dir / f"{name}.html"))
    fig.write_image(str(plots_dir / f"{name}.png"), scale=2)
