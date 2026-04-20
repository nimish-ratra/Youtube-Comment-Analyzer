"""
visualizations.py
-----------------
All Plotly-based chart generation functions for the YouTube Comment Analyzer.

Each function takes processed data (stats dict or DataFrame) and returns a
Plotly Figure object ready for st.plotly_chart().

Charts included:
  - Sentiment pie chart
  - Sentiment bar chart
  - Emotion distribution bar chart
  - Toxicity distribution bar chart
  - Intent distribution bar chart
  - Keyword bar chart
  - Bigram bar chart
  - Comment length histogram
  - Sentiment vs Intent heatmap
  - Language distribution pie chart
  - Engagement radar / summary chart
  - Word cloud image (via matplotlib)
"""

from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Design Tokens
# ---------------------------------------------------------------------------

PALETTE = {
    "Very Positive": "#22c55e",
    "Positive": "#86efac",
    "Neutral": "#94a3b8",
    "Negative": "#f87171",
    "Very Negative": "#dc2626",
    "Joy": "#fbbf24",
    "Anger": "#ef4444",
    "Sadness": "#60a5fa",
    "Fear": "#a78bfa",
    "Surprise": "#fb923c",
    "Disgust": "#4ade80",
    "Mixed/Other": "#94a3b8",
    "Non-toxic": "#22c55e",
    "Mildly Toxic": "#facc15",
    "Toxic": "#ef4444",
    "Spam-like": "#f97316",
}

DARK_BG = "#0f172a"
CARD_BG = "#1e293b"
TEXT_COLOR = "#e2e8f0"
GRID_COLOR = "#334155"
ACCENT = "#7c3aed"

FONT = dict(family="Inter, system-ui, sans-serif", color=TEXT_COLOR)

BASE_LAYOUT = dict(
    paper_bgcolor=DARK_BG,
    plot_bgcolor=CARD_BG,
    font=FONT,
    margin=dict(l=20, r=20, t=50, b=20),
    legend=dict(
        bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_COLOR),
    ),
    xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, color=TEXT_COLOR),
    yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, color=TEXT_COLOR),
)


def _apply_base(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply the dark dashboard base layout to a figure."""
    layout = dict(BASE_LAYOUT)
    if title:
        layout["title"] = dict(
            text=title,
            font=dict(size=16, color=TEXT_COLOR, family="Inter, sans-serif"),
            x=0.03,
        )
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# Sentiment Charts
# ---------------------------------------------------------------------------


def sentiment_pie_chart(sentiment_counts: Dict[str, int]) -> go.Figure:
    """
    Donut pie chart for sentiment distribution.

    Args:
        sentiment_counts: Dict mapping label → count.

    Returns:
        Plotly Figure.
    """
    labels = list(sentiment_counts.keys())
    values = list(sentiment_counts.values())
    colours = [PALETTE.get(l, "#94a3b8") for l in labels]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.55,
            marker=dict(colors=colours, line=dict(color=DARK_BG, width=2)),
            textinfo="percent+label",
            textfont=dict(size=12, color=TEXT_COLOR),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig = _apply_base(fig, "Sentiment Distribution")
    return fig


def sentiment_bar_chart(sentiment_counts: Dict[str, int]) -> go.Figure:
    """Horizontal bar chart for sentiment counts."""
    labels = list(sentiment_counts.keys())
    values = list(sentiment_counts.values())
    colours = [PALETTE.get(l, "#94a3b8") for l in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colours, line=dict(color=DARK_BG, width=1)),
            text=values,
            textposition="outside",
            textfont=dict(color=TEXT_COLOR),
            hovertemplate="<b>%{y}</b>: %{x}<extra></extra>",
        )
    )
    fig = _apply_base(fig, "Sentiment Counts")
    fig.update_yaxes(autorange="reversed")
    return fig


# ---------------------------------------------------------------------------
# Emotion Chart
# ---------------------------------------------------------------------------


def emotion_bar_chart(emotion_counts: Dict[str, int]) -> go.Figure:
    """Bar chart for emotion distribution sorted descending."""
    sorted_items = sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True)
    labels = [i[0] for i in sorted_items]
    values = [i[1] for i in sorted_items]
    colours = [PALETTE.get(l, ACCENT) for l in labels]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=colours, line=dict(color=DARK_BG, width=1)),
            text=values,
            textposition="outside",
            textfont=dict(color=TEXT_COLOR),
            hovertemplate="<b>%{x}</b>: %{y}<extra></extra>",
        )
    )
    fig = _apply_base(fig, "Emotion Distribution")
    return fig


# ---------------------------------------------------------------------------
# Toxicity Chart
# ---------------------------------------------------------------------------


def toxicity_bar_chart(toxicity_counts: Dict[str, int]) -> go.Figure:
    """Horizontal bar chart for toxicity labels."""
    order = ["Non-toxic", "Mildly Toxic", "Spam-like", "Toxic"]
    labels, values, colours = [], [], []
    for label in order:
        if label in toxicity_counts:
            labels.append(label)
            values.append(toxicity_counts[label])
            colours.append(PALETTE.get(label, "#94a3b8"))

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colours, line=dict(color=DARK_BG, width=1)),
            text=values,
            textposition="outside",
            textfont=dict(color=TEXT_COLOR),
        )
    )
    fig = _apply_base(fig, "Toxicity Distribution")
    fig.update_yaxes(autorange="reversed")
    return fig


# ---------------------------------------------------------------------------
# Intent Chart
# ---------------------------------------------------------------------------


def intent_bar_chart(intent_counts: Dict[str, int]) -> go.Figure:
    """Bar chart for comment intent categories."""
    sorted_items = sorted(intent_counts.items(), key=lambda x: x[1], reverse=True)
    labels = [i[0] for i in sorted_items]
    values = [i[1] for i in sorted_items]

    # Generate gradient colours
    n = len(labels)
    colours = px.colors.sample_colorscale("Plasma", [k / max(n - 1, 1) for k in range(n)])

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=colours, line=dict(color=DARK_BG, width=1)),
            text=values,
            textposition="outside",
            textfont=dict(color=TEXT_COLOR),
        )
    )
    fig = _apply_base(fig, "Comment Intent Classification")
    fig.update_xaxes(tickangle=-30)
    return fig


# ---------------------------------------------------------------------------
# Keyword / Bigram Charts
# ---------------------------------------------------------------------------


def keyword_bar_chart(keyword_counts: Dict[str, int], top_n: int = 20) -> go.Figure:
    """Horizontal bar chart for top keywords."""
    items = sorted(keyword_counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
    if not items:
        return go.Figure()
    labels = [i[0] for i in items]
    values = [i[1] for i in items]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=values,
                colorscale="Plasma",
                showscale=True,
                colorbar=dict(title="Count", tickfont=dict(color=TEXT_COLOR)),
                line=dict(color=DARK_BG, width=1),
            ),
            text=values,
            textposition="outside",
            textfont=dict(color=TEXT_COLOR),
        )
    )
    fig = _apply_base(fig, f"Top {top_n} Keywords")
    fig.update_yaxes(autorange="reversed")
    return fig


def bigram_bar_chart(bigram_counts: Dict[str, int], top_n: int = 15) -> go.Figure:
    """Horizontal bar chart for top bigrams."""
    items = sorted(bigram_counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
    if not items:
        return go.Figure()
    labels = [i[0] for i in items]
    values = [i[1] for i in items]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=values,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Count", tickfont=dict(color=TEXT_COLOR)),
                line=dict(color=DARK_BG, width=1),
            ),
            text=values,
            textposition="outside",
            textfont=dict(color=TEXT_COLOR),
        )
    )
    fig = _apply_base(fig, f"Top {top_n} Bigrams")
    fig.update_yaxes(autorange="reversed")
    return fig


# ---------------------------------------------------------------------------
# Comment Length Histogram
# ---------------------------------------------------------------------------


def length_histogram(df: pd.DataFrame) -> go.Figure:
    """Histogram of comment character lengths."""
    if "char_count" not in df.columns or df.empty:
        return go.Figure()

    fig = go.Figure(
        go.Histogram(
            x=df["char_count"],
            nbinsx=50,
            marker=dict(
                color=ACCENT,
                line=dict(color=DARK_BG, width=0.5),
            ),
            opacity=0.85,
            hovertemplate="Length: %{x}<br>Count: %{y}<extra></extra>",
        )
    )
    fig = _apply_base(fig, "Comment Length Distribution")
    fig.update_xaxes(title="Character Count")
    fig.update_yaxes(title="Number of Comments")
    return fig


# ---------------------------------------------------------------------------
# Sentiment vs Intent Heatmap
# ---------------------------------------------------------------------------


def sentiment_intent_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Heatmap showing the frequency of each (sentiment, intent) combination.

    Args:
        df: Analysed DataFrame with sentiment_label and intent columns.

    Returns:
        Plotly Figure.
    """
    if "sentiment_label" not in df.columns or "intent" not in df.columns:
        return go.Figure()

    pivot = (
        df.groupby(["sentiment_label", "intent"])
        .size()
        .unstack(fill_value=0)
    )

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale="Plasma",
            hovertemplate="Sentiment: %{y}<br>Intent: %{x}<br>Count: %{z}<extra></extra>",
            text=pivot.values,
            texttemplate="%{text}",
            textfont=dict(size=10, color=TEXT_COLOR),
        )
    )
    fig = _apply_base(fig, "Sentiment × Intent Heatmap")
    fig.update_xaxes(title="Intent", tickangle=-35, tickfont=dict(size=9))
    fig.update_yaxes(title="Sentiment")
    return fig


# ---------------------------------------------------------------------------
# Language Distribution Pie
# ---------------------------------------------------------------------------


def language_pie_chart(language_counts: Dict[str, int]) -> go.Figure:
    """Donut pie chart for detected languages."""
    # Group non-dominant languages as 'Other'
    sorted_langs = sorted(language_counts.items(), key=lambda x: x[1], reverse=True)
    labels, values = [], []
    other_count = 0
    for lang, count in sorted_langs[:8]:
        labels.append(lang.upper())
        values.append(count)
    for _, count in sorted_langs[8:]:
        other_count += count
    if other_count:
        labels.append("Other")
        values.append(other_count)

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.5,
            textinfo="percent+label",
            textfont=dict(size=11, color=TEXT_COLOR),
        )
    )
    fig = _apply_base(fig, "Language Distribution")
    return fig


# ---------------------------------------------------------------------------
# Engagement Radar Chart
# ---------------------------------------------------------------------------


def engagement_radar_chart(stats: Dict[str, Any]) -> go.Figure:
    """
    Radar / spider chart for normalised engagement metrics.

    Args:
        stats: Output of compute_all_stats().

    Returns:
        Plotly Figure.
    """
    metrics = {
        "Emoji Usage": stats.get("emoji_ratio", 0),
        "URL Presence": stats.get("url_ratio", 0),
        "Very Short": stats.get("very_short_count", 0) / max(stats.get("total_comments", 1), 1),
        "Very Long": stats.get("very_long_count", 0) / max(stats.get("total_comments", 1), 1),
        "Toxic": stats.get("toxic_count", 0) / max(stats.get("total_comments", 1), 1),
        "Positive": stats.get("positive_ratio", 0),
        "Spam": stats.get("spam_count", 0) / max(stats.get("total_comments", 1), 1),
    }

    cats = list(metrics.keys())
    vals = list(metrics.values())
    # Close the radar
    cats += [cats[0]]
    vals += [vals[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=vals,
            theta=cats,
            fill="toself",
            fillcolor=f"rgba(124, 58, 237, 0.25)",
            line=dict(color=ACCENT, width=2),
            marker=dict(color=ACCENT, size=6),
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor=CARD_BG,
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                gridcolor=GRID_COLOR,
                linecolor=GRID_COLOR,
                tickfont=dict(color=TEXT_COLOR, size=9),
            ),
            angularaxis=dict(
                linecolor=GRID_COLOR,
                gridcolor=GRID_COLOR,
                tickfont=dict(color=TEXT_COLOR, size=10),
            ),
        ),
        paper_bgcolor=DARK_BG,
        font=FONT,
        margin=dict(l=40, r=40, t=50, b=30),
        title=dict(
            text="Engagement Metrics Overview",
            font=dict(size=16, color=TEXT_COLOR),
            x=0.03,
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


# ---------------------------------------------------------------------------
# Stacked Sentiment Trend (over time if date available)
# ---------------------------------------------------------------------------


def sentiment_over_time(df: pd.DataFrame) -> Optional[go.Figure]:
    """
    Stacked area chart of sentiment counts over time (by month).

    Returns None if no valid date column is found.
    """
    if "published_at" not in df.columns or "sentiment_label" not in df.columns:
        return None
    date_df = df.dropna(subset=["published_at"]).copy()
    if date_df.empty:
        return None

    date_df["month"] = pd.to_datetime(date_df["published_at"], utc=True).dt.to_period("M").astype(str)
    pivot = (
        date_df.groupby(["month", "sentiment_label"])
        .size()
        .unstack(fill_value=0)
    )
    if pivot.empty or len(pivot) < 2:
        return None

    sentiment_order = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
    fig = go.Figure()
    for label in sentiment_order:
        if label in pivot.columns:
            fig.add_trace(
                go.Scatter(
                    x=pivot.index.tolist(),
                    y=pivot[label].tolist(),
                    stackgroup="one",
                    name=label,
                    line=dict(width=0.5),
                    fillcolor=PALETTE.get(label, "#94a3b8"),
                    mode="lines",
                    hovertemplate=f"{label}: %{{y}}<extra></extra>",
                )
            )
    fig = _apply_base(fig, "Sentiment Trend Over Time")
    fig.update_xaxes(title="Month", tickangle=-30)
    fig.update_yaxes(title="Comment Count")
    return fig


# ---------------------------------------------------------------------------
# Word Cloud (matplotlib-based, returns image bytes)
# ---------------------------------------------------------------------------


def wordcloud_figure(wc_obj) -> Optional[Any]:
    """
    Convert a WordCloud object to a matplotlib figure and return it.

    Args:
        wc_obj: A WordCloud instance (from analysis.py).

    Returns:
        matplotlib Figure, or None if wordcloud is unavailable.
    """
    if wc_obj is None:
        return None
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 5), facecolor="#0f172a")
        ax.imshow(wc_obj, interpolation="bilinear")
        ax.axis("off")
        ax.set_facecolor("#0f172a")
        fig.tight_layout(pad=0)
        return fig
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Overview metric card data helper
# ---------------------------------------------------------------------------


def build_overview_metrics(stats: Dict[str, Any], video_meta: Dict[str, Any]) -> List[Dict]:
    """
    Build a list of metric-card data dicts for the overview section.

    Args:
        stats:      Output of compute_all_stats().
        video_meta: Output of get_video_metadata() or empty dict.

    Returns:
        List of dicts with keys: label, value, delta, color.
    """
    total = stats.get("total_comments", 0)
    cards = [
        {
            "label": "Total Comments",
            "value": f"{total:,}",
            "delta": None,
            "color": "#7c3aed",
            "icon": "💬",
        },
        {
            "label": "Positive",
            "value": f"{stats.get('positive_ratio', 0):.1%}",
            "delta": None,
            "color": "#22c55e",
            "icon": "😊",
        },
        {
            "label": "Negative",
            "value": f"{stats.get('negative_ratio', 0):.1%}",
            "delta": None,
            "color": "#ef4444",
            "icon": "😠",
        },
        {
            "label": "Neutral",
            "value": f"{stats.get('neutral_ratio', 0):.1%}",
            "delta": None,
            "color": "#94a3b8",
            "icon": "😐",
        },
        {
            "label": "Toxic Comments",
            "value": f"{stats.get('toxic_count', 0):,}",
            "delta": None,
            "color": "#f59e0b",
            "icon": "⚠️",
        },
        {
            "label": "Avg. Length",
            "value": f"{stats.get('avg_length', 0):.0f} chars",
            "delta": None,
            "color": "#38bdf8",
            "icon": "📝",
        },
        {
            "label": "Emoji Usage",
            "value": f"{stats.get('emoji_ratio', 0):.1%}",
            "delta": None,
            "color": "#fb923c",
            "icon": "😂",
        },
        {
            "label": "Spam Comments",
            "value": f"{stats.get('spam_count', 0):,}",
            "delta": None,
            "color": "#f43f5e",
            "icon": "🚫",
        },
    ]

    if video_meta.get("view_count"):
        cards.append(
            {
                "label": "Video Views",
                "value": f"{video_meta['view_count']:,}",
                "delta": None,
                "color": "#a78bfa",
                "icon": "👁️",
            }
        )

    return cards
