"""
Local interactive Dash dashboard for exploring sentiment results.

Run:
    python Analyze.py Data/reviews_chicago.csv 5
    python visualize.py
    # then open http://127.0.0.1:8050

For the public live demo we use the static dashboard in `docs/`,
which is hosted on GitHub Pages and requires no server.
"""

from __future__ import annotations

import os
from typing import Optional

import dash
import pandas as pd
import plotly.express as px
from dash import Input, Output, State, dcc, html

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #

PALETTE = {
    "bg": "#0f172a",
    "card": "#1e293b",
    "primary": "#7c3aed",
    "accent": "#22d3ee",
    "good": "#10b981",
    "bad": "#ef4444",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
}

PAGE_STYLE = {
    "fontFamily": "Inter, Segoe UI, Arial, sans-serif",
    "backgroundColor": PALETTE["bg"],
    "color": PALETTE["text"],
    "minHeight": "100vh",
    "padding": "24px",
}

CARD_STYLE = {
    "backgroundColor": PALETTE["card"],
    "borderRadius": "16px",
    "padding": "24px",
    "marginBottom": "24px",
    "boxShadow": "0 8px 32px rgba(0,0,0,0.35)",
    "border": "1px solid rgba(255,255,255,0.05)",
}

HEADING_STYLE = {
    "color": PALETTE["text"],
    "marginBottom": "16px",
    "fontWeight": "600",
}

BUTTON_STYLE = {
    "padding": "10px 20px",
    "background": f"linear-gradient(135deg, {PALETTE['primary']}, {PALETTE['accent']})",
    "color": "white",
    "border": "none",
    "borderRadius": "8px",
    "cursor": "pointer",
    "fontWeight": "600",
}


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #


def load_ranked() -> pd.DataFrame:
    if not os.path.exists("listings_ranked.csv"):
        raise FileNotFoundError(
            "listings_ranked.csv not found. Run `python Analyze.py "
            "Data/reviews_chicago.csv 5` first."
        )
    return pd.read_csv("listings_ranked.csv")


def load_review_length() -> Optional[pd.DataFrame]:
    """Compute per-review length bucket + sentiment from the source data, if available."""
    src = "Data/reviews_chicago.csv"
    if not os.path.exists(src):
        return None
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer

        df = pd.read_csv(src)[["comments"]].dropna()

        def bucket(text: str) -> str:
            n = len(str(text).split())
            if n < 50:
                return "Short"
            if n < 150:
                return "Medium"
            return "Long"

        df["review_length"] = df["comments"].apply(bucket)
        sid = SentimentIntensityAnalyzer()
        df["sentiment_score"] = df["comments"].apply(
            lambda c: sid.polarity_scores(str(c))["compound"]
        )
        return df[["review_length", "sentiment_score"]]
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #

ranked_df = load_ranked()
length_df = load_review_length()

app = dash.Dash(__name__, title="Airbnb Sentiment Analysis")
app.layout = html.Div(
    [
        # Header
        html.Div(
            [
                html.H1(
                    "Airbnb Sentiment Analysis",
                    style={"margin": 0, "fontSize": "32px", "fontWeight": "700"},
                ),
                html.P(
                    "Interactive explorer over review-level sentiment scores.",
                    style={"color": PALETTE["muted"], "marginTop": "8px"},
                ),
            ],
            style={**CARD_STYLE, "textAlign": "center"},
        ),
        # KPIs
        html.Div(
            [
                _kpi("Listings analyzed", len(ranked_df)),
                _kpi("Avg sentiment", round(ranked_df["sentiment_score"].mean(), 3)),
                _kpi(
                    "Positive listings",
                    int((ranked_df["sentiment_score"] >= 0).sum()),
                ),
                _kpi(
                    "Negative listings",
                    int((ranked_df["sentiment_score"] < 0).sum()),
                ),
            ],
            style={
                "display": "grid",
                "gridTemplateColumns": "repeat(auto-fit, minmax(200px, 1fr))",
                "gap": "16px",
                "marginBottom": "24px",
            },
        ),
        # Top 10 listings
        html.Div(
            [
                html.H2("Top 10 Listings by Sentiment", style=HEADING_STYLE),
                dcc.Graph(
                    figure=px.bar(
                        ranked_df.head(10),
                        x="listing_id",
                        y="sentiment_score",
                        color="sentiment_score",
                        color_continuous_scale="RdYlGn",
                        labels={
                            "listing_id": "Listing ID",
                            "sentiment_score": "Sentiment",
                        },
                    ).update_layout(
                        plot_bgcolor=PALETTE["card"],
                        paper_bgcolor=PALETTE["card"],
                        font={"color": PALETTE["text"]},
                        xaxis={"type": "category"},
                    )
                ),
            ],
            style=CARD_STYLE,
        ),
        # Sentiment distribution
        html.Div(
            [
                html.H2("Sentiment Distribution", style=HEADING_STYLE),
                dcc.Graph(
                    figure=px.histogram(
                        ranked_df,
                        x="sentiment_score",
                        nbins=40,
                        color_discrete_sequence=[PALETTE["accent"]],
                    ).update_layout(
                        plot_bgcolor=PALETTE["card"],
                        paper_bgcolor=PALETTE["card"],
                        font={"color": PALETTE["text"]},
                    )
                ),
            ],
            style=CARD_STYLE,
        ),
        # Review length analysis
        html.Div(
            [
                html.H2("Sentiment by Review Length", style=HEADING_STYLE),
                dcc.Graph(
                    figure=(
                        px.box(
                            length_df,
                            x="review_length",
                            y="sentiment_score",
                            color="review_length",
                            category_orders={"review_length": ["Short", "Medium", "Long"]},
                        )
                        .update_layout(
                            plot_bgcolor=PALETTE["card"],
                            paper_bgcolor=PALETTE["card"],
                            font={"color": PALETTE["text"]},
                        )
                        if length_df is not None
                        else _empty_figure("Source data not found")
                    )
                ),
            ],
            style=CARD_STYLE,
        ),
        # Linked report cards
        html.Div(
            [
                html.H2("Interactive reports", style=HEADING_STYLE),
                html.Div(
                    [
                        _report_link("Positive feature wordcloud",
                                     "Results/positive_wordcloud_interactive.html",
                                     PALETTE["good"]),
                        _report_link("Negative feature wordcloud",
                                     "Results/negative_wordcloud_interactive.html",
                                     PALETTE["bad"]),
                        _report_link("Length vs sentiment",
                                     "Results/length_sentiment.html",
                                     PALETTE["primary"]),
                        _report_link("Emoji analysis",
                                     "Results/emoji_analysis.html",
                                     PALETTE["accent"]),
                    ],
                    style={
                        "display": "grid",
                        "gridTemplateColumns": "repeat(auto-fit, minmax(220px, 1fr))",
                        "gap": "16px",
                    },
                ),
            ],
            style=CARD_STYLE,
        ),
        # Search
        html.Div(
            [
                html.H2("Search by Listing ID", style=HEADING_STYLE),
                html.Div(
                    [
                        dcc.Input(
                            id="search-input",
                            type="text",
                            placeholder="e.g. 349265",
                            style={
                                "padding": "10px",
                                "borderRadius": "8px",
                                "border": f"1px solid {PALETTE['muted']}",
                                "backgroundColor": PALETTE["bg"],
                                "color": PALETTE["text"],
                                "marginRight": "8px",
                                "minWidth": "240px",
                            },
                        ),
                        html.Button("Search", id="search-button", n_clicks=0,
                                    style=BUTTON_STYLE),
                    ],
                    style={"marginBottom": "16px"},
                ),
                html.Div(id="search-results"),
            ],
            style=CARD_STYLE,
        ),
        html.P(
            "Built by Shreeshail Padadali · Data: insideairbnb.com",
            style={"textAlign": "center", "color": PALETTE["muted"], "marginTop": "32px"},
        ),
    ],
    style=PAGE_STYLE,
)


# --------------------------------------------------------------------------- #
# Components / helpers
# --------------------------------------------------------------------------- #


def _kpi(label: str, value) -> html.Div:
    return html.Div(
        [
            html.Div(
                str(value),
                style={
                    "fontSize": "32px",
                    "fontWeight": "700",
                    "background": f"linear-gradient(135deg, {PALETTE['primary']}, {PALETTE['accent']})",
                    "WebkitBackgroundClip": "text",
                    "WebkitTextFillColor": "transparent",
                },
            ),
            html.Div(
                label,
                style={
                    "color": PALETTE["muted"],
                    "fontSize": "13px",
                    "textTransform": "uppercase",
                    "letterSpacing": "1px",
                    "marginTop": "4px",
                },
            ),
        ],
        style=CARD_STYLE,
    )


def _report_link(title: str, href: str, color: str) -> html.A:
    return html.A(
        title,
        href=href,
        target="_blank",
        style={
            "padding": "16px",
            "background": color,
            "color": "white",
            "borderRadius": "12px",
            "textDecoration": "none",
            "fontWeight": "600",
            "textAlign": "center",
            "display": "block",
        },
    )


def _empty_figure(message: str):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"color": PALETTE["muted"], "size": 16},
    )
    fig.update_layout(
        plot_bgcolor=PALETTE["card"],
        paper_bgcolor=PALETTE["card"],
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return fig


@app.callback(
    Output("search-results", "children"),
    Input("search-button", "n_clicks"),
    State("search-input", "value"),
)
def on_search(n_clicks, search_value):
    if not search_value:
        return html.Div(
            "Enter a listing ID and press Search.",
            style={"color": PALETTE["muted"], "fontStyle": "italic"},
        )
    try:
        listing_id = int(search_value)
    except ValueError:
        return html.Div(
            "Listing ID must be numeric.",
            style={"color": PALETTE["bad"]},
        )

    match = ranked_df[ranked_df["listing_id"] == listing_id]
    if match.empty:
        return html.Div(
            f"No listing found with id {listing_id}.",
            style={"color": PALETTE["bad"]},
        )

    row = match.iloc[0]
    sentiment = float(row["sentiment_score"])
    color = PALETTE["good"] if sentiment >= 0 else PALETTE["bad"]
    return html.Div(
        [
            html.Div(
                f"Listing {listing_id}",
                style={"fontSize": "20px", "fontWeight": "600", "marginBottom": "8px"},
            ),
            html.Div(
                f"Sentiment score: {sentiment:.4f}",
                style={"color": color, "fontSize": "16px"},
            ),
        ],
        style={
            "padding": "16px",
            "background": PALETTE["bg"],
            "borderRadius": "12px",
            "border": f"1px solid {color}",
        },
    )


if __name__ == "__main__":
    app.run(debug=False, port=8050)
