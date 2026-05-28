"""
Airbnb Sentiment Analysis
=========================

End-to-end pipeline that turns raw Airbnb review CSVs into:

    1. A ranked CSV of listings ordered by average review sentiment.
    2. Per-listing positive / negative feature breakdowns
       (nouns + the adjectives describing them).
    3. Static and interactive visualisations
       (bar graphs, wordclouds, Plotly charts).
    4. A summary JSON that powers the static GitHub Pages dashboard.

The scoring engine is NLTK's VADER lexicon, augmented with a few
domain-specific tokens. Features are extracted via POS tagging and
a regex-based noun-phrase chunker.

Usage
-----
    python Analyze.py <source_csv> <output_type> [<range>]

    output_type:
        1 = ranked listings csv only
        2 = + bar graphs
        3 = + nouns/adjectives csvs
        4 = + wordclouds
        5 = all of the above

    range (optional):
        ""              -> use all rows
        "[a:b]"         -> rows a through b
        "[id1,id2,...]" -> specific listing ids

Author: Shreeshail Shivppa Padadali
Concept based on: Kashif Khan, CS 410 UIUC final project (refactored)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import nltk
import numpy as np
import pandas as pd
from langdetect import detect
from nltk import RegexpParser, pos_tag, word_tokenize
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from wordcloud import WordCloud

import matplotlib

matplotlib.use("Agg")  # non-interactive backend, safe for servers/CI
import matplotlib.pyplot as plt
import seaborn as sns

import plotly.express as px
import plotly.graph_objects as go

try:
    import emoji as emoji_lib
    _HAS_EMOJI = True
except ImportError:
    _HAS_EMOJI = False


# --------------------------------------------------------------------------- #
# Constants & configuration
# --------------------------------------------------------------------------- #

RESULTS_DIR = "Results"
RANKED_CSV = "listings_ranked.csv"
DASHBOARD_DATA = "docs/data/listings.json"

NOUN_PHRASE_PATTERN = (
    "NP: {(<NN>|<NNS>)(<VBZ>|<VBD>)*<CC>*<RB>*(<JJ>|<NN>)"
    "  | <JJ>(<NN>|<NNS>)"
    "  | (<NN>|<NNS>)(<VBZ>|<VBD>)<RB>*<JJ>}"
)

VADER_LEXICON_OVERRIDES: Dict[str, float] = {
    "canceled": -0.1,
    "decent": 0.1,
    "convenient": 0.1,
    "homey": 0.1,
    "cozy": 0.1,
    "stop": 0.15,
    "block": 0.0,
    "blocks": 0.0,
}

REQUIRED_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("sentiment/vader_lexicon.zip", "vader_lexicon"),
    ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("airbnb-sentiment")


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #


@dataclass
class ListingResult:
    """Per-listing aggregated sentiment + feature data."""

    listing_id: int
    sentiment_score: float
    review_count: int
    positive_count: int
    negative_count: int
    positive_features: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    negative_features: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def top_features(self, sentiment: str, n: int = 10) -> List[Dict[str, Any]]:
        bucket = (
            self.positive_features if sentiment == "positive" else self.negative_features
        )
        items = sorted(bucket.items(), key=lambda kv: kv[1]["count"], reverse=True)[:n]
        return [
            {"noun": noun, "count": data["count"], "adjectives": data["adjectives"][:5]}
            for noun, data in items
        ]


# --------------------------------------------------------------------------- #
# NLTK setup
# --------------------------------------------------------------------------- #


def ensure_nltk_resources() -> None:
    """Download any missing NLTK corpora/models on first run."""
    missing = []
    for path, pkg in REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(path)
        except LookupError:
            missing.append(pkg)

    if missing:
        log.info("Downloading missing NLTK resources: %s", ", ".join(missing))
        for pkg in missing:
            try:
                nltk.download(pkg, quiet=True)
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not download NLTK resource %s: %s", pkg, exc)


# --------------------------------------------------------------------------- #
# CLI parsing
# --------------------------------------------------------------------------- #


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="Analyze.py",
        description="Airbnb review sentiment analysis pipeline.",
    )
    parser.add_argument(
        "source_file",
        type=str,
        help="Path to a CSV with at least 'listing_id' and 'comments' columns.",
    )
    parser.add_argument(
        "output_type",
        type=int,
        choices=range(1, 6),
        help=(
            "1=csv only, 2=+bar graphs, 3=+noun/adj csvs, "
            "4=+wordclouds, 5=all of the above"
        ),
    )
    parser.add_argument(
        "range",
        nargs="?",
        type=str,
        default="",
        help='Optional row slice like "[0:1000]" or listing ids "[1,2,3]".',
    )
    return parser.parse_args(argv)


def load_dataframe(args: argparse.Namespace) -> pd.DataFrame:
    """Load the source CSV and apply optional row/listing filters."""
    df = pd.read_csv(args.source_file)

    if "listing_id" not in df.columns or "comments" not in df.columns:
        raise ValueError("Input CSV must contain 'listing_id' and 'comments' columns.")

    rng = args.range.strip()
    if not rng:
        return df

    if not (rng.startswith("[") and rng.endswith("]")):
        raise ValueError(f"Invalid range format: {rng!r}")

    body = rng[1:-1]

    if ":" in body:
        lo, hi = body.split(":")
        return df.loc[int(lo) : int(hi)]

    listings = [int(x) for x in body.split(",") if x.strip()]
    return df.loc[df["listing_id"].isin(listings)]


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #


def extract_noun_features(
    comment: str,
    sid: SentimentIntensityAnalyzer,
    chunker: RegexpParser,
    stopwords_set: Counter,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """For a single comment, return (positive_features, negative_features) maps."""
    pos_features: Dict[str, Dict[str, Any]] = {}
    neg_features: Dict[str, Dict[str, Any]] = {}

    try:
        tokens = word_tokenize(comment.lower())
        tagged = pos_tag(tokens)
        tree = chunker.parse(tagged)
    except Exception:
        return pos_features, neg_features

    for subtree in tree.subtrees(filter=lambda t: t.label() == "NP"):
        leaves = subtree.leaves()
        noun_phrase = " ".join(word for word, _ in leaves)

        root_noun: Optional[str] = None
        root_adj: Optional[str] = None
        negation = False

        for word, tag in leaves:
            if tag in ("NN", "NNS") and word not in stopwords_set:
                root_noun = word
            elif tag == "JJ":
                root_adj = word
            elif word == "not":
                negation = True

        if not root_noun:
            continue

        if root_adj and negation:
            root_adj = f"not {root_adj}"

        ss = sid.polarity_scores(noun_phrase)
        bucket = (
            pos_features if ss["compound"] > 0 else (neg_features if ss["compound"] < 0 else None)
        )
        if bucket is None:
            continue

        entry = bucket.setdefault(root_noun, {"adjectives": [], "count": 0})
        if root_adj:
            entry["adjectives"].append(root_adj)
        entry["count"] += 1

    return pos_features, neg_features


def merge_features(
    target: Dict[str, Dict[str, Any]], src: Dict[str, Dict[str, Any]]
) -> None:
    """Merge `src` features into `target` in place."""
    for noun, data in src.items():
        entry = target.setdefault(noun, {"adjectives": [], "count": 0})
        entry["adjectives"].extend(data["adjectives"])
        entry["count"] += data["count"]


# --------------------------------------------------------------------------- #
# Per-listing analysis
# --------------------------------------------------------------------------- #


def analyze_listing(
    listing_id: int,
    comments: List[str],
    sid: SentimentIntensityAnalyzer,
    chunker: RegexpParser,
    stopwords_set: Counter,
) -> Optional[ListingResult]:
    """Score every English review for one listing and aggregate features."""
    pos_features: Dict[str, Dict[str, Any]] = {}
    neg_features: Dict[str, Dict[str, Any]] = {}
    pos_count = 0
    neg_count = 0
    total_score = 0.0

    for comment in comments:
        if not isinstance(comment, str) or not comment.strip():
            continue
        try:
            if detect(comment) != "en":
                continue
        except Exception:
            continue

        ss = sid.polarity_scores(comment)
        total_score += ss["compound"]

        if ss["compound"] < 0:
            neg_count += 1
        else:
            pos_count += 1

        cp, cn = extract_noun_features(comment, sid, chunker, stopwords_set)
        merge_features(pos_features, cp)
        merge_features(neg_features, cn)

    total_reviews = pos_count + neg_count
    if total_reviews == 0:
        return None

    return ListingResult(
        listing_id=int(listing_id),
        sentiment_score=total_score / total_reviews,
        review_count=total_reviews,
        positive_count=pos_count,
        negative_count=neg_count,
        positive_features=pos_features,
        negative_features=neg_features,
    )


# --------------------------------------------------------------------------- #
# Output generators
# --------------------------------------------------------------------------- #


def write_ranked_csv(results: List[ListingResult], path: str = RANKED_CSV) -> None:
    rows = [
        {
            "listing_id": r.listing_id,
            "sentiment_score": round(r.sentiment_score, 4),
            "review_count": r.review_count,
            "positive_count": r.positive_count,
            "negative_count": r.negative_count,
        }
        for r in results
    ]
    df = pd.DataFrame(rows).sort_values("sentiment_score", ascending=False)
    df.to_csv(path, index=False)
    log.info("Wrote %s (%d listings)", path, len(df))


def write_dashboard_json(results: List[ListingResult], path: str = DASHBOARD_DATA) -> None:
    """Export a compact JSON suitable for the static dashboard."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    sorted_results = sorted(results, key=lambda r: r.sentiment_score, reverse=True)

    listings_payload = [
        {
            "listing_id": r.listing_id,
            "sentiment_score": round(r.sentiment_score, 4),
            "review_count": r.review_count,
            "positive_count": r.positive_count,
            "negative_count": r.negative_count,
            "top_positive": r.top_features("positive", 5),
            "top_negative": r.top_features("negative", 5),
        }
        for r in sorted_results
    ]

    if listings_payload:
        scores = [item["sentiment_score"] for item in listings_payload]
        summary = {
            "total_listings": len(listings_payload),
            "total_reviews": sum(item["review_count"] for item in listings_payload),
            "avg_sentiment": round(float(np.mean(scores)), 4),
            "median_sentiment": round(float(np.median(scores)), 4),
            "positive_listings": int(sum(1 for s in scores if s >= 0)),
            "negative_listings": int(sum(1 for s in scores if s < 0)),
        }
    else:
        summary = {
            "total_listings": 0,
            "total_reviews": 0,
            "avg_sentiment": 0.0,
            "median_sentiment": 0.0,
            "positive_listings": 0,
            "negative_listings": 0,
        }

    payload = {
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "summary": summary,
        "listings": listings_payload,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    log.info("Wrote dashboard data to %s", path)


def write_features_csv(result: ListingResult, sentiment: str) -> None:
    bucket = (
        result.positive_features if sentiment == "positive" else result.negative_features
    )
    if not bucket:
        return
    rows = [
        {"noun": noun, "count": data["count"], "adjectives": ", ".join(data["adjectives"])}
        for noun, data in sorted(bucket.items(), key=lambda kv: kv[1]["count"], reverse=True)
    ]
    df = pd.DataFrame(rows)
    out = f"{RESULTS_DIR}/{result.listing_id}_nouns_and_adjectives_{sentiment}.csv"
    df.to_csv(out, index=False)


def generate_bar_graph(result: ListingResult, sentiment: str, top_n: int = 20) -> None:
    bucket = (
        result.positive_features if sentiment == "positive" else result.negative_features
    )
    if not bucket:
        return
    items = sorted(bucket.items(), key=lambda kv: kv[1]["count"], reverse=True)[:top_n]
    nouns = [n for n, _ in items]
    counts = [d["count"] for _, d in items]

    fig, ax = plt.subplots(figsize=(12, 6))
    palette = sns.color_palette(
        "crest" if sentiment == "positive" else "rocket_r", n_colors=len(nouns)
    )
    sns.barplot(x=nouns, y=counts, hue=nouns, palette=palette, legend=False, ax=ax)
    ax.set_title(
        f"Top {sentiment.capitalize()} Features for Listing {result.listing_id}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Feature (noun)")
    ax.set_ylabel("Mentions")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(
        f"{RESULTS_DIR}/{result.listing_id}_bar_graph_{sentiment}.png", dpi=120
    )
    plt.close(fig)


def generate_wordcloud(result: ListingResult, sentiment: str) -> None:
    bucket = (
        result.positive_features if sentiment == "positive" else result.negative_features
    )
    if not bucket:
        return

    text = " ".join(noun for noun, data in bucket.items() for _ in range(data["count"]))
    if not text.strip():
        return

    wc = WordCloud(
        width=900,
        height=500,
        background_color="white",
        colormap="viridis" if sentiment == "positive" else "magma",
        random_state=42,
        collocations=False,
    ).generate(text)

    plt.figure(figsize=(10, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/{result.listing_id}_wordcloud_{sentiment}.png", dpi=120)
    plt.close()


def write_aggregate_html_reports(
    results: List[ListingResult], df: pd.DataFrame
) -> None:
    """Generate the lightweight (CDN-based) interactive Plotly reports."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Aggregate positive / negative feature word frequencies across all listings
    pos_counter: Counter = Counter()
    neg_counter: Counter = Counter()
    for r in results:
        for noun, data in r.positive_features.items():
            pos_counter[noun] += data["count"]
        for noun, data in r.negative_features.items():
            neg_counter[noun] += data["count"]

    _write_word_freq_chart(
        pos_counter,
        title="Most Mentioned Positive Features",
        color_scale="Blues",
        out_path=f"{RESULTS_DIR}/positive_wordcloud_interactive.html",
    )
    _write_word_freq_chart(
        neg_counter,
        title="Most Mentioned Negative Features",
        color_scale="Reds",
        out_path=f"{RESULTS_DIR}/negative_wordcloud_interactive.html",
    )

    # Review-length analysis
    if "review_length" in df.columns:
        length_df = (
            df.groupby("review_length", as_index=False)["sentiment_score"]
            .mean()
            .rename(columns={"sentiment_score": "avg_sentiment"})
        )
        category_order = ["Short", "Medium", "Long"]
        length_df["review_length"] = pd.Categorical(
            length_df["review_length"], categories=category_order, ordered=True
        )
        length_df = length_df.sort_values("review_length")
        fig = px.bar(
            length_df,
            x="review_length",
            y="avg_sentiment",
            color="avg_sentiment",
            color_continuous_scale="RdYlGn",
            title="Average Sentiment by Review Length",
            labels={"review_length": "Review length", "avg_sentiment": "Avg sentiment"},
        )
        _save_plotly(fig, f"{RESULTS_DIR}/length_sentiment.html")

    # Emoji analysis
    if _HAS_EMOJI:
        emoji_counts: Counter = Counter()
        for c in df.get("comments", pd.Series([], dtype=str)).fillna(""):
            emoji_counts.update(extract_emojis(str(c)))
        top = emoji_counts.most_common(20)
        if top:
            edf = pd.DataFrame(top, columns=["Emoji", "Count"])
            fig = px.bar(
                edf,
                x="Emoji",
                y="Count",
                title="Top 20 Most Used Emojis in Reviews",
                color="Count",
                color_continuous_scale="Plasma",
            )
            _save_plotly(fig, f"{RESULTS_DIR}/emoji_analysis.html")


def _write_word_freq_chart(
    counter: Counter,
    title: str,
    color_scale: str,
    out_path: str,
    top_n: int = 30,
) -> None:
    if not counter:
        return
    items = counter.most_common(top_n)
    df = pd.DataFrame(items, columns=["Feature", "Count"])
    fig = px.bar(
        df.sort_values("Count"),
        x="Count",
        y="Feature",
        orientation="h",
        color="Count",
        color_continuous_scale=color_scale,
        title=title,
    )
    fig.update_layout(height=700, yaxis_title="", xaxis_title="Mentions")
    _save_plotly(fig, out_path)


def _save_plotly(fig: go.Figure, path: str) -> None:
    """Save a Plotly figure as a lightweight HTML file (Plotly.js loaded from CDN)."""
    fig.update_layout(template="plotly_white", title_x=0.5)
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    log.info("Wrote %s", path)


# --------------------------------------------------------------------------- #
# Helpers (length / emoji / season)
# --------------------------------------------------------------------------- #


def review_length_bucket(text: str) -> str:
    words = len(str(text).split())
    if words < 50:
        return "Short"
    if words < 150:
        return "Medium"
    return "Long"


def extract_emojis(text: str) -> List[str]:
    if not _HAS_EMOJI:
        return []
    return [c for c in text if c in emoji_lib.EMOJI_DATA]


def season_from_date(date_str: Any) -> str:
    try:
        date = datetime.strptime(str(date_str), "%Y-%m-%d")
    except (ValueError, TypeError):
        try:
            date = datetime.strptime(str(date_str), "%m/%d/%Y")
        except (ValueError, TypeError):
            return "Unknown"
    return {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Fall", 10: "Fall", 11: "Fall",
    }.get(date.month, "Unknown")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def run_pipeline(args: argparse.Namespace) -> List[ListingResult]:
    ensure_nltk_resources()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    log.info("Loading data from %s", args.source_file)
    df = load_dataframe(args)
    df = df[df["comments"].notna()].copy()
    log.info("Loaded %d reviews across %d listings",
             len(df), df["listing_id"].nunique())

    sid = SentimentIntensityAnalyzer()
    sid.lexicon.update(VADER_LEXICON_OVERRIDES)
    chunker = RegexpParser(NOUN_PHRASE_PATTERN)
    stopwords_set = Counter(stopwords.words("english"))

    # Pre-compute per-row sentiment + length for the auxiliary charts
    df["sentiment_score"] = df["comments"].apply(
        lambda c: sid.polarity_scores(str(c))["compound"]
    )
    df["review_length"] = df["comments"].apply(review_length_bucket)

    results: List[ListingResult] = []
    grouped = df.groupby("listing_id")["comments"].apply(list)
    total = len(grouped)

    for i, (listing_id, comments) in enumerate(grouped.items(), start=1):
        log.info("[%d/%d] analyzing listing %s (%d reviews)",
                 i, total, listing_id, len(comments))
        result = analyze_listing(listing_id, comments, sid, chunker, stopwords_set)
        if result is None:
            continue
        results.append(result)

        if args.output_type in (3, 5):
            write_features_csv(result, "positive")
            write_features_csv(result, "negative")
        if args.output_type in (2, 5):
            generate_bar_graph(result, "positive")
            generate_bar_graph(result, "negative")
        if args.output_type in (4, 5):
            generate_wordcloud(result, "positive")
            generate_wordcloud(result, "negative")

    return results, df


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    try:
        results, df = run_pipeline(args)
    except FileNotFoundError as exc:
        log.error("Input file not found: %s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001
        log.exception("Pipeline failed: %s", exc)
        return 1

    if not results:
        log.warning("No analyzable English reviews found. Exiting.")
        return 0

    write_ranked_csv(results)
    write_dashboard_json(results)

    if args.output_type in (4, 5):
        write_aggregate_html_reports(results, df)

    log.info("Done. %d listings analyzed.", len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
