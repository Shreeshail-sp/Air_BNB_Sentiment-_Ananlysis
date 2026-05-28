<div align="center">

# Airbnb Sentiment Analysis

### Rank Airbnb listings by review sentiment and surface the features guests love &mdash; or hate.

[![Live Demo](https://img.shields.io/badge/-Live%20Demo-7c3aed?style=for-the-badge&logo=githubpages&logoColor=white)](https://shreeshail-sp.github.io/Air_BNB_Sentiment-_Ananlysis/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NLTK](https://img.shields.io/badge/NLP-NLTK%20VADER-26A69A?style=for-the-badge)](https://www.nltk.org/)
[![Plotly](https://img.shields.io/badge/Charts-Plotly%20%2B%20Chart.js-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-22d3ee?style=for-the-badge)](LICENSE)

[Live demo](https://shreeshail-sp.github.io/Air_BNB_Sentiment-_Ananlysis/) &nbsp;&middot;&nbsp;
[Code](Analyze.py) &nbsp;&middot;&nbsp;
[Methodology](#-methodology) &nbsp;&middot;&nbsp;
[Author](https://github.com/Shreeshail-sp)

</div>

---

## What it does

Reviews tell you a lot more than star ratings. A 4-star Airbnb review can hide a complaint about a noisy neighbour, and a 3-star review can have one of the warmest descriptions of a host you'll ever read. **This project mines that signal.**

Given a CSV of Airbnb reviews, the pipeline:

1. Filters out non-English reviews using `langdetect`.
2. Scores every review with **NLTK's VADER** lexicon (purpose-built for short, social-media-style text).
3. Tokenises and POS-tags each review, then uses a regex chunker to extract `<adjective> <noun>` phrases.
4. Re-scores each noun phrase to figure out whether a feature ("location", "host", "wifi", "bed") was mentioned in a positive or negative way.
5. Aggregates per listing &mdash; producing a ranked CSV, per-listing feature breakdowns, static visualisations, and an interactive web dashboard.

The result is something an Airbnb guest, host, or analyst can actually use.

---

## Live demo

The static dashboard is deployed on **GitHub Pages**:

> **https://shreeshail-sp.github.io/Air_BNB_Sentiment-_Ananlysis/**

It shows aggregated KPIs, a top-3 podium, a sortable & searchable ranking table, a sentiment-distribution histogram, top-vs-bottom comparison, and links to four interactive Plotly reports (positive features, negative features, length vs sentiment, emoji analysis).

The dashboard is fully static &mdash; it loads `docs/data/listings.json` and renders everything client-side. No server, no build step.

---

## Sample output

After running on the demo dataset (Chicago reviews from [Inside Airbnb](http://insideairbnb.com)):

```
listing_id,sentiment_score,review_count,positive_count,negative_count
349265,0.9716,32,32,0
12140,0.9710,4,4,0
484898,0.9635,13,13,0
446474,0.9607,8,8,0
...
```

Each listing also gets an extracted feature breakdown:

| feature (noun) | mentions | adjectives                                |
| -------------- | -------- | ----------------------------------------- |
| location       | 47       | great, perfect, amazing, central          |
| host           | 39       | friendly, kind, responsive, welcoming     |
| apartment      | 24       | clean, cozy, spacious, comfortable        |
| bed            | 11       | comfortable, soft, big                    |

---

## Methodology

```
┌────────────────┐   ┌──────────────┐   ┌────────────────┐   ┌─────────────┐
│  Raw reviews   │ → │ Clean &      │ → │ VADER          │ → │ Aggregate   │
│  CSV           │   │ language     │   │ sentiment +    │   │ per listing │
│  (any city)    │   │ detect (en)  │   │ noun-phrase    │   │ + features  │
└────────────────┘   └──────────────┘   │ POS chunking   │   └─────────────┘
                                        └────────────────┘          │
                                                                    ▼
                            ┌────────────┐  ┌────────────┐  ┌────────────────┐
                            │ ranked.csv │  │ Plotly     │  │ docs/data/     │
                            │ (overall)  │  │ HTML       │  │ listings.json  │
                            │            │  │ reports    │  │ (dashboard)    │
                            └────────────┘  └────────────┘  └────────────────┘
```

### Why VADER

VADER is a **rule-based, lexicon-driven** sentiment analyser tuned for short text (tweets, comments, reviews). For this domain it has three big wins:

- It understands punctuation and capitalisation: `"Bad."` &ne; `"BAD!!!"`.
- It handles common social-media constructs (intensifiers, contractions, slang).
- It's deterministic and instant &mdash; no GPU, no API key, no rate limit. Perfect for a pipeline that must run on tens of thousands of reviews.

The lexicon is augmented with a few domain-specific overrides (`cozy`, `homey`, `convenient`, `canceled`) tuned from manual error analysis.

### Why noun-phrase mining and not just sentiment

A review's overall score tells you _whether_ a guest liked the stay. It doesn't tell you _what_ they liked or disliked. By extracting `<adjective><noun>` phrases via POS tagging and re-running VADER on each phrase, we can attribute polarity to specific features &mdash; turning a stream of free-text reviews into structured, comparable insights.

---

## Quick start

### 1. Clone & install

```bash
git clone https://github.com/Shreeshail-sp/Air_BNB_Sentiment-_Ananlysis.git
cd Air_BNB_Sentiment-_Ananlysis
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
# Full run with everything (csvs + bar graphs + wordclouds + interactive reports)
python Analyze.py Data/reviews_chicago.csv 5

# Just the ranked CSV (fastest)
python Analyze.py Data/reviews_chicago.csv 1

# Only specific listings
python Analyze.py Data/reviews_chicago.csv 5 "[349265,37738,46151]"

# Only the first 1000 rows of the input
python Analyze.py Data/reviews_chicago.csv 5 "[0:1000]"
```

Outputs:

- `listings_ranked.csv` &mdash; overall ranked listings (always written)
- `docs/data/listings.json` &mdash; data feed for the static dashboard (always written)
- `Results/*.html` &mdash; lightweight interactive Plotly reports (when output_type is 4 or 5)
- `Results/<id>_*_<sentiment>.{png,csv}` &mdash; per-listing graphs and feature CSVs

### 3. Explore interactively (local)

```bash
python visualize.py
# open http://127.0.0.1:8050
```

This launches a local **Dash** dashboard with KPIs, top-10 listings, sentiment distribution, length-vs-sentiment box plots, and a search box.

For the **public live demo**, see the GitHub Pages link above &mdash; it's the same data, but a fully static site.

---

## Output reference

### `output_type` values

| Value | Output                                                               |
| ----- | -------------------------------------------------------------------- |
| 1     | `listings_ranked.csv` only (fastest)                                 |
| 2     | + per-listing bar graphs (PNG)                                       |
| 3     | + per-listing noun + adjective CSVs                                  |
| 4     | + interactive Plotly reports (positive/negative wordclouds, length, emoji) |
| 5     | All of the above                                                     |

### `range` values (optional 3rd argument)

| Format            | Meaning                                       |
| ----------------- | --------------------------------------------- |
| _(omitted)_       | Use every row in the input                    |
| `[a:b]`           | Rows `a` through `b` (pandas slice semantics) |
| `[id1,id2,id3]`   | Only those specific listing IDs               |

---

## Project structure

```
Air_BNB_Sentiment-_Ananlysis/
├── Analyze.py              # Main analysis pipeline (CLI)
├── visualize.py            # Local interactive Dash dashboard
├── requirements.txt        # Pinned Python deps
├── Data/
│   └── reviews_chicago.csv # Demo dataset (Inside Airbnb)
├── Graphs/                 # Sample output images for the README
├── Results/                # Generated outputs (per-listing PNGs, CSVs, HTML reports)
├── listings_ranked.csv     # Overall ranking output
├── docs/                   # GitHub Pages site (the live demo)
│   ├── index.html
│   ├── data/listings.json
│   ├── reports/            # Mirror of Results/*.html (set up in CI)
│   └── assets/{css,js}
├── .github/workflows/
│   ├── deploy.yml          # Deploys docs/ to GitHub Pages
│   └── lint.yml            # Ruff + py_compile checks
└── README.md
```

---

## Tech stack

| Layer       | Tools                                                |
| ----------- | ---------------------------------------------------- |
| Language    | Python 3.10+                                         |
| Data        | `pandas`, `numpy`                                    |
| NLP         | `nltk` (VADER + POS tagger + chunker), `langdetect`  |
| Static viz  | `matplotlib`, `seaborn`, `wordcloud`                 |
| Interactive | `plotly`, `dash`                                     |
| Web demo    | Vanilla HTML/CSS/JS + `Chart.js` + GitHub Pages      |
| CI/CD       | GitHub Actions (lint workflow + Pages deploy)        |

---

## Deploy your own copy

The dashboard auto-deploys to GitHub Pages on every push to `main` via the workflow in `.github/workflows/deploy.yml`. To enable it:

1. Push the repo to GitHub.
2. **Settings &rarr; Pages &rarr; Source: GitHub Actions**.
3. Done. The next push to `main` will deploy.

If you want to update the data the dashboard shows:

```bash
python Analyze.py Data/reviews_chicago.csv 4
git add docs/data/listings.json Results/*.html
git commit -m "data: refresh dashboard"
git push
```

---

## Roadmap

- [ ] Aspect-based sentiment with a transformer model (e.g. `cardiffnlp/twitter-roberta-base-sentiment`) and compare against VADER.
- [ ] Per-listing detail pages on the dashboard with feature drilldowns.
- [ ] Multi-city support &mdash; parameterise the pipeline by city/region.
- [ ] Time-series view: how does sentiment for a listing change over months/years?
- [ ] Add Streamlit alternative for the local explorer.

---

## Credits & attribution

- **Original concept:** _Airbnb Sentiment Analysis_ by Kashif Khan (CS 410 Final Project, UIUC). The high-level idea of pairing review-level sentiment with noun-phrase mining is from that work and is attributed here.
- **This implementation:** refactor, dashboard, deployment, and CI by **[Shreeshail Shivppa Padadali](https://github.com/Shreeshail-sp)**. The code in this repository has been substantially restructured (typed dataclasses, modular pipeline, JSON dashboard feed, lightweight CDN-based reports, GitHub Pages deploy).
- **Data:** [Inside Airbnb](http://insideairbnb.com/) &mdash; Chicago listings dataset.

If you're using this for an interview or portfolio piece: please don't claim the underlying _idea_ as original. Do feel free to build on the code.

---

## License

[MIT](LICENSE) &mdash; do whatever you want, just keep the notice.

---

<div align="center">
  <sub>Built by <a href="https://github.com/Shreeshail-sp">Shreeshail Padadali</a> &middot;
  <a href="https://shreeshail-sp.github.io/Portfolio/">Portfolio</a> &middot;
  <a href="https://www.linkedin.com/in/shreeshail-padadali/">LinkedIn</a></sub>
</div>
