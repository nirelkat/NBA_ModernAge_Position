# Positionless NBA Player Archetypes

An unsupervised-learning pipeline that groups the 379 NBA players with at least 500 minutes in the 2025-26 regular
season by *how they play*, finds the league's one-of-a-kind players, and measures what the five official positions
miss. Six notebooks go from raw Basketball-Reference tables to validated player archetypes. The full manual is the
[System Book](SYSTEM_BOOK.md).

[Purpose](#purpose) · [Core pipeline](#core-pipeline) · [Main findings](#main-findings) · [Quick start](#quick-start) ·
[Running on real data](#running-on-real-data) · [Outputs at a glance](#outputs-at-a-glance) ·
[Project architecture](#project-architecture)

## Purpose

The NBA still describes players with five positions, but centres now run offenses and forwards shoot half their shots
from three. The project asks: **if players are grouped only by what they do on the court, which groups emerge, how well
do they match the official positions, and which players fit no group at all?** It deliberately uses only techniques
practised in the course; how each step maps to the homework is in [docs/HOMEWORK_MAPPING.md](docs/HOMEWORK_MAPPING.md).

→ System Book: [1.1 Purpose](SYSTEM_BOOK.md#11-purpose) · [1.7 Guiding principles](SYSTEM_BOOK.md#17-guiding-principles-and-notation)

## Core pipeline

1. **EDA** ([`01_EDA.ipynb`](SYSTEM_BOOK.md#21-notebook-01-exploratory-data-analysis)): 500-minute filter (582 → 379 players), structural missing values, skewness, redundancy.
2. **Features & scaling** ([`02_Features_Scaling.ipynb`](SYSTEM_BOOK.md#22-notebook-02-features-and-scaling)): 13 style features in four dimensions (shot diet, creation,
   rebounding, defense); power transform for clustering, standardisation for anomalies.
3. **PCA** ([`03_PCA.ipynb`](SYSTEM_BOOK.md#23-notebook-03-principal-component-analysis)): three style axes, interior ↔ perimeter, on-ball creator ↔ off-ball finisher,
   disruptor ↔ scorer (69% of the variance).
4. **Clustering** ([`04_Clustering.ipynb`](SYSTEM_BOOK.md#24-notebook-04-clustering)): k-means into **3 families** (On-Ball Creator, Off-Ball Perimeter, Big) and
   **8 archetypes**; silhouette, bootstrap stability, border players; DBSCAN.
5. **Anomalies** ([`05_Anomalies.ipynb`](SYSTEM_BOOK.md#25-notebook-05-anomaly-detection)): statistical unicorns vs. border players, from DBSCAN noise persistence,
   distance to centroid and extreme z-scores.
6. **Validation** ([`06_Validation.ipynb`](SYSTEM_BOOK.md#26-notebook-06-validation)): families and archetypes against listed and played positions.

| Validation tool | Question it answers |
|---|---|
| Adjusted Rand Index + permutation baseline | Are archetypes and positions related beyond chance? |
| R² of a regression on group dummies | Which aspects of style does each grouping explain? |
| Cross-tabulation read as a confusion matrix | If each archetype "predicts" a position, how often is it right? |
| KNN and decision tree, stratified cross-validation | Can playing style predict the position? |
| Silhouette by labelling | Which labelling forms compact groups in style space? |

→ System Book: [1.2 The pipeline at a glance](SYSTEM_BOOK.md#12-the-pipeline-at-a-glance) ·
[2. The six-notebook pipeline](SYSTEM_BOOK.md#2-the-six-notebook-pipeline) ·
[2.6 Notebook 06: Validation](SYSTEM_BOOK.md#26-notebook-06-validation)

## Main findings

| Finding | Evidence |
|---|---|
| Positions describe one dimension, size | Position explains PC1 (R² ≈ 0.6) but hardly PC2–PC3 (R² ≤ 0.16) |
| Archetypes explain twice as much style variance | Mean R² over 13 features: positions 0.27, families 0.39, archetypes 0.54 |
| Related to positions, not a relabelling | ARI 0.14–0.18; 1,000 label shuffles give about 0.000 (p = 0.001) |
| Style predicts position only moderately | Best cross-validated accuracy 0.59 (majority baseline 0.27) |
| Roles form a continuum | Silhouette ≤ 0.21 at every k; DBSCAN sees one connected cloud |
| Unusual ≠ in-between | 17 unicorns (10 of them centres) vs. 76 border players (mostly wings) |
| Archetypes describe style, not quality | Archetype explains about 21% of BPM variance; every archetype has players with negative BPM |

→ System Book: [3.1 Cross-notebook takeaways](SYSTEM_BOOK.md#31-cross-notebook-takeaways) ·
[3.4 Remaining limitations](SYSTEM_BOOK.md#34-remaining-limitations)

## Quick start

Install (Python 3.10 or newer):

```bash
pip install -r requirements.txt
```

The data is in the repository. Open the notebooks in order:

```bash
jupyter notebook notebooks/
```

Or run all six headless (each reads the previous one's outputs):

```bash
for nb in notebooks/0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

Reproduce every number quoted in the System Book (`--only 2.4` limits the output to one notebook's section):

```bash
python scripts/book_evidence.py
```

→ System Book: [1.6 Running and reproducing](SYSTEM_BOOK.md#16-running-and-reproducing)

## Running on real data

Notebook 01 reads exactly one file, `data/nba_2025_26_players.csv`; every later notebook reads only what the previous
ones wrote to `data/processed/`. Nothing is downloaded or generated while the notebooks run. To build a file for
another season:

```bash
python scripts/fetch_data.py --season 2025
```

| Option | Meaning |
|---|---|
| `--season N` | Season ending in year N (default 2026 = 2025-26) |
| `--src PATH` | Use a local copy of the source `Data/` folder instead of cloning it |
| `--out PATH` | Output folder (default `data/`) |

Then point the first code cell of `01_EDA.ipynb` at the new file. The anchor players that name the archetypes
(notebook 04) must exist in that season, and every run **overwrites** the files in `data/processed/`.

→ System Book: [1.3 Data collection](SYSTEM_BOOK.md#13-data-collection) · [1.4 Input data](SYSTEM_BOOK.md#14-input-data) ·
[1.6 Running and reproducing](SYSTEM_BOOK.md#16-running-and-reproducing)

## Outputs at a glance

| Output | What you get |
|---|---|
| The six notebooks | Every figure and table embedded, with Goal / Why it matters / What to look for before each code cell and Findings after each section |
| `data/processed/archetypes.csv` | Each player's family, archetype, silhouette and border flag, plus PCA coordinates |
| `data/processed/anomalies.csv` | Each player's anomaly measures, score, category (unicorn / unique hybrid / border / typical) and signature features |
| `data/processed/validation_summary.csv` | ARI with permutation baseline, R² tables, confusion-matrix scores, CV results, silhouettes |
| `data/processed/features_*.csv`, `pca_scores.csv`, `nba_2025_26_mp500.csv` | Intermediate tables passed between notebooks |

→ System Book: [1.5 Architecture and data flow](SYSTEM_BOOK.md#15-architecture-and-data-flow) ·
[3.2 Reading the archetypes together](SYSTEM_BOOK.md#32-reading-the-archetypes-together)

## Project architecture

```
 sumitrodatta/bball-reference-datasets (GitHub mirror of Basketball-Reference)
        │  scripts/fetch_data.py
        ▼
 data/raw/*_2026.csv ──► data/nba_2025_26_players.csv   582 players × 127 columns
                                   │
              01_EDA ──────────────┴──► processed/nba_2025_26_mp500.csv      379 players
                                   │
              02_Features_Scaling ─┴──► processed/features_raw|power|standard.csv
                                   │
              03_PCA ──────────────┴──► processed/pca_scores.csv
                                   │
              04_Clustering ───────┴──► processed/archetypes.csv           family, archetype, silhouette
                                   │
              05_Anomalies ────────┴──► processed/anomalies.csv            unicorns, border players
                                   │
              06_Validation ───────┴──► processed/validation_summary.csv   conclusions
```

| File | Purpose |
|---|---|
| `README.md` | This overview |
| `SYSTEM_BOOK.md` | Full manual: data and usage, one section per notebook (method, worked example, findings), synthesis and design evolution |
| `requirements.txt` | Python dependencies |
| `scripts/fetch_data.py` | Builds `data/` from the Basketball-Reference mirror |
| `scripts/book_evidence.py` | Re-derives every worked example and evidence table in the System Book |
| `notebooks/01_EDA.ipynb` … `06_Validation.ipynb` | The six pipeline stages |
| `data/README.md` | Source tables and data notes |
| `data/nba_2025_26_players.csv`, `data/raw/` | Merged and per-table source data |
| `data/processed/` | Notebook outputs |
| `docs/HOMEWORK_MAPPING.md` | How each notebook step maps to the course homework |

→ System Book: [1.5 Architecture and data flow](SYSTEM_BOOK.md#15-architecture-and-data-flow) ·
[3.3 How the design evolved](SYSTEM_BOOK.md#33-how-the-design-evolved)
