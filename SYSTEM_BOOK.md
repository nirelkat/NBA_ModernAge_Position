# Positionless NBA Player Archetypes - System Book

The full reference manual for the project: an unsupervised-learning pipeline that groups the players of the 2025-26
NBA regular season by *how they play*, finds the one-of-a-kind players, and measures what the five official positions
miss. It documents how to run the pipeline, how every number it reports is calculated, and why the analysis is built
the way it is.

For a short overview and the commands to get started, see the [README](README.md).

## Table of Contents

- [1. Project overview & architecture](#1-project-overview--architecture)
  - [1.1 Purpose](#11-purpose)
  - [1.2 What it does](#12-what-it-does)
  - [1.3 Quick start](#13-quick-start)
  - [1.4 Running on your own data](#14-running-on-your-own-data)
  - [1.5 Command-line usage](#15-command-line-usage)
  - [1.6 Input format](#16-input-format)
  - [1.7 Parameters](#17-parameters)
  - [1.8 Architecture](#18-architecture)
  - [1.9 Notebook outputs](#19-notebook-outputs)
  - [1.10 Processed files](#110-processed-files)
  - [1.11 How to read the results](#111-how-to-read-the-results)
  - [1.12 Data builder](#112-data-builder)
- [2. Methodology](#2-methodology)
  - [2.1 Notation and guiding principles](#21-notation-and-guiding-principles)
  - [2.2 Minutes filter](#22-minutes-filter)
  - [2.3 Feature construction](#23-feature-construction)
  - [2.4 Variance inflation factor](#24-variance-inflation-factor)
  - [2.5 Scaling](#25-scaling)
  - [2.6 Principal component analysis](#26-principal-component-analysis)
  - [2.7 k-means, silhouette and stability](#27-k-means-silhouette-and-stability)
    - [2.7.1 k-means](#271-k-means)
    - [2.7.2 Silhouette and border players](#272-silhouette-and-border-players)
    - [2.7.3 Bootstrap stability](#273-bootstrap-stability)
  - [2.8 DBSCAN and exact noise persistence](#28-dbscan-and-exact-noise-persistence)
  - [2.9 Anomaly score, unicorns and border players](#29-anomaly-score-unicorns-and-border-players)
- [3. Validating archetypes against positions](#3-validating-archetypes-against-positions)
  - [3.1 Why several tools](#31-why-several-tools)
  - [3.2 Adjusted Rand Index and permutation baseline](#32-adjusted-rand-index-and-permutation-baseline)
    - [3.2.1 The question it answers](#321-the-question-it-answers)
    - [3.2.2 Intuition](#322-intuition)
    - [3.2.3 The statistic](#323-the-statistic)
    - [3.2.4 Worked example: archetypes vs. listed position](#324-worked-example-archetypes-vs-listed-position)
    - [3.2.5 From the statistic to a p-value](#325-from-the-statistic-to-a-p-value)
    - [3.2.6 The decision](#326-the-decision)
    - [3.2.7 What it misses](#327-what-it-misses)
  - [3.3 Variance explained by group membership](#33-variance-explained-by-group-membership)
    - [3.3.1 The question it answers](#331-the-question-it-answers)
    - [3.3.2 The statistic](#332-the-statistic)
    - [3.3.3 Worked example: usage by listed position](#333-worked-example-usage-by-listed-position)
    - [3.3.4 Results](#334-results)
  - [3.4 Cross-tabulation read as a confusion matrix](#34-cross-tabulation-read-as-a-confusion-matrix)
    - [3.4.1 The question it answers](#341-the-question-it-answers)
    - [3.4.2 The procedure](#342-the-procedure)
    - [3.4.3 Worked example](#343-worked-example)
    - [3.4.4 How to read it](#344-how-to-read-it)
  - [3.5 Supervised check: can playing style predict the position?](#35-supervised-check-can-playing-style-predict-the-position)
    - [3.5.1 The question it answers](#351-the-question-it-answers)
    - [3.5.2 The procedure](#352-the-procedure)
    - [3.5.3 The circularity caveat](#353-the-circularity-caveat)
  - [3.6 Silhouette by labelling](#36-silhouette-by-labelling)
  - [3.7 Reading the results together](#37-reading-the-results-together)
- [4. Methodological evolution](#4-methodological-evolution)
  - [4.1 The starting point](#41-the-starting-point)
  - [4.2 How to judge a design choice](#42-how-to-judge-a-design-choice)
  - [4.3 The experiments](#43-the-experiments)
  - [4.4 Results](#44-results)
    - [4.4.1 Scaling](#441-scaling)
    - [4.4.2 Choosing k](#442-choosing-k)
    - [4.4.3 Anomaly space](#443-anomaly-space)
    - [4.4.4 Variance explained](#444-variance-explained)
    - [4.4.5 Validation design](#445-validation-design)
  - [4.5 Why the alternatives fall short](#45-why-the-alternatives-fall-short)
  - [4.6 Why the final design closes the gap](#46-why-the-final-design-closes-the-gap)
  - [4.7 Refinements requested along the way](#47-refinements-requested-along-the-way)
  - [4.8 The decision](#48-the-decision)
  - [4.9 Remaining limitations](#49-remaining-limitations)

---

## 1. Project overview & architecture

### 1.1 Purpose

The NBA still describes players with five positions (PG, SG, SF, PF, C), but the modern game no longer works that
way: centres run the offense, forwards take half their shots from three, and "point guard" describes a skill set
more than a spot on the floor. The project brief puts the goal of the final stage this way:

> "formally validate the data-driven groups against the official positions and conclude what archetypes add to the
> five-position system."

| Goal | How the pipeline addresses it |
|---|---|
| Describe players by *what they do*, not by their label | 13 rate-based style features; the position is never a model input ([2.3](#23-feature-construction)) |
| Find the main dimensions of playing style | PCA with parallel analysis: three axes ([2.6](#26-principal-component-analysis)) |
| Group players into roles | k-means: 3 families and 8 archetypes ([2.7](#27-k-means-silhouette-and-stability)) |
| Find the players who fit no role | DBSCAN noise persistence, distance to centroid, z-scores ([2.8](#28-dbscan-and-exact-noise-persistence), [2.9](#29-anomaly-score-unicorns-and-border-players)) |
| Measure what positions capture and miss | Six validation tools ([chapter 3](#3-validating-archetypes-against-positions)) |
| Use only techniques practised in the course | Course-technique constraint; mapping in [docs/HOMEWORK_MAPPING.md](docs/HOMEWORK_MAPPING.md) |

### 1.2 What it does

| Stage | Notebook | Result |
|---|---|---|
| 1 | `01_EDA.ipynb` | Filters to 379 players with ≥ 500 minutes; shows missing values are structural; makes the preprocessing decisions |
| 2 | `02_Features_Scaling.ipynb` | Builds 13 non-redundant style features; chooses the power transform for clustering and standardisation for anomalies |
| 3 | `03_PCA.ipynb` | Finds three style axes: interior ↔ perimeter, on-ball creator ↔ off-ball finisher, disruptor ↔ scorer |
| 4 | `04_Clustering.ipynb` | k-means families (k = 3) and archetypes (k = 8), silhouette, bootstrap stability, border players, DBSCAN |
| 5 | `05_Anomalies.ipynb` | Statistical unicorns vs. border players |
| 6 | `06_Validation.ipynb` | Validates families and archetypes against listed and played positions; final conclusions |

The main findings:

| Finding | Evidence |
|---|---|
| Positions describe one dimension, size | Position explains PC1 (R² ≈ 0.6) but hardly PC2–PC3 (R² ≤ 0.16) |
| Archetypes explain twice as much style variance as positions | Mean R² over 13 features: positions 0.27, families 0.39, archetypes 0.54 |
| Archetypes are related to positions but are not a relabelling | ARI 0.14–0.18; chance gives about 0.000 (permutation p = 0.001) |
| Roles form a continuum | Silhouette ≤ 0.21 at every k; DBSCAN sees one connected cloud |
| Unusual ≠ in-between | Unicorns (mostly centres) and border players (mostly wings) are different players |
| Archetypes describe style, not quality | Archetype explains about 21% of BPM variance; every archetype has players with negative BPM |

### 1.3 Quick start

Install the dependencies (Python 3.10 or newer):

```bash
pip install -r requirements.txt
```

The data is already in the repository, so you can open the notebooks in order:

```bash
jupyter notebook notebooks/
```

Or run the whole pipeline headless, in order (each notebook reads the previous one's outputs):

```bash
for nb in notebooks/0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

Reproduce every number quoted in this book:

```bash
python scripts/book_evidence.py
```

### 1.4 Running on your own data

**1. What data the pipeline uses.** Notebook 01 reads exactly one file, `data/nba_2025_26_players.csv`. Nothing is
downloaded, generated or picked automatically while the notebooks run. Every later notebook reads only the files the
previous notebooks wrote to `data/processed/`.

**2. Building the file for another season.** The data builder writes the season you ask for:

```bash
python scripts/fetch_data.py --season 2025
```

This writes `data/nba_2024_25_players.csv` (season = the year the season *ends*) and `data/raw/*_2025.csv`. To analyse
it, change the file name in the first code cell of §1 in `01_EDA.ipynb`. Two things are tied to 2025-26 and must be
checked for another season:

| Tied to the season | Where | What to do |
|---|---|---|
| Anchor players that name the 8 archetypes and 3 families | `04_Clustering.ipynb` §4a and §9 | Each anchor must be in the data and fall in a different cluster (an `assert` stops the notebook if not) |
| Numbers quoted in the Findings cells | every notebook | They describe 2025-26 and must be re-read against the new outputs |

**3. What gets written.** Every run **overwrites** the files below; nothing is appended.

| File | Written by | When |
|---|---|---|
| `data/processed/nba_2025_26_mp500.csv` | 01 | last cell of §7 |
| `data/processed/features_raw.csv`, `features_power.csv`, `features_standard.csv` | 02 | §6 |
| `data/processed/pca_scores.csv` | 03 | §6 |
| `data/processed/archetypes.csv` | 04 | §9 |
| `data/processed/anomalies.csv` | 05 | §7 |
| `data/processed/validation_summary.csv` | 06 | §9 |
| the notebook itself | each notebook | when run with `--inplace` or saved from Jupyter (figures and tables are embedded) |

**4. What to look at first.** The k-means model-selection plot (04 §2), the archetype fingerprints (04 §4a), the
unusualness map (05 §5c) and the conclusions table (06 §10).

### 1.5 Command-line usage

The notebooks take no arguments; their settings are constants in the first code cell ([1.7](#17-parameters)). The
two scripts do:

| Command | Option | Meaning |
|---|---|---|
| `python scripts/fetch_data.py` | `--season N` | Season ending in year N (default 2026 = 2025-26) |
| | `--src PATH` | Use an existing local copy of the source `Data/` folder instead of cloning it |
| | `--out PATH` | Output folder (default `data/`) |
| `python scripts/book_evidence.py` | `--only ID` | Print only the sections whose id starts with ID, e.g. `--only 4` or `--only 2.7` |

### 1.6 Input format

`data/nba_2025_26_players.csv` has one row per player (582 rows × 127 columns): traded players keep only their
season-total row. The columns the pipeline actually uses:

| Use | Columns |
|---|---|
| Identity and validation targets | `player_id`, `player`, `team`, `pos`; `pg_percent` … `c_percent` (minutes share at each slot, turned into `pos_played`) |
| Filter | `mp` (total minutes) |
| The 13 style features | `x3p_ar`, `percent_corner_3s_of_3pa`, `percent_fga_from_x0_3_range`, `percent_fga_from_x10_16_range`, `percent_fga_from_x16_3p_range`, `f_tr`, `usg_percent`, `ast_percent`, `tov_percent`, `percent_assisted_x2p_fg`, `orb_percent`, `drb_percent`, `blk_percent`, `stl_percent` |
| Value stats (description only, never clustered) | `ts_percent`, `bpm`, `ws_48`, `vorp`, `mp` |
| Held-out style descriptors (validation only) | `avg_dist_fga`, `percent_dunks_of_fga`, `trb_percent`, `pts_per_100_poss`, `percent_assisted_x3p_fg`, `pf_per_100_poss`, `percent_fga_from_x3_10_range` |

Missing values occur only in shooting percentages, where the player had zero attempts (0 ÷ 0). They are never
imputed: those columns are not features, and the one share used (`percent_corner_3s_of_3pa`) becomes 0 when a player
took no threes. The source tables are described in [data/README.md](data/README.md).

### 1.7 Parameters

| Constant | Value | Notebook | Role |
|---|---|---|---|
| `MIN_MP` | 500 | 01 | Minutes filter |
| scaler | Yeo-Johnson `PowerTransformer` | 02 | Clustering space; `StandardScaler` for anomalies |
| parallel-analysis shuffles | 200, seed 0 | 03 | Number of PCA components to keep |
| `n_init` | 50 | 04 | k-means restarts per fit (the best is kept) |
| `SEED` | 0 | 04, 06 | k-means and permutation seeds |
| `K` | 8 (archetypes); 3 (families) | 04 | Number of clusters |
| bootstrap refits | 30 per k (ARI), 100 (Jaccard) | 04 | Stability |
| border threshold | silhouette < 0.05 | 04, 05 | Border player |
| DBSCAN `min_samples` | 6 | 04, 05 | Density requirement |
| DBSCAN ε | 2.25 (structure), 2.75 (outliers) | 04 | Two illustrative settings |
| `TOP_SHARE` | 0.05 | 05 | Share of players flagged as anomalies |
| `N_PERM` | 1,000 | 06 | Label shuffles for the ARI baseline |
| `CV_SEED` | 42 | 06 | Cross-validation folds and decision trees |
| KNN `K` grid / tree depth grid | 1–30 / 1–15 | 06 | Model sweeps |

### 1.8 Architecture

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
| `README.md` | Overview and quick start |
| `SYSTEM_BOOK.md` | This manual |
| `requirements.txt` | Python dependencies |
| `scripts/fetch_data.py` | Builds `data/` from the Basketball-Reference mirror ([1.12](#112-data-builder)) |
| `scripts/book_evidence.py` | Re-derives every worked example and evidence table in this book |
| `notebooks/01_EDA.ipynb` … `06_Validation.ipynb` | The six pipeline stages ([1.2](#12-what-it-does)) |
| `data/README.md` | Source tables and data notes |
| `data/nba_2025_26_players.csv`, `data/raw/` | Merged and per-table source data |
| `data/processed/` | Notebook outputs ([1.10](#110-processed-files)) |
| `docs/HOMEWORK_MAPPING.md` | How each notebook step maps to the course homework |

### 1.9 Notebook outputs

Each notebook is standalone: before every code cell a markdown cell states the **Goal**, **Why it matters** and
**What to look for**; after every section a **Findings** cell interprets the executed output. The notebooks are
committed with all outputs and figures embedded.

| Notebook | Key figures and tables |
|---|---|
| 01 | Minutes "funnel", missing-value report, skewness table, correlation heatmap, style stats by position, listed vs. played position |
| 02 | VIF table, three-scaler comparison, distance and neighbour agreement, nearest neighbours of well-known players |
| 03 | Scree plot with parallel analysis, loadings heatmap, player map by position, biplot, robustness table |
| 04 | Inertia / silhouette / stability by k, archetype fingerprints, archetypes on the PCA map, silhouette plot, Jaccard stability, border players, DBSCAN sweep |
| 05 | Noise-survival curve, distance to centroid, extreme z-scores, unusualness map, unicorn fingerprints |
| 06 | ARI vs. the permutation baseline, confusion matrices, R² by feature, CV curves, PCA maps side by side, BPM by archetype, conclusions table |

### 1.10 Processed files

Each file holds only what a later notebook reads, or the final results. All are one row per player in the same
order, keyed by `player_id`.

| File | Written by | Read by | Contents |
|---|---|---|---|
| `nba_2025_26_mp500.csv` | 01 | 02, 06 | The 379 players with ≥ 500 minutes, all original columns + `pos_played` |
| `features_raw.csv` | 02 | 04, 05, 06 | Identifiers, `pos`, `pos_played` + the 13 style features in real units |
| `features_power.csv` | 02 | 03, 04, 05, 06 | Same, Yeo-Johnson power-transformed (clustering space) |
| `features_standard.csv` | 02 | 03, 04, 05 | Same, standardised (anomaly space, robustness checks) |
| `pca_scores.csv` | 03 | 04 | Identifiers + PC1–PC5 scores |
| `archetypes.csv` | 04 | 05, 06 | Identifiers, PC1–PC3, `family`, `archetype`, `silhouette`, `border_player` |
| `anomalies.csv` | 05 | 06 | `player_id`, `player`, `eps_exit`, `controlling_neighbour`, `dist_to_centroid`, `max_abs_z`, `max_z_feature`, `n_features_abs_z_ge_3`, `anomaly_score`, `category`, `unicorn_type`, `signature` |
| `validation_summary.csv` | 06 | — | ARI with permutation baseline, R² tables, confusion-matrix scores, CV results, silhouettes |

### 1.11 How to read the results

| Question | Where to look |
|---|---|
| Which role does a player have, and how clearly? | `archetypes.csv`: `archetype`, `family`, `silhouette` (near 0 = between two roles) |
| Is a player one of a kind? | `anomalies.csv`: `category`, `anomaly_score`, `signature` (the three most extreme features) |
| What does each archetype look like? | 04 §4b (medians in real units) and 06 §7 (with TS%, BPM, WS/48) |
| How do archetypes relate to positions? | 06 §3 (cross-tabulations) and the conclusions table in 06 §10 |

### 1.12 Data builder

`scripts/fetch_data.py` clones the public mirror `sumitrodatta/bball-reference-datasets` (shallow) into a temporary
folder, or reads a local copy given with `--src`. For six tables (per game, per 100 possessions, advanced, totals,
shooting, play-by-play) it keeps the requested season's NBA rows, writes them to `data/raw/`, keeps one row per player
(the season-total row for traded players), and merges the tables on `player_id`.

- The script needs network access to GitHub unless `--src` is given.
- The mirror is updated over time; the committed data is a snapshot (see [data/README.md](data/README.md)), so a new
  download can differ slightly for a season that was still being corrected.
- Re-running it overwrites the files for that season. It does not touch `data/processed/`.

---

## 2. Methodology

### 2.1 Notation and guiding principles

| Symbol | Meaning |
|---|---|
| n | number of players (379) |
| p | number of style features (13) |
| xᵢⱼ | value of feature j for player i |
| x̄ⱼ, sⱼ | mean and standard deviation of feature j |
| d(i, q) | Euclidean distance between players i and q in a feature space |
| c(i) | the cluster (archetype) of player i; μ_c its centroid |

Three principles run through every stage:

| Principle | What it means in practice |
|---|---|
| Style, not quality or volume | Only rates and shares; no per-game totals, shooting percentages or impact metrics in the features |
| The position is a validation target, never an input | `pos` and `pos_played` are carried as metadata and used only in notebook 06 |
| Only course techniques | EDA, scaling, PCA, k-means, DBSCAN, silhouette, z-scores, R², confusion-matrix metrics, KNN, decision trees, cross-validation; a few supporting checks are listed in [4.8](#48-the-decision) |

### 2.2 Minutes filter

Rate stats computed over a few minutes are dominated by chance, so players with fewer than 500 minutes are removed.

| Step | Formula | Meaning |
|---|---|---|
| 1 | keep player i if mpᵢ ≥ 500 | about 10 minutes per game over 50 games |

```math
\text{keep}_i = \big[\, \mathrm{mp}_i \ge 500 \,\big]
```

**Example.** 582 players → **379 kept**. The most extreme block rates below the cut belong to tiny samples:

| Player | Games | Minutes | BLK% |
|---|---|---|---|
| Grant Nelson | 4 | 35 | 13.3 |
| Rocco Zikarsky | 5 | 36 | 12.0 |
| Vladislav Goldin | 9 | 24 | 11.1 |

- Every position keeps 68–101 players, so position comparisons stay meaningful.

### 2.3 Feature construction

Thirteen features describe a role in four dimensions, each concept once.

| Dimension | Features |
|---|---|
| Shot diet | `x3p_ar` (3PA rate), `corner3_rate`, `mid_share`, `rim_share`, `f_tr` (free-throw rate) |
| Creation | `usg_percent`, `ast_percent`, `tov_percent`, `percent_assisted_x2p_fg` |
| Rebounding | `orb_percent`, `drb_percent` |
| Defense | `blk_percent`, `stl_percent` |

Three are built rather than read:

| Step | Formula | Meaning |
|---|---|---|
| 1 | rim_share = share of FGA from 0–3 ft | renamed for readability |
| 2 | mid_share = share from 10–16 ft + share from 16 ft to the arc | one mid-range signal; also breaks the zones' sum-to-1 constraint |
| 3 | corner3_rate = x3p_ar · corner share of 3PA | corner threes as a share of *all* shots: 0 for non-shooters, small for low-volume shooters |

```math
\mathrm{mid\_share}_i = z^{10\text{-}16}_i + z^{16\text{-}3P}_i
```

```math
\mathrm{corner3\_rate}_i = \mathrm{x3p\_ar}_i \cdot \mathrm{corner\_share}_i
```

**Example (Josh Green).** 3PA rate 0.762 × corner share of threes 0.594 = **corner3_rate 0.453**, the highest in the
league. Mid-range share 0.017 + 0.000 = 0.017; rim share 0.138.

- The 3–10 ft zone is left out: with the other three shares known it adds no information.
- No feature is undefined for any player, so no imputation is needed anywhere.

### 2.4 Variance inflation factor

VIF detects a feature that is a combination of several others, which pairwise correlation can miss.

| Step | Formula | Meaning |
|---|---|---|
| 1 | regress feature j on the other p − 1 features → R²ⱼ | how well the others reproduce it |
| 2 | VIFⱼ = 1 / (1 − R²ⱼ) | 1 = independent; > 10 = serious redundancy; ∞ = exact combination |

```math
\mathrm{VIF}_j = \frac{1}{1 - R_j^2}
```

**Example.** With all five shot zones the shares sum to 1 and the **maximum VIF is 88,082** (perfect collinearity).
For the 13 selected features the maximum is **8.8** (rim share, R² = 0.887 on the other 12).

- Computed as the diagonal of the inverse correlation matrix.

### 2.5 Scaling

Euclidean distances need features on a common scale. Two scalers are used, each for a different job.

| Step | Formula | Meaning |
|---|---|---|
| 1 (standard) | zᵢⱼ = (xᵢⱼ − x̄ⱼ) / sⱼ | number of standard deviations from the league mean; shape unchanged |
| 2 (power) | yᵢⱼ = ψ(xᵢⱼ; λⱼ), then standardise | Yeo-Johnson transform; λⱼ fitted so the feature is as close to normal as possible |

```math
z_{ij} = \frac{x_{ij} - \bar{x}_j}{s_j}
```

```math
\psi(x;\lambda) = \frac{(x+1)^{\lambda} - 1}{\lambda} \quad (x \ge 0,\ \lambda \ne 0)
```

**Example (Dwight Powell, free-throw rate).** Raw 1.109 against a league mean of 0.256 and standard deviation 0.126:
**z = +6.75**, the most extreme value in the league. The fitted λ for free-throw rate is −2.225, which compresses the
long right tail: after the power transform Powell sits at **+3.44** and the feature's skew falls from 1.35 to 0.01.

| Space | Used for | Why |
|---|---|---|
| Power-transformed | PCA, k-means, DBSCAN, classifiers | No small group of extreme players dominates the distances |
| Standardised | Anomaly detection | Keeps genuine extremes extreme; values are z-scores |

- The choice is justified with evidence in [4.4.1](#441-scaling).

### 2.6 Principal component analysis

PCA finds the few directions along which players differ most.

| Step | Formula | Meaning |
|---|---|---|
| 1 | eigen-decompose the correlation matrix of the 13 power-transformed features | eigenvalue = variance along a direction; they sum to 13 |
| 2 | keep component k if its eigenvalue beats the 95th percentile of eigenvalues from 200 column-shuffled copies of the data | parallel analysis: real structure must beat random data |
| 3 | scoreᵢₖ = Σⱼ xᵢⱼ · loadingⱼₖ | the player's position on axis k |

```math
\Sigma\, v_k = \lambda_k\, v_k
```

```math
\text{keep } k \iff \lambda_k > Q_{0.95}\big(\lambda_k^{\text{shuffled}}\big)
```

```math
\mathrm{PC}_{ik} = \sum_{j=1}^{p} x_{ij}\, v_{jk}
```

**Example.**

| Component | Eigenvalue | Random 95th pct | Explained % |
|---|---|---|---|
| PC1 | 4.22 | 1.41 | 32.4 |
| PC2 | 3.38 | 1.29 | 25.9 |
| PC3 | 1.40 | 1.23 | 10.7 |
| PC4 | 0.83 | 1.16 | 6.4 |
| PC5 | 0.82 | 1.11 | 6.3 |

Three components are kept (69% of the variance). Nikola Jokić scores PC1 = +1.65 (interior side), PC2 = +3.49 (far
on the on-ball creator side) and PC3 = +0.18.

| Axis | Positive end (largest loadings) | Negative end |
|---|---|---|
| PC1 Interior ↔ Perimeter | rim share, ORB%, BLK%, DRB% | 3PA rate, mid-range share |
| PC2 On-ball creator ↔ Off-ball finisher | AST%, usage, mid-range share | corner-3 rate, % of 2s assisted |
| PC3 Disruptor ↔ Self-sufficient scorer | steal rate, TOV% | usage, mid-range share |

- The sign of each axis is fixed by an anchor feature (rim share, usage, steal rate), so reruns give the same
  orientation.
- PC4 and PC5 have nearly equal eigenvalues, so their directions are not stable and they are not interpreted.

### 2.7 k-means, silhouette and stability

#### 2.7.1 k-means

k-means splits the players into k groups around centres.

| Step | Formula | Meaning |
|---|---|---|
| 1 | assign each player to the nearest centroid | c(i) = argmin over c of d(i, μ_c) |
| 2 | move each centroid to the mean of its players | μ_c = mean of {xᵢ : c(i) = c} |
| 3 | repeat until nothing changes; keep the best of 50 random starts | lowest inertia |
| 4 | inertia = Σᵢ ‖xᵢ − μ_c(i)‖² | total squared distance to the own centre |

```math
c(i) = \underset{c}{\arg\min}\ \lVert x_i - \mu_c \rVert
```

```math
\mu_c = \frac{1}{|C_c|} \sum_{i \in C_c} x_i
```

```math
\mathrm{inertia} = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2
```

**Example.** On the 13 power-transformed features, inertia is 3,112.4 at k = 3 and 2,268.2 at k = 8 (full table in
[4.4.2](#442-choosing-k)).

- Cluster numbers are arbitrary; names are attached through anchor players (e.g. Rudy Gobert → Rim-Running Big), so
  they survive library changes.

#### 2.7.2 Silhouette and border players

The silhouette says how clearly a player belongs to their own cluster.

| Step | Formula | Meaning |
|---|---|---|
| 1 | aᵢ = mean distance from i to the other members of c(i) | cohesion |
| 2 | bᵢ = smallest mean distance from i to the members of another cluster | the nearest other cluster ("second archetype") |
| 3 | sᵢ = (bᵢ − aᵢ) / max(aᵢ, bᵢ) | 1 = clear member, 0 = on a border, < 0 = closer to another cluster |
| 4 | border player if sᵢ < 0.05 | |

```math
a_i = \underset{q \in C_{c(i)},\, q \ne i}{\mathrm{mean}}\ d(i,q)
```

```math
b_i = \underset{c \ne c(i)}{\min}\ \underset{q \in C_c}{\mathrm{mean}}\ d(i,q)
```

```math
s_i = \frac{b_i - a_i}{\max(a_i, b_i)}
```

**Example (Jalen Brunson, Shot-Making Guard).** a = 3.910, nearest other archetype Primary Creator with b = 3.944, so
**s = 0.009**: Brunson is almost exactly between the two roles. In total **78 of 379 players** are border players.

#### 2.7.3 Bootstrap stability

Would a slightly different season give the same groups?

| Step | Formula | Meaning |
|---|---|---|
| 1 (whole partition) | resample the players with replacement, refit k-means, predict labels for all players, compare with ARI ([3.2](#32-adjusted-rand-index-and-permutation-baseline)); average over 30 resamples | stability of the solution for a given k |
| 2 (per archetype) | for each archetype, the best Jaccard overlap (shared ÷ combined members) with a cluster of the refit; average over 100 resamples | > 0.85 highly stable, 0.6–0.85 valid, 0.5–0.6 indicative, < 0.5 unstable |

```math
J(A,B) = \frac{|A \cap B|}{|A \cup B|}
```

**Example.** k = 3 has stability 0.837 (the highest); k = 8 has 0.532. Per archetype, Rim-Running Big is the only
highly stable one (Jaccard ≈ 0.86) and Secondary Scoring Wing is unstable (≈ 0.46).

### 2.8 DBSCAN and exact noise persistence

DBSCAN calls a player **core** if at least `min_samples` players (including itself) lie within ε, **border** if it is
within ε of a core player, and **noise** otherwise. Instead of choosing one ε, notebook 05 computes for every player
the **smallest ε at which it stops being noise** (ε-exit).

| Step | Formula | Meaning |
|---|---|---|
| 1 | k-dist(i) = distance from i to its 6th closest player (counting itself) | i becomes core at ε = k-dist(i) |
| 2 | for every other player q: max(d(i, q), k-dist(q)) | i becomes a border point of q once q is core *and* i is within ε of q |
| 3 | ε-exit(i) = min(k-dist(i), min over q of step 2) | the first moment either happens |

```math
\varepsilon_{\mathrm{exit}}(i) = \min\Big( \mathrm{kdist}(i),\ \underset{q \ne i}{\min}\ \max\big(d(i,q),\ \mathrm{kdist}(q)\big) \Big)
```

**Example (Dwight Powell, standardised space).** Powell's own k-dist is 5.884. The best link is Rudy Gobert: distance
5.271, and Gobert is core from ε = 2.467, so **ε-exit = 5.271**, the largest in the league. Running scikit-learn's
DBSCAN confirms it: at ε = 5.261 Powell is noise, at ε = 5.281 Powell is in a cluster.

- The formula matches scikit-learn at every ε tested (notebook 05 §2).
- The player q that achieves the minimum is the **controlling neighbour**: the closest comparable player.

### 2.9 Anomaly score, unicorns and border players

Three measures of "unusual", all in the standardised space, are combined by rank.

| Step | Formula | Meaning |
|---|---|---|
| 1 | ε-exitᵢ | isolation from other players ([2.8](#28-dbscan-and-exact-noise-persistence)) |
| 2 | dᵢ = ‖zᵢ − μ_c(i)‖ | distance to the own archetype centre |
| 3 | mᵢ = maxⱼ \|zᵢⱼ\| | the most extreme single feature |
| 4 | scoreᵢ = mean of the percentile ranks of steps 1–3 | 0 = least unusual, 1 = most unusual |
| 5 | top 5% of score → unusual; silhouette < 0.05 → between archetypes | four categories |

```math
d_i = \lVert z_i - \mu_{c(i)} \rVert
```

```math
m_i = \underset{j}{\max}\ |z_{ij}|
```

```math
\mathrm{score}_i = \tfrac{1}{3}\big(\mathrm{rank}(\varepsilon_{\mathrm{exit},i}) + \mathrm{rank}(d_i) + \mathrm{rank}(m_i)\big)
```

| | Silhouette ≥ 0.05 | Silhouette < 0.05 |
|---|---|---|
| **Score in top 5%** | Statistical unicorn (17) | Unique hybrid (2) |
| **Below top 5%** | Typical (284) | Border player (76) |

**Example (Dwight Powell).** ε-exit 5.271, distance to centroid 6.182, max |z| 6.75 (free-throw rate): rank 1.000 on
all three, so **score = 1.000**, the most unusual player in the league (cut-off for the top 5%: 0.929).

- The three measures agree with one another (Spearman 0.66–0.79) but not with the silhouette (|ρ| ≤ 0.24): being
  unusual and being in-between are different things (notebook 05 §5a).

---

## 3. Validating archetypes against positions

### 3.1 Why several tools

No single number answers "what do archetypes add to positions?". Each tool answers one part:

| Tool | Question | Main result |
|---|---|---|
| ARI + permutation baseline | Are the two partitions related beyond chance? | 0.14–0.18, far above chance (p = 0.001) |
| R² on group dummies | Which aspects of style does each grouping capture? | Mean R²: positions 0.27, families 0.39, archetypes 0.54 |
| Confusion matrix (majority mapping) | If each archetype "predicts" a position, how often is it right? | Accuracy 0.50, macro F1 0.45 |
| KNN / decision tree with CV | Can playing style predict the position? | Best accuracy 0.59 (baseline 0.27) |
| Silhouette by labelling | Does a labelling form compact groups in style space? | Positions 0.023, archetypes 0.134, families 0.205 |
| Group medians, value stats | What does each archetype mean? Style or quality? | Archetype explains about 21% of BPM variance |

All results are in `validation_summary.csv`; the exact cells are in notebook 06.

### 3.2 Adjusted Rand Index and permutation baseline

#### 3.2.1 The question it answers

Do archetypes and positions put the same players together? ARI compares two partitions of the same players without
caring about the group names.

#### 3.2.2 Intuition

Look at every pair of players. A pair "agrees" if both partitions put the two players together. Count the agreeing
pairs, subtract the number you would expect if the labels were assigned at random with the same group sizes, and
divide by the largest possible improvement over that.

#### 3.2.3 The statistic

| Step | Formula | Meaning |
|---|---|---|
| 1 | nᵢⱼ = players in archetype i and position j | the cross-tabulation |
| 2 | S = Σᵢⱼ C(nᵢⱼ, 2) | pairs together in both |
| 3 | A = Σᵢ C(aᵢ, 2), B = Σⱼ C(bⱼ, 2) | pairs together in the same archetype / same position |
| 4 | E = A · B / C(n, 2) | pairs together in both, expected by chance |
| 5 | ARI = (S − E) / ((A + B)/2 − E) | 0 = chance, 1 = identical |

```math
S = \sum_{i,j} \binom{n_{ij}}{2}
```

```math
E = \frac{A \cdot B}{\binom{n}{2}}
```

```math
\mathrm{ARI} = \frac{S - E}{\tfrac{1}{2}(A + B) - E}
```

#### 3.2.4 Worked example: archetypes vs. listed position

| Quantity | Value |
|---|---|
| All pairs of players, C(379, 2) | 71,631 |
| Together in the same archetype (A) | 9,239 |
| Together at the same position (B) | 14,585 |
| Together in both (S) | 3,319 |
| Expected by chance (E) | 1,881.2 |
| Maximum, (A + B)/2 | 11,912.0 |

ARI = (3,319 − 1,881.2) / (11,912.0 − 1,881.2) = **0.1433**, identical to scikit-learn.

#### 3.2.5 From the statistic to a p-value

ARI is already corrected for chance on average, but how far from 0 can chance alone get? Shuffle the archetype labels
across players 1,000 times (group sizes stay fixed), recompute the ARI each time, and compare:

```math
p = \frac{\#\{\text{shuffles with ARI} \ge \text{observed}\} + 1}{1000 + 1}
```

| Comparison | Observed ARI | Null mean | Null sd | Null max | z | p |
|---|---|---|---|---|---|---|
| 8 archetypes vs. listed position | 0.143 | −0.0001 | 0.0035 | 0.016 | 41.5 | 0.001 |
| 8 archetypes vs. played position | 0.158 | 0.0000 | 0.0036 | 0.018 | 43.9 | 0.001 |
| 3 families vs. listed position | 0.170 | 0.0002 | 0.0038 | 0.022 | 44.4 | 0.001 |
| 3 families vs. played position | 0.177 | 0.0000 | 0.0034 | 0.018 | 52.0 | 0.001 |

p = 0.001 is the smallest value 1,000 shuffles can give: no shuffle came close.

#### 3.2.6 The decision

ARI is low but far above chance: archetypes are **related to** positions, but they are **not a relabelling** of them.
For scale, the two versions of "position" (listed and played) agree at ARI 0.54.

#### 3.2.7 What it misses

- ARI rewards partitions of the *same granularity*. Families and archetypes nest roughly inside each other yet agree
  only at 0.26, because a 3-group and an 8-group labelling cannot score highly against each other.
- It says nothing about *which* players or features drive the disagreement; that is the job of
  [3.3](#33-variance-explained-by-group-membership) and [3.4](#34-cross-tabulation-read-as-a-confusion-matrix).

### 3.3 Variance explained by group membership

#### 3.3.1 The question it answers

For each style feature, what share of the differences between players does a grouping explain?

#### 3.3.2 The statistic

Fit a linear regression of the feature on one-hot dummies of the grouping (one group dropped, plus an intercept).
With only dummies as inputs, the prediction for every player is their group's mean, so R² is the between-group part of
the variance divided by the total.

| Step | Formula | Meaning |
|---|---|---|
| 1 | ŷᵢ = mean of the feature in player i's group | what the regression predicts |
| 2 | R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)² | share of variance explained |
| 3 | equivalently Σ_g n_g (ȳ_g − ȳ)² / Σ(yᵢ − ȳ)² | between-group sum of squares ÷ total |

```math
\hat{y}_i = \bar{y}_{g(i)}
```

```math
R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2} = \frac{\sum_g n_g (\bar{y}_g - \bar{y})^2}{\sum_i (y_i - \bar{y})^2}
```

#### 3.3.3 Worked example: usage by listed position

| | PG | SG | SF | PF | C |
|---|---|---|---|---|---|
| Players | 68 | 101 | 68 | 74 | 68 |
| Mean USG% | 21.88 | 18.66 | 20.04 | 18.70 | 18.31 |

League mean 19.43; between-group sum of squares 617.3; total 11,626.1; **R² = 0.053**. Position tells you almost
nothing about how much of the offense runs through a player. The 8 archetypes explain the same feature with
**R² = 0.574**.

#### 3.3.4 Results

| Grouping | Mean R², 13 style features | Mean R², 7 held-out descriptors |
|---|---|---|
| Listed position (5 groups) | 0.274 | 0.281 |
| 3 families | 0.391 | 0.401 |
| 8 archetypes | 0.543 | 0.532 |

- Position does best on size features (ORB% 0.55, DRB% 0.53, BLK% 0.46) and worst on usage (0.05), steals (0.08),
  mid-range share (0.09) and turnovers (0.11).
- Position beats archetypes on one feature, defensive rebounding (0.53 vs. 0.51).
- The held-out descriptors (average shot distance, dunk share, total rebound %, points per 100 possessions, share of
  made threes assisted, fouls per 100, share of shots from 3–10 ft) were never used for clustering, so they check
  that the gain is not only a consequence of how the archetypes were built ([3.5.3](#353-the-circularity-caveat)).

### 3.4 Cross-tabulation read as a confusion matrix

#### 3.4.1 The question it answers

If each archetype stood for one position, how often would it name the right one?

#### 3.4.2 The procedure

| Step | Formula | Meaning |
|---|---|---|
| 1 | map each archetype to its most common listed position | majority mapping |
| 2 | predicted position of player i = mapping of c(i) | |
| 3 | precision = correct ÷ predicted; recall = correct ÷ actual; F1 = harmonic mean | per position |
| 4 | accuracy = correct ÷ n; macro F1 = mean F1 over the five positions | overall |

```math
\mathrm{precision} = \frac{TP}{TP + FP} \qquad \mathrm{recall} = \frac{TP}{TP + FN} \qquad F_1 = \frac{2 \cdot \mathrm{precision} \cdot \mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}
```

#### 3.4.3 Worked example

The majority mapping is Primary Creator and Shot-Making Guard → PG; Secondary Scoring Wing, Spot-Up Floor Spacer and
Defensive Disruptor → SG; Stretch Forward → PF; Hub Big and Rim-Running Big → C. For centres: 62 players are
predicted C, 68 are listed C and 47 are both, so precision = 47/62 = 0.758 and recall = 47/68 = 0.691.

| Position | Precision | Recall | F1 |
|---|---|---|---|
| PG | 0.509 | 0.794 | 0.621 |
| SG | 0.419 | 0.644 | 0.508 |
| SF | 0.000 | 0.000 | 0.000 |
| PF | 0.446 | 0.338 | 0.385 |
| C | 0.758 | 0.691 | 0.723 |

Accuracy **0.504**, macro F1 **0.447**.

#### 3.4.4 How to read it

- A low score here does **not** mean the clustering failed: the archetypes were never trained to predict positions.
  It means one position hides several roles and one role is shared by several positions.
- No archetype is mostly listed small forwards, so SF is never predicted. With the played position, Secondary Scoring
  Wing maps to SF instead and PF is never predicted: the forward spots are where roles and positions disagree most.
- Purity (the share of an archetype's most common position) tells the same story: Rim-Running Big is 90% listed
  centres; the size-weighted average purity is 50%.

### 3.5 Supervised check: can playing style predict the position?

#### 3.5.1 The question it answers

If a model sees only how a player plays, how reliably can it recover the listed position? And how does that compare
with recovering the archetype or family?

#### 3.5.2 The procedure

KNN (K = 1–30) and a decision tree (depth 1–15) are trained on the 13 power-transformed features with 5-fold
stratified cross-validation (shuffled, seed 42): each player is predicted by a model that never saw them, and every
fold keeps the class proportions. A majority-class baseline always predicts the most common class.

**Worked example (KNN, K = 11, listed position).** Five test folds of 76, 76, 76, 76 and 75 players give accuracies
0.618, 0.605, 0.500, 0.566 and 0.640, so **0.586 ± 0.049** (macro F1 0.584).

| Target | Majority baseline | Best KNN | Best tree |
|---|---|---|---|
| Listed position | 0.266 | 0.586 ± 0.049 (K = 11) | 0.570 ± 0.044 (depth 4) |
| 8 archetypes | 0.161 | 0.881 ± 0.039 (K = 17) | 0.691 ± 0.037 (depth 7) |
| 3 families | 0.462 | 0.937 ± 0.021 (K = 12) | 0.865 ± 0.021 (depth 3) |

#### 3.5.3 The circularity caveat

The archetypes and families were *built* from these 13 features, so predicting them well is expected and partly
circular: their scores are a **ceiling** for a label that really is a region of style space. The meaningful result is
how far the listed position stays below that ceiling: about four players in ten are assigned the wrong position by a
model that knows exactly how they play.

### 3.6 Silhouette by labelling

The silhouette ([2.7.2](#272-silhouette-and-border-players)) can be computed for any labelling, not only for clusters.

| Labelling | Average silhouette |
|---|---|
| Listed position | 0.023 |
| Played position | 0.025 |
| 8 archetypes | 0.134 |
| 3 families | 0.205 |

Positions are hardly better than an arbitrary split of the style space. Even the data-driven labels have low values,
the continuum seen throughout the project. On the PCA map, position medians are ordered along PC1; archetype medians
spread over both PC1 and PC2.

### 3.7 Reading the results together

| If you see… | It means… |
|---|---|
| Low ARI but tiny permutation p | Related to positions, not a relabelling |
| High R² for position on rebounding and blocks, low on usage and steals | Positions encode size, not creation or disruption |
| Archetypes ahead of positions on held-out descriptors too | The gain is not only an artefact of how the archetypes were built |
| SF never predicted; forward positions spread over five archetypes | The forward positions are where labels and roles disagree most |
| Style predicts position at 0.59 but archetype at 0.88 | Position carries non-style information (height, roster conventions) and misses style |
| Archetype R² for BPM ≈ 0.21; negative BPM in every archetype | Archetypes describe style, not quality |

---

## 4. Methodological evolution

### 4.1 The starting point

The first versions of the pipeline differed from the final one in four ways:

| Area | First version | Final version |
|---|---|---|
| Clustering | k-means plus Gaussian mixtures and Ward hierarchical clustering; Calinski-Harabasz and Davies-Bouldin indices | k-means (primary) and DBSCAN; inertia, silhouette and bootstrap stability |
| Variance explained | η² (between-group sum of squares ÷ total), computed by hand | R² of a `LinearRegression` on one-hot dummies, the same tool everywhere |
| Validation | ARI and cross-tabulations | Six tools ([3.1](#31-why-several-tools)) |
| Artifacts | Extra columns and files kept "just in case" | Only what a later notebook reads ([1.10](#110-processed-files)) |

### 4.2 How to judge a design choice

Two kinds of error matter for an unsupervised project, and each costs the reader something different:

| Error | Example | Cost |
|---|---|---|
| Seeing structure that is not there | Reporting 8 sharply separated "types" in a continuum | The reader trusts labels that move with the next season's data |
| Missing structure that is there | Compressing the extremes so unicorns look ordinary | The most interesting players disappear |
| Circular validation | Judging archetypes only on the features they were built from | The archetypes look better than they are |

Every decision below is checked against these errors with a reproducible experiment.

### 4.3 The experiments

All tables in 4.4 are printed verbatim by:

```bash
python scripts/book_evidence.py --only 4
```

The script uses the same fixed seeds as the notebooks (k-means seed 0, bootstrap seed 0, quantile transformer seed 0).

### 4.4 Results

#### 4.4.1 Scaling

```
                     mean |skew|  mean excess kurtosis  max |z|  spread share of top 5%
Standard                   1.026                 1.561    6.749                   0.172
Power (Yeo-Johnson)        0.035                -0.386    3.443                   0.128
Quantile (normal)          0.286                 2.991    5.199                   0.227
```

#### 4.4.2 Choosing k

```
     inertia  silhouette  stability (bootstrap ARI)
k                                                  
2   3866.255       0.199                      0.661
3   3112.386       0.205                      0.837
4   2815.547       0.181                      0.795
5   2629.435       0.163                      0.627
6   2482.669       0.147                      0.527
7   2367.950       0.138                      0.531
8   2268.173       0.134                      0.532
9   2198.242       0.129                      0.474
10  2131.720       0.128                      0.476
11  2068.456       0.130                      0.459
12  2017.855       0.122                      0.452
```

#### 4.4.3 Anomaly space

```
min_samples = 4    Spearman 0.993 | top-19 overlap 18
min_samples = 10   Spearman 0.990 | top-19 overlap 17
power-transformed  Spearman 0.779 | top-19 overlap 8
dropped by the power space: ['Andre Drummond', 'Giannis Antetokounmpo', 'Isaiah Stewart', 'Jay Huff', 'Joel Embiid', 'Jusuf Nurkić', 'Luka Dončić', 'Mitchell Robinson', 'Nikola Jokić', 'Paul Reed', 'Victor Wembanyama']
```

#### 4.4.4 Variance explained

```
largest |between/total ratio - R²| over 13 features: 1.94e-16
```

#### 4.4.5 Validation design

```
           item  silhouette
listed position       0.023
played position       0.025
     3 families       0.205
   8 archetypes       0.134
mean R², 13 clustering features: {'listed position': 0.274, '8 archetypes': 0.543, '3 families': 0.391}
mean R², 7 held-out features:   {'listed position': 0.281, '8 archetypes': 0.532, '3 families': 0.401}
```

### 4.5 Why the alternatives fall short

| Alternative | Problem shown by the evidence |
|---|---|
| Standardised features for clustering (compared in notebook 02) | Mean \|skew\| 1.03 and a player 6.7 standard deviations out: the top 5% of players carry 17% of the total spread, so a few specialists dominate the distances |
| Quantile transform (compared in notebook 02) | Looks normal feature by feature, but ties at 0 are piled onto one artificial value (max \|z\| 5.2, kurtosis 3.0, top-5% share 23%) |
| A single "best" k | Silhouette and stability both peak at k = 3, but three groups are too coarse to describe rotation roles |
| Power-transformed space for anomalies | Keeps only 8 of the 19 most unusual players; it drops exactly the long-tail specialists (Wembanyama, Jokić, Giannis, Dončić, Robinson) |
| η² computed by hand (first version) | Correct, but a separate formula from the R² used elsewhere; two names for one quantity |
| ARI alone (first version of notebook 06) | A low ARI cannot say *which* aspects of style positions miss, and it penalises different granularities (families vs. archetypes 0.26) |

### 4.6 Why the final design closes the gap

| Final choice | Evidence |
|---|---|
| Power transform for clustering | Mean \|skew\| 0.035, max \|z\| 3.4, top-5% share 12.8% |
| Two-level taxonomy (k = 3 and k = 8) | k = 3 is the statistical optimum (silhouette 0.205, stability 0.837); from k = 6 to 12 all metrics are nearly flat (stability 0.45–0.53), so k = 8 is chosen for interpretability and its reliability is reported per archetype |
| Standardised space for anomalies | Ranking insensitive to `min_samples` (Spearman 0.99, 17–18 of 19 shared) |
| R² on dummies everywhere | Identical to the old ratio (largest difference 2e-16), and the same course tool in 01, 03 and 06 |
| Six validation tools, with held-out descriptors | Archetypes keep their advantage on features never used for clustering (mean R² 0.53 vs. 0.28 for positions) |

### 4.7 Refinements requested along the way

The design was tightened in several steps, most of them at the project owner's request:

| Refinement | Reason |
|---|---|
| Gaussian mixtures, Ward clustering, Calinski-Harabasz and Davies-Bouldin removed; DBSCAN added | Keep to the techniques practised in the course |
| Notebooks made standalone, with Goal / Why it matters / What to look for before each code cell and Findings after each section; every number checked against the executed output | Readability for a non-specialist; correctness that is checked rather than claimed |
| η² replaced by R² of a regression on one-hot dummies | One statistical language across the project |
| Confusion-matrix reading, KNN and decision trees with stratified CV, silhouette by labelling added to the validation | Course tools that answer questions ARI cannot |
| End-to-end audit: unused files and columns removed, stale forward references fixed | No historical residue in code, data or narrative |

### 4.8 The decision

| Component | Role |
|---|---|
| Power-transformed 13 features | The style space for PCA, clustering and classifiers |
| Standardised 13 features | The anomaly space |
| 3 families | Robust structure (stability 0.84, robust to scaler and PCA input) |
| 8 archetypes | Detailed roles, read together with each player's silhouette and each archetype's Jaccard stability |
| DBSCAN | Shows where density really separates roles (only the rim-running big) and measures isolation |
| Six validation tools | Agreement, variance explained, confusion matrix, prediction, compactness, meaning |

**Supporting checks beyond the course homework** (used to verify decisions, not as models): variance inflation
factor, parallel analysis, bootstrap ARI and Jaccard stability, the k-distance plot, the exact DBSCAN noise-persistence
formula, the Adjusted Rand Index with its permutation baseline, and held-out style descriptors.

### 4.9 Remaining limitations

- **Box-score data under-describes defence.** Only steals, blocks and rebounding enter the features; on-ball defence,
  switching and rim deterrence without a block are invisible.
- **One season.** Roles change with team context, injuries and age.
- **The 500-minute cut-off** excludes low-minute and injured players.
- **k = 8 is partly an interpretability choice**; k = 3 is the statistical optimum.
- **Circularity.** Archetypes are favoured on the features they were built from; held-out descriptors and value stats
  reduce, but do not remove, this advantage.
- **Noisy labels.** The two versions of position agree only at ARI 0.54, so a perfect match was never possible.
- **No out-of-season test yet.** Assigning another season's players to the 2025-26 centroids would be the first
  validation that is not circular.
