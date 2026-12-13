# Positionless NBA Player Archetypes - System Book

The full reference manual for the project: an unsupervised-learning pipeline that groups the players of the 2025-26
NBA regular season by *how they play*, finds the one-of-a-kind players, and measures what the five official positions
miss. The book follows the project's own workflow: the data and how to run it (chapter 1), each of the six notebooks
in order (chapter 2), and what they add up to (chapter 3).

For a short overview and the commands to get started, see the [README](README.md).

## Table of Contents

- [1. Overview, data collection & architecture](#1-overview-data-collection--architecture)
  - [1.1 Purpose](#11-purpose)
  - [1.2 The pipeline at a glance](#12-the-pipeline-at-a-glance)
  - [1.3 Data collection](#13-data-collection)
  - [1.4 Input data](#14-input-data)
  - [1.5 Architecture and data flow](#15-architecture-and-data-flow)
  - [1.6 Running and reproducing](#16-running-and-reproducing)
  - [1.7 Guiding principles and notation](#17-guiding-principles-and-notation)
- [2. The six-notebook pipeline](#2-the-six-notebook-pipeline)
  - [2.1 Notebook 01: Exploratory data analysis](#21-notebook-01-exploratory-data-analysis)
    - [2.1.1 Purpose, inputs and outputs](#211-purpose-inputs-and-outputs)
    - [2.1.2 The 500-minute filter](#212-the-500-minute-filter)
    - [2.1.3 Structural missing values](#213-structural-missing-values)
    - [2.1.4 Skewness and redundancy](#214-skewness-and-redundancy)
    - [2.1.5 Variance explained by position](#215-variance-explained-by-position)
    - [2.1.6 Findings and design choices](#216-findings-and-design-choices)
  - [2.2 Notebook 02: Features and scaling](#22-notebook-02-features-and-scaling)
    - [2.2.1 Purpose, inputs and outputs](#221-purpose-inputs-and-outputs)
    - [2.2.2 Feature construction](#222-feature-construction)
    - [2.2.3 Variance inflation factor](#223-variance-inflation-factor)
    - [2.2.4 Scaling](#224-scaling)
    - [2.2.5 Findings and design choices](#225-findings-and-design-choices)
  - [2.3 Notebook 03: Principal component analysis](#23-notebook-03-principal-component-analysis)
    - [2.3.1 Purpose, inputs and outputs](#231-purpose-inputs-and-outputs)
    - [2.3.2 Components and parallel analysis](#232-components-and-parallel-analysis)
    - [2.3.3 Naming the axes](#233-naming-the-axes)
    - [2.3.4 Findings and design choices](#234-findings-and-design-choices)
  - [2.4 Notebook 04: Clustering](#24-notebook-04-clustering)
    - [2.4.1 Purpose, inputs and outputs](#241-purpose-inputs-and-outputs)
    - [2.4.2 k-means](#242-k-means)
    - [2.4.3 Choosing k](#243-choosing-k)
    - [2.4.4 Silhouette and border players](#244-silhouette-and-border-players)
    - [2.4.5 Bootstrap stability](#245-bootstrap-stability)
    - [2.4.6 DBSCAN](#246-dbscan)
    - [2.4.7 Findings and design choices](#247-findings-and-design-choices)
  - [2.5 Notebook 05: Anomaly detection](#25-notebook-05-anomaly-detection)
    - [2.5.1 Purpose, inputs and outputs](#251-purpose-inputs-and-outputs)
    - [2.5.2 Exact noise persistence](#252-exact-noise-persistence)
    - [2.5.3 Distance to centroid, z-scores and the anomaly score](#253-distance-to-centroid-z-scores-and-the-anomaly-score)
    - [2.5.4 Findings and design choices](#254-findings-and-design-choices)
  - [2.6 Notebook 06: Validation](#26-notebook-06-validation)
    - [2.6.1 Purpose, inputs and outputs](#261-purpose-inputs-and-outputs)
    - [2.6.2 Adjusted Rand Index and permutation baseline](#262-adjusted-rand-index-and-permutation-baseline)
    - [2.6.3 Variance explained by each grouping](#263-variance-explained-by-each-grouping)
    - [2.6.4 Cross-tabulation read as a confusion matrix](#264-cross-tabulation-read-as-a-confusion-matrix)
    - [2.6.5 Supervised check](#265-supervised-check)
    - [2.6.6 Silhouette by labelling](#266-silhouette-by-labelling)
    - [2.6.7 Archetype profiles and value](#267-archetype-profiles-and-value)
    - [2.6.8 Unicorns and border players by position](#268-unicorns-and-border-players-by-position)
    - [2.6.9 Findings and design choices](#269-findings-and-design-choices)
- [3. Synthesis & evolution](#3-synthesis--evolution)
  - [3.1 Cross-notebook takeaways](#31-cross-notebook-takeaways)
  - [3.2 Reading the archetypes together](#32-reading-the-archetypes-together)
  - [3.3 How the design evolved](#33-how-the-design-evolved)
  - [3.4 Remaining limitations](#34-remaining-limitations)

---

## 1. Overview, data collection & architecture

### 1.1 Purpose

The NBA still describes players with five positions (PG, SG, SF, PF, C), but the modern game no longer works that
way: centres run the offense, forwards take half their shots from three, and "point guard" describes a skill set
more than a spot on the floor. The project brief puts the goal of the final stage this way:

> "formally validate the data-driven groups against the official positions and conclude what archetypes add to the
> five-position system."

| Goal | Where it is addressed |
|---|---|
| Describe players by *what they do*, not by their label | 13 rate-based style features; the position is never a model input ([2.2](#22-notebook-02-features-and-scaling)) |
| Find the main dimensions of playing style | PCA with parallel analysis: three axes ([2.3](#23-notebook-03-principal-component-analysis)) |
| Group players into roles | k-means: 3 families and 8 archetypes ([2.4](#24-notebook-04-clustering)) |
| Find the players who fit no role | Noise persistence, distance to centroid, z-scores ([2.5](#25-notebook-05-anomaly-detection)) |
| Measure what positions capture and miss | Six validation tools ([2.6](#26-notebook-06-validation)) |
| Use only techniques practised in the course | Course-technique constraint ([1.7](#17-guiding-principles-and-notation)); mapping in [docs/HOMEWORK_MAPPING.md](docs/HOMEWORK_MAPPING.md) |

### 1.2 The pipeline at a glance

| Notebook | Question | Main output | Book section |
|---|---|---|---|
| `01_EDA.ipynb` | Which players and columns can be trusted, and how should they be prepared? | `nba_2025_26_mp500.csv` | [2.1](#21-notebook-01-exploratory-data-analysis) |
| `02_Features_Scaling.ipynb` | Which features describe a role, and on which scale? | `features_raw / _power / _standard.csv` | [2.2](#22-notebook-02-features-and-scaling) |
| `03_PCA.ipynb` | How many independent dimensions of style are there, and what are they? | `pca_scores.csv` | [2.3](#23-notebook-03-principal-component-analysis) |
| `04_Clustering.ipynb` | Which roles exist, and how sharply are they separated? | `archetypes.csv` | [2.4](#24-notebook-04-clustering) |
| `05_Anomalies.ipynb` | Who fits no role, and is that the same as sitting between roles? | `anomalies.csv` | [2.5](#25-notebook-05-anomaly-detection) |
| `06_Validation.ipynb` | What do archetypes add to the five positions? | `validation_summary.csv` | [2.6](#26-notebook-06-validation) |

Each notebook is standalone: before every code cell a markdown cell states the **Goal**, **Why it matters** and
**What to look for**; after every section a **Findings** cell interprets the executed output. The notebooks are
committed with all outputs and figures embedded.

### 1.3 Data collection

`scripts/fetch_data.py` builds `data/` from the public GitHub mirror `sumitrodatta/bball-reference-datasets` of
Basketball-Reference season tables.

| Step | What happens |
|---|---|
| 1 | Clones the mirror (shallow) into a temporary folder, or reads a local copy given with `--src` |
| 2 | For six tables (per game, per 100 possessions, advanced, totals, shooting, play-by-play) keeps the season's NBA rows and writes them to `data/raw/<table>_<season>.csv` |
| 3 | Keeps one row per player: the season-total row (`2TM`, `3TM`, …) for traded players |
| 4 | Merges the tables on `player_id` into `data/nba_<yy>_<yy>_players.csv` |

| Option | Meaning |
|---|---|
| `--season N` | Season ending in year N (default 2026 = 2025-26) |
| `--src PATH` | Use an existing local copy of the source `Data/` folder instead of cloning it |
| `--out PATH` | Output folder (default `data/`) |

- The script needs network access to GitHub unless `--src` is given.
- The mirror is updated over time; the committed data is a snapshot (see [data/README.md](data/README.md)), so a new
  download can differ slightly for a season that was still being corrected.
- Re-running it overwrites the files for that season. It never touches `data/processed/`.

### 1.4 Input data

`data/nba_2025_26_players.csv` has **582 players × 127 columns**, one row per player. The columns the pipeline uses:

| Use | Columns |
|---|---|
| Identity and validation targets | `player_id`, `player`, `team`, `pos`; `pg_percent` … `c_percent` (minutes share at each slot, turned into `pos_played` in notebook 01) |
| Filter | `mp` (total minutes) |
| The 13 style features | `x3p_ar`, `percent_corner_3s_of_3pa`, `percent_fga_from_x0_3_range`, `percent_fga_from_x10_16_range`, `percent_fga_from_x16_3p_range`, `f_tr`, `usg_percent`, `ast_percent`, `tov_percent`, `percent_assisted_x2p_fg`, `orb_percent`, `drb_percent`, `blk_percent`, `stl_percent` |
| Value stats (description only, never clustered) | `ts_percent`, `bpm`, `ws_48`, `vorp`, `mp` |
| Held-out style descriptors (validation only) | `avg_dist_fga`, `percent_dunks_of_fga`, `trb_percent`, `pts_per_100_poss`, `percent_assisted_x3p_fg`, `pf_per_100_poss`, `percent_fga_from_x3_10_range` |

Missing values occur only in shooting percentages of players with zero attempts and are never imputed
([2.1.3](#213-structural-missing-values)).

### 1.5 Architecture and data flow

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
| `scripts/fetch_data.py` | Builds `data/` from the Basketball-Reference mirror ([1.3](#13-data-collection)) |
| `scripts/book_evidence.py` | Re-derives every worked example and evidence number in this book ([1.6](#16-running-and-reproducing)) |
| `notebooks/01_EDA.ipynb` … `06_Validation.ipynb` | The six pipeline stages ([chapter 2](#2-the-six-notebook-pipeline)) |
| `data/README.md` | Source tables and data notes |
| `data/nba_2025_26_players.csv`, `data/raw/` | Merged and per-table source data |
| `data/processed/` | Notebook outputs (table below) |
| `docs/HOMEWORK_MAPPING.md` | How each notebook step maps to the course homework |

Each processed file holds only what a later notebook reads, or the final results. All are one row per player in the
same order, keyed by `player_id`.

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

### 1.6 Running and reproducing

**Install** (Python 3.10 or newer):

```bash
pip install -r requirements.txt
```

**Run the notebooks.** The data is in the repository. Open them in order:

```bash
jupyter notebook notebooks/
```

Or run all six headless, in order (each reads the previous one's outputs):

```bash
for nb in notebooks/0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

**Reproduce the numbers in this book.** Section ids match the book's sections (2.1 = notebook 01 … 2.6 = notebook 06):

```bash
python scripts/book_evidence.py
```

```bash
python scripts/book_evidence.py --only 2.4
```

**Which data is used.** Notebook 01 reads exactly one file, `data/nba_2025_26_players.csv`. Nothing is downloaded,
generated or picked automatically while the notebooks run; every later notebook reads only what the previous ones wrote
to `data/processed/`.

**Running on another season.** Build the file with `python scripts/fetch_data.py --season 2025`; this writes
`data/nba_2024_25_players.csv` and `data/raw/*_2025.csv`. Change the file name in the first code cell of §1 in
`01_EDA.ipynb`, then run the notebooks in order. Two things are tied to 2025-26:

| Tied to the season | Where | What to do |
|---|---|---|
| Anchor players that name the 8 archetypes and 3 families | `04_Clustering.ipynb` §4a and §9 | Each anchor must be in the data and fall in a different cluster (an `assert` stops the notebook if not) |
| Numbers quoted in the Findings cells | every notebook | They describe 2025-26 and must be re-read against the new outputs |

**What gets written.** Every run **overwrites** the processed files; nothing is appended.

| File | Written by | When |
|---|---|---|
| `nba_2025_26_mp500.csv` | 01 | §7 |
| `features_raw.csv`, `features_power.csv`, `features_standard.csv` | 02 | §6 |
| `pca_scores.csv` | 03 | §6 |
| `archetypes.csv` | 04 | §9 |
| `anomalies.csv` | 05 | §7 |
| `validation_summary.csv` | 06 | §9 |
| the notebook itself | each | when run with `--inplace` or saved from Jupyter |

**What to look at first:** the k-means model-selection plot (04 §2), the archetype fingerprints (04 §4a), the
unusualness map (05 §5c) and the conclusions table (06 §10).

**Settings.** The notebooks take no arguments; their settings are constants in the first code cell.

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

### 1.7 Guiding principles and notation

| Principle | What it means in practice |
|---|---|
| Style, not quality or volume | Only rates and shares; no per-game totals, shooting percentages or impact metrics in the features |
| The position is a validation target, never an input | `pos` and `pos_played` are carried as metadata and used only in notebook 06 |
| Only course techniques | EDA, scaling, PCA, k-means, DBSCAN, silhouette, z-scores, R², confusion-matrix metrics, KNN, decision trees, cross-validation; the few supporting checks beyond these are listed in [3.3](#33-how-the-design-evolved) |
| One measure of "variance explained" | Wherever a grouping is compared with a variable, the same tool is used: R² of a linear regression on one-hot dummies ([2.1.5](#215-variance-explained-by-position)) |

| Symbol | Meaning |
|---|---|
| n | number of players (379) |
| p | number of style features (13) |
| xᵢⱼ | value of feature j for player i |
| x̄ⱼ, sⱼ | mean and standard deviation of feature j |
| d(i, q) | Euclidean distance between players i and q in a feature space |
| c(i) | the cluster (archetype) of player i; μ_c its centroid |

---

## 2. The six-notebook pipeline

Each section follows the same order: purpose with inputs and outputs, then the methods with their formulas and a
worked example, then the findings and the design choices with their evidence. All numbers are printed by
`python scripts/book_evidence.py --only 2.k` for section 2.k.

### 2.1 Notebook 01: Exploratory data analysis

#### 2.1.1 Purpose, inputs and outputs

| | |
|---|---|
| Purpose | Understand the data and make the five preprocessing decisions every later step depends on |
| Input | `data/nba_2025_26_players.csv` (582 players × 127 columns) |
| Output | `processed/nba_2025_26_mp500.csv`: the 379 players with ≥ 500 minutes, all columns, plus `pos_played` |

#### 2.1.2 The 500-minute filter

Rate stats computed over a few minutes are dominated by chance, so players with fewer than 500 minutes (about 10
minutes per game over 50 games) are removed.

| Step | Formula | Meaning |
|---|---|---|
| 1 | keep player i if mpᵢ ≥ 500 | reliable sample of minutes |

```math
\text{keep}_i = \big[\, \mathrm{mp}_i \ge 500 \,\big]
```

**Example.** 582 players → **379 kept** (203 removed, 35%). The most extreme block rates below the cut belong to tiny
samples:

| Player | Games | Minutes | BLK% |
|---|---|---|---|
| Grant Nelson | 4 | 35 | 13.3 |
| Rocco Zikarsky | 5 | 36 | 12.0 |
| Vladislav Goldin | 9 | 24 | 11.1 |

Every position keeps enough players for comparisons: PG 68, SG 101, SF 68, PF 74, C 68.

#### 2.1.3 Structural missing values

After the filter only **7 columns** have missing values, all shooting percentages, and every one is 0 ÷ 0: the
player had no attempts from that zone. The value is undefined, not unknown, so imputation would invent information.

**Example.** The 10 players with zero three-point attempts are all centres. Filling their three-point percentage with
the column median would make each of them a **35.4% three-point shooter**, indistinguishable from a floor-spacing wing.

| Column(s) | Decision |
|---|---|
| Shooting percentages (`x3p_percent`, zone make-percentages, corner 3P%) | Excluded from the features; efficiency is used only afterwards to describe archetypes |
| `percent_corner_3s_of_3pa` | Set to 0 when there are no threes (a frequency: no threes means no corner threes) |
| `percent_assisted_x3p_fg` | Excluded; `percent_assisted_x2p_fg` (complete) carries the self-creation signal |

#### 2.1.4 Skewness and redundancy

- **Skewness.** 13 of 23 candidate style features have |skew| > 1, mostly the specialist stats (blocks, offensive
  rebounds, assists, free throws). A Yeo-Johnson transform brings 22 of 23 to |skew| < 0.3. This motivates the power
  transform chosen in [2.2.4](#224-scaling).
- **Per-game vs. per-100.** Per-game stats correlate with minutes per game at 0.25–0.86; per-100-possession stats only
  at −0.09–0.59 (the remaining link is scoring volume, a real basketball signal). Per-100 and percentage stats are used.
- **Redundant groups.** Pairs with |r| ≥ 0.8 collapse into a few concepts (three-point volume, rebounding, blocks,
  assists, scoring load, rim attempts); one representative of each is kept. The five shot-zone shares sum to 1, which
  is resolved in [2.2.3](#223-variance-inflation-factor).

#### 2.1.5 Variance explained by position

How much of a stat does the listed position explain? Fit a linear regression of the stat on one-hot dummies of the
position (one dropped, plus an intercept). With only dummies as inputs, the prediction for every player is the mean of
their position, so R² is the between-position part of the variance divided by the total. The same tool is reused in
notebooks 03 and 06.

| Step | Formula | Meaning |
|---|---|---|
| 1 | ŷᵢ = mean of the stat at player i's position | what the regression predicts |
| 2 | R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)² | share of variance explained |
| 3 | equivalently Σ_g n_g (ȳ_g − ȳ)² / Σ(yᵢ − ȳ)² | between-group sum of squares ÷ total |

```math
\hat{y}_i = \bar{y}_{g(i)}
```

```math
R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2} = \frac{\sum_g n_g (\bar{y}_g - \bar{y})^2}{\sum_i (y_i - \bar{y})^2}
```

**Example: usage (USG%) by listed position.**

| | PG | SG | SF | PF | C |
|---|---|---|---|---|---|
| Players | 68 | 101 | 68 | 74 | 68 |
| Mean USG% | 21.88 | 18.66 | 20.04 | 18.70 | 18.31 |

League mean 19.43; between-group sum of squares 617.3; total 11,626.1; **R² = 0.053**. Position says almost nothing
about how much of the offense runs through a player. Total rebound rate, by contrast, has R² = 0.641.

#### 2.1.6 Findings and design choices

| Finding | Decision |
|---|---|
| 35% of players have < 500 minutes and extreme, unreliable rates | Keep `mp ≥ 500` → 379 players |
| Missing values are structural | No imputation; exclude make-percentages; corner share → 0 without threes |
| Per-game stats track minutes | Per-100 and percentage stats only |
| 13 of 23 candidates strongly skewed | Power transform for clustering ([2.2.4](#224-scaling)) |
| Only centres are clearly distinct by position; usage is almost unrelated to position (R² = 0.05) | Positions look like a continuum; read cluster labels together with a fit score (silhouette) |
| Listed = most-played position for 77% of players; disagreements only between neighbouring slots | Keep both `pos` and `pos_played` as validation targets, never as inputs |

### 2.2 Notebook 02: Features and scaling

#### 2.2.1 Purpose, inputs and outputs

| | |
|---|---|
| Purpose | Turn the EDA decisions into a non-redundant, scaled feature matrix that defines what "similar players" means |
| Input | `processed/nba_2025_26_mp500.csv` |
| Outputs | `features_raw.csv` (real units), `features_power.csv` (clustering space), `features_standard.csv` (anomaly space) |

#### 2.2.2 Feature construction

Thirteen features describe a role in four dimensions, each concept once:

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
league (Nicolas Batum is second at 0.416). Mid-range share 0.017 + 0.000 = 0.017; rim share 0.138.

- The 3–10 ft zone is left out: with the other three shares known it adds no information.
- No feature is undefined for any player, so no imputation is needed anywhere in the pipeline.

#### 2.2.3 Variance inflation factor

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

#### 2.2.4 Scaling

Euclidean distances need features on a common scale. Two scalers are used, each for a different job.

| Step | Formula | Meaning |
|---|---|---|
| 1 (standard) | zᵢⱼ = (xᵢⱼ − x̄ⱼ) / sⱼ | standard deviations from the league mean; shape unchanged |
| 2 (power) | yᵢⱼ = ψ(xᵢⱼ; λⱼ), then standardise | Yeo-Johnson transform; λⱼ fitted so the feature is as close to normal as possible |

```math
z_{ij} = \frac{x_{ij} - \bar{x}_j}{s_j}
```

```math
\psi(x;\lambda) = \frac{(x+1)^{\lambda} - 1}{\lambda} \quad (x \ge 0,\ \lambda \ne 0)
```

**Example (Dwight Powell, free-throw rate).** Raw 1.109 against a league mean of 0.256 and standard deviation 0.126:
**z = +6.75**, the most extreme value in the league. The fitted λ for free-throw rate is −2.225, which compresses the
long right tail: after the power transform Powell sits at **+3.44**, and the feature's skew falls from 1.35 to 0.01.

#### 2.2.5 Findings and design choices

Three scalers were compared on the 13 selected features:

```
                     mean |skew|  mean excess kurtosis  max |z|  spread share of top 5%
Standard                   1.026                 1.561    6.749                   0.172
Power (Yeo-Johnson)        0.035                -0.386    3.443                   0.128
Quantile (normal)          0.285                 2.994    5.199                   0.228
```

This is the script's output with scikit-learn 1.10. The committed notebook 02 was executed with an earlier version,
whose quantile transformer gives 0.286 / 2.991 / 0.227 for that row; the other two rows are identical. The quantile
scaler is only a rejected comparison and feeds nothing downstream.

| Scaler | Verdict | Why |
|---|---|---|
| Standard | Anomaly space; sensitivity check | Keeps the long tails: the top 5% of players carry 17% of the spread. Wrong for clustering, right for finding extremes |
| Power (Yeo-Johnson) | **Clustering space** | Mean \|skew\| 0.035, no player beyond 3.4 standard deviations, top-5% share 12.8% |
| Quantile (normal) | Rejected | Looks normal feature by feature, but ties at 0 are piled onto one artificial value (max \|z\| 5.2, kurtosis 3.0, top-5% share about 23%) |

- The geometry is fairly robust to the choice: pairwise distances rank-correlate at 0.87–0.92 between scalers.
- Neighbours cross listed positions freely (e.g. Jokić's nearest players are hub forwards and bigs), which is the
  point of the feature space.

### 2.3 Notebook 03: Principal component analysis

#### 2.3.1 Purpose, inputs and outputs

| | |
|---|---|
| Purpose | Find and name the main axes of playing style; give every later result a map |
| Inputs | `features_power.csv` (analysis), `features_standard.csv` (robustness) |
| Output | `pca_scores.csv`: PC1–PC5 scores (PC1–PC3 for the map, PC1–PC5 for one robustness check) |

#### 2.3.2 Components and parallel analysis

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
| PC4 | 0.83 | 1.16 | 6.3 |
| PC5 | 0.82 | 1.11 | 6.3 |

Three components are kept (69% of the variance). Nikola Jokić scores PC1 = +1.65 (interior side), PC2 = +3.49 (far
on the on-ball creator side) and PC3 = +0.18.

#### 2.3.3 Naming the axes

Each axis is named from its largest loadings; the sign is fixed by an anchor feature (rim share, usage, steal rate)
so reruns give the same orientation.

| Axis | Positive end (loading) | Negative end (loading) |
|---|---|---|
| PC1 Interior ↔ Perimeter | rim share 0.43, ORB% 0.43, BLK% 0.36, DRB% 0.35, FT rate 0.28 | 3PA rate −0.34, mid-range share −0.23 |
| PC2 On-ball creator ↔ Off-ball finisher | AST% 0.42, usage 0.41, mid-range share 0.34 | corner-3 rate −0.43, % of 2s assisted −0.37, 3PA rate −0.30 |
| PC3 Disruptor ↔ Self-sufficient scorer | steal rate 0.63, TOV% 0.54 | usage −0.29, mid-range share −0.25 |

#### 2.3.4 Findings and design choices

| Axis | R² by listed position | R² by played position |
|---|---|---|
| PC1 | 0.59 | 0.61 |
| PC2 | 0.16 | 0.13 |
| PC3 | 0.13 | 0.10 |

- **Positions are a one-dimensional description.** Position explains the size axis well and the creation and
  disruption axes hardly at all (R² from [2.1.5](#215-variance-explained-by-position)).
- **The axes are a property of the data, not the scaler:** the loadings of PC1–PC3 under the power and standard
  scalers point the same way (|cos| = 0.996 each). PC4 and PC5 do not (|cos| ≈ 0.34), as expected from their nearly
  equal eigenvalues; they are not interpreted.
- **Decision for clustering:** use the full 13 power-transformed features (redundancy was already removed, and they
  keep the 31% of variance outside PC1–PC3). PC scores are used for the map and as a robustness check.

### 2.4 Notebook 04: Clustering

#### 2.4.1 Purpose, inputs and outputs

| | |
|---|---|
| Purpose | Group players into roles; measure how sharply the roles are separated |
| Inputs | `features_power.csv` (clustering), `features_raw.csv` (profiles), `features_standard.csv`, `pca_scores.csv` (robustness, map) |
| Output | `archetypes.csv`: `family` (k = 3), `archetype` (k = 8), `silhouette`, `border_player`, PC1–PC3 |

#### 2.4.2 k-means

| Step | Formula | Meaning |
|---|---|---|
| 1 | assign each player to the nearest centroid | c(i) = argmin over c of d(i, μ_c) |
| 2 | move each centroid to the mean of its players | |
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

Cluster numbers are arbitrary; names are attached through anchor players (e.g. Rudy Gobert → Rim-Running Big), so
they survive library changes.

#### 2.4.3 Choosing k

k-means was fitted for k = 2 … 12 and scored with inertia, the average silhouette ([2.4.4](#244-silhouette-and-border-players))
and bootstrap stability ([2.4.5](#245-bootstrap-stability)):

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

- Inertia always falls as k grows and shows no sharp elbow, so it cannot choose k on its own.
- **k = 3 is the statistical optimum:** the highest silhouette (0.205) and the highest stability (0.837).
- From k = 6 to 12 every metric is nearly flat (silhouette 0.12–0.15, stability 0.45–0.53), so within that range k is
  chosen for interpretability: at **k = 8** every cluster has a distinct, nameable profile.
- The result is a **two-level taxonomy**: 3 families (robust) and 8 archetypes (detailed).

#### 2.4.4 Silhouette and border players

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

#### 2.4.5 Bootstrap stability

Would a slightly different season give the same groups?

| Step | Formula | Meaning |
|---|---|---|
| 1 (whole partition) | resample players with replacement, refit k-means, predict labels for all players, compare with the Adjusted Rand Index ([2.6.2](#262-adjusted-rand-index-and-permutation-baseline)); average over 30 resamples | stability of the solution for a given k |
| 2 (per archetype) | best Jaccard overlap of each archetype with a cluster of the refit; average over 100 resamples | > 0.85 highly stable, 0.6–0.85 valid, 0.5–0.6 indicative, < 0.5 unstable |

```math
J(A,B) = \frac{|A \cap B|}{|A \cup B|}
```

| Archetype | Jaccard | Verdict |
|---|---|---|
| Rim-Running Big | 0.86 | highly stable |
| Spot-Up Floor Spacer | 0.69 | valid |
| Stretch Forward | 0.64 | valid |
| Primary Creator | 0.61 | valid |
| Hub Big | 0.58 | indicative |
| Defensive Disruptor | 0.53 | indicative |
| Shot-Making Guard | 0.52 | indicative |
| Secondary Scoring Wing | 0.46 | unstable ("versatile / no specialty") |

#### 2.4.6 DBSCAN

DBSCAN calls a player **core** if at least `min_samples` = 6 players (including itself) lie within ε, **border** if it
is within ε of a core player, and **noise** otherwise. Clusters are chains of overlapping core neighbourhoods, so the
number of clusters is an output, not an input.

| ε | Result |
|---|---|
| 2.25 | Two dense regions (250 and 29 players: a perimeter core and an interior core of mostly rim-running bigs), 100 noise |
| 2.75 | One cluster of 364 players, 15 noise |

Over the whole sweep (ε 1.5–4.0, `min_samples` 4–14) there are never more than two clusters of 20 or more players:
**roles form one connected cloud**, and only the rim-running big is separated by genuinely lower density. The
isolation of individual players is measured exactly in [2.5.2](#252-exact-noise-persistence).

#### 2.4.7 Findings and design choices

**The eight archetypes** (medians from notebook 04 §4b):

| Archetype | n | Signature |
|---|---|---|
| Primary Creator | 61 | Usage 26%, AST% 26%, only 34% of 2s assisted |
| Shot-Making Guard | 45 | Usage 21%, AST% 21%, half the shots are threes, very low rebounding |
| Secondary Scoring Wing | 57 | Close to league average on almost everything |
| Spot-Up Floor Spacer | 48 | 70% of shots are threes, the most corner threes, low usage |
| Defensive Disruptor | 50 | Highest steal rate, low usage, three-heavy |
| Stretch Forward | 56 | Three-point volume *and* rim shots, big-man rebounding and blocks |
| Hub Big | 31 | Big-man rebounding with usage 23% and AST% 18% (Jokić, Şengün, Giannis, Wembanyama) |
| Rim-Running Big | 31 | Almost no threes, 63% of shots at the rim, highest ORB% and BLK% |

**Archetypes nest inside families:**

| Archetype | Share in its main family |
|---|---|
| Primary Creator, Spot-Up Floor Spacer, Rim-Running Big | 100% |
| Defensive Disruptor | 92% (Off-Ball Perimeter) |
| Shot-Making Guard | 87% (On-Ball Creator) |
| Hub Big | 74% (Big; the rest On-Ball Creator) |
| Stretch Forward | 70% (Off-Ball Perimeter; the rest Big) |
| Secondary Scoring Wing | 63% (Off-Ball Perimeter; the rest On-Ball Creator) |

**Robustness to the input** (ARI with the main solution):

| Alternative input | k = 3 | k = 8 |
|---|---|---|
| Standardised features | 0.82 | 0.62 |
| 3 PC scores | 0.96 | 0.68 |
| 5 PC scores | 0.90 | 0.70 |

- The **family** label is a robust fact about the data; the **archetype** label is a useful description with soft
  borders, read together with each player's silhouette and each archetype's Jaccard stability.
- Silhouettes are low at every k (≤ 0.21): **roles form a continuum, not islands.** Clusters partition it.
- Only the border flag, the silhouette and the labels are exported; the DBSCAN results are not, because notebook 05
  measures noise itself, for every ε at once.

### 2.5 Notebook 05: Anomaly detection

#### 2.5.1 Purpose, inputs and outputs

| | |
|---|---|
| Purpose | Find the players no archetype describes, and separate *unusual* players from *in-between* players |
| Inputs | `features_standard.csv` (anomaly space), `features_power.csv` (robustness), `features_raw.csv` (signatures), `archetypes.csv` |
| Output | `anomalies.csv`: the three measures, the anomaly score, the category and each player's signature features |

#### 2.5.2 Exact noise persistence

Instead of choosing one DBSCAN ε, compute for every player the **smallest ε at which it stops being noise** (ε-exit).
Growing ε only adds neighbours, so a player who joins a cluster never returns to noise.

| Step | Formula | Meaning |
|---|---|---|
| 1 | k-dist(i) = distance from i to its 6th closest player (counting itself) | i becomes core at ε = k-dist(i) |
| 2 | for every other player q: max(d(i, q), k-dist(q)) | i becomes a border point of q once q is core *and* i is within ε of q |
| 3 | ε-exit(i) = min(k-dist(i), min over q of step 2) | the first moment either happens |

```math
\varepsilon_{\mathrm{exit}}(i) = \min\Big( \mathrm{kdist}(i),\ \underset{q \ne i}{\min}\ \max\big(d(i,q),\ \mathrm{kdist}(q)\big) \Big)
```

**Example (Dwight Powell, standardised space).** Powell's own k-dist is 5.884. The best link is Rudy Gobert: distance
5.271, and Gobert is core from ε = 2.467, so **ε-exit = 5.271**, the largest in the league. scikit-learn's DBSCAN
confirms it: at ε = 5.261 Powell is noise, at ε = 5.281 Powell is in a cluster.

- The player q that achieves the minimum is the **controlling neighbour**: the closest comparable player.

#### 2.5.3 Distance to centroid, z-scores and the anomaly score

| Step | Formula | Meaning |
|---|---|---|
| 1 | ε-exitᵢ | isolation from other players |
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

#### 2.5.4 Findings and design choices

- **Unusual ≠ in-between.** The three measures agree with one another (Spearman 0.66–0.80) but not with the silhouette
  (|ρ| ≤ 0.24): unicorns are extreme versions of a role, border players are ordinary profiles between two roles.
- **Choice of space.** The ranking is insensitive to `min_samples` but changes a lot in the power-transformed space:

```
min_samples = 4    Spearman 0.993 | top-19 overlap 18
min_samples = 10   Spearman 0.990 | top-19 overlap 17
power-transformed  Spearman 0.779 | top-19 overlap 8
dropped by the power space: ['Andre Drummond', 'Giannis Antetokounmpo', 'Isaiah Stewart', 'Jay Huff', 'Joel Embiid', 'Jusuf Nurkić', 'Luka Dončić', 'Mitchell Robinson', 'Nikola Jokić', 'Paul Reed', 'Victor Wembanyama']
```

- The power transform compresses exactly the long-tail specialists an anomaly analysis is looking for, which is why
  anomalies are measured in the standardised space.

### 2.6 Notebook 06: Validation

#### 2.6.1 Purpose, inputs and outputs

| | |
|---|---|
| Purpose | Formally compare families and archetypes with listed and played positions; conclude what archetypes add |
| Inputs | `archetypes.csv`, `features_power.csv`, `features_raw.csv`, `anomalies.csv`, `nba_2025_26_mp500.csv` (value stats and held-out descriptors) |
| Output | `validation_summary.csv` |

No single number answers "what do archetypes add?", so six tools each answer one part:

| Tool | Question | Section |
|---|---|---|
| ARI + permutation baseline | Are the two partitions related beyond chance? | [2.6.2](#262-adjusted-rand-index-and-permutation-baseline) |
| R² on group dummies | Which aspects of style does each grouping capture? | [2.6.3](#263-variance-explained-by-each-grouping) |
| Confusion matrix | If each archetype "predicts" a position, how often is it right? | [2.6.4](#264-cross-tabulation-read-as-a-confusion-matrix) |
| KNN / decision tree with CV | Can playing style predict the position? | [2.6.5](#265-supervised-check) |
| Silhouette by labelling | Does a labelling form compact groups in style space? | [2.6.6](#266-silhouette-by-labelling) |
| Profiles and value stats | Do archetypes describe style or quality? | [2.6.7](#267-archetype-profiles-and-value) |

#### 2.6.2 Adjusted Rand Index and permutation baseline

**The question.** Do archetypes and positions put the same players together? ARI compares two partitions of the same
players without caring about the group names.

**The idea.** Look at every pair of players. A pair agrees if both partitions put the two players together. Count the
agreeing pairs, subtract the number expected if labels were assigned at random with the same group sizes, and divide
by the largest possible improvement over that.

| Step | Formula | Meaning |
|---|---|---|
| 1 | nᵢⱼ = players in archetype i and position j | the cross-tabulation |
| 2 | S = Σᵢⱼ C(nᵢⱼ, 2) | pairs together in both |
| 3 | A = Σᵢ C(aᵢ, 2), B = Σⱼ C(bⱼ, 2) | pairs together in the same archetype / at the same position |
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

**Example: archetypes vs. listed position.**

| Quantity | Value |
|---|---|
| All pairs of players, C(379, 2) | 71,631 |
| Together in the same archetype (A) | 9,239 |
| Together at the same position (B) | 14,585 |
| Together in both (S) | 3,319 |
| Expected by chance (E) | 1,881.2 |
| Maximum, (A + B)/2 | 11,912.0 |

ARI = (3,319 − 1,881.2) / (11,912.0 − 1,881.2) = **0.1433**, identical to scikit-learn.

**From the statistic to a p-value.** Shuffle the cluster labels across players 1,000 times (group sizes stay fixed),
recompute the ARI each time, and compare:

```math
p = \frac{\#\{\text{shuffles with ARI} \ge \text{observed}\} + 1}{1000 + 1}
```

| Comparison | Observed ARI | Null mean | Null sd | Null max | z | p |
|---|---|---|---|---|---|---|
| 8 archetypes vs. listed position | 0.143 | −0.0001 | 0.0035 | 0.0162 | 41.5 | 0.001 |
| 8 archetypes vs. played position | 0.158 | 0.0000 | 0.0036 | 0.0181 | 43.9 | 0.001 |
| 3 families vs. listed position | 0.170 | 0.0002 | 0.0038 | 0.0215 | 44.4 | 0.001 |
| 3 families vs. played position | 0.177 | 0.0000 | 0.0034 | 0.0176 | 52.0 | 0.001 |

**Reading it.** ARI is low but far above chance (p = 0.001 is the smallest value 1,000 shuffles can give): archetypes
are **related to** positions but are **not a relabelling** of them. For scale, the two versions of "position" agree
at 0.538.

**What it misses.** ARI rewards partitions of the same granularity: families and archetypes nest roughly inside each
other yet agree only at 0.264. And it cannot say *which* aspects of style drive the disagreement; that is the job of
the next sections.

#### 2.6.3 Variance explained by each grouping

The R² of [2.1.5](#215-variance-explained-by-position), computed for every style feature and three groupings:

| Feature | Listed position | 3 families | 8 archetypes |
|---|---|---|---|
| ORB% | 0.546 | 0.607 | 0.704 |
| DRB% | 0.533 | 0.339 | 0.506 |
| BLK% | 0.464 | 0.401 | 0.503 |
| AST% | 0.356 | 0.474 | 0.588 |
| % of 2s assisted | 0.354 | 0.512 | 0.651 |
| Rim share | 0.334 | 0.522 | 0.705 |
| 3PA rate | 0.267 | 0.541 | 0.720 |
| Corner-3 rate | 0.218 | 0.563 | 0.644 |
| FT rate | 0.152 | 0.263 | 0.439 |
| TOV% | 0.113 | 0.099 | 0.246 |
| Mid-range share | 0.089 | 0.336 | 0.444 |
| STL% | 0.078 | 0.014 | 0.341 |
| USG% | 0.053 | 0.413 | 0.574 |
| **Mean, 13 style features** | **0.274** | **0.391** | **0.543** |
| **Mean, 7 held-out descriptors** | **0.281** | **0.401** | **0.532** |

- Position does best on size (rebounding, blocks) and worst on creation and disruption (usage, steals, mid-range,
  turnovers). Archetypes explain usage more than ten times better (0.574 vs. 0.053).
- Position beats archetypes on one feature, defensive rebounding (0.533 vs. 0.506): height drives it directly, while
  archetypes split bigs by offensive role.
- Even 3 families beat 5 positions, so the gain is not just a matter of more groups.
- The **held-out descriptors** (average shot distance, dunk share, total rebound %, points per 100 possessions, share
  of made threes assisted, fouls per 100, share of shots from 3–10 ft) were never used for clustering, so they check
  that the gain is not only a consequence of how the archetypes were built.
- The first version of this analysis used η², a separately coded between/total ratio. It equals this R² to within
  2e-16 on all 13 features; the project now uses the regression formulation everywhere.

#### 2.6.4 Cross-tabulation read as a confusion matrix

**The procedure.** Map each archetype to its most common listed position (majority mapping), "predict" that position
for every member, and score the predictions.

| Step | Formula | Meaning |
|---|---|---|
| 1 | predicted position of player i = most common position in c(i) | majority mapping |
| 2 | precision = correct ÷ predicted; recall = correct ÷ actual | per position |
| 3 | F1 = harmonic mean of precision and recall; macro F1 = mean over positions | |

```math
\mathrm{precision} = \frac{TP}{TP + FP} \qquad \mathrm{recall} = \frac{TP}{TP + FN} \qquad F_1 = \frac{2 \cdot \mathrm{precision} \cdot \mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}
```

**Example.** Primary Creator and Shot-Making Guard map to PG; Secondary Scoring Wing, Spot-Up Floor Spacer and
Defensive Disruptor to SG; Stretch Forward to PF; Hub Big and Rim-Running Big to C. For centres: 62 players are
predicted C, 68 are listed C and 47 are both, so precision = 47/62 = 0.758 and recall = 47/68 = 0.691.

| Position | Precision | Recall | F1 |
|---|---|---|---|
| PG | 0.509 | 0.794 | 0.621 |
| SG | 0.419 | 0.644 | 0.508 |
| SF | 0.000 | 0.000 | 0.000 |
| PF | 0.446 | 0.338 | 0.385 |
| C | 0.758 | 0.691 | 0.723 |

Accuracy **0.504**, macro F1 **0.447**.

- A low score does **not** mean the clustering failed: archetypes were never trained to predict positions. It means
  one position hides several roles, and one role is shared by several positions.
- No archetype is mostly listed small forwards, so SF is never predicted. With the played position, Secondary Scoring
  Wing maps to SF instead and PF is never predicted: the forward spots are where labels and roles disagree most.
- Purity (share of an archetype's most common position): Rim-Running Big 90%; size-weighted average 50%.

#### 2.6.5 Supervised check

**The procedure.** KNN (K = 1–30) and a decision tree (depth 1–15) are trained on the 13 power-transformed features to
predict the listed position, the archetype and the family, with 5-fold stratified cross-validation (shuffled, seed
42): each player is predicted by a model that never saw them, and every fold keeps the class proportions. A
majority-class baseline always predicts the most common class.

**Example (KNN, K = 11, listed position).** Five test folds of 76, 76, 76, 76 and 75 players give accuracies 0.618,
0.605, 0.500, 0.566 and 0.640, so **0.586 ± 0.049** (macro F1 0.584).

| Target | Majority baseline | Best KNN | Best tree |
|---|---|---|---|
| Listed position | 0.266 | 0.586 ± 0.049 (K = 11) | 0.570 ± 0.044 (depth 4) |
| 8 archetypes | 0.161 | 0.881 ± 0.039 (K = 17) | 0.691 ± 0.037 (depth 7) |
| 3 families | 0.462 | 0.937 ± 0.021 (K = 12) | 0.865 ± 0.021 (depth 3) |

**The circularity caveat.** The archetypes and families were *built* from these 13 features, so predicting them well
is expected and partly circular: their scores are a **ceiling** for a label that really is a region of style space.
The meaningful result is how far the listed position stays below it: about four players in ten get the wrong position
from a model that knows exactly how they play.

#### 2.6.6 Silhouette by labelling

The silhouette of [2.4.4](#244-silhouette-and-border-players) can be computed for any labelling, not only clusters.

| Labelling | Average silhouette |
|---|---|
| Listed position | 0.023 |
| Played position | 0.025 |
| 8 archetypes | 0.134 |
| 3 families | 0.205 |

Positions are hardly better than an arbitrary split of the style space. On the PCA map, position medians are ordered
along PC1; archetype medians spread over both PC1 and PC2.

#### 2.6.7 Archetype profiles and value

Efficiency and impact stats were never used for clustering, so they test whether archetypes describe *how* players
play or *how well*.

| Value stat | R² by listed position | R² by archetype |
|---|---|---|
| TS% | 0.167 | 0.289 |
| BPM | 0.065 | 0.215 |
| WS/48 | 0.157 | 0.242 |
| VORP | 0.044 | 0.205 |
| Minutes | 0.019 | 0.072 |

| Archetype | Median BPM | BPM range |
|---|---|---|
| Hub Big | +2.0 | −2.4 … +14.2 |
| Primary Creator | +1.5 | −7.3 … +11.7 |
| Rim-Running Big | +0.8 | −6.1 … +5.0 |
| Secondary Scoring Wing | −0.7 | −6.2 … +3.0 |
| Spot-Up Floor Spacer | −1.0 | −5.4 … +2.5 |
| Stretch Forward | −1.0 | −4.0 … +2.8 |
| Defensive Disruptor | −1.2 | −7.0 … +3.0 |
| Shot-Making Guard | −2.3 | −6.8 … +3.2 |

Archetype explains about 21% of the variance in BPM (position 7%), and every archetype contains players with a
negative BPM: **archetypes describe style, not quality**. Knowing a player is a Primary Creator does not say whether
they are an MVP candidate or a struggling backup.

#### 2.6.8 Unicorns and border players by position

| Category | PG | SG | SF | PF | C |
|---|---|---|---|---|---|
| Statistical unicorn | 2 | 0 | 1 | 4 | 10 |
| Unique hybrid | 0 | 1 | 0 | 0 | 1 |
| Border player | 13 | 23 | 20 | 12 | 8 |
| Typical | 53 | 77 | 47 | 58 | 49 |

- **Unicorns are mostly centres** (10 of 17): "C" lumps together very different extreme profiles (rim-runners, hubs,
  stretch bigs).
- **Border players are most common on the wings:** 29.4% of small forwards and 22.8% of shooting guards, against
  11.8% of centres. The wings are where roles blend.

#### 2.6.9 Findings and design choices

| If you see… | It means… |
|---|---|
| Low ARI but tiny permutation p | Related to positions, not a relabelling |
| High R² for position on rebounding and blocks, low on usage and steals | Positions encode size, not creation or disruption |
| Archetypes ahead of positions on held-out descriptors too | The gain is not only an artefact of how the archetypes were built |
| SF never predicted; forward positions spread over five archetypes | The forward positions are where labels and roles disagree most |
| Style predicts position at 0.59 but archetype at 0.88 | Position carries non-style information (height, roster conventions) and misses style |
| Archetype R² for BPM ≈ 0.21; negative BPM in every archetype | Archetypes describe style, not quality |

Several tools are used because each fails alone: ARI cannot say which aspects of style differ and penalises
different granularities; R² on the clustering features favours the archetypes by construction; the classifiers'
archetype scores are circular. Read together, with held-out descriptors and value stats as independent checks, they
give a consistent picture.

---

## 3. Synthesis & evolution

### 3.1 Cross-notebook takeaways

| Finding | Evidence | Section |
|---|---|---|
| Positions describe one dimension, size | Position explains PC1 (R² 0.59) but hardly PC2–PC3 (R² ≤ 0.16) | [2.3.4](#234-findings-and-design-choices) |
| Archetypes explain twice as much style variance | Mean R²: positions 0.274, families 0.391, archetypes 0.543 | [2.6.3](#263-variance-explained-by-each-grouping) |
| Related to positions, not a relabelling | ARI 0.14–0.18; permutation p = 0.001 | [2.6.2](#262-adjusted-rand-index-and-permutation-baseline) |
| Style predicts position only moderately | Best CV accuracy 0.586 (baseline 0.266) | [2.6.5](#265-supervised-check) |
| Roles form a continuum | Silhouette ≤ 0.21 at every k; DBSCAN sees one connected cloud | [2.4.3](#243-choosing-k), [2.4.6](#246-dbscan) |
| Only the rim-running big is sharply separated | Jaccard 0.86; DBSCAN's only separate dense region | [2.4.5](#245-bootstrap-stability) |
| Unusual ≠ in-between | Unicorns (mostly centres) vs. border players (mostly wings) | [2.5.4](#254-findings-and-design-choices), [2.6.8](#268-unicorns-and-border-players-by-position) |
| Archetypes describe style, not quality | Archetype explains about 21% of BPM variance | [2.6.7](#267-archetype-profiles-and-value) |

### 3.2 Reading the archetypes together

A player's label is best read as four layers:

| Layer | Column | How to read it |
|---|---|---|
| Family | `archetypes.csv: family` | The robust level (stability 0.84; ARI 0.82–0.96 across inputs) |
| Archetype | `archetypes.csv: archetype` | The detailed role; trust it more for stable archetypes ([2.4.5](#245-bootstrap-stability)) |
| Fit | `archetypes.csv: silhouette`, `border_player` | Near 0: the player combines this role with the nearest other one |
| Unusualness | `anomalies.csv: category`, `anomaly_score`, `signature` | A unicorn is an extreme version of its archetype; its signature lists the three most extreme features |

| Question | Where to look |
|---|---|
| What does each archetype look like? | 04 §4b (medians in real units) and 06 §7 (with TS%, BPM, WS/48) |
| How do archetypes relate to positions? | 06 §3 (cross-tabulations) and the conclusions table in 06 §10 |
| Who is most similar to a unicorn? | `anomalies.csv: controlling_neighbour` |

### 3.3 How the design evolved

| Step (in order) | Change | Reason |
|---|---|---|
| 1 | Data builder and the 01–03 notebooks | Fetch, explore, choose features and scaling, find the style axes |
| 2 | First clustering with k-means, Gaussian mixtures and Ward hierarchical clustering, scored also with Calinski-Harabasz and Davies-Bouldin | Compare several clustering families |
| 3 | Gaussian mixtures, Ward and both extra indices removed; DBSCAN added | At the project owner's request: keep to techniques practised in the course |
| 4 | Notebooks made standalone, with Goal / Why it matters / What to look for and Findings cells; every number checked against the executed output | Readability for a non-specialist; correctness checked rather than claimed |
| 5 | Anomaly notebook: unicorns vs. border players | Separate "unusual" from "in-between" |
| 6 | First validation notebook: ARI, cross-tabulations, η² | Compare archetypes with positions |
| 7 | η² replaced by R² of a regression on one-hot dummies; confusion-matrix reading, KNN and decision trees with stratified CV, silhouette by labelling added | At the project owner's request: one statistical language and course tools that answer what ARI cannot |
| 8 | End-to-end audit: unused files and columns removed, stale references fixed, the same R² used in notebooks 01 and 03 | No historical residue in code, data or narrative |
| 9 | This project book and `scripts/book_evidence.py`, organised along the notebook workflow | Every number in the documentation reproducible |

**Supporting checks beyond the course homework** (used to verify decisions, not as models): variance inflation
factor, parallel analysis, bootstrap ARI and Jaccard stability, the k-distance plot, the exact noise-persistence
formula, the Adjusted Rand Index with its permutation baseline, and held-out style descriptors.

### 3.4 Remaining limitations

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
