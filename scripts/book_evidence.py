"""
Reproduce every worked example and evidence number quoted in SYSTEM_BOOK.md.

The notebooks are the analysis; this script re-derives, from the same data and with the same fixed seeds, the
numbers the System Book uses to explain each method and to justify each design choice. Section ids match the book's
section numbers (2.1 = notebook 01, ..., 2.6 = notebook 06). Run it from the repository root after the notebooks have
produced data/processed/:

    python scripts/book_evidence.py              # all sections
    python scripts/book_evidence.py --only 2.4   # sections whose id starts with "2.4" (notebook 04)

Nothing is written to disk; everything is printed.
"""
import argparse
import warnings
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import skew, kurtosis, spearmanr
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (adjusted_rand_score, silhouette_score, r2_score, accuracy_score, precision_score,
                             recall_score, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, PowerTransformer, QuantileTransformer

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
FEAT = ["x3p_ar", "corner3_rate", "mid_share", "rim_share", "f_tr", "usg_percent", "ast_percent", "tov_percent",
        "percent_assisted_x2p_fg", "orb_percent", "drb_percent", "blk_percent", "stl_percent"]
POS = ["PG", "SG", "SF", "PF", "C"]

full_raw = pd.read_csv(ROOT / "data" / "nba_2025_26_players.csv")
nba = pd.read_csv(P / "nba_2025_26_mp500.csv")
raw = pd.read_csv(P / "features_raw.csv")
power = pd.read_csv(P / "features_power.csv")
std = pd.read_csv(P / "features_standard.csv")
pcs = pd.read_csv(P / "pca_scores.csv")
arch = pd.read_csv(P / "archetypes.csv")
anom = pd.read_csv(P / "anomalies.csv")
val = pd.read_csv(P / "validation_summary.csv")
for t in (nba, raw, power, std, pcs, anom):
    assert (t["player_id"].values == arch["player_id"].values).all()
names = arch["player"]
X, Z = power[FEAT].values, std[FEAT].values


def idx(player):
    return int(np.where(names == player)[0][0])


def group_r2(y, g):
    """R² of a linear regression of y on one-hot dummies of g (share of variance explained by the grouping)."""
    y = pd.Series(np.asarray(y, float)); g = pd.Series(np.asarray(g))
    ok = y.notna() & g.notna()
    D = pd.get_dummies(g[ok], drop_first=True).astype(float)
    return r2_score(y[ok], LinearRegression().fit(D, y[ok]).predict(D))


def eps_exit(F, ms=6):
    """Exact smallest DBSCAN eps at which each player stops being noise, plus the pieces of the formula."""
    D = cdist(F, F)
    kd = np.sort(D, axis=1)[:, ms - 1]                     # column 0 is the player itself
    via = np.maximum(D, kd[None, :]); np.fill_diagonal(via, np.inf)
    return np.minimum(kd, via.min(axis=1)), kd, via, D


def rank(v):
    return pd.Series(v).rank(pct=True).values


SECTIONS = {}


def section(sid, title):
    def deco(f):
        SECTIONS[sid] = (title, f)
        return f
    return deco


# --------------------------------------------------------------------------------------------- 2.1 notebook 01
@section("2.1.1", "Source data")
def s_source():
    print(f"merged file: {full_raw.shape[0]} players x {full_raw.shape[1]} columns; "
          f"players with mp >= 500: {(full_raw['mp'] >= 500).sum()}")


@section("2.1.2", "The 500-minute filter")
def s_filter():
    low = full_raw[full_raw["mp"] < 500]
    print(f"removed: {len(low)} ({len(low) / len(full_raw):.0%}); most extreme BLK% below the cut:")
    print(low.nlargest(3, "blk_percent")[["player", "g", "mp", "blk_percent"]].to_string(index=False))
    print("players per listed position after the filter:", nba["pos"].value_counts().loc[POS].to_dict())


@section("2.1.3", "Structural missing values")
def s_missing():
    print("columns with missing values after the filter:", int((nba.isna().sum() > 0).sum()))
    no3 = nba[nba["x3pa"] == 0]
    print(f"players with 0 three-point attempts: {len(no3)} (positions {no3['pos'].value_counts().to_dict()}); "
          f"median-imputed 3P% would be {nba['x3p_percent'].median():.3f}")


@section("2.1.4", "Skewness and per-game vs. per-100")
def s_skew():
    cand = ["usg_percent", "ast_percent", "tov_percent", "orb_percent", "drb_percent", "trb_percent", "stl_percent",
            "blk_percent", "x3p_ar", "f_tr", "avg_dist_fga", "percent_fga_from_x0_3_range",
            "percent_fga_from_x3_10_range", "percent_fga_from_x10_16_range", "percent_fga_from_x16_3p_range",
            "percent_fga_from_x3p_range", "percent_dunks_of_fga", "percent_assisted_x2p_fg", "pts_per_100_poss",
            "fta_per_100_poss", "ast_per_100_poss", "blk_per_100_poss", "trb_per_100_poss"]
    s_raw = nba[cand].apply(skew)
    s_pt = pd.DataFrame(PowerTransformer().fit_transform(nba[cand]), columns=cand).apply(skew)
    print(f"candidates: {len(cand)}; |skew| > 1: {(s_raw.abs() > 1).sum()}; "
          f"|skew| < 0.3 after Yeo-Johnson: {(s_pt.abs() < 0.3).sum()}")
    stats = ["pts", "trb", "ast", "stl", "blk", "tov", "fga", "x3pa", "fta"]
    pg = [nba[f"{s}_per_game"].corr(nba["mp_per_game"]) for s in stats]
    p100 = [nba[f"{s}_per_100_poss"].corr(nba["mp_per_game"]) for s in stats]
    print(f"corr with minutes/game: per-game {min(pg):.2f}..{max(pg):.2f}; per-100 {min(p100):.2f}..{max(p100):.2f}")


@section("2.1.5", "Variance explained by position (worked example: usage)")
def s_r2_pos():
    y, g = raw["usg_percent"], arch["pos"]
    m = y.groupby(g).agg(["count", "mean"]).loc[POS]
    grand = y.mean()
    ss_b = (m["count"] * (m["mean"] - grand) ** 2).sum()
    ss_t = ((y - grand) ** 2).sum()
    print(m.round(2).T.to_string())
    print(f"grand mean = {grand:.2f}; between SS = {ss_b:.1f}; total SS = {ss_t:.1f}; ratio = {ss_b / ss_t:.4f}; "
          f"LinearRegression on dummies R² = {group_r2(y, g):.4f}")
    print(f"TRB% R² by position = {group_r2(nba['trb_percent'], nba['pos']):.3f}; "
          f"listed = played position for {(nba['pos'] == nba['pos_played']).mean():.0%} of players")


# --------------------------------------------------------------------------------------------- 2.2 notebook 02
@section("2.2.2", "Feature construction (worked example: Josh Green)")
def s_features():
    i = idx("Josh Green")
    r = nba.iloc[i]
    print(f"x3p_ar = {r['x3p_ar']:.3f}, corner share of 3PA = {r['percent_corner_3s_of_3pa']:.3f} "
          f"-> corner3_rate = {r['x3p_ar'] * r['percent_corner_3s_of_3pa']:.3f} (stored: {raw.loc[i, 'corner3_rate']:.3f})")
    print(f"10-16 ft = {r['percent_fga_from_x10_16_range']:.3f}, 16 ft-3P = {r['percent_fga_from_x16_3p_range']:.3f} "
          f"-> mid_share = {raw.loc[i, 'mid_share']:.3f}; rim_share = {raw.loc[i, 'rim_share']:.3f}")
    print("highest corner3_rate:", raw.nlargest(2, "corner3_rate")[["player", "corner3_rate"]].round(3)
          .to_dict("records"))


@section("2.2.3", "Variance inflation factor")
def s_vif():
    def vif(frame):
        return pd.Series(np.diag(np.linalg.pinv(np.corrcoef(frame.values, rowvar=False))), index=frame.columns)
    zones = ["percent_fga_from_x0_3_range", "percent_fga_from_x3_10_range", "percent_fga_from_x10_16_range",
             "percent_fga_from_x16_3p_range"]
    naive = pd.concat([raw[[f for f in FEAT if f not in ("rim_share", "mid_share")]], nba[zones]], axis=1)
    v_naive, v_sel = vif(naive), vif(raw[FEAT])
    print(f"naive set (all five zones): max VIF = {v_naive.max():,.0f}")
    print(f"selected 13 features: max VIF = {v_sel.max():.1f} ({v_sel.idxmax()}); "
          f"R² of rim_share on the other 12 = {1 - 1 / v_sel['rim_share']:.3f}")


@section("2.2.4", "Scaling (worked example: Dwight Powell, free-throw rate)")
def s_scaling():
    i = idx("Dwight Powell")
    x = raw["f_tr"]
    print(f"raw f_tr = {x[i]:.3f}; mean = {x.mean():.3f}; sd = {x.std(ddof=0):.3f} "
          f"-> z = {(x[i] - x.mean()) / x.std(ddof=0):+.2f} (stored standardised: {std.loc[i, 'f_tr']:+.2f})")
    pt = PowerTransformer(method="yeo-johnson").fit(raw[["f_tr"]])
    print(f"Yeo-Johnson lambda = {pt.lambdas_[0]:.3f}; Powell after the power transform = {power.loc[i, 'f_tr']:+.2f}; "
          f"skew raw {skew(x):.2f} -> power {skew(power['f_tr']):.2f}")


@section("2.2.5", "Scaler comparison (13 selected features)")
def s_scalers():
    Xr = raw[FEAT]
    sc = {"Standard": StandardScaler(), "Power (Yeo-Johnson)": PowerTransformer(method="yeo-johnson"),
          "Quantile (normal)": QuantileTransformer(n_quantiles=len(Xr), output_distribution="normal",
                                                   random_state=0)}
    rows, spaces = {}, {}
    for n, s in sc.items():
        A = pd.DataFrame(s.fit_transform(Xr), columns=FEAT)
        spaces[n] = A.values
        sq = (A ** 2).sum(axis=1)
        rows[n] = {"mean |skew|": A.apply(skew).abs().mean(), "mean excess kurtosis": A.apply(kurtosis).mean(),
                   "max |z|": A.abs().values.max(),
                   "spread share of top 5%": sq.nlargest(int(round(0.05 * len(A)))).sum() / sq.sum()}
    print(pd.DataFrame(rows).T.round(3).to_string())
    d = {n: pdist(a) for n, a in spaces.items()}
    ks = list(d)
    rho = [spearmanr(d[a], d[b])[0] for j, a in enumerate(ks) for b in ks[j + 1:]]
    print(f"Spearman correlation of pairwise distances between scalers: {min(rho):.2f}..{max(rho):.2f}")


# --------------------------------------------------------------------------------------------- 2.3 notebook 03
@section("2.3.2", "PCA and parallel analysis (worked example: Nikola Jokić)")
def s_pca():
    pca = PCA().fit(X)
    rng = np.random.default_rng(0)
    rand = np.array([PCA().fit(np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])]))
                     .explained_variance_ for _ in range(200)])
    thr = np.percentile(rand, 95, axis=0)
    t = pd.DataFrame({"eigenvalue": pca.explained_variance_[:5], "random 95th pct": thr[:5],
                      "explained %": pca.explained_variance_ratio_[:5] * 100},
                     index=[f"PC{k}" for k in range(1, 6)]).round(2)
    print(t.to_string())
    i = idx("Nikola Jokić")
    print("Jokić PC1..PC3 =", pcs.loc[i, ["PC1", "PC2", "PC3"]].round(2).to_dict())


@section("2.3.3", "Loadings of the three axes")
def s_loadings():
    pca = PCA().fit(X)
    L = pd.DataFrame(pca.components_[:3].T, index=FEAT, columns=["PC1", "PC2", "PC3"])
    for c, a in zip(L, ["rim_share", "usg_percent", "stl_percent"]):
        L[c] *= np.sign(L.loc[a, c])
    print(L.round(2).to_string())


@section("2.3.4", "Position vs. the axes; robustness to the scaler")
def s_pca_findings():
    for p in ["PC1", "PC2", "PC3"]:
        print(f"{p}: R² listed {group_r2(pcs[p], arch['pos']):.2f}, played {group_r2(pcs[p], arch['pos_played']):.2f}")
    a, b = PCA().fit(X), PCA().fit(Z)
    print("|cos| power vs. standard loadings, PC1..PC5:",
          [round(float(abs(a.components_[k] @ b.components_[k])), 3) for k in range(5)])


# --------------------------------------------------------------------------------------------- 2.4 notebook 04
@section("2.4.3", "Choosing k (k-means, n_init = 50, 30 bootstrap refits per k)")
def s_k():
    rng = np.random.default_rng(0)
    rows = []
    for k in range(2, 13):
        km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
        boot = []
        for b in range(30):
            ix = rng.choice(len(X), len(X), replace=True)
            boot.append(adjusted_rand_score(km.labels_, KMeans(n_clusters=k, n_init=10, random_state=b)
                                            .fit(X[ix]).predict(X)))
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_),
                     "stability (bootstrap ARI)": np.mean(boot)})
    print(pd.DataFrame(rows).set_index("k").round(3).to_string())


@section("2.4.4", "Silhouette and border players (worked example: Jalen Brunson)")
def s_sil():
    lab = arch["archetype"].values
    i = idx("Jalen Brunson")
    d = np.linalg.norm(X - X[i], axis=1)
    own = lab[i]
    a = d[(lab == own) & (np.arange(len(X)) != i)].mean()
    others = {g: d[lab == g].mean() for g in np.unique(lab) if g != own}
    nearest = min(others, key=others.get)
    b = others[nearest]
    print(f"own archetype = {own}; a = {a:.3f}; nearest other = {nearest}; b = {b:.3f}; "
          f"s = {(b - a) / max(a, b):.3f} (stored: {arch.loc[i, 'silhouette']:.3f})")
    print("border players (s < 0.05):", int(arch["border_player"].sum()), "of", len(arch))


@section("2.4.5", "Per-archetype bootstrap Jaccard (100 refits)")
def s_jaccard():
    lab8 = KMeans(n_clusters=8, n_init=50, random_state=0).fit(X).labels_
    names8 = pd.Series(arch["archetype"].values).groupby(lab8).agg(lambda s: s.mode()[0])
    rng = np.random.default_rng(1)
    jac = np.zeros((100, 8))
    for b in range(100):
        ix = np.unique(rng.choice(len(X), len(X), replace=True))
        lb = KMeans(n_clusters=8, n_init=10, random_state=b).fit(X[ix]).labels_
        for c in range(8):
            a = set(ix[lab8[ix] == c])
            jac[b, c] = max(len(a & set(ix[lb == d])) / len(a | set(ix[lb == d])) for d in range(8))
    print(pd.Series(jac.mean(axis=0), index=names8.values).sort_values(ascending=False).round(2).to_string())


@section("2.4.6", "DBSCAN at the two illustrative settings")
def s_dbscan():
    for eps in (2.25, 2.75):
        lab = DBSCAN(eps=eps, min_samples=6).fit_predict(X)
        sizes = sorted(np.bincount(lab[lab >= 0]).tolist(), reverse=True)
        print(f"eps = {eps}: clusters {sizes}, noise {int((lab == -1).sum())} players")


@section("2.4.7", "Families, nesting and robustness to the input")
def s_families():
    fa = pd.crosstab(arch["archetype"], arch["family"])
    print("share of each archetype in its main family:", (fa.max(axis=1) / fa.sum(axis=1)).round(2).to_dict())
    base = {k: KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(X) for k in (3, 8)}
    alts = {"standard (13)": Z, "3 PC scores": pcs[["PC1", "PC2", "PC3"]].values,
            "5 PC scores": pcs[[f"PC{k}" for k in range(1, 6)]].values}
    for n, d in alts.items():
        print(f"{n:14s}", {f"k={k}": round(adjusted_rand_score(
            base[k], KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(d)), 2) for k in (3, 8)})


# --------------------------------------------------------------------------------------------- 2.5 notebook 05
@section("2.5.2", "Exact noise persistence (worked example: Dwight Powell)")
def s_eps():
    ee, kd, via, D = eps_exit(Z)
    i = idx("Dwight Powell")
    q = via[i].argmin()
    print(f"k-dist(Powell) = {kd[i]:.3f}; best link: {names[q]} with d = {D[i, q]:.3f}, k-dist = {kd[q]:.3f} "
          f"-> eps-exit = {ee[i]:.3f} (stored: {anom.loc[i, 'eps_exit']:.3f})")
    for e in (ee[i] - 0.01, ee[i] + 0.01):
        lab = DBSCAN(eps=e, min_samples=6).fit_predict(Z)
        print(f"  sklearn DBSCAN at eps = {e:.3f}: Powell is {'noise' if lab[i] == -1 else 'in a cluster'}")


@section("2.5.3", "Distance to centroid, z-scores and anomaly score (worked example: Dwight Powell)")
def s_anom():
    i = idx("Dwight Powell")
    r = anom.iloc[i]
    rk = lambda c: anom[c].rank(pct=True)[i]
    print(f"eps_exit {r['eps_exit']:.3f} (rank {rk('eps_exit'):.3f}), dist_to_centroid {r['dist_to_centroid']:.3f} "
          f"(rank {rk('dist_to_centroid'):.3f}), max|z| {r['max_abs_z']:.2f} on {r['max_z_feature']} "
          f"(rank {rk('max_abs_z'):.3f})")
    print(f"anomaly score = {(rk('eps_exit') + rk('dist_to_centroid') + rk('max_abs_z')) / 3:.4f} "
          f"(stored {r['anomaly_score']:.4f}); top-5% cut = {np.quantile(anom['anomaly_score'], 0.95):.4f}")
    print("categories:", anom["category"].value_counts().to_dict())


@section("2.5.4", "Measure agreement and the choice of anomaly space")
def s_space():
    m = pd.DataFrame({"eps": anom["eps_exit"], "dist": anom["dist_to_centroid"], "maxz": anom["max_abs_z"],
                      "sil": arch["silhouette"]}).corr(method="spearman")
    pair = [m.loc["eps", "dist"], m.loc["eps", "maxz"], m.loc["dist", "maxz"]]
    print(f"Spearman among the three measures: {min(pair):.2f}..{max(pair):.2f}; "
          f"largest |rho| with silhouette: {m.loc['sil', ['eps', 'dist', 'maxz']].abs().max():.2f}")
    lab = arch["archetype"]
    def score(F, ms=6):
        ee = eps_exit(F, ms)[0]
        c = pd.DataFrame(F).groupby(lab).mean()
        dc = np.linalg.norm(F - c.loc[lab].values, axis=1)
        return (rank(ee) + rank(dc) + rank(np.abs(F).max(axis=1))) / 3
    base = score(Z)
    k = int(anom["category"].isin(["Statistical unicorn", "Unique hybrid"]).sum())
    top = set(np.argsort(-base)[:k])
    for lbl, F, ms in [("min_samples = 4", Z, 4), ("min_samples = 10", Z, 10), ("power-transformed", X, 6)]:
        alt = score(F, ms)
        print(f"{lbl:18s} Spearman {spearmanr(base, alt)[0]:.3f} | top-{k} overlap {len(top & set(np.argsort(-alt)[:k]))}")
    print("dropped by the power space:", sorted(names[list(top - set(np.argsort(-score(X))[:k]))]))


# --------------------------------------------------------------------------------------------- 2.6 notebook 06
@section("2.6.2", "Adjusted Rand Index by hand, and the permutation baseline")
def s_ari():
    ct = pd.crosstab(arch["archetype"], arch["pos"]).values
    n = int(ct.sum())
    s_ij = sum(comb(int(v), 2) for v in ct.ravel())
    s_a = sum(comb(int(v), 2) for v in ct.sum(axis=1))
    s_b = sum(comb(int(v), 2) for v in ct.sum(axis=0))
    exp = s_a * s_b / comb(n, 2)
    mx = (s_a + s_b) / 2
    print(f"pairs = {comb(n, 2)}; together in both = {s_ij}; same archetype = {s_a}; same position = {s_b}")
    print(f"expected = {exp:.1f}; max = {mx:.1f}; ARI = {(s_ij - exp) / (mx - exp):.4f} "
          f"(sklearn: {adjusted_rand_score(arch['archetype'], arch['pos']):.4f})")
    print(val[val["section"] == "ARI"][["item", "observed ARI", "null mean", "null sd", "null max", "z vs. null",
                                        "p (permutation)"]].to_string(index=False))
    print(f"listed vs. played position: {adjusted_rand_score(arch['pos'], arch['pos_played']):.3f}; "
          f"families vs. archetypes: {adjusted_rand_score(arch['family'], arch['archetype']):.3f}")


@section("2.6.3", "R² on group dummies: all features, held-out descriptors, equivalence with the old ratio")
def s_r2():
    r2 = val[val["section"] == "R2 style feature"].set_index("item")[["listed position", "8 archetypes", "3 families"]]
    print(r2.round(3).to_string())
    held = val[val["section"] == "R2 held-out feature"][["listed position", "8 archetypes", "3 families"]].mean()
    print("mean R², 13 clustering features:", r2.mean().round(3).to_dict())
    print("mean R², 7 held-out features:   ", held.round(3).to_dict())
    diffs = []
    for f in FEAT:
        y, g = raw[f], arch["pos"]
        grand = y.mean()
        ratio = (y.groupby(g).transform("mean").sub(grand) ** 2).sum() / ((y - grand) ** 2).sum()
        diffs.append(abs(ratio - group_r2(y, g)))
    print(f"largest |between/total ratio - R²| over 13 features: {max(diffs):.2e}")


@section("2.6.4", "Confusion matrix of the majority mapping")
def s_cm():
    ct = pd.crosstab(arch["archetype"], arch["pos"])
    pred = arch["archetype"].map(ct.idxmax(axis=1))
    y = arch["pos"]
    tp = ((pred == "C") & (y == "C")).sum()
    print(f"C: predicted {int((pred == 'C').sum())}, actual {int((y == 'C').sum())}, correct {int(tp)}")
    print(pd.DataFrame({"precision": precision_score(y, pred, labels=POS, average=None, zero_division=0),
                        "recall": recall_score(y, pred, labels=POS, average=None, zero_division=0),
                        "F1": f1_score(y, pred, labels=POS, average=None, zero_division=0)}, index=POS)
          .round(3).to_string())
    print(f"accuracy = {accuracy_score(y, pred):.3f}; macro F1 = {f1_score(y, pred, average='macro'):.3f}")
    pur = ct.max(axis=1) / ct.sum(axis=1)
    print(f"Rim-Running Big purity = {pur['Rim-Running Big']:.2f}; size-weighted purity = "
          f"{ct.max(axis=1).sum() / ct.values.sum():.2f}")


@section("2.6.5", "Supervised check (KNN, K = 11, listed position) and all CV results")
def s_cv():
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    s = cross_validate(KNeighborsClassifier(n_neighbors=11), X, arch["pos"], cv=cv, scoring=["accuracy", "f1_macro"])
    print("test fold sizes:", [len(te) for _, te in cv.split(X, arch["pos"])], "| fold accuracies:",
          np.round(s["test_accuracy"], 3).tolist(),
          f"-> {s['test_accuracy'].mean():.3f} ± {s['test_accuracy'].std():.3f}; macro F1 {s['test_f1_macro'].mean():.3f}")
    print(val[val["section"] == "CV"][["item", "setting", "accuracy", "accuracy sd", "macro F1"]].round(3)
          .to_string(index=False))


@section("2.6.6", "Silhouette by labelling")
def s_sil_lab():
    print({k: round(float(silhouette_score(X, arch[c])), 3) for k, c in
           [("listed position", "pos"), ("played position", "pos_played"), ("8 archetypes", "archetype"),
            ("3 families", "family")]})


@section("2.6.7", "Value stats: style, not quality")
def s_value():
    print(val[val["section"] == "R2 value stat"][["item", "listed position", "8 archetypes"]].round(3)
          .to_string(index=False))
    print(nba["bpm"].groupby(arch["archetype"]).agg(["median", "min", "max"]).round(1).to_string())


@section("2.6.8", "Unicorns and border players by position")
def s_unicorns():
    cat = anom["category"]
    print(pd.crosstab(cat, arch["pos"])[POS].to_string())
    print("border-player rate by position (%):",
          (pd.crosstab(cat, arch["pos"], normalize="columns").loc["Border player", POS] * 100).round(1).to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="run only sections whose id starts with this prefix, e.g. 2.4 or 2.6.2")
    args = ap.parse_args()
    for sid, (title, f) in SECTIONS.items():
        if args.only and not sid.startswith(args.only):
            continue
        print(f"\n=== [{sid}] {title} ===")
        f()


if __name__ == "__main__":
    main()
