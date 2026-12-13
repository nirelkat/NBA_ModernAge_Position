"""
Reproduce every worked example and evidence table quoted in SYSTEM_BOOK.md.

The notebooks are the analysis; this script re-derives, from the same data and with the same fixed seeds, the
numbers the System Book uses to explain each method (worked examples, chapters 2-3) and to justify each design
decision (chapter 4). Run it from the repository root after the notebooks have produced data/processed/:

    python scripts/book_evidence.py            # all sections
    python scripts/book_evidence.py --only 4   # sections whose id starts with "4"

Nothing is written to disk; everything is printed.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import skew, kurtosis, spearmanr
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (adjusted_rand_score, silhouette_score, silhouette_samples, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score)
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
arch = pd.read_csv(P / "archetypes.csv")
anom = pd.read_csv(P / "anomalies.csv")
for t in (nba, raw, power, std, arch, anom):
    assert (t["player_id"].values == arch["player_id"].values).all()
names = arch["player"]
X, Z = power[FEAT].values, std[FEAT].values


def idx(player):
    return int(np.where(names == player)[0][0])


def group_r2(y, g):
    y = pd.Series(np.asarray(y, float)); g = pd.Series(np.asarray(g))
    ok = y.notna() & g.notna()
    D = pd.get_dummies(g[ok], drop_first=True).astype(float)
    return r2_score(y[ok], LinearRegression().fit(D, y[ok]).predict(D))


SECTIONS = {}


def section(sid, title):
    def deco(f):
        SECTIONS[sid] = (title, f)
        return f
    return deco


# --------------------------------------------------------------------------------------------- chapter 2
@section("2.2", "Minutes filter")
def s_filter():
    print("players in the merged file:", len(full_raw), "| with mp >= 500:", (full_raw["mp"] >= 500).sum())
    low = full_raw[full_raw["mp"] < 500]
    print("most extreme BLK% below the cut:")
    print(low.nlargest(3, "blk_percent")[["player", "g", "mp", "blk_percent"]].to_string(index=False))


@section("2.3", "Engineered features (worked example: Josh Green)")
def s_features():
    i = idx("Josh Green")
    r = nba.iloc[i]
    print(f"x3p_ar = {r['x3p_ar']:.3f}, corner share of 3PA = {r['percent_corner_3s_of_3pa']:.3f} "
          f"-> corner3_rate = {r['x3p_ar'] * r['percent_corner_3s_of_3pa']:.3f} (stored: {raw.loc[i, 'corner3_rate']:.3f})")
    print(f"10-16 ft = {r['percent_fga_from_x10_16_range']:.3f}, 16 ft-3P = {r['percent_fga_from_x16_3p_range']:.3f} "
          f"-> mid_share = {raw.loc[i, 'mid_share']:.3f}; rim_share = {raw.loc[i, 'rim_share']:.3f}")


@section("2.4", "Variance inflation factor")
def s_vif():
    def vif(frame):
        return pd.Series(np.diag(np.linalg.pinv(np.corrcoef(frame.values, rowvar=False))), index=frame.columns)
    zones = ["percent_fga_from_x0_3_range", "percent_fga_from_x3_10_range", "percent_fga_from_x10_16_range",
             "percent_fga_from_x16_3p_range"]
    naive = nba[[f for f in FEAT if f not in ("rim_share", "mid_share", "corner3_rate")]].copy()
    naive["corner3_rate"] = raw["corner3_rate"]
    naive = pd.concat([naive, nba[zones]], axis=1)
    v_naive, v_sel = vif(naive), vif(raw[FEAT])
    print(f"naive set (all five zones): max VIF = {v_naive.max():,.0f}")
    print(f"selected 13 features: max VIF = {v_sel.max():.1f} ({v_sel.idxmax()}); "
          f"R² of rim_share on the other 12 = {1 - 1 / v_sel['rim_share']:.3f}")


@section("2.5", "Scaling (worked example: Dwight Powell, free-throw rate)")
def s_scaling():
    i = idx("Dwight Powell")
    x = raw["f_tr"]
    print(f"raw f_tr = {x[i]:.3f}; mean = {x.mean():.3f}; sd (population) = {x.std(ddof=0):.3f} "
          f"-> z = {(x[i] - x.mean()) / x.std(ddof=0):+.2f} (stored standardised: {std.loc[i, 'f_tr']:+.2f})")
    pt = PowerTransformer(method="yeo-johnson").fit(raw[["f_tr"]])
    print(f"Yeo-Johnson lambda for f_tr = {pt.lambdas_[0]:.3f}; Powell after the power transform = "
          f"{power.loc[i, 'f_tr']:+.2f}; skew raw {skew(x):.2f} -> power {skew(power['f_tr']):.2f}")


@section("2.6", "PCA and parallel analysis (worked example: Nikola Jokić)")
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
    sc = pd.read_csv(P / "pca_scores.csv")
    i = idx("Nikola Jokić")
    print("Jokić PC1..PC3 =", sc.loc[i, ["PC1", "PC2", "PC3"]].round(2).to_dict())


@section("2.7", "k-means, silhouette and border players (worked example: Jalen Brunson)")
def s_kmeans():
    lab = arch["archetype"].values
    i = idx("Jalen Brunson")
    d = np.linalg.norm(X - X[i], axis=1)
    own = lab[i]
    a = d[(lab == own) & (np.arange(len(X)) != i)].mean()
    others = {g: d[lab == g].mean() for g in np.unique(lab) if g != own}
    nearest = min(others, key=others.get)
    b = others[nearest]
    print(f"own archetype = {own}; a = {a:.3f}; nearest other = {nearest}; b = {b:.3f}; "
          f"s = (b - a)/max(a, b) = {(b - a) / max(a, b):.3f} (stored: {arch.loc[i, 'silhouette']:.3f})")
    print("border players (s < 0.05):", int(arch["border_player"].sum()), "of", len(arch))


@section("2.8", "DBSCAN noise persistence (worked example: Dwight Powell)")
def s_eps():
    D = cdist(Z, Z)
    kd = np.sort(D, axis=1)[:, 5]                          # min_samples = 6, column 0 is the player itself
    via = np.maximum(D, kd[None, :]); np.fill_diagonal(via, np.inf)
    eps_exit = np.minimum(kd, via.min(axis=1))
    i = idx("Dwight Powell")
    q = via[i].argmin()
    print(f"k-dist(Powell) = {kd[i]:.3f}; best link: {names[q]} with d = {D[i, q]:.3f}, k-dist = {kd[q]:.3f} "
          f"-> eps-exit = {eps_exit[i]:.3f} (stored: {anom.loc[i, 'eps_exit']:.3f})")
    for e in (eps_exit[i] - 0.01, eps_exit[i] + 0.01):
        lab = DBSCAN(eps=e, min_samples=6).fit_predict(Z)
        print(f"  sklearn DBSCAN at eps = {e:.3f}: Powell is {'noise' if lab[i] == -1 else 'in a cluster'}")


@section("2.9", "Distance to centroid, z-scores and anomaly score (worked example: Dwight Powell)")
def s_anom():
    i = idx("Dwight Powell")
    r = anom.iloc[i]
    rk = lambda c: anom[c].rank(pct=True)[i]
    print(f"eps_exit {r['eps_exit']:.3f} (rank {rk('eps_exit'):.3f}), dist_to_centroid {r['dist_to_centroid']:.3f} "
          f"(rank {rk('dist_to_centroid'):.3f}), max|z| {r['max_abs_z']:.2f} on {r['max_z_feature']} "
          f"(rank {rk('max_abs_z'):.3f})")
    print(f"anomaly score = mean of ranks = {(rk('eps_exit') + rk('dist_to_centroid') + rk('max_abs_z')) / 3:.4f} "
          f"(stored {r['anomaly_score']:.4f}); top-5% cut = {np.quantile(anom['anomaly_score'], 0.95):.4f}")
    print("categories:", anom["category"].value_counts().to_dict())


# --------------------------------------------------------------------------------------------- chapter 3
@section("3.1", "Adjusted Rand Index by hand (8 archetypes vs. listed position)")
def s_ari():
    from math import comb
    ct = pd.crosstab(arch["archetype"], arch["pos"]).values
    n = ct.sum()
    s_ij = sum(comb(int(v), 2) for v in ct.ravel())
    s_a = sum(comb(int(v), 2) for v in ct.sum(axis=1))
    s_b = sum(comb(int(v), 2) for v in ct.sum(axis=0))
    exp = s_a * s_b / comb(int(n), 2)
    mx = (s_a + s_b) / 2
    print(f"pairs of players = {comb(int(n), 2)}; together in both = {s_ij}; same archetype = {s_a}; "
          f"same position = {s_b}")
    print(f"expected by chance = {exp:.1f}; max = {mx:.1f}; ARI = ({s_ij} - {exp:.1f}) / ({mx:.1f} - {exp:.1f}) = "
          f"{(s_ij - exp) / (mx - exp):.4f} (sklearn: {adjusted_rand_score(arch['archetype'], arch['pos']):.4f})")
    v = pd.read_csv(P / "validation_summary.csv")
    print(v[v["section"] == "ARI"][["item", "observed ARI", "null mean", "null sd", "null max", "z vs. null",
                                    "p (permutation)"]].to_string(index=False))


@section("3.2", "R² on group dummies by hand (USG% by listed position)")
def s_r2():
    y, g = raw["usg_percent"], arch["pos"]
    m = y.groupby(g).agg(["count", "mean"]).loc[POS]
    grand = y.mean()
    ss_b = (m["count"] * (m["mean"] - grand) ** 2).sum()
    ss_t = ((y - grand) ** 2).sum()
    print(m.round(2).T.to_string())
    print(f"grand mean = {grand:.2f}; between SS = {ss_b:.1f}; total SS = {ss_t:.1f}; "
          f"ratio = {ss_b / ss_t:.4f}; LinearRegression on dummies R² = {group_r2(y, g):.4f}")
    print(f"same feature, 8 archetypes: R² = {group_r2(y, arch['archetype']):.4f}")
    print("mean R² over the 13 features:",
          {k: round(float(np.mean([group_r2(raw[f], arch[c]) for f in FEAT])), 3)
           for k, c in [("listed position", "pos"), ("3 families", "family"), ("8 archetypes", "archetype")]})


@section("3.3", "Confusion matrix of the majority mapping")
def s_cm():
    ct = pd.crosstab(arch["archetype"], arch["pos"])
    pred = arch["archetype"].map(ct.idxmax(axis=1))
    y = arch["pos"]
    print("majority mapping:", ct.idxmax(axis=1).to_dict())
    tp = ((pred == "C") & (y == "C")).sum()
    print(f"C: predicted {int((pred == 'C').sum())}, actual {int((y == 'C').sum())}, correct {int(tp)}")
    print(pd.DataFrame({"precision": precision_score(y, pred, labels=POS, average=None, zero_division=0),
                        "recall": recall_score(y, pred, labels=POS, average=None, zero_division=0),
                        "F1": f1_score(y, pred, labels=POS, average=None, zero_division=0)}, index=POS)
          .round(3).to_string())
    print(f"accuracy = {accuracy_score(y, pred):.3f}; macro F1 = {f1_score(y, pred, average='macro'):.3f}")


@section("3.4", "Stratified cross-validation (KNN, K = 11, listed position)")
def s_cv():
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    s = cross_validate(KNeighborsClassifier(n_neighbors=11), X, arch["pos"], cv=cv, scoring=["accuracy", "f1_macro"])
    print("fold accuracies:", np.round(s["test_accuracy"], 3).tolist(),
          f"-> mean {s['test_accuracy'].mean():.3f} ± {s['test_accuracy'].std():.3f}; "
          f"macro F1 {s['test_f1_macro'].mean():.3f}")
    print("fold sizes (test):", [len(te) for _, te in cv.split(X, arch["pos"])])
    v = pd.read_csv(P / "validation_summary.csv")
    print(v[v["section"] == "CV"][["item", "setting", "accuracy", "accuracy sd", "macro F1"]].round(3)
          .to_string(index=False))


@section("3.5", "Silhouette by labelling")
def s_sil():
    print({k: round(silhouette_score(X, arch[c]), 3) for k, c in
           [("listed position", "pos"), ("played position", "pos_played"), ("8 archetypes", "archetype"),
            ("3 families", "family")]})


# --------------------------------------------------------------------------------------------- chapter 4
@section("4.1", "Scaler choice (13 selected features)")
def s_scalers():
    Xr = raw[FEAT]
    sc = {"Standard": StandardScaler(), "Power (Yeo-Johnson)": PowerTransformer(method="yeo-johnson"),
          "Quantile (normal)": QuantileTransformer(n_quantiles=len(Xr), output_distribution="normal",
                                                   random_state=0)}
    rows = {}
    for n, s in sc.items():
        A = pd.DataFrame(s.fit_transform(Xr), columns=FEAT)
        sq = (A ** 2).sum(axis=1)
        rows[n] = {"mean |skew|": A.apply(skew).abs().mean(), "mean excess kurtosis": A.apply(kurtosis).mean(),
                   "max |z|": A.abs().values.max(),
                   "spread share of top 5%": sq.nlargest(int(round(0.05 * len(A)))).sum() / sq.sum()}
    print(pd.DataFrame(rows).T.round(3).to_string())


@section("4.2", "Choosing k (k-means, n_init = 50, 30 bootstrap refits per k)")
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


@section("4.3", "Anomaly space: standardised vs. power-transformed features")
def s_space():
    lab = arch["archetype"]
    def score(F, ms=6):
        D = cdist(F, F); kd = np.sort(D, axis=1)[:, ms - 1]
        v = np.maximum(D, kd[None, :]); np.fill_diagonal(v, np.inf)
        ee = np.minimum(kd, v.min(axis=1))
        c = pd.DataFrame(F).groupby(lab).mean()
        dc = np.linalg.norm(F - c.loc[lab].values, axis=1)
        rk = lambda a: pd.Series(a).rank(pct=True).values
        return (rk(ee) + rk(dc) + rk(np.abs(F).max(axis=1))) / 3
    base = score(Z)
    k = int((anom["category"].isin(["Statistical unicorn", "Unique hybrid"])).sum())
    top = set(np.argsort(-base)[:k])
    for lbl, F, ms in [("min_samples = 4", Z, 4), ("min_samples = 10", Z, 10), ("power-transformed", X, 6)]:
        alt = score(F, ms)
        alt_top = set(np.argsort(-alt)[:k])
        print(f"{lbl:18s} Spearman {spearmanr(base, alt)[0]:.3f} | top-{k} overlap {len(top & alt_top)}")
    alt = score(X)
    print("dropped by the power space:", sorted(names[list(top - set(np.argsort(-alt)[:k]))]))


@section("4.4", "Variance explained: the old between/total ratio equals R² on dummies")
def s_eta():
    diffs = []
    for f in FEAT:
        y = raw[f]; g = arch["pos"]
        grand = y.mean()
        ratio = (y.groupby(g).transform("mean").sub(grand) ** 2).sum() / ((y - grand) ** 2).sum()
        diffs.append(abs(ratio - group_r2(y, g)))
    print(f"largest |between/total ratio - R²| over 13 features: {max(diffs):.2e}")


@section("4.5", "Validation design: what each tool adds (from validation_summary.csv)")
def s_val():
    v = pd.read_csv(P / "validation_summary.csv")
    print(v[v["section"] == "silhouette"][["item", "silhouette"]].round(3).to_string(index=False))
    held = v[v["section"] == "R2 held-out feature"][["listed position", "8 archetypes", "3 families"]].mean()
    style = v[v["section"] == "R2 style feature"][["listed position", "8 archetypes", "3 families"]].mean()
    print("mean R², 13 clustering features:", style.round(3).to_dict())
    print("mean R², 7 held-out features:  ", held.round(3).to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="run only sections whose id starts with this prefix, e.g. 2 or 4.2")
    args = ap.parse_args()
    for sid, (title, f) in SECTIONS.items():
        if args.only and not sid.startswith(args.only):
            continue
        print(f"\n=== [{sid}] {title} ===")
        f()


if __name__ == "__main__":
    main()
