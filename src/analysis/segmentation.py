"""Customer segmentation (Chapter 6): RFM + K-Means, tested on later spend (H2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from src import config, db
from src.analysis import utils


def _fit(X: np.ndarray, k: int, seed: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)


def _rfm_scores(df: pd.DataFrame) -> pd.Series:
    """Manager-style baseline: quintile scores 1-5 for R (reversed), F and M, summed (3-15)."""
    r = pd.qcut(df["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    f = pd.qcut(df["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    m = pd.qcut(df["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    return r + f + m


def load_customers() -> pd.DataFrame:
    """RFM at the segmentation cut-off and spend in the following 13 weeks (zero if no purchase)."""
    feats = db.query_df("SELECT customer_id, recency_days, frequency, monetary FROM analytics.fn_customer_features(:c)",
                        {"c": config.CUTOFF_SEGMENTATION})
    spend = db.query_df("SELECT customer_id, window_spend FROM analytics.fn_window_spend(:c, :d)",
                        {"c": config.CUTOFF_SEGMENTATION, "d": config.LABEL_WINDOW_DAYS})
    df = feats.merge(spend, on="customer_id", how="left")
    df["holdout_spend"] = df["window_spend"].fillna(0.0).astype(float)
    df = df.drop(columns="window_spend")
    for c in ("monetary",):
        df[c] = df[c].astype(float)
    return df


def run() -> dict:
    utils.setup_style()
    df = load_customers()
    X = StandardScaler().fit_transform(np.log1p(df[["recency_days", "frequency", "monetary"]].to_numpy(dtype=float)))
    res: dict = {"cutoff": str(config.CUTOFF_SEGMENTATION.date()), "customers": int(len(df)),
                 "holdout_window_days": config.LABEL_WINDOW_DAYS}

    # --- choose k (silhouette + elbow; at least three segments) ---------------
    rows = []
    for k in config.K_RANGE:
        km = _fit(X, k, config.SEED)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    ksel = pd.DataFrame(rows)
    utils.save_table(ksel, "segmentation_k_selection")
    eligible = ksel[ksel["k"] >= config.K_MIN_SELECT]
    k = int(eligible.loc[eligible["silhouette"].idxmax(), "k"])
    res["k_selection"] = {"chosen_k": k, "silhouette_at_chosen_k": float(ksel.loc[ksel["k"] == k, "silhouette"].iloc[0]),
                          "best_k_overall": int(ksel.loc[ksel["silhouette"].idxmax(), "k"]),
                          "best_silhouette_overall": float(ksel["silhouette"].max()),
                          "rule": f"highest silhouette among k >= {config.K_MIN_SELECT}"}

    # --- final model and stability -------------------------------------------
    final = _fit(X, k, config.SEED)
    labels = final.labels_
    aris = [adjusted_rand_score(labels, _fit(X, k, config.SEED + 1 + i).labels_) for i in range(config.N_SEEDS_STABILITY)]
    res["stability"] = {"seeds": config.N_SEEDS_STABILITY, "mean_ari_vs_reference": float(np.mean(aris)),
                        "min_ari_vs_reference": float(np.min(aris))}

    # --- rank segments by median monetary value (S1 = most valuable) ----------
    df["cluster"] = labels
    order = df.groupby("cluster")["monetary"].median().sort_values(ascending=False).index.tolist()
    mapping = {c: f"S{i + 1}" for i, c in enumerate(order)}
    df["segment"] = df["cluster"].map(mapping)
    df["baseline_score"] = _rfm_scores(df)

    total_monetary = df["monetary"].sum()
    total_holdout = df["holdout_spend"].sum()
    prof = df.groupby("segment").agg(
        customers=("customer_id", "size"),
        median_recency_days=("recency_days", "median"), median_frequency=("frequency", "median"),
        median_monetary=("monetary", "median"), mean_monetary=("monetary", "mean"),
        share_of_past_revenue=("monetary", lambda s: s.sum() / total_monetary),
        mean_holdout_spend=("holdout_spend", "mean"), median_holdout_spend=("holdout_spend", "median"),
        share_of_holdout_revenue=("holdout_spend", lambda s: s.sum() / total_holdout),
        share_bought_in_holdout=("holdout_spend", lambda s: float((s > 0).mean())),
    ).reset_index()
    prof["share_of_customers"] = prof["customers"] / len(df)
    prof = prof.sort_values("segment")
    utils.save_table(prof, "segment_profile")
    utils.save_table(df.drop(columns="cluster"), "segmentation_customers")

    # --- H2: Kruskal-Wallis on holdout spend ----------------------------------
    groups = [g["holdout_spend"].to_numpy() for _, g in df.groupby("segment")]
    H, p = stats.kruskal(*groups)
    n = len(df)
    eps2 = float((H - k + 1) / (n - k))
    pairs = []
    names = sorted(df["segment"].unique())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = df.loc[df["segment"] == names[i], "holdout_spend"]; b = df.loc[df["segment"] == names[j], "holdout_spend"]
            u, pu = stats.mannwhitneyu(a, b, alternative="two-sided")
            pairs.append({"segment_a": names[i], "segment_b": names[j], "u": u, "p_raw": pu})
    pw = pd.DataFrame(pairs)
    pw["p_holm"] = multipletests(pw["p_raw"], method="holm")[1]
    pw["significant_5pct"] = pw["p_holm"] < 0.05
    utils.save_table(pw, "segment_pairwise_tests")
    res["h2"] = {"kruskal_h": float(H), "p_value": float(p), "epsilon_squared": eps2, "n": int(n), "k": k,
                 "pairs_significant": int(pw["significant_5pct"].sum()), "pairs_total": int(len(pw)),
                 "supported": bool(p < 0.05),
                 "rule": "supported if Kruskal-Wallis p < 0.05 on spend in the 13 weeks after the cut-off"}

    # --- sensitivity: without the top 1% of customers by monetary value -------
    keep = df["monetary"] <= df["monetary"].quantile(0.99)
    Xt = StandardScaler().fit_transform(np.log1p(df.loc[keep, ["recency_days", "frequency", "monetary"]].to_numpy(dtype=float)))
    kt = _fit(Xt, k, config.SEED)
    res["sensitivity_without_top1pct"] = {
        "customers_kept": int(keep.sum()), "silhouette": float(silhouette_score(Xt, kt.labels_)),
        "ari_vs_full_model_on_kept_customers": float(adjusted_rand_score(labels[keep.to_numpy()], kt.labels_)),
    }
    res["segments"] = prof.round(4).to_dict(orient="records")

    # --- figures --------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3))
    axes[0].plot(ksel["k"], ksel["inertia"], marker="o", color=utils.PALETTE[0]); axes[0].set_title("Elbow curve")
    axes[0].set_xlabel("Number of clusters k"); axes[0].set_ylabel("Within-cluster sum of squares")
    axes[1].plot(ksel["k"], ksel["silhouette"], marker="o", color=utils.PALETTE[1]); axes[1].set_title("Silhouette coefficient")
    axes[1].axvline(k, ls="--", color="grey"); axes[1].set_xlabel("Number of clusters k")
    utils.save_fig(fig, "fig_segmentation_k_selection")

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for i, s in enumerate(names):
        d = df[df["segment"] == s]
        ax.scatter(np.log1p(d["frequency"]), np.log1p(d["monetary"]), s=6, alpha=0.5, color=utils.PALETTE[i % 8], label=s)
    ax.set_xlabel("log(1 + frequency)"); ax.set_ylabel("log(1 + monetary value)"); ax.legend(markerscale=3, title="Segment")
    ax.set_title("Customer segments in frequency-monetary space")
    utils.save_fig(fig, "fig_segments_scatter")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    data = [np.log1p(df.loc[df["segment"] == s, "holdout_spend"]) for s in names]
    ax.boxplot(data, tick_labels=names, showfliers=False)
    ax.set_ylabel("log(1 + spend in the following 13 weeks)"); ax.set_xlabel("Segment (S1 = highest past value)")
    ax.set_title("Later spend by segment")
    utils.save_fig(fig, "fig_segments_holdout_spend")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    w = 0.38; x = np.arange(len(prof))
    ax.bar(x - w / 2, prof["share_of_customers"], w, label="Share of customers", color=utils.PALETTE[5])
    ax.bar(x + w / 2, prof["share_of_holdout_revenue"], w, label="Share of later revenue", color=utils.PALETTE[0])
    ax.set_xticks(x); ax.set_xticklabels(prof["segment"]); ax.legend(); ax.set_title("Customers versus later revenue by segment")
    utils.save_fig(fig, "fig_segments_shares")

    utils.save_json(res, "segmentation")
    return res
