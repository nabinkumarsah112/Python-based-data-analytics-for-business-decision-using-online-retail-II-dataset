"""Repeat-purchase prediction (Chapter 8): logistic regression and random forest vs recency baseline (H4b).

Train: features before 6 Jun 2011, label = bought in the following 91 days.
Test:  features before 5 Sep 2011, label = bought in the following 91 days.
Hyperparameters are tuned by stratified 5-fold cross-validation on the training cut-off only; the
test cut-off is scored once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config, db
from src.analysis import segmentation, utils

FEATURES = ["recency_days", "frequency", "monetary", "tenure_days", "purchases_last_90d",
            "avg_basket_value", "avg_basket_items", "return_rate", "n_products", "is_uk"]
LOG_COLS = ["recency_days", "frequency", "monetary", "tenure_days", "purchases_last_90d",
            "avg_basket_value", "avg_basket_items", "n_products"]


def _log_cols(X):
    X = pd.DataFrame(X, columns=FEATURES).copy()
    X[LOG_COLS] = np.log1p(X[LOG_COLS].clip(lower=0))
    X["return_rate"] = X["return_rate"].clip(0, 1)
    return X


def build_dataset(cutoff) -> pd.DataFrame:
    feats = db.query_df("SELECT * FROM analytics.fn_customer_features(:c)", {"c": cutoff})
    spend = db.query_df("SELECT customer_id, window_spend FROM analytics.fn_window_spend(:c, :d)",
                        {"c": cutoff, "d": config.LABEL_WINDOW_DAYS})
    df = feats.merge(spend, on="customer_id", how="left")
    df["window_spend"] = df["window_spend"].fillna(0.0).astype(float)
    df["label"] = (df["window_spend"] > 0).astype(int)
    for c in FEATURES:
        df[c] = df[c].astype(float)
    df["return_rate"] = df["return_rate"].fillna(0.0)
    return df


def topk_table(df: pd.DataFrame, scores: dict[str, np.ndarray], rng: np.random.Generator) -> pd.DataFrame:
    n = len(df); total_pos = df["label"].sum(); total_rev = df["window_spend"].sum()
    rows = []
    for frac in config.TOP_K_FRACTIONS:
        k = int(round(frac * n))
        for name, s in scores.items():
            idx = np.argsort(-s, kind="stable")[:k]
            rows.append({"fraction": frac, "scorer": name, "contacted": k,
                         "repeat_purchasers_captured": int(df["label"].to_numpy()[idx].sum()),
                         "precision": float(df["label"].to_numpy()[idx].mean()),
                         "share_of_all_repeaters": float(df["label"].to_numpy()[idx].sum() / total_pos),
                         "revenue_captured": float(df["window_spend"].to_numpy()[idx].sum()),
                         "share_of_later_revenue": float(df["window_spend"].to_numpy()[idx].sum() / total_rev)})
        # random targeting: average of 1000 random draws
        pos, rev = [], []
        for _ in range(1000):
            idx = rng.choice(n, size=k, replace=False)
            pos.append(df["label"].to_numpy()[idx].sum()); rev.append(df["window_spend"].to_numpy()[idx].sum())
        rows.append({"fraction": frac, "scorer": "random (mean of 1000 draws)", "contacted": k,
                     "repeat_purchasers_captured": float(np.mean(pos)), "precision": float(np.mean(pos) / k),
                     "share_of_all_repeaters": float(np.mean(pos) / total_pos),
                     "revenue_captured": float(np.mean(rev)), "share_of_later_revenue": float(np.mean(rev) / total_rev)})
    return pd.DataFrame(rows)


def run() -> dict:
    utils.setup_style()
    rng = np.random.default_rng(config.SEED)
    train = build_dataset(config.CUTOFF_TRAIN)
    test = build_dataset(config.CUTOFF_TEST)
    Xtr, ytr = train[FEATURES], train["label"].to_numpy()
    Xte, yte = test[FEATURES], test["label"].to_numpy()
    res: dict = {
        "train": {"cutoff": str(config.CUTOFF_TRAIN.date()), "customers": int(len(train)), "repeat_rate": float(ytr.mean())},
        "test": {"cutoff": str(config.CUTOFF_TEST.date()), "customers": int(len(test)), "repeat_rate": float(yte.mean())},
        "label_window_days": config.LABEL_WINDOW_DAYS, "features": FEATURES,
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    lr = GridSearchCV(
        Pipeline([("log", FunctionTransformer(_log_cols)), ("scale", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=2000, random_state=config.SEED))]),
        {"clf__C": [0.01, 0.1, 1, 10]}, scoring="roc_auc", cv=cv, n_jobs=-1)
    rf = GridSearchCV(
        RandomForestClassifier(n_estimators=300, random_state=config.SEED, n_jobs=1),
        {"max_depth": [4, 8, None], "min_samples_leaf": [5, 20]}, scoring="roc_auc", cv=cv, n_jobs=-1)
    lr.fit(Xtr, ytr); rf.fit(Xtr, ytr)
    res["cv"] = {"logistic_regression": {"best_params": lr.best_params_, "cv_auc": float(lr.best_score_)},
                 "random_forest": {"best_params": rf.best_params_, "cv_auc": float(rf.best_score_)}}
    best_name = "random_forest" if rf.best_score_ >= lr.best_score_ else "logistic_regression"
    res["best_model_by_cv"] = best_name

    # --- single scoring of the test cut-off ------------------------------------------
    s_lr = lr.predict_proba(Xte)[:, 1]; s_rf = rf.predict_proba(Xte)[:, 1]
    s_rec = -Xte["recency_days"].to_numpy()                       # recency-only baseline
    s_rfm = segmentation._rfm_scores(test).to_numpy().astype(float)  # manager-style RFM quintile score
    scores = {"logistic_regression": s_lr, "random_forest": s_rf, "recency_only_baseline": s_rec, "rfm_quintile_baseline": s_rfm}
    s_best = scores[best_name]

    rows = []
    for name, s in scores.items():
        row = {"scorer": name, "auc": float(roc_auc_score(yte, s))}
        if name in ("logistic_regression", "random_forest"):
            pred = (s >= 0.5).astype(int)
            row.update({"precision_at_0.5": float(precision_score(yte, pred, zero_division=0)),
                        "recall_at_0.5": float(recall_score(yte, pred)), "f1_at_0.5": float(f1_score(yte, pred))})
        rows.append(row)
    mt = pd.DataFrame(rows)
    utils.save_table(mt, "repeat_model_metrics")

    # --- paired bootstrap of the AUC (customers resampled) --------------------------------
    n = len(yte); boot = {k: [] for k in ("best", "recency", "rfm", "diff_recency", "diff_rfm")}
    for _ in range(config.N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        yb = yte[idx]
        if yb.min() == yb.max():
            continue
        a_best = roc_auc_score(yb, s_best[idx]); a_rec = roc_auc_score(yb, s_rec[idx]); a_rfm = roc_auc_score(yb, s_rfm[idx])
        boot["best"].append(a_best); boot["recency"].append(a_rec); boot["rfm"].append(a_rfm)
        boot["diff_recency"].append(a_best - a_rec); boot["diff_rfm"].append(a_best - a_rfm)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    auc_best = float(roc_auc_score(yte, s_best)); auc_rec = float(roc_auc_score(yte, s_rec))
    res["h4b"] = {
        "best_model": best_name, "auc_best": auc_best, "auc_best_ci95": ci(boot["best"]),
        "auc_recency_baseline": auc_rec, "auc_recency_ci95": ci(boot["recency"]),
        "auc_rfm_quintile_baseline": float(roc_auc_score(yte, s_rfm)),
        "auc_difference_vs_recency": auc_best - auc_rec, "auc_difference_ci95": ci(boot["diff_recency"]),
        "auc_difference_vs_rfm": auc_best - float(roc_auc_score(yte, s_rfm)), "auc_difference_vs_rfm_ci95": ci(boot["diff_rfm"]),
        "threshold": config.AUC_THRESHOLD, "bootstrap_resamples": int(len(boot["best"])),
        "supported": bool(auc_best >= config.AUC_THRESHOLD and ci(boot["diff_recency"])[0] > 0),
        "rule": "supported if the best model's AUC >= 0.70 and the 95% bootstrap interval of its AUC difference from the recency-only baseline lies above zero",
    }
    # also report the other model so the reader sees both
    other = {"logistic_regression": s_lr, "random_forest": s_rf}
    res["auc_all_models"] = {k: float(roc_auc_score(yte, v)) for k, v in other.items()}

    tk = topk_table(test.assign(label=yte), scores, rng)
    utils.save_table(tk, "repeat_topk_targeting")
    res["topk"] = tk.round(4).to_dict(orient="records")

    # --- importance -------------------------------------------------------------------------
    imp = pd.DataFrame({"feature": FEATURES, "rf_importance": rf.best_estimator_.feature_importances_,
                        "lr_standardised_coefficient": lr.best_estimator_.named_steps["clf"].coef_[0]})
    utils.save_table(imp.sort_values("rf_importance", ascending=False), "repeat_feature_importance")

    scored = test[["customer_id", "recency_days", "frequency", "monetary", "window_spend", "label"]].copy()
    scored["score_best_model"] = s_best; scored["score_logistic"] = s_lr; scored["score_random_forest"] = s_rf
    scored["score_recency"] = s_rec; scored["score_rfm_quintile"] = s_rfm
    utils.save_table(scored, "repeat_test_scores")

    # --- figures ------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4.4))
    for i, (name, s) in enumerate(scores.items()):
        fpr, tpr, _ = roc_curve(yte, s)
        ax.plot(fpr, tpr, color=utils.PALETTE[i], label=f"{name.replace('_', ' ')} (AUC {roc_auc_score(yte, s):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test cut-off (5 Sep 2011)"); ax.legend(fontsize=7.5, loc="lower right")
    utils.save_fig(fig, "fig_repeat_roc")

    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    base = yte.sum()
    for i, (name, s) in enumerate(scores.items()):
        order = np.argsort(-s, kind="stable"); cum = np.cumsum(yte[order]) / base
        ax.plot(np.arange(1, n + 1) / n, cum, color=utils.PALETTE[i], label=name.replace("_", " "))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="random"); ax.set_xlabel("Share of customers contacted (highest score first)")
    ax.set_ylabel("Share of repeat purchasers reached"); ax.set_title("Cumulative gains"); ax.legend(fontsize=7.5)
    utils.save_fig(fig, "fig_repeat_gains")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    t = imp.sort_values("rf_importance")
    ax.barh(t["feature"], t["rf_importance"], color=utils.PALETTE[0]); ax.set_title("Random forest feature importance")
    utils.save_fig(fig, "fig_repeat_importance")

    utils.save_json(res, "repeat_purchase")
    return res
