"""Decision mapping and backtested decision value (Chapter 9, RQ6).

Every table here is computed from the outputs of the other modules on data that lies after the
relevant cut-off, so it shows what each rule *would have* delivered, compared with a baseline.
Revenue is sales revenue (the dataset has no cost or margin).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config
from src.analysis import utils


def _tbl(name: str) -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / f"{name}.csv")


def retention_targeting() -> tuple[pd.DataFrame, dict]:
    tk = _tbl("repeat_topk_targeting")
    best = utils.load_json("repeat_purchase")["best_model_by_cv"]
    rows = []
    for frac, g in tk.groupby("fraction"):
        g = g.set_index("scorer")
        rnd, rec, rfm, mdl = g.loc["random (mean of 1000 draws)"], g.loc["recency_only_baseline"], g.loc["rfm_quintile_baseline"], g.loc[best]
        rows.append({
            "share_contacted": frac, "customers_contacted": int(mdl["contacted"]),
            "model": best,
            "model_precision": mdl["precision"], "model_share_of_repeaters": mdl["share_of_all_repeaters"],
            "model_revenue_captured": mdl["revenue_captured"], "model_share_of_later_revenue": mdl["share_of_later_revenue"],
            "recency_share_of_later_revenue": rec["share_of_later_revenue"],
            "rfm_quintile_share_of_later_revenue": rfm["share_of_later_revenue"],
            "random_share_of_later_revenue": rnd["share_of_later_revenue"],
            "model_vs_random_revenue_ratio": mdl["revenue_captured"] / rnd["revenue_captured"],
            "model_minus_recency_revenue": mdl["revenue_captured"] - rec["revenue_captured"],
            "model_minus_rfm_quintile_revenue": mdl["revenue_captured"] - rfm["revenue_captured"],
        })
    out = pd.DataFrame(rows)
    utils.save_table(out, "decision_retention_targeting")
    return out, out.round(4).to_dict(orient="records")


def segment_targeting() -> tuple[pd.DataFrame, dict]:
    c = _tbl("segmentation_customers")
    total_hold = c["holdout_spend"].sum(); n = len(c); overall_median_m = c["monetary"].median()
    prof = c.groupby("segment").agg(customers=("customer_id", "size"), median_recency_days=("recency_days", "median"),
                                     median_monetary=("monetary", "median"),
                                     later_revenue=("holdout_spend", "sum")).reset_index()
    prof["share_of_customers"] = prof["customers"] / n
    prof["share_of_later_revenue"] = prof["later_revenue"] / total_hold

    def action(r):
        high = r["median_monetary"] >= overall_median_m
        recent = r["median_recency_days"] <= 90
        if high and recent:
            return "Retain and reward: protect the customers that drive revenue"
        if high and not recent:
            return "Win back: personal outreach before the autumn peak"
        if not high and recent:
            return "Grow: cross-sell and bundle suggestions"
        return "Low-cost reactivation only"
    prof["suggested_action"] = prof.apply(action, axis=1)

    # same-size group chosen by the manager-style RFM quintile score (ties broken by past spend)
    ranked = c.sort_values(["baseline_score", "monetary"], ascending=False)
    # the comparison is only meaningful for the top-value segment (S1): "the best group of this size"
    size = int((c["segment"] == "S1").sum())
    comp = [{"segment": "S1",
             "same_size_group_by_rfm_score_share_of_later_revenue": ranked.head(size)["holdout_spend"].sum() / total_hold,
             "random_group_of_same_size_share": size / n}]
    prof = prof.merge(pd.DataFrame(comp), on="segment", how="left")
    utils.save_table(prof, "decision_segments")
    s1 = prof[prof["segment"] == "S1"].iloc[0]
    return prof, {"top_segment_customer_share": float(s1["share_of_customers"]),
                  "top_segment_later_revenue_share": float(s1["share_of_later_revenue"]),
                  "rfm_score_same_size_group_later_revenue_share": float(s1["same_size_group_by_rfm_score_share_of_later_revenue"])}


def forecast_value() -> tuple[pd.DataFrame, dict]:
    mt = _tbl("forecast_metrics")
    allh = mt[mt["horizon"].astype(str) == "all (1-4)"].set_index("model")
    base = allh.loc["seasonal_naive"]
    mean_week = utils.load_json("forecasting")["test_period_revenue"] / (config.N_WEEKS - config.TRAIN_WEEKS)
    out = allh[["rmse", "mae", "mape_pct", "mase"]].copy()
    out["rmse_vs_seasonal_naive_pct"] = (out["rmse"] / base["rmse"] - 1) * 100
    out["mae_vs_seasonal_naive_pct"] = (out["mae"] / base["mae"] - 1) * 100
    out["mae_as_share_of_mean_weekly_revenue"] = out["mae"] / mean_week
    out = out.reset_index()
    utils.save_table(out, "decision_forecast")
    return out, {"mean_weekly_revenue_test_period": float(mean_week),
                 "best_model_by_rmse": str(allh["rmse"].idxmin()),
                 "seasonal_naive_mae": float(base["mae"])}


def run() -> dict:
    utils.setup_style()
    res: dict = {}
    ret_tbl, res["retention_targeting"] = retention_targeting()
    seg_tbl, res["segment_targeting"] = segment_targeting()
    fc_tbl, res["forecast"] = forecast_value()
    res["bundles"] = utils.load_json("basket").get("decision_inputs", {})
    res["hypotheses"] = {
        "H1": utils.load_json("eda")["h1"]["supported"], "H2": utils.load_json("segmentation")["h2"]["supported"],
        "H3": utils.load_json("basket")["h3"]["supported"], "H4a": utils.load_json("forecasting")["h4a"]["supported"],
        "H4b": utils.load_json("repeat_purchase")["h4b"]["supported"]}

    # --- decision map (who decides what, with which result, against which baseline) ---
    r20 = ret_tbl[ret_tbl["share_contacted"].round(2) == 0.2].iloc[0]
    s1 = res["segment_targeting"]; bd = res["bundles"]; h4a = utils.load_json("forecasting")["h4a"]
    dmap = pd.DataFrame([
        {"decision": "Whom to contact first in a retention campaign", "owner": "Marketing manager",
         "analytical_result": f"{r20['model']} repeat-purchase score (top 20% of customers)",
         "baseline": "Recency-only ranking; RFM quintile score; random",
         "measured_outcome": f"{r20['model_share_of_later_revenue']:.1%} of later revenue vs {r20['recency_share_of_later_revenue']:.1%} (recency), "
                             f"{r20['rfm_quintile_share_of_later_revenue']:.1%} (RFM quintiles), {r20['random_share_of_later_revenue']:.1%} (random)"},
        {"decision": "Which customer groups get which action", "owner": "Marketing manager",
         "analytical_result": "K-Means segments S1-S4 (RFM)", "baseline": "RFM quintile score, same group size",
         "measured_outcome": f"Top segment = {s1['top_segment_customer_share']:.1%} of customers and {s1['top_segment_later_revenue_share']:.1%} of later revenue "
                             f"(RFM-score group of same size: {s1['rfm_score_same_size_group_later_revenue_share']:.1%})"},
        {"decision": "Which products to bundle or suggest together", "owner": "Merchandiser",
         "analytical_result": "FP-Growth rules validated in period B", "baseline": "No suggestion (base rate of the suggested product)",
         "measured_outcome": f"Valid rules lift the chance of the suggested product from {bd.get('mean_base_rate_consequent_b', float('nan')):.1%} to "
                             f"{bd.get('mean_hit_rate_valid_rules_b', float('nan')):.1%} on average; "
                             f"{bd.get('share_baskets_with_open_suggestion_b', float('nan')):.1%} of period-B baskets had an open suggestion"},
        {"decision": "How much stock and staff to plan for the next four weeks", "owner": "Purchasing and operations",
         "analytical_result": f"Best tested model: {h4a['selected_model']}", "baseline": "Seasonal naive (same week last year)",
         "measured_outcome": f"4-week-ahead RMSE {h4a['rmse_change_pct']:+.1f}% vs seasonal naive (Diebold-Mariano p = {h4a['p_two_sided']:.2f}); no tested model beat the baseline"},
    ])
    utils.save_table(dmap, "decision_map")

    # --- figure: revenue captured by targeting rule ---------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    cols = [("random_share_of_later_revenue", "Random"), ("recency_share_of_later_revenue", "Recency only"),
            ("rfm_quintile_share_of_later_revenue", "RFM quintile score"), ("model_share_of_later_revenue", "Random forest")]
    x = np.arange(len(ret_tbl)); w = 0.2
    for i, (c, lab) in enumerate(cols):
        ax.bar(x + (i - 1.5) * w, ret_tbl[c], w, label=lab, color=utils.PALETTE[i])
    ax.set_xticks(x); ax.set_xticklabels([f"Top {int(f * 100)}% contacted" for f in ret_tbl["share_contacted"]])
    ax.set_ylabel("Share of later revenue reached"); ax.set_title("Retention targeting: revenue reached by each rule"); ax.legend(fontsize=8)
    utils.save_fig(fig, "fig_decision_targeting")

    utils.save_json(res, "decisions")
    return res
