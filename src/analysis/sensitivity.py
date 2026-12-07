"""Sensitivity analysis (Chapter 8): forecast comparison without orders that were reversed within a day.

Some invoices are cancelled in full (same customer, product and quantity) on the day they are placed. They
count as sales in the primary analysis, because returns are reported separately. This module removes them from
the daily and weekly revenue series and repeats the forecasting comparison with the model variants that were
selected on weeks 1-78 in the primary run (no re-tuning). The primary result is not changed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, db
from src.analysis import forecasting, utils


def reversed_invoices() -> pd.DataFrame:
    """Invoices in the study window whose every line is reversed by a cancellation within one day."""
    s = db.query_df("SELECT invoice, invoice_date, customer_id, stock_code, quantity, line_revenue FROM analytics.v_sales")
    s["line_revenue"] = s["line_revenue"].astype(float)
    r = db.query_df("SELECT customer_id, stock_code, quantity, invoice_date FROM clean.return_lines")
    r = r.assign(rq=-r["quantity"], rd=r["invoice_date"].dt.normalize())[["customer_id", "stock_code", "rq", "rd"]]
    s["sd"] = s["invoice_date"].dt.normalize()
    m = s.dropna(subset=["customer_id"]).merge(r, left_on=["customer_id", "stock_code", "quantity"],
                                               right_on=["customer_id", "stock_code", "rq"])
    m = m[(m["rd"] >= m["sd"]) & (m["rd"] <= m["sd"] + pd.Timedelta(days=1))].drop_duplicates(["invoice", "stock_code"])
    lines = s.groupby("invoice").size()
    matched = m.groupby("invoice").size()
    full = matched[matched == lines.reindex(matched.index)].index
    inv = s[s["invoice"].isin(full)].groupby("invoice").agg(
        day=("sd", "min"), value=("line_revenue", "sum"), customer_id=("customer_id", "max")).reset_index()
    return inv


def run() -> dict:
    inv = reversed_invoices()
    total = float(db.scalar("SELECT SUM(line_revenue) FROM analytics.v_sales"))
    weekly, d = forecasting.load_series()
    y = weekly["sales_revenue"].to_numpy().copy()
    d = d.copy()
    origin = pd.Timestamp(config.WEEK_ORIGIN)
    removed_by_week = np.zeros(len(y))
    for _, row in inv.iterrows():
        day_idx = (pd.Timestamp(row["day"]) - origin).days
        if 0 <= day_idx < len(d):
            d[day_idx] -= row["value"]
            y[day_idx // 7] -= row["value"]
            removed_by_week[day_idx // 7] += row["value"]
    weekly = weekly.assign(sales_revenue=y)

    primary = utils.load_json("forecasting")
    reg, hw = primary["tuning"]["regression_variant"], primary["tuning"]["holt_winters_variant"]
    names = ["naive", "moving_average_4w", "seasonal_naive", reg, hw]
    models = forecasting.make_models(weekly, y, d)
    scale = float(np.mean(np.abs(np.diff(y[:config.TRAIN_WEEKS]))))
    test = forecasting.rolling_origin(models, names, config.TRAIN_WEEKS, len(y) - forecasting.H, weekly, y)

    rows = []
    for name, g in test.groupby("model"):
        rows.append({"model": name, **forecasting.metrics(g, scale)})
    mt = pd.DataFrame(rows).set_index("model").loc[names].reset_index()
    utils.save_table(mt, "sensitivity_forecast_metrics")

    dm_rows = []
    for name in [reg, hw, "moving_average_4w", "naive"]:
        for h in (1, 4):
            m_ = test[(test["model"] == name) & (test["horizon"] == h)].sort_values("origin_week")
            b_ = test[(test["model"] == "seasonal_naive") & (test["horizon"] == h)].sort_values("origin_week")
            dm = forecasting.diebold_mariano(m_["error"].to_numpy(), b_["error"].to_numpy(), h)
            rm, rb = float(np.sqrt(np.mean(m_["error"] ** 2))), float(np.sqrt(np.mean(b_["error"] ** 2)))
            dm_rows.append({"model": name, "horizon": h, "rmse_model": rm, "rmse_seasonal_naive": rb,
                            "rmse_change_pct": (rm / rb - 1) * 100, **dm})
    dmt = pd.DataFrame(dm_rows)
    utils.save_table(dmt, "sensitivity_forecast_diebold_mariano")
    sel = dmt[(dmt["model"] == primary["h4a"]["selected_model"]) & (dmt["horizon"] == 4)].iloc[0]

    res = {
        "reversed_invoices": int(len(inv)), "reversed_value": float(inv["value"].sum()),
        "share_of_sales_revenue": float(inv["value"].sum() / total),
        "largest": inv.sort_values("value", ascending=False).head(5).assign(day=lambda x: x["day"].astype(str)).to_dict(orient="records"),
        "weeks_most_affected": [{"week_no": int(i + 1), "removed": float(v)} for i, v in
                                sorted(enumerate(removed_by_week), key=lambda t: -t[1])[:3]],
        "h4a_without_reversed_orders": {
            "selected_model": primary["h4a"]["selected_model"], "rmse_selected": float(sel["rmse_model"]),
            "rmse_seasonal_naive": float(sel["rmse_seasonal_naive"]), "rmse_change_pct": float(sel["rmse_change_pct"]),
            "p_two_sided": float(sel["p_two_sided"]),
            "supported": bool(sel["rmse_model"] < sel["rmse_seasonal_naive"] and sel["p_two_sided"] < 0.05)},
        "primary_h4a_rmse_change_pct": primary["h4a"]["rmse_change_pct"],
        "conclusion_unchanged": bool(not (sel["rmse_model"] < sel["rmse_seasonal_naive"] and sel["p_two_sided"] < 0.05)),
    }
    utils.save_json(res, "sensitivity")
    return res
