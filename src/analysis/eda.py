"""Exploratory analysis (Chapter 5): sales performance and customer concentration (H1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from src import config, db
from src.analysis import utils


def gini(values: np.ndarray) -> float:
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    cum = np.cumsum(v)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


def top_share(values: np.ndarray, fraction: float = 0.2) -> float:
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    k = int(np.ceil(fraction * len(v)))
    return float(v[:k].sum() / v.sum())


def bootstrap_ci(values: np.ndarray, stat, n: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    stats = [stat(rng.choice(values, size=len(values), replace=True)) for _ in range(n)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def run() -> dict:
    utils.setup_style()
    res: dict = {}
    sales = db.query_df(
        "SELECT invoice, invoice_date, customer_id, stock_code, country, quantity, line_revenue "
        "FROM analytics.v_sales")
    sales["line_revenue"] = sales["line_revenue"].astype(float)
    total = sales["line_revenue"].sum()

    # --- headline numbers ----------------------------------------------------
    inv = sales.groupby("invoice").agg(value=("line_revenue", "sum"), items=("stock_code", "nunique"),
                                       units=("quantity", "sum"))
    returns = db.query_df(
        "SELECT COALESCE(SUM(ABS(line_revenue)),0) AS v, COUNT(DISTINCT invoice) AS n FROM clean.return_lines "
        "WHERE invoice_date >= TIMESTAMP '{{analysis_start}}' AND invoice_date < TIMESTAMP '{{analysis_end}}'").iloc[0]
    res["headline"] = {
        "sales_revenue": total, "invoices": int(inv.shape[0]),
        "identified_customers": int(sales["customer_id"].nunique()),
        "products": int(sales["stock_code"].nunique()), "countries": int(sales["country"].nunique()),
        "avg_order_value": float(inv["value"].mean()), "median_order_value": float(inv["value"].median()),
        "avg_items_per_invoice": float(inv["items"].mean()), "median_items_per_invoice": float(inv["items"].median()),
        "return_value": float(returns["v"]), "return_invoices": int(returns["n"]),
        "return_share_of_sales": float(returns["v"] / total),
        "net_revenue": float(total - returns["v"]),
        "revenue_share_without_customer_id": float(sales.loc[sales["customer_id"].isna(), "line_revenue"].sum() / total),
    }

    # --- time ---------------------------------------------------------------
    sales["month"] = sales["invoice_date"].dt.to_period("M").dt.to_timestamp()
    monthly = sales.groupby("month").agg(sales_revenue=("line_revenue", "sum"), invoices=("invoice", "nunique"),
                                         customers=("customer_id", "nunique")).reset_index()
    monthly["month_label"] = monthly["month"].dt.strftime("%Y-%m")
    utils.save_table(monthly, "monthly_revenue")

    weekly = db.query_df("SELECT week_no, week_start, sales_revenue, invoices, trading_days FROM analytics.v_weekly_revenue")
    weekly["sales_revenue"] = weekly["sales_revenue"].astype(float)
    utils.save_table(weekly, "weekly_revenue")

    sales["dow"] = sales["invoice_date"].dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = sales.groupby("dow").agg(sales_revenue=("line_revenue", "sum"), invoices=("invoice", "nunique")).reindex(order).fillna(0)
    dow["share"] = dow["sales_revenue"] / total
    utils.save_table(dow.reset_index(), "revenue_by_weekday")

    y1 = sales[(sales["invoice_date"] >= "2009-12-01") & (sales["invoice_date"] < "2010-12-01")]["line_revenue"].sum()
    y2 = sales[(sales["invoice_date"] >= "2010-12-01") & (sales["invoice_date"] < "2011-12-01")]["line_revenue"].sum()
    sep_nov = sales[sales["invoice_date"].dt.month.isin([9, 10, 11])]["line_revenue"].sum()
    res["time"] = {
        "year1_revenue_dec2009_nov2010": float(y1), "year2_revenue_dec2010_nov2011": float(y2),
        "yoy_growth": float(y2 / y1 - 1),
        "share_sep_to_nov": float(sep_nov / total),
        "peak_month": monthly.loc[monthly["sales_revenue"].idxmax(), "month_label"],
        "peak_month_revenue": float(monthly["sales_revenue"].max()),
        "saturday_revenue": float(dow.loc["Saturday", "sales_revenue"]),
        "closure_weeks": weekly.loc[weekly["trading_days"] == 0, "week_start"].astype(str).tolist(),
    }

    # --- countries ----------------------------------------------------------
    country = sales.groupby("country").agg(sales_revenue=("line_revenue", "sum"), invoices=("invoice", "nunique"),
                                           customers=("customer_id", "nunique")).sort_values("sales_revenue", ascending=False)
    country["share"] = country["sales_revenue"] / total
    country["cumulative_share"] = country["share"].cumsum()
    utils.save_table(country.reset_index(), "revenue_by_country")
    res["country"] = {"uk_share": float(country.loc["United Kingdom", "share"]),
                      "top5": country.head(5)["share"].round(4).to_dict(),
                      "countries_with_sales": int(country.shape[0])}

    # --- products -----------------------------------------------------------
    prod = db.query_df(
        """SELECT s.stock_code, p.description, SUM(s.quantity) AS units, SUM(s.line_revenue) AS sales_revenue,
                  COUNT(DISTINCT s.invoice) AS invoices
           FROM analytics.v_sales s LEFT JOIN clean.product_names p USING (stock_code)
           GROUP BY s.stock_code, p.description ORDER BY sales_revenue DESC""")
    prod["sales_revenue"] = prod["sales_revenue"].astype(float)
    prod["share"] = prod["sales_revenue"] / prod["sales_revenue"].sum()
    utils.save_table(prod.head(20), "top_products_by_revenue")
    utils.save_table(prod.sort_values("units", ascending=False).head(20), "top_products_by_units")
    res["products"] = {"top20pct_products_revenue_share": top_share(prod["sales_revenue"].to_numpy()),
                       "n_products": int(prod.shape[0])}

    # --- customer concentration (H1) ---------------------------------------
    cust = sales.dropna(subset=["customer_id"]).groupby("customer_id")["line_revenue"].sum()
    vals = cust.to_numpy()
    share = top_share(vals)
    lo, hi = bootstrap_ci(vals, top_share, config.N_BOOTSTRAP, config.SEED)
    g = gini(vals)
    glo, ghi = bootstrap_ci(vals, gini, config.N_BOOTSTRAP, config.SEED)
    ret = db.query_df(
        """SELECT customer_id, SUM(ABS(line_revenue)) AS ret FROM clean.return_lines
           WHERE customer_id IS NOT NULL AND invoice_date >= TIMESTAMP '{{analysis_start}}'
             AND invoice_date < TIMESTAMP '{{analysis_end}}' GROUP BY customer_id""").set_index("customer_id")["ret"].astype(float)
    net = (cust - ret.reindex(cust.index).fillna(0)).to_numpy()
    sorted_vals = np.sort(vals)[::-1]
    cum = np.cumsum(sorted_vals) / sorted_vals.sum()
    res["h1"] = {
        "identified_customers": int(len(vals)),
        "top20_share": share, "top20_ci95": [lo, hi],
        "gini": g, "gini_ci95": [glo, ghi],
        "top10_share": top_share(vals, 0.10), "top1_share": top_share(vals, 0.01),
        "top20_share_net_of_returns_sensitivity": top_share(np.clip(net, 0, None)),
        "customers_for_50pct_revenue": int(np.searchsorted(cum, 0.5) + 1),
        "supported": bool(share > 0.5 and lo > 0.5),
        "rule": "supported if the point estimate and the lower bound of the 95% bootstrap interval both exceed 0.50",
    }
    utils.save_table(cust.reset_index().rename(columns={"line_revenue": "sales_revenue"}), "customer_revenue_totals")

    # --- figures -------------------------------------------------------------
    fmt = FuncFormatter(utils.gbp)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(monthly["month"], monthly["sales_revenue"], marker="o", color=utils.PALETTE[0])
    ax.yaxis.set_major_formatter(fmt); ax.set_ylabel("Sales revenue"); ax.set_xlabel("")
    ax.set_title("Monthly sales revenue, December 2009 to 8 December 2011 (December 2011 is partial)")
    utils.save_fig(fig, "fig_monthly_revenue")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(weekly["week_start"], weekly["sales_revenue"], color=utils.PALETTE[0])
    ax.yaxis.set_major_formatter(fmt); ax.set_ylabel("Sales revenue per week")
    ax.set_title("Weekly sales revenue, 104 complete weeks (zero weeks are the Christmas closure)")
    utils.save_fig(fig, "fig_weekly_revenue")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    top = country.head(10)["sales_revenue"][::-1]
    axes[0].barh(top.index, top.values, color=utils.PALETTE[0]); axes[0].xaxis.set_major_formatter(fmt)
    axes[0].set_title("Top 10 countries by sales revenue")
    nuk = country.drop(index="United Kingdom").head(10)["sales_revenue"][::-1]
    axes[1].barh(nuk.index, nuk.values, color=utils.PALETTE[2]); axes[1].xaxis.set_major_formatter(fmt)
    axes[1].set_title("Top 10 excluding the United Kingdom")
    utils.save_fig(fig, "fig_country_revenue")

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    x = np.insert(np.arange(1, len(vals) + 1) / len(vals), 0, 0)
    y = np.insert(np.cumsum(np.sort(vals)) / vals.sum(), 0, 0)
    ax.plot(x, y, color=utils.PALETTE[0], label=f"Lorenz curve (Gini = {g:.2f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Equality")
    ax.axvline(0.8, color=utils.PALETTE[1], lw=0.8); ax.axhline(1 - share, color=utils.PALETTE[1], lw=0.8)
    ax.set_xlabel("Cumulative share of customers (lowest to highest spend)")
    ax.set_ylabel("Cumulative share of revenue")
    ax.set_title(f"Top 20% of customers = {share:.0%} of revenue")
    ax.legend(loc="upper left")
    utils.save_fig(fig, "fig_lorenz_customers")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(dow.index, dow["sales_revenue"], color=utils.PALETTE[0]); ax.yaxis.set_major_formatter(fmt)
    ax.set_title("Sales revenue by day of week"); plt.setp(ax.get_xticklabels(), rotation=30)
    utils.save_fig(fig, "fig_revenue_by_weekday")

    utils.save_json(res, "eda")
    return res
