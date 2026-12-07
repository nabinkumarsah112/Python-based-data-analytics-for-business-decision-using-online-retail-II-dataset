"""Leakage tests: features must use only data before the cut-off (Chapter 3, Section 3.8)."""
import pandas as pd

from src import config, db


def test_features_equal_independent_recomputation(database):
    cutoff = config.CUTOFF_TEST
    feats = db.query_df("SELECT * FROM analytics.fn_customer_features(:c)", {"c": cutoff}).set_index("customer_id")
    sample = feats.sample(40, random_state=config.SEED).index.tolist()
    lines = db.query_df(
        """SELECT customer_id, invoice, invoice_date, line_revenue FROM clean.sales_lines
           WHERE customer_id = ANY(:ids) AND invoice_date < :c""", {"ids": sample, "c": cutoff})
    lines["line_revenue"] = lines["line_revenue"].astype(float)
    for cid in sample:
        g = lines[lines["customer_id"] == cid]
        assert int(feats.loc[cid, "frequency"]) == g["invoice"].nunique()
        assert abs(float(feats.loc[cid, "monetary"]) - g["line_revenue"].sum()) < 0.01
        assert int(feats.loc[cid, "recency_days"]) == (cutoff.date() - g["invoice_date"].max().date()).days


def test_no_feature_uses_data_on_or_after_the_cutoff(database):
    cutoff = config.CUTOFF_TEST
    feats = db.query_df("SELECT customer_id FROM analytics.fn_customer_features(:c)", {"c": cutoff})
    first_purchase = db.query_df(
        "SELECT customer_id, MIN(invoice_date) AS first FROM clean.sales_lines WHERE customer_id IS NOT NULL GROUP BY customer_id")
    never_before = first_purchase[first_purchase["first"] >= cutoff]["customer_id"]
    assert feats["customer_id"].isin(never_before).sum() == 0


def test_labels_come_only_from_the_window_after_the_cutoff(database):
    cutoff = config.CUTOFF_TRAIN
    spend = db.query_df("SELECT * FROM analytics.fn_window_spend(:c, :d)", {"c": cutoff, "d": config.LABEL_WINDOW_DAYS})
    check = db.query_df(
        """SELECT customer_id, SUM(line_revenue) AS s FROM clean.sales_lines
           WHERE customer_id IS NOT NULL AND invoice_date >= :c AND invoice_date < :e GROUP BY customer_id""",
        {"c": cutoff, "e": cutoff + pd.Timedelta(days=config.LABEL_WINDOW_DAYS)})
    merged = spend.merge(check, on="customer_id")
    assert len(merged) == len(spend) == len(check)
    assert ((merged["window_spend"].astype(float) - merged["s"].astype(float)).abs() < 0.01).all()
