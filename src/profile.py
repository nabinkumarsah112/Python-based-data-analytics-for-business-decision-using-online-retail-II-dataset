"""Data understanding: profile the raw table (Chapters 3 and 4)."""
from __future__ import annotations

import json

import pandas as pd

from src import config, db


def run() -> dict:
    q = db.scalar
    overview = {
        "rows": q("SELECT COUNT(*) FROM raw.online_retail_raw"),
        "rows_sheet_1": q("SELECT COUNT(*) FROM raw.online_retail_raw WHERE source_sheet = '{{sheet_1}}'"),
        "rows_sheet_2": q("SELECT COUNT(*) FROM raw.online_retail_raw WHERE source_sheet = '{{sheet_2}}'"),
        "first_invoice_date": str(q("SELECT MIN(invoice_date) FROM raw.online_retail_raw")),
        "last_invoice_date": str(q("SELECT MAX(invoice_date) FROM raw.online_retail_raw")),
        "invoices": q("SELECT COUNT(DISTINCT invoice) FROM raw.online_retail_raw"),
        "customers": q("SELECT COUNT(DISTINCT customer_id) FROM raw.online_retail_raw"),
        "stock_codes": q("SELECT COUNT(DISTINCT stock_code) FROM raw.online_retail_raw"),
        "countries": q("SELECT COUNT(DISTINCT country) FROM raw.online_retail_raw"),
        "lines_without_customer": q("SELECT COUNT(*) FROM raw.online_retail_raw WHERE customer_id IS NULL"),
        "lines_without_description": q("SELECT COUNT(*) FROM raw.online_retail_raw WHERE description IS NULL"),
        "cancellation_lines": q("SELECT COUNT(*) FROM raw.online_retail_raw WHERE invoice ~ '^C'"),
        "cancellation_invoices": q("SELECT COUNT(DISTINCT invoice) FROM raw.online_retail_raw WHERE invoice ~ '^C'"),
        "lines_quantity_nonpositive": q("SELECT COUNT(*) FROM raw.online_retail_raw WHERE quantity <= 0"),
        "lines_price_zero": q("SELECT COUNT(*) FROM raw.online_retail_raw WHERE price = 0"),
        "lines_price_negative": q("SELECT COUNT(*) FROM raw.online_retail_raw WHERE price < 0"),
        "exact_duplicate_lines": q(
            """SELECT COALESCE(SUM(c - 1), 0) FROM (
                 SELECT COUNT(*) AS c FROM raw.online_retail_raw
                 GROUP BY invoice, stock_code, description, quantity, invoice_date, price, customer_id, country
                 HAVING COUNT(*) > 1) t"""),
        "sheet_2_lines_in_overlap_window": q(
            """SELECT COUNT(*) FROM raw.online_retail_raw
               WHERE source_sheet = '{{sheet_2}}'
                 AND invoice_date <= (SELECT MAX(invoice_date) FROM raw.online_retail_raw
                                      WHERE source_sheet = '{{sheet_1}}')"""),
        "lines_with_non_standard_stock_code": q("SELECT COUNT(*) FROM raw.online_retail_raw WHERE stock_code !~ '^[0-9]{5}'"),
    }
    overview = {k: (int(v) if isinstance(v, (int,)) or hasattr(v, "__int__") and not isinstance(v, str) else v)
                for k, v in overview.items()}
    overview["share_lines_without_customer"] = round(overview["lines_without_customer"] / overview["rows"], 4)

    columns = db.query_df(
        """SELECT 'invoice' AS column_name, COUNT(*) FILTER (WHERE invoice IS NULL) AS nulls, COUNT(DISTINCT invoice) AS distinct_values FROM raw.online_retail_raw
           UNION ALL SELECT 'stock_code', COUNT(*) FILTER (WHERE stock_code IS NULL), COUNT(DISTINCT stock_code) FROM raw.online_retail_raw
           UNION ALL SELECT 'description', COUNT(*) FILTER (WHERE description IS NULL), COUNT(DISTINCT description) FROM raw.online_retail_raw
           UNION ALL SELECT 'quantity', COUNT(*) FILTER (WHERE quantity IS NULL), COUNT(DISTINCT quantity) FROM raw.online_retail_raw
           UNION ALL SELECT 'invoice_date', COUNT(*) FILTER (WHERE invoice_date IS NULL), COUNT(DISTINCT invoice_date) FROM raw.online_retail_raw
           UNION ALL SELECT 'price', COUNT(*) FILTER (WHERE price IS NULL), COUNT(DISTINCT price) FROM raw.online_retail_raw
           UNION ALL SELECT 'customer_id', COUNT(*) FILTER (WHERE customer_id IS NULL), COUNT(DISTINCT customer_id) FROM raw.online_retail_raw
           UNION ALL SELECT 'country', COUNT(*) FILTER (WHERE country IS NULL), COUNT(DISTINCT country) FROM raw.online_retail_raw"""
    )
    country = db.query_df(
        """SELECT country, COUNT(*) AS lines FROM raw.online_retail_raw
           GROUP BY country ORDER BY lines DESC"""
    )
    codes = db.query_df(
        """SELECT stock_code, MIN(description) AS example_description, COUNT(*) AS lines,
                  ROUND(AVG(price)::numeric, 2) AS mean_price
           FROM raw.online_retail_raw WHERE stock_code !~ '^[0-9]{5}'
           GROUP BY stock_code ORDER BY lines DESC"""
    )
    columns.to_csv(config.TABLES_DIR / "raw_profile_columns.csv", index=False)
    country.to_csv(config.TABLES_DIR / "raw_profile_countries.csv", index=False)
    codes.to_csv(config.TABLES_DIR / "raw_profile_non_standard_codes.csv", index=False)
    (config.RESULTS_DIR / "raw_profile.json").write_text(json.dumps(overview, indent=2, default=str), encoding="utf-8")
    return overview
