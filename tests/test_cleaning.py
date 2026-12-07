"""Data-quality tests on the cleaned tables (need the pipeline to have run)."""
from src import db


def q(sql):
    return db.scalar(sql)


def test_row_accounting(database):
    raw = q("SELECT COUNT(*) FROM raw.online_retail_raw")
    out = q("""SELECT (SELECT COUNT(*) FROM clean.sales_lines) + (SELECT COUNT(*) FROM clean.return_lines)
                      + (SELECT COUNT(*) FROM quarantine.rejected_lines)""")
    assert raw == out


def test_sales_lines_are_positive_products_without_cancellations(database):
    assert q("SELECT COUNT(*) FROM clean.sales_lines WHERE quantity <= 0 OR price <= 0") == 0
    assert q("SELECT COUNT(*) FROM clean.sales_lines WHERE invoice ~ '^C'") == 0
    assert q("SELECT COUNT(*) FROM clean.sales_lines WHERE stock_code ~* '{{non_product_regex}}'") == 0


def test_no_exact_duplicates_remain(database):
    assert q("""SELECT COUNT(*) FROM (SELECT 1 FROM clean.sales_lines
                GROUP BY invoice, stock_code, description, quantity, invoice_date, price, customer_id, country
                HAVING COUNT(*) > 1) t""") == 0


def test_sheet_overlap_removed_exactly_once(database):
    # every removed overlap row has an identical twin in the first sheet, so no revenue was lost
    assert q("""SELECT COUNT(*) FROM quarantine.rejected_lines r WHERE r.reason = 'SHEET_OVERLAP_DUPLICATE'
                AND NOT EXISTS (SELECT 1 FROM raw.online_retail_raw o WHERE o.source_sheet = '{{sheet_1}}'
                  AND o.invoice = r.invoice AND o.stock_code = r.stock_code AND o.quantity = r.quantity
                  AND o.invoice_date = r.invoice_date AND o.price = r.price
                  AND o.customer_id IS NOT DISTINCT FROM r.customer_id)""") == 0


def test_every_row_has_exactly_one_destination(database):
    assert q("""SELECT COUNT(*) FROM (SELECT row_id FROM clean.sales_lines UNION ALL
                SELECT row_id FROM clean.return_lines UNION ALL SELECT row_id FROM quarantine.rejected_lines) t
              """) == q("SELECT COUNT(DISTINCT row_id) FROM raw.online_retail_raw")


def test_weekly_series_has_104_weeks(database):
    assert q("SELECT COUNT(*) FROM analytics.v_weekly_revenue") == 104
