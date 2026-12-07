"""Transform: apply the ordered cleaning rules with full row accounting.

Rules are SQL predicates executed in order on staging.lines. Each rule only touches
rows that no earlier rule has claimed (reason IS NULL), so every raw row ends in
exactly one place: clean.sales_lines, clean.return_lines or quarantine.rejected_lines.
After every step the number of remaining lines, invoices, customers and the line
value is written to audit.cleaning_log (this answers research question RQ1).
"""
from __future__ import annotations

from dataclasses import dataclass

from src import db


@dataclass(frozen=True)
class Rule:
    code: str          # stored as the reason code
    description: str
    sql: str           # UPDATE statement setting staging.lines.reason
    route: str         # 'quarantine' or 'returns'


RULES: list[Rule] = [
    Rule(
        "SHEET_OVERLAP_DUPLICATE",
        "Second-sheet rows inside the window already covered by the first sheet (1-9 Dec 2010)",
        """UPDATE staging.lines SET reason = 'SHEET_OVERLAP_DUPLICATE'
           WHERE reason IS NULL
             AND source_sheet = '{{sheet_2}}'
             AND invoice_date <= (SELECT MAX(invoice_date) FROM raw.online_retail_raw
                                  WHERE source_sheet = '{{sheet_1}}')""",
        "quarantine",
    ),
    Rule(
        "EXACT_DUPLICATE",
        "Lines identical in all eight source columns to an earlier line (first occurrence kept)",
        """UPDATE staging.lines s SET reason = 'EXACT_DUPLICATE'
           FROM (SELECT row_id,
                        ROW_NUMBER() OVER (PARTITION BY invoice, stock_code, description, quantity,
                                                        invoice_date, price, customer_id, country
                                           ORDER BY row_id) AS rn
                 FROM staging.lines WHERE reason IS NULL) d
           WHERE s.row_id = d.row_id AND d.rn > 1""",
        "quarantine",
    ),
    Rule(
        "NONPOSITIVE_PRICE",
        "Lines with a unit price of zero or less (free items, adjustments, bad-debt entries)",
        "UPDATE staging.lines SET reason = 'NONPOSITIVE_PRICE' WHERE reason IS NULL AND price <= 0",
        "quarantine",
    ),
    Rule(
        "NON_PRODUCT_CODE",
        "Stock codes that are not merchandise: postage, fees, manual entries, tests, gift vouchers",
        """UPDATE staging.lines SET reason = 'NON_PRODUCT_CODE'
           WHERE reason IS NULL AND stock_code ~* '{{non_product_regex}}'""",
        "quarantine",
    ),
    Rule(
        "CANCELLATION",
        "Lines on cancellation invoices (invoice number starting with C); routed to clean.return_lines",
        "UPDATE staging.lines SET reason = 'CANCELLATION' WHERE reason IS NULL AND invoice ~ '^C'",
        "returns",
    ),
    Rule(
        "NONPOSITIVE_QUANTITY",
        "Remaining lines with zero or negative quantity on non-cancellation invoices (stock adjustments)",
        "UPDATE staging.lines SET reason = 'NONPOSITIVE_QUANTITY' WHERE reason IS NULL AND quantity <= 0",
        "quarantine",
    ),
]


def _remaining() -> tuple[int, int, int, float]:
    row = db.query_df(
        """SELECT COUNT(*)                    AS n,
                  COUNT(DISTINCT invoice)     AS inv,
                  COUNT(DISTINCT customer_id) AS cust,
                  COALESCE(SUM(line_revenue), 0) AS val
           FROM staging.lines WHERE reason IS NULL"""
    ).iloc[0]
    return int(row["n"]), int(row["inv"]), int(row["cust"]), float(row["val"])


def _log(run_id: int, step_no: int, step: str, affected: int) -> None:
    n, inv, cust, val = _remaining()
    db.execute(
        """INSERT INTO audit.cleaning_log
           (run_id, step_no, step, rows_affected, rows_remaining, invoices_remaining,
            customers_remaining, line_value_remaining)
           VALUES (:run_id, :step_no, :step, :affected, :n, :inv, :cust, :val)""",
        {"run_id": run_id, "step_no": step_no, "step": step, "affected": affected,
         "n": n, "inv": inv, "cust": cust, "val": round(val, 2)},
    )


def run(run_id: int) -> dict:
    db.execute("DROP TABLE IF EXISTS staging.lines")
    db.execute(
        """CREATE TABLE staging.lines AS
           SELECT r.row_id, r.source_sheet, r.source_row, r.invoice, r.stock_code, r.description,
                  r.quantity, r.invoice_date, r.price, r.customer_id, r.country,
                  (r.quantity * r.price)::numeric(18,4) AS line_revenue,
                  NULL::text AS reason
           FROM raw.online_retail_raw r"""
    )
    db.execute("ALTER TABLE staging.lines ADD PRIMARY KEY (row_id)")
    db.execute("DELETE FROM audit.cleaning_log WHERE run_id = :r", {"r": run_id})
    _log(run_id, 0, "RAW (before any rule)", 0)

    for step_no, rule in enumerate(RULES, start=1):
        affected = db.execute(rule.sql)
        _log(run_id, step_no, rule.code, affected)

    _build_clean_tables()
    _disposition_summary(run_id)

    return {
        "rows_raw": int(db.scalar("SELECT COUNT(*) FROM raw.online_retail_raw")),
        "rows_sales": int(db.scalar("SELECT COUNT(*) FROM clean.sales_lines")),
        "rows_returns": int(db.scalar("SELECT COUNT(*) FROM clean.return_lines")),
        "rows_quarantine": int(db.scalar("SELECT COUNT(*) FROM quarantine.rejected_lines")),
    }


def _build_clean_tables() -> None:
    cols = ("row_id, invoice, stock_code, description, quantity, invoice_date, "
            "price, customer_id, country, line_revenue")
    for stmt in (
        "DROP TABLE IF EXISTS clean.sales_lines CASCADE",   # CASCADE drops dependent views; views.sql recreates them
        "DROP TABLE IF EXISTS clean.return_lines CASCADE",
        "DROP TABLE IF EXISTS clean.product_names",
        "DROP TABLE IF EXISTS quarantine.rejected_lines",
        f"CREATE TABLE clean.sales_lines  AS SELECT {cols} FROM staging.lines WHERE reason IS NULL",
        f"CREATE TABLE clean.return_lines AS SELECT {cols} FROM staging.lines WHERE reason = 'CANCELLATION'",
        f"""CREATE TABLE quarantine.rejected_lines AS
            SELECT {cols}, source_sheet, source_row, reason
            FROM staging.lines WHERE reason IS NOT NULL AND reason <> 'CANCELLATION'""",
        "ALTER TABLE clean.sales_lines  ADD PRIMARY KEY (row_id)",
        "ALTER TABLE clean.return_lines ADD PRIMARY KEY (row_id)",
        "ALTER TABLE quarantine.rejected_lines ADD PRIMARY KEY (row_id)",
        "CREATE INDEX ix_sales_date     ON clean.sales_lines (invoice_date)",
        "CREATE INDEX ix_sales_customer ON clean.sales_lines (customer_id)",
        "CREATE INDEX ix_sales_invoice  ON clean.sales_lines (invoice)",
        "CREATE INDEX ix_returns_cust   ON clean.return_lines (customer_id)",
        # most frequent standardised description per stock code
        """CREATE TABLE clean.product_names AS
           SELECT DISTINCT ON (stock_code) stock_code, description
           FROM (SELECT stock_code, TRIM(UPPER(description)) AS description, COUNT(*) AS c
                 FROM clean.sales_lines WHERE description IS NOT NULL
                 GROUP BY stock_code, TRIM(UPPER(description))) t
           ORDER BY stock_code, c DESC, description""",
        "ALTER TABLE clean.product_names ADD PRIMARY KEY (stock_code)",
        "ANALYZE clean.sales_lines",
        "ANALYZE clean.return_lines",
    ):
        db.execute(stmt)


def _disposition_summary(run_id: int) -> None:
    db.execute("DELETE FROM audit.disposition_summary WHERE run_id = :r", {"r": run_id})
    db.execute(
        """INSERT INTO audit.disposition_summary (run_id, disposition, rows, invoices, line_value)
           SELECT :r, COALESCE(reason, 'KEPT_SALES'), COUNT(*), COUNT(DISTINCT invoice),
                  ROUND(COALESCE(SUM(line_revenue), 0), 2)
           FROM staging.lines GROUP BY COALESCE(reason, 'KEPT_SALES')""",
        {"r": run_id},
    )
