"""Validate: post-load checks. A failed check stops the pipeline."""
from __future__ import annotations

from src import config, db


def _check(name: str, passed: bool, detail: str) -> dict:
    return {"check_name": name, "passed": bool(passed), "detail": detail}


def run_checks() -> list[dict]:
    q = db.scalar
    checks: list[dict] = []

    raw = q("SELECT COUNT(*) FROM raw.online_retail_raw")
    sales = q("SELECT COUNT(*) FROM clean.sales_lines")
    rets = q("SELECT COUNT(*) FROM clean.return_lines")
    quar = q("SELECT COUNT(*) FROM quarantine.rejected_lines")
    checks.append(_check("row_accounting", raw == sales + rets + quar,
                         f"raw={raw} sales={sales} returns={rets} quarantine={quar}"))

    distinct_ids = q("""SELECT COUNT(DISTINCT row_id) FROM (
                          SELECT row_id FROM clean.sales_lines UNION ALL
                          SELECT row_id FROM clean.return_lines UNION ALL
                          SELECT row_id FROM quarantine.rejected_lines) t""")
    checks.append(_check("each_row_in_exactly_one_table", distinct_ids == raw,
                         f"distinct row_ids across outputs={distinct_ids}, raw={raw}"))

    unmatched = q("""SELECT COUNT(*) FROM quarantine.rejected_lines r
                     WHERE r.reason = 'SHEET_OVERLAP_DUPLICATE'
                       AND NOT EXISTS (SELECT 1 FROM raw.online_retail_raw o
                                       WHERE o.source_sheet = '{{sheet_1}}'
                                         AND o.invoice = r.invoice AND o.stock_code = r.stock_code
                                         AND o.quantity = r.quantity AND o.invoice_date = r.invoice_date
                                         AND o.price = r.price
                                         AND o.customer_id IS NOT DISTINCT FROM r.customer_id)""")
    checks.append(_check("sheet_overlap_rows_all_have_a_twin", unmatched == 0,
                         f"overlap rows without an identical first-sheet row: {unmatched}"))

    bad = q("SELECT COUNT(*) FROM clean.sales_lines WHERE quantity <= 0 OR price <= 0")
    checks.append(_check("sales_positive_quantity_and_price", bad == 0, f"violations={bad}"))

    bad = q("SELECT COUNT(*) FROM clean.sales_lines WHERE invoice ~ '^C'")
    checks.append(_check("sales_has_no_cancellation_invoices", bad == 0, f"violations={bad}"))

    bad = q("SELECT COUNT(*) FROM clean.sales_lines WHERE stock_code ~* '{{non_product_regex}}'")
    checks.append(_check("sales_has_no_non_product_codes", bad == 0, f"violations={bad}"))

    bad = q("""SELECT COUNT(*) FROM (SELECT 1 FROM clean.sales_lines
                 GROUP BY invoice, stock_code, description, quantity, invoice_date, price, customer_id, country
                 HAVING COUNT(*) > 1) t""")
    checks.append(_check("sales_has_no_exact_duplicates", bad == 0, f"duplicate groups={bad}"))

    bad = q("SELECT COUNT(*) FROM clean.return_lines WHERE invoice !~ '^C'")
    checks.append(_check("returns_only_cancellation_invoices", bad == 0, f"violations={bad}"))

    max_date = q("SELECT MAX(invoice_date) FROM clean.sales_lines")
    min_date = q("SELECT MIN(invoice_date) FROM clean.sales_lines")
    ok = config.ANALYSIS_START <= min_date and max_date < config.ANALYSIS_END.replace(day=10)
    checks.append(_check("dates_within_source_period", ok, f"min={min_date} max={max_date}"))

    weeks = q("SELECT COUNT(*) FROM analytics.v_weekly_revenue")
    # The retailer closes over Christmas, so weeks without trading are expected there (20 Dec - 3 Jan)
    # and nowhere else.
    unexpected = q("""SELECT COUNT(*) FROM analytics.v_weekly_revenue
                      WHERE trading_days = 0
                        AND NOT (to_char(week_start, 'MM-DD') >= '12-20' OR to_char(week_start, 'MM-DD') <= '01-03')""")
    closure = q("SELECT COUNT(*) FROM analytics.v_weekly_revenue WHERE trading_days = 0")
    checks.append(_check("weekly_series_complete", weeks == config.N_WEEKS and unexpected == 0,
                         f"weeks={weeks} (expected {config.N_WEEKS}); weeks without trading={closure} "
                         f"(Christmas closure), outside closure window={unexpected}"))

    label_ok = (config.CUTOFF_TRAIN.toordinal() + config.LABEL_WINDOW_DAYS <= config.CUTOFF_TEST.toordinal()
                and config.CUTOFF_TEST.toordinal() + config.LABEL_WINDOW_DAYS <= config.ANALYSIS_END.toordinal())
    checks.append(_check("label_windows_do_not_overlap_and_fit_in_data", label_ok,
                         f"train cutoff {config.CUTOFF_TRAIN.date()}, test cutoff {config.CUTOFF_TEST.date()}, "
                         f"label window {config.LABEL_WINDOW_DAYS} days, data end {config.ANALYSIS_END.date()}"))
    return checks


def run(run_id: int) -> list[dict]:
    checks = run_checks()
    db.execute("DELETE FROM audit.validation_results WHERE run_id = :r", {"r": run_id})
    for c in checks:
        db.execute(
            """INSERT INTO audit.validation_results (run_id, check_name, passed, detail)
               VALUES (:r, :n, :p, :d)""",
            {"r": run_id, "n": c["check_name"], "p": c["passed"], "d": c["detail"]},
        )
    failed = [c for c in checks if not c["passed"]]
    if failed:
        raise RuntimeError("Validation failed: " + "; ".join(f"{c['check_name']} ({c['detail']})" for c in failed))
    return checks
