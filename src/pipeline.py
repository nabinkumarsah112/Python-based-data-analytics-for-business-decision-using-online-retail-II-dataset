"""Pipeline entry point: extract -> load -> profile -> transform -> views -> validate.

Usage:
    python -m src.pipeline --init            # first run: create schemas, load raw, clean, validate
    python -m src.pipeline                   # re-run cleaning on the stored raw data (idempotent)
    python -m src.pipeline --reload-raw      # re-read the workbook into the raw table

Only --init drops existing data, so run history in audit.pipeline_runs survives normal runs.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from src import config, db, extract, load, profile, transform, validate

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("pipeline")


def export_cleaning_outputs(run_id: int) -> dict:
    cleaning = db.query_df(
        "SELECT step_no, step, rows_affected, rows_remaining, invoices_remaining, customers_remaining, "
        "line_value_remaining FROM audit.cleaning_log WHERE run_id = :r ORDER BY step_no", {"r": run_id})
    disposition = db.query_df(
        "SELECT disposition, rows, invoices, line_value FROM audit.disposition_summary "
        "WHERE run_id = :r ORDER BY rows DESC", {"r": run_id})
    validation = db.query_df(
        "SELECT check_name, passed, detail FROM audit.validation_results WHERE run_id = :r ORDER BY check_name",
        {"r": run_id})
    cleaning.to_csv(config.TABLES_DIR / "cleaning_log.csv", index=False)
    disposition.to_csv(config.TABLES_DIR / "disposition_summary.csv", index=False)
    validation.to_csv(config.TABLES_DIR / "validation_results.csv", index=False)

    sales = db.query_df(
        """SELECT COUNT(*) AS lines, COUNT(DISTINCT invoice) AS invoices,
                  COUNT(DISTINCT customer_id) AS customers, COUNT(DISTINCT stock_code) AS products,
                  COUNT(DISTINCT country) AS countries,
                  SUM(line_revenue) AS sales_revenue,
                  SUM(line_revenue) FILTER (WHERE customer_id IS NULL) AS sales_revenue_no_customer,
                  COUNT(*) FILTER (WHERE customer_id IS NULL) AS lines_no_customer,
                  MIN(invoice_date) AS first_date, MAX(invoice_date) AS last_date
           FROM clean.sales_lines""").iloc[0]
    returns = db.query_df(
        "SELECT COUNT(*) AS lines, COUNT(DISTINCT invoice) AS invoices, SUM(ABS(line_revenue)) AS value "
        "FROM clean.return_lines").iloc[0]
    summary = {
        "sales_lines": int(sales["lines"]), "sales_invoices": int(sales["invoices"]),
        "sales_customers": int(sales["customers"]), "sales_products": int(sales["products"]),
        "sales_countries": int(sales["countries"]),
        "sales_revenue": float(sales["sales_revenue"]),
        "sales_revenue_no_customer": float(sales["sales_revenue_no_customer"]),
        "share_sales_revenue_no_customer": float(sales["sales_revenue_no_customer"] / sales["sales_revenue"]),
        "share_sales_lines_no_customer": float(sales["lines_no_customer"] / sales["lines"]),
        "return_lines": int(returns["lines"]), "return_invoices": int(returns["invoices"]),
        "return_value": float(returns["value"]),
        "net_revenue": float(sales["sales_revenue"] - returns["value"]),
        "first_date": str(sales["first_date"]), "last_date": str(sales["last_date"]),
    }
    (config.RESULTS_DIR / "cleaning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Online retail data pipeline")
    parser.add_argument("--init", action="store_true", help="drop and recreate all schemas, then run")
    parser.add_argument("--reload-raw", action="store_true", help="re-read the workbook into the raw table")
    args = parser.parse_args(argv)
    t0 = time.time()

    if args.init:
        log.info("Creating schemas (sql/schema.sql)")
        db.run_sql_file(config.SQL_DIR / "schema.sql")

    run_id = load.start_run()
    log.info("Pipeline run %s started", run_id)
    counts: dict = {}
    try:
        if args.init or args.reload_raw or load.raw_row_count() == 0:
            log.info("Extracting %s", config.RAW_FILE)
            df = extract.read_workbook()
            n = load.copy_raw(df)
            log.info("Loaded %s raw rows", f"{n:,}")
        else:
            log.info("Raw table already loaded (%s rows); skipping extract", f"{load.raw_row_count():,}")

        log.info("Profiling raw data")
        profile.run()

        log.info("Applying cleaning rules")
        counts = transform.run(run_id)
        log.info("Cleaning done: %s", counts)

        log.info("Creating analytical views (sql/views.sql)")
        db.run_sql_file(config.SQL_DIR / "views.sql")

        log.info("Validating")
        validate.run(run_id)

        summary = export_cleaning_outputs(run_id)
        counts["notes"] = f"net revenue {summary['net_revenue']:.2f}"
        load.finish_run(run_id, "SUCCESS", **counts)
        log.info("Run %s finished successfully in %.0f s", run_id, time.time() - t0)
        return 0
    except Exception as exc:  # noqa: BLE001 - record the failure, then re-raise
        counts["notes"] = f"{type(exc).__name__}: {exc}"[:500]
        try:
            load.finish_run(run_id, "FAILED", **counts)
        finally:
            log.exception("Pipeline failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
