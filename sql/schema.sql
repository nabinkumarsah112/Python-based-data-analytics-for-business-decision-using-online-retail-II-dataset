-- Schema for the online retail analytics project.
-- Run once with:  python -m src.pipeline --init   (drops and recreates everything)

DROP SCHEMA IF EXISTS analytics CASCADE;
DROP SCHEMA IF EXISTS quarantine CASCADE;
DROP SCHEMA IF EXISTS clean CASCADE;
DROP SCHEMA IF EXISTS staging CASCADE;
DROP SCHEMA IF EXISTS raw CASCADE;
DROP SCHEMA IF EXISTS audit CASCADE;

CREATE SCHEMA raw;         -- untouched copy of the source workbook
CREATE SCHEMA staging;     -- working table where cleaning rules are applied
CREATE SCHEMA clean;       -- validated tables used by the analysis
CREATE SCHEMA quarantine;  -- rejected rows, kept with a reason code
CREATE SCHEMA analytics;   -- views and functions for the analytical modules
CREATE SCHEMA audit;       -- pipeline runs, cleaning log, validation results

CREATE TABLE raw.online_retail_raw (
    row_id        INTEGER PRIMARY KEY,
    source_sheet  TEXT          NOT NULL,
    source_row    INTEGER       NOT NULL,
    invoice       TEXT          NOT NULL,
    stock_code    TEXT          NOT NULL,
    description   TEXT,
    quantity      INTEGER       NOT NULL,
    invoice_date  TIMESTAMP     NOT NULL,
    price         NUMERIC(14,4) NOT NULL,
    customer_id   INTEGER,
    country       TEXT
);

CREATE TABLE audit.pipeline_runs (
    run_id          SERIAL PRIMARY KEY,
    started_at      TIMESTAMP NOT NULL DEFAULT now(),
    finished_at     TIMESTAMP,
    status          TEXT NOT NULL DEFAULT 'RUNNING',
    rows_raw        INTEGER,
    rows_sales      INTEGER,
    rows_returns    INTEGER,
    rows_quarantine INTEGER,
    notes           TEXT
);

CREATE TABLE audit.cleaning_log (
    run_id               INTEGER NOT NULL,
    step_no              INTEGER NOT NULL,
    step                 TEXT    NOT NULL,
    rows_affected        INTEGER NOT NULL,
    rows_remaining       INTEGER NOT NULL,
    invoices_remaining   INTEGER NOT NULL,
    customers_remaining  INTEGER NOT NULL,
    line_value_remaining NUMERIC(18,2) NOT NULL,
    PRIMARY KEY (run_id, step_no)
);

CREATE TABLE audit.disposition_summary (
    run_id      INTEGER NOT NULL,
    disposition TEXT    NOT NULL,
    rows        INTEGER NOT NULL,
    invoices    INTEGER NOT NULL,
    line_value  NUMERIC(18,2) NOT NULL,
    PRIMARY KEY (run_id, disposition)
);

CREATE TABLE audit.validation_results (
    run_id     INTEGER NOT NULL,
    check_name TEXT    NOT NULL,
    passed     BOOLEAN NOT NULL,
    detail     TEXT,
    PRIMARY KEY (run_id, check_name)
);
