# Pipeline documentation

## Flow

```
online_retail_II.xlsx (2 sheets)
   | extract.py     read both sheets, add source_sheet and source_row, assign row_id
   v
raw.online_retail_raw            untouched copy (COPY, idempotent: truncate and reload)
   | profile.py     raw profile -> reports/tables/raw_profile_*.csv
   | transform.py   staging.lines + ordered SQL rules; each row gets one reason code or none
   v
clean.sales_lines                product sales used by all analyses
clean.return_lines               cancellation lines (routed, not deleted)
quarantine.rejected_lines        every other removed line, with reason code
clean.product_names              most frequent standardised description per stock code
   | views.sql      analytics views and functions
   v
analytics.v_sales / v_daily_revenue / v_weekly_revenue / v_invoices / v_baskets
analytics.fn_customer_features(cutoff) / fn_window_spend(cutoff, days)
   | validate.py    11 checks; failure stops the run
   v
audit.pipeline_runs, audit.cleaning_log, audit.disposition_summary, audit.validation_results
```

## Schemas

| Schema | Content |
|---|---|
| `raw` | `online_retail_raw`: the workbook as loaded, 1,067,371 rows |
| `staging` | `lines`: working table with `line_revenue` and `reason` |
| `clean` | `sales_lines`, `return_lines`, `product_names` |
| `quarantine` | `rejected_lines` (with `reason`) |
| `analytics` | views and functions used by the Python modules |
| `audit` | run history, step-by-step cleaning log, disposition summary, validation results |

## Idempotence and run history

`--init` drops and recreates everything. Without it, the raw table is reused (add `--reload-raw` to re-read the
workbook) and the cleaned tables are rebuilt from it, so repeated runs give identical counts while
`audit.pipeline_runs` keeps one row per run (status, row counts, notes).

## Where each thesis table comes from

| Thesis content | File |
|---|---|
| Raw profile (Chapter 3, Table 3; Chapter 4) | `reports/results/raw_profile.json`, `reports/tables/raw_profile_*.csv` |
| Impact of each cleaning rule (RQ1) | `reports/tables/cleaning_log.csv`, `disposition_summary.csv` |
| Cleaned data summary | `reports/results/cleaning_summary.json` |
| Validation evidence | `reports/tables/validation_results.csv`, `audit.validation_results` |
| Hypothesis decisions | `reports/tables/hypothesis_summary.csv` |
| Chapters 5 to 9 | the tables and figures named after each module in `reports/` |
