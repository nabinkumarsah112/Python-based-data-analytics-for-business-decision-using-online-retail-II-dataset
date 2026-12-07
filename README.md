# Online Retail Analytics: a Python and SQL decision-support workflow

Implementation for the thesis *Contribution of python-based data analytics in promoting effective decision
making in businesses* (case study: UCI **Online Retail II**, 1 Dec 2009 to 9 Dec 2011).

The repository holds the complete, reproducible workflow behind Chapters 4 to 9: a data pipeline
(extract, load, clean with row accounting, validate) in Python and PostgreSQL, and five analytical modules
(exploratory analysis, segmentation, market basket analysis, forecasting, repeat-purchase prediction) plus a
decision-value module. Every study window, threshold and random seed is fixed in `src/config.py`.

## What it produces

| Module | Command | Thesis chapter | Hypothesis |
|---|---|---|---|
| `src.pipeline` (cleaning with quarantine and audit log) | `python -m src.pipeline --init` | 4 | RQ1 |
| `src.analysis.eda` | via `run_all.py` | 5 | H1 |
| `src.analysis.segmentation` | via `run_all.py` | 6 | H2 |
| `src.analysis.basket` | via `run_all.py` | 7 | H3 |
| `src.analysis.forecasting` | via `run_all.py` | 8 | H4a |
| `src.analysis.sensitivity` (forecast comparison without same-day reversed orders) | via `run_all.py` | 8 | H4a robustness |
| `src.analysis.repeat_purchase` | via `run_all.py` | 8 | H4b |
| `src.analysis.decisions` | via `run_all.py` | 9 | RQ6 |

Outputs: `reports/tables/*.csv`, `reports/figures/*.png`, `reports/results/*.json`, and
`reports/tables/hypothesis_summary.csv` (the decision on each hypothesis).

## Requirements

* Python 3.10 or newer (tested with 3.12)
* PostgreSQL 14 or newer (tested with 16), and a database the pipeline can write to
* The dataset: download **Online Retail II** (UCI repository, ID 502, licence CC BY 4.0) and save the workbook as
  `data/raw/online_retail_II.xlsx`. The workbook is not included in this repository.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create the database and a user (once), for example with psql:

```sql
CREATE USER retail WITH PASSWORD 'retail' CREATEDB;
CREATE DATABASE retail_analytics OWNER retail;
```

Copy `.env.example` to `.env` and change the connection settings if yours differ.

## Run

```bash
python run_all.py --init      # first run: schemas, load workbook, clean, validate, all analyses (a few minutes; about 2.5 minutes in the reference run)
python run_all.py             # re-run the cleaning and all analyses on the stored raw data
python run_all.py --skip-etl  # re-run the analyses only
python -m src.pipeline --init # pipeline only (cleaning, validation, audit log)
pytest                        # data-quality, leakage and method tests (needs the pipeline to have run)
```

`--init` is the only option that drops existing data. Normal runs rebuild the cleaned tables deterministically
and keep the history in `audit.pipeline_runs`.

## Layout

```
src/config.py            study windows, thresholds, seeds, database settings
src/extract.py           read the two-sheet workbook, tag every row with sheet and row number
src/load.py              COPY into the raw table; pipeline run audit
src/transform.py         ordered cleaning rules (SQL), row accounting, cleaned/returns/quarantine tables
src/validate.py          11 post-load checks; a failed check stops the run
src/profile.py           raw-data profile (Chapters 3 and 4)
src/pipeline.py          entry point: extract, load, profile, transform, views, validate
src/analysis/            eda, segmentation, basket, forecasting, repeat_purchase, decisions, utils
sql/schema.sql           schemas raw, staging, clean, quarantine, analytics, audit
sql/views.sql            views and functions (weekly revenue, customer features, window spend)
tests/                   pytest suite
docs/                    pipeline documentation, cleaning rules, analysis design, evidence checklist
reports/                 generated tables, figures and results
```

## Reproducibility

Random seed 42 everywhere (with 20 extra seeds for the K-Means stability check); bootstrap with 2,000 resamples;
all windows defined once in `src/config.py`; raw data never modified; every removed row is kept in a quarantine
or returns table with a reason code; tests check row accounting, duplicate removal and the absence of leakage.

## Data licence and citation

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D (CC BY 4.0). Customers appear only as coded identifiers.
