"""Load: bulk-load the raw table and keep the audit trail (runs, cleaning steps)."""
from __future__ import annotations

import io

import pandas as pd

from src import db
from src.extract import RAW_COLUMNS


def raw_row_count() -> int:
    return int(db.scalar("SELECT COUNT(*) FROM raw.online_retail_raw"))


def copy_raw(df: pd.DataFrame) -> int:
    """Replace the content of raw.online_retail_raw with df using COPY (fast, idempotent)."""
    buffer = io.StringIO()
    df[RAW_COLUMNS].to_csv(buffer, index=False, header=False, na_rep="")
    buffer.seek(0)
    cols = ", ".join(RAW_COLUMNS)
    conn = db.get_engine().raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE raw.online_retail_raw")
            cur.copy_expert(f"COPY raw.online_retail_raw ({cols}) FROM STDIN WITH (FORMAT csv, NULL '')", buffer)
        conn.commit()
    finally:
        conn.close()
    return raw_row_count()


# --- Audit trail -------------------------------------------------------------
def start_run() -> int:
    return int(db.insert_returning("INSERT INTO audit.pipeline_runs DEFAULT VALUES RETURNING run_id"))


def finish_run(run_id: int, status: str, **counts) -> None:
    db.execute(
        """UPDATE audit.pipeline_runs
           SET finished_at = now(), status = :status,
               rows_raw = :rows_raw, rows_sales = :rows_sales,
               rows_returns = :rows_returns, rows_quarantine = :rows_quarantine,
               notes = :notes
           WHERE run_id = :run_id""",
        {
            "run_id": run_id, "status": status,
            "rows_raw": counts.get("rows_raw"), "rows_sales": counts.get("rows_sales"),
            "rows_returns": counts.get("rows_returns"), "rows_quarantine": counts.get("rows_quarantine"),
            "notes": counts.get("notes"),
        },
    )
