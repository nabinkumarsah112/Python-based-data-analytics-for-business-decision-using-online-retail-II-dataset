"""Database helpers: engine, SQL file execution with parameter tokens, query helpers."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src import config

_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = create_engine(config.database_url(), future=True)
    return _engine


def sql_params() -> dict[str, str]:
    """Tokens substituted into SQL files as {{token}}."""
    return {
        "analysis_start": config.ANALYSIS_START.strftime("%Y-%m-%d"),
        "analysis_end": config.ANALYSIS_END.strftime("%Y-%m-%d"),
        "week_origin": config.WEEK_ORIGIN.strftime("%Y-%m-%d"),
        "n_weeks": str(config.N_WEEKS),
        "non_product_regex": config.NON_PRODUCT_REGEX,
        "sheet_1": config.SHEET_1,
        "sheet_2": config.SHEET_2,
    }


def render(sql: str, extra: dict[str, str] | None = None) -> str:
    params = sql_params()
    if extra:
        params.update(extra)
    for key, value in params.items():
        sql = sql.replace("{{" + key + "}}", value)
    return sql


def run_sql_file(path: str | Path, extra: dict[str, str] | None = None) -> None:
    sql = render(Path(path).read_text(encoding="utf-8"), extra)
    raw = get_engine().raw_connection()
    try:
        with raw.cursor() as cur:
            cur.execute(sql)
        raw.commit()
    finally:
        raw.close()


def execute(sql: str, params: dict | None = None) -> int:
    with get_engine().begin() as conn:
        result = conn.execute(text(render(sql)), params or {})
        return result.rowcount


def scalar(sql: str, params: dict | None = None):
    with get_engine().connect() as conn:
        return conn.execute(text(render(sql)), params or {}).scalar()


def query_df(sql: str, params: dict | None = None) -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(text(render(sql)), conn, params=params or {})


def insert_returning(sql: str, params: dict | None = None):
    """Run an INSERT ... RETURNING statement in its own committed transaction."""
    with get_engine().begin() as conn:
        return conn.execute(text(render(sql)), params or {}).scalar()
