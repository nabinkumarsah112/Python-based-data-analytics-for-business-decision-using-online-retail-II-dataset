import pytest

from src import db


@pytest.fixture(scope="session")
def database():
    """Skip database tests when the pipeline has not been run (or PostgreSQL is not reachable)."""
    try:
        n = db.scalar("SELECT COUNT(*) FROM clean.sales_lines")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Database not available or pipeline not run: {exc}")
    if not n:
        pytest.skip("clean.sales_lines is empty - run `python -m src.pipeline --init` first")
    return True
