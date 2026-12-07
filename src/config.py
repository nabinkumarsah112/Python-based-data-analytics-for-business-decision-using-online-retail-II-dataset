"""Central configuration: database settings, paths, study periods and seeds.

Every study window used in the thesis (Chapter 3, Table 10) is defined here, so
that no analysis module hard-codes a date. Values can be overridden with
environment variables (or a .env file) for the database and raw-file path only.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    """Minimal .env reader so the project works without python-dotenv."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()

# --- Paths -----------------------------------------------------------------
SQL_DIR = ROOT / "sql"
REPORTS_DIR = ROOT / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"
RAW_FILE = Path(os.environ.get("RETAIL_RAW_FILE", ROOT / "data" / "raw" / "online_retail_II.xlsx"))

# --- Database --------------------------------------------------------------
DB = {
    "host": os.environ.get("RETAIL_DB_HOST", "localhost"),
    "port": int(os.environ.get("RETAIL_DB_PORT", "5432")),
    "name": os.environ.get("RETAIL_DB_NAME", "retail_analytics"),
    "user": os.environ.get("RETAIL_DB_USER", "retail"),
    "password": os.environ.get("RETAIL_DB_PASSWORD", "retail"),
}


def database_url() -> str:
    return (
        f"postgresql+psycopg2://{DB['user']}:{DB['password']}"
        f"@{DB['host']}:{DB['port']}/{DB['name']}"
    )


# --- Reproducibility -------------------------------------------------------
SEED = 42
N_SEEDS_STABILITY = 20          # K-Means stability runs (Chapter 3, 3.6.2)
N_BOOTSTRAP = 2000              # bootstrap resamples (Chapter 3, 3.6.1 and 3.6.5)

# --- Source workbook -------------------------------------------------------
SHEET_1 = "Year 2009-2010"
SHEET_2 = "Year 2010-2011"

# --- Cleaning --------------------------------------------------------------
# Stock codes that are not merchandise (postage, fees, manual entries, tests, vouchers).
NON_PRODUCT_REGEX = (
    r"^(POST|DOT|M|C2|D|S|B|CRUK|ADJUST2?|AMAZONFEE|BANK CHARGES|TEST[0-9]+|GIFT_[0-9]+_[0-9]+)$"
)

# --- Study periods (Chapter 3, Section 3.5) --------------------------------
ANALYSIS_START = datetime(2009, 12, 1)
ANALYSIS_END = datetime(2011, 12, 9)        # exclusive: 9 Dec 2011 is a partial day
WEEK_ORIGIN = datetime(2009, 12, 7)         # Monday of week 1
N_WEEKS = 104                               # weeks 1..104 end on Sunday 4 Dec 2011

TRAIN_WEEKS = 78                            # forecasting design/tuning window: weeks 1-78
FORECAST_HORIZON = 4                        # weeks
SEASONAL_LAG = 52                           # weeks

LABEL_WINDOW_DAYS = 91                      # 13 weeks
CUTOFF_TRAIN = WEEK_ORIGIN + timedelta(weeks=TRAIN_WEEKS)        # 2011-06-06 (start of week 79)
CUTOFF_TEST = WEEK_ORIGIN + timedelta(weeks=91)                  # 2011-09-05 (start of week 92)
CUTOFF_SEGMENTATION = CUTOFF_TEST

BASKET_SPLIT = datetime(2010, 12, 1)        # period A < split <= period B

# --- Modelling choices fixed before evaluation -----------------------------
K_RANGE = range(2, 11)                      # K-Means candidates (Chapter 3)
K_MIN_SELECT = 3                            # fewer than three segments cannot support differentiated actions
BASKET_MIN_SUPPORT_STEPS = [0.01, 0.0075, 0.005, 0.004]
BASKET_MIN_RULES = 20
BASKET_MAX_LEN = 3
BASKET_MIN_CONFIDENCE = 0.3
BASKET_MIN_LIFT = 1.2
BASKET_TOP_N = 20
AUC_THRESHOLD = 0.70
TOP_K_FRACTIONS = (0.10, 0.20)

for _d in (TABLES_DIR, FIGURES_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
