"""Extract: read the UCI Online Retail II workbook into one DataFrame.

The workbook has two sheets (one per trading year). Every row keeps its sheet
name and Excel row number so that any record can be traced back to the source.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config

EXPECTED_COLUMNS = [
    "Invoice", "StockCode", "Description", "Quantity",
    "InvoiceDate", "Price", "Customer ID", "Country",
]

RAW_COLUMNS = [
    "row_id", "source_sheet", "source_row", "invoice", "stock_code", "description",
    "quantity", "invoice_date", "price", "customer_id", "country",
]


def read_workbook(path: Path | str | None = None) -> pd.DataFrame:
    path = Path(path or config.RAW_FILE)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw file not found: {path}\n"
            "Download 'Online Retail II' from the UCI repository (ID 502) and place "
            "online_retail_II.xlsx in data/raw/ (or set RETAIL_RAW_FILE)."
        )
    sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    frames = []
    for name in (config.SHEET_1, config.SHEET_2):
        if name not in sheets:
            raise ValueError(f"Sheet '{name}' not found. Sheets present: {list(sheets)}")
        df = sheets[name].copy()
        missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Sheet '{name}' is missing columns: {missing}")
        df["source_sheet"] = name
        df["source_row"] = np.arange(2, len(df) + 2)   # Excel row numbers; row 1 is the header
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out = out.rename(columns={
        "Invoice": "invoice", "StockCode": "stock_code", "Description": "description",
        "Quantity": "quantity", "InvoiceDate": "invoice_date", "Price": "price",
        "Customer ID": "customer_id", "Country": "country",
    })
    out["row_id"] = np.arange(1, len(out) + 1)
    out["invoice"] = out["invoice"].astype(str).str.strip()
    out["stock_code"] = out["stock_code"].astype(str).str.strip()
    out["quantity"] = out["quantity"].astype("int64")
    out["invoice_date"] = pd.to_datetime(out["invoice_date"])
    out["price"] = out["price"].astype("float64")
    out["customer_id"] = pd.to_numeric(out["customer_id"], errors="coerce").astype("Int64")
    return out[RAW_COLUMNS]
