"""Load and validate the grocery orders data.

One row = one product in one order: user (uid), order (oid), product (pid),
plus product name, aisle and department.

Promises:
- A missing file raises FileNotFoundError.
- A sheet with no rows raises ValueError.
- A missing required column raises ValueError.
- A missing value in an id column (uid, oid, pid) raises ValueError.
- The same product twice in the same order is kept once.
"""

from __future__ import annotations
from pathlib import Path

import pandas as pd
from grocery_recsys.config import  ID_COLUMNS,ORDERS_COLUMNS,ORDERS_PATH,SHEET_NAME

def _read_excel(path:Path,sheet:str,required_columns:tuple[str,...])->pd.DataFrame:
    """Read one Excel sheet and check it exists, is not empty and has the columns."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    df=pd.read_excel(path,sheet_name=sheet)
    if df.empty:
        raise  ValueError(f"Empty sheet '{sheet}' in {path}")
    missing =[col for col in required_columns if col not in df.columns]
    if missing:
        raise  ValueError(f"Columns missing in {path}:{missing}")
    return df

def load_orders(path: Path = ORDERS_PATH, sheet: str = SHEET_NAME) -> pd.DataFrame:
    """Read the orders sheet, validate the ids, drop duplicate order lines."""
    orders = _read_excel(path, sheet, ORDERS_COLUMNS)
    null_ids = orders[list(ID_COLUMNS)].isna().sum()
    if null_ids.any():
        raise ValueError(f"Missing ids: {null_ids[null_ids > 0].to_dict()}")
    return orders.drop_duplicates(subset=list(ID_COLUMNS)).reset_index(drop=True)