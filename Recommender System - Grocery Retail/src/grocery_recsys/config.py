"""Paths and constants shared across the package."""

from __future__ import annotations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT/"data"/"raw"
ORDERS_PATH=DATA_DIR/"Online Grocery Retail Customer Data.xlsx"
SHEET_NAME="data"

ORDERS_COLUMNS=(
    "uid", "oid", "pid", "pname", "aisle", "department",
    "aisle_department", "pname_aisle_department",
)
ID_COLUMNS=("uid","oid","pid")

RANDOM_STATE=42
