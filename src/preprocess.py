"""Notebook 02 as a script: raw USDA nutrition.csv -> data/processed/nutrition_clean.csv.

Usage:
    python -m src.preprocess --raw data/raw/nutrition.csv --out data/processed/nutrition_clean.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "protein", "fat", "carbohydrate", "fiber", "sugars", "sodium",
    "saturated_fatty_acids", "monounsaturated_fatty_acids",
    "polyunsaturated_fatty_acids",
]
TARGET = "calories"
ROOT = Path(__file__).resolve().parent.parent

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def clean_numeric(value) -> float:
    """Turn strings like '72g', '6.2 g' or '0.00 mg' into floats; anything else becomes NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    match = _NUMBER.search(str(value).replace(",", ""))
    return float(match.group()) if match else np.nan


def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep name + features + target, convert units to numbers, drop rows with no target,
    fill other gaps with the column median."""
    cols = ["name"] + [c for c in FEATURES if c in raw.columns] + [TARGET]
    missing = {"name", TARGET} - set(raw.columns)
    if missing:
        raise ValueError(f"raw data is missing columns: {sorted(missing)}")
    df = raw[cols].copy()
    for col in cols[1:]:
        df[col] = df[col].map(clean_numeric)
    df = df.dropna(subset=[TARGET])
    features = [c for c in cols[1:] if c != TARGET]
    df[features] = df[features].fillna(df[features].median())
    return df.reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "nutrition.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "nutrition_clean.csv")
    args = ap.parse_args(argv)
    df = preprocess(pd.read_csv(args.raw, index_col=0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"saved {len(df):,} rows -> {args.out}")


if __name__ == "__main__":
    main()
