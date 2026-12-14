"""Load and preprocess the PJME hourly electricity-demand dataset.

Adapted from Hourly_Energy_Consumption.ipynb:
- Cell 6: load PJME CSV
- Cell 8: rename PJME_MW to mw_energy_consumption
- Cells 12, 15, 21: copy, standardize column names, parse timestamps

This module deliberately does not remove duplicate timestamps, fill missing hours,
or impute demand values. Investigate these data-quality issues before deciding
how to handle them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "PJME_hourly.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "PJME_processed.csv"

TIMESTAMP_COLUMN = "datetime"
TARGET_COLUMN = "mw_energy_consumption"


def load_pjme(input_path: str | Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Load PJME data and return a standardized, chronologically sorted frame."""
    input_path = Path(input_path)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    if not input_path.exists():
        raise FileNotFoundError(
            f"PJME dataset not found: {input_path}\n"
            "Place PJME_hourly.csv in the project's data/raw/ directory."
        )

    df = pd.read_csv(input_path, low_memory=False)

    required_columns = {"Datetime", "PJME_MW"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Expected columns {sorted(required_columns)}; "
            f"missing: {sorted(missing_columns)}. "
            f"Found: {df.columns.tolist()}"
        )

    # Based on notebook cells 8 and 15: standardize the target and timestamp names.
    df = df.rename(
        columns={
            "Datetime": TIMESTAMP_COLUMN,
            "PJME_MW": TARGET_COLUMN,
        }
    ).copy()

    # Based on notebook cell 21.
    df[TIMESTAMP_COLUMN] = pd.to_datetime(
        df[TIMESTAMP_COLUMN], errors="coerce"
    )
    if df[TIMESTAMP_COLUMN].isna().any():
        bad_count = int(df[TIMESTAMP_COLUMN].isna().sum())
        raise ValueError(f"Found {bad_count} invalid or missing timestamps.")

    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if df[TARGET_COLUMN].isna().any():
        bad_count = int(df[TARGET_COLUMN].isna().sum())
        raise ValueError(f"Found {bad_count} missing or non-numeric demand values.")

    # Keep duplicate timestamps and irregular time gaps for explicit investigation.
    # Sorting is safe and makes later chronological splitting reproducible.
    df = df.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)

    return df


def save_processed_data(
    df: pd.DataFrame, output_path: str | Path = DEFAULT_OUTPUT
) -> Path:
    """Save the processed dataframe as CSV and return the output path."""
    output_path = Path(output_path)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess the PJME dataset.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    df = load_pjme(args.input)
    output_path = save_processed_data(df, args.output)

    print(f"Loaded and preprocessed {len(df):,} rows.")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Duplicate timestamps retained for investigation: "
          f"{df[TIMESTAMP_COLUMN].duplicated().sum():,}")
    print(f"Date range: {df[TIMESTAMP_COLUMN].min()} to "
          f"{df[TIMESTAMP_COLUMN].max()}")
    print(f"Saved processed dataset to: {output_path}")


if __name__ == "__main__":
    main()
