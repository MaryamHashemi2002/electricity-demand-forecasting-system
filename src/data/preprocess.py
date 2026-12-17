"""Load and clean the PJME hourly electricity-demand dataset.

Adapted from Hourly_Energy_Consumption.ipynb cells 6, 8, 12, 15 and 21.
This first version intentionally uses PJME only, not the original 12-company merge.
It does not silently deduplicate timestamps or fill missing hours.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "PJME_hourly.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "PJME_processed.csv"


def load_pjme(input_path: str | Path = DEFAULT_INPUT) -> pd.DataFrame:
    path = Path(input_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put PJME_hourly.csv in data/raw/."
        )

    df = pd.read_csv(path, low_memory=False)
    required = {"Datetime", "PJME_MW"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns {sorted(missing)}; found {list(df.columns)}")

    # Notebook cells 8 and 15: standardize column names.
    df = df.rename(columns={
        "Datetime": "datetime",
        "PJME_MW": "mw_energy_consumption",
    }).copy()

    # Notebook cell 21: parse timestamps.
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df["mw_energy_consumption"] = pd.to_numeric(
        df["mw_energy_consumption"], errors="coerce"
    )

    if df["datetime"].isna().any():
        raise ValueError(f"{df['datetime'].isna().sum()} invalid/missing timestamps found.")
    if df["mw_energy_consumption"].isna().any():
        raise ValueError(
            f"{df['mw_energy_consumption'].isna().sum()} invalid/missing demand values found."
        )

    # Preserve duplicates and gaps for investigation; only sort chronologically.
    return df.sort_values("datetime").reset_index(drop=True)


def save_processed_data(df: pd.DataFrame, output_path: str | Path = DEFAULT_OUTPUT) -> Path:
    path = Path(output_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess PJME hourly demand data.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    df = load_pjme(args.input)
    output = save_processed_data(df, args.output)
    print(f"Rows: {len(df):,}")
    print(f"Date range: {df['datetime'].min()} -> {df['datetime'].max()}")
    print(f"Duplicate timestamps retained: {df['datetime'].duplicated().sum():,}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
