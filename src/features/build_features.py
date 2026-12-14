"""Calendar feature engineering for hourly PJME demand.

Adapted from Hourly_Energy_Consumption.ipynb:
- Cell 53: date, year, month, hour_of_day, season, holidays, day_of_week
- Cell 55: convert date to datetime
- Cell 103: one-hot encode holidays
- Cell 109: cyclical sine/cosine encodings

No lag or rolling-window features are added here because they were not present
in the source notebook. They can be added later with leakage-safe logic.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import holidays

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "PJME_processed.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "PJME_features.csv"

TIMESTAMP_COLUMN = "datetime"
SEASON_ORDER = {"Winter": 1, "Spring": 2, "Summer": 3, "Autumn": 4}


def add_calendar_features(
    df: pd.DataFrame,
    timestamp_column: str = TIMESTAMP_COLUMN,
    country: str = "US",
) -> pd.DataFrame:
    """Return a copy of df with calendar and cyclical time features."""
    if timestamp_column not in df.columns:
        raise ValueError(
            f"Timestamp column '{timestamp_column}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    result = df.copy()
    result[timestamp_column] = pd.to_datetime(
        result[timestamp_column], errors="coerce"
    )
    if result[timestamp_column].isna().any():
        raise ValueError("Timestamp column contains invalid or missing values.")

    timestamps = result[timestamp_column]
    result["date"] = timestamps.dt.normalize()
    result["year"] = timestamps.dt.year
    result["month"] = timestamps.dt.month
    result["hour_of_day"] = timestamps.dt.hour

    # Same season definitions as notebook cell 53.
    month_to_season = {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    }
    result["season"] = timestamps.dt.month.map(month_to_season)

    # Preserve the notebook's rule: a public holiday and its eve are both flagged.
    country_holidays = holidays.country_holidays(country)
    dates = timestamps.dt.date
    next_dates = dates + pd.Timedelta(days=1)
    is_holiday = dates.map(lambda day: day in country_holidays)
    is_holiday_eve = next_dates.map(lambda day: day in country_holidays)
    result["holidays"] = np.where(
        is_holiday | is_holiday_eve, "Holiday", "Normal day"
    )

    # Monday=0 ... Sunday=6, matching notebook cell 53.
    result["day_of_week"] = timestamps.dt.weekday

    # Notebook cell 103: one-hot encode the holiday category.
    holiday_dummies = pd.get_dummies(
        result["holidays"], prefix="holidays", dtype=int
    )
    result = pd.concat([result, holiday_dummies], axis=1)

    # Notebook cell 109: cyclical encodings.
    result["hour_of_day_sin"] = np.sin(
        result["hour_of_day"] * (2.0 * np.pi / 24)
    )
    result["hour_of_day_cos"] = np.cos(
        result["hour_of_day"] * (2.0 * np.pi / 24)
    )

    season_number = result["season"].map(SEASON_ORDER)
    result["season_sin"] = np.sin(season_number * (2.0 * np.pi / 4))
    result["season_cos"] = np.cos(season_number * (2.0 * np.pi / 4))

    result["day_of_week_sin"] = np.sin(
        result["day_of_week"] * (2.0 * np.pi / 7)
    )
    result["day_of_week_cos"] = np.cos(
        result["day_of_week"] * (2.0 * np.pi / 7)
    )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build calendar features for the PJME dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    input_path = args.input
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    output_path = args.output
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    if not input_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {input_path}. "
            "Run src/data/preprocess.py first."
        )

    df = pd.read_csv(input_path, parse_dates=[TIMESTAMP_COLUMN])
    featured = add_calendar_features(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(output_path, index=False)

    print(f"Created calendar features for {len(featured):,} rows.")
    print(f"New columns: {[c for c in featured.columns if c not in df.columns]}")
    print(f"Saved feature dataset to: {output_path}")


if __name__ == "__main__":
    main()
