"""Calendar feature engineering adapted from notebook cells 53, 55, 103 and 109."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import holidays
except ImportError:  # Give a useful error only when holiday features are requested.
    holidays = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "PJME_processed.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "PJME_features.csv"


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    if "datetime" not in df.columns:
        raise ValueError("Expected a 'datetime' column. Run preprocess.py first.")
    result = df.copy()
    result["datetime"] = pd.to_datetime(result["datetime"], errors="coerce")
    if result["datetime"].isna().any():
        raise ValueError("Invalid timestamps found in datetime column.")

    dt = result["datetime"]
    # Notebook cell 53.
    result["date"] = dt.dt.normalize()
    result["year"] = dt.dt.year
    result["month"] = dt.dt.month
    result["hour_of_day"] = dt.dt.hour
    result["day_of_week"] = dt.dt.weekday

    month_to_season = {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    }
    result["season"] = dt.dt.month.map(month_to_season)

    # Original notebook flags the holiday itself and the preceding day.
    if holidays is None:
        raise ImportError("Install the 'holidays' package: python -m pip install holidays")
    us_holidays = holidays.country_holidays("US")
    date_values = dt.dt.date
    next_date_values = date_values + pd.Timedelta(days=1)
    holiday_flag = date_values.map(lambda d: d in us_holidays)
    holiday_eve_flag = next_date_values.map(lambda d: d in us_holidays)
    result["holidays"] = np.where(
        holiday_flag | holiday_eve_flag, "Holiday", "Normal day"
    )

    # Notebook cell 103: one-hot encoding, with stable columns.
    result["holidays_Holiday"] = (result["holidays"] == "Holiday").astype("int8")
    result["holidays_Normal day"] = (result["holidays"] == "Normal day").astype("int8")

    # Notebook cell 109: cyclical encoding.
    result["hour_of_day_sin"] = np.sin(2 * np.pi * result["hour_of_day"] / 24)
    result["hour_of_day_cos"] = np.cos(2 * np.pi * result["hour_of_day"] / 24)
    season_order = {"Winter": 1, "Spring": 2, "Summer": 3, "Autumn": 4}
    season_number = result["season"].map(season_order)
    result["season_sin"] = np.sin(2 * np.pi * season_number / 4)
    result["season_cos"] = np.cos(2 * np.pi * season_number / 4)
    result["day_of_week_sin"] = np.sin(2 * np.pi * result["day_of_week"] / 7)
    result["day_of_week_cos"] = np.cos(2 * np.pi * result["day_of_week"] / 7)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Create PJME calendar features.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    input_path = args.input if args.input.is_absolute() else PROJECT_ROOT / args.input
    output_path = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    if not input_path.exists():
        raise FileNotFoundError(f"Processed data not found: {input_path}")
    df = pd.read_csv(input_path, parse_dates=["datetime"])
    featured = add_calendar_features(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(output_path, index=False)
    print(f"Created {len(featured):,} rows and {featured.shape[1]} columns.")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
