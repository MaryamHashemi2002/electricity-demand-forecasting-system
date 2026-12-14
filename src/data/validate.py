
"""
Data validation module for the Electricity Demand Forecasting System.

Responsibilities:
- Validate raw electricity demand CSV files.
- Check schema, timestamps, missing values and duplicates.
- Validate numeric demand values.
- Check hourly time-series continuity.
- Generate a JSON validation report.

This module reports data quality issues. It does not modify or clean
the original dataset.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "PJME_hourly.csv"
)

DEFAULT_REPORT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "reports"
    / "data_validation_report.json"
)

DEFAULT_TIMESTAMP_COLUMN = "Datetime"
DEFAULT_TARGET_COLUMN = "PJME_MW"

EXPECTED_FREQUENCY = pd.Timedelta(hours=1)


# ============================================================
# 2. LOGGING CONFIGURATION
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


# ============================================================
# 3. VALIDATION REPORT
# ============================================================

@dataclass
class ValidationReport:
    """Stores the results of a dataset validation process."""

    dataset_name: str

    is_valid: bool = False

    row_count: int = 0
    column_count: int = 0

    columns: list[str] = field(default_factory=list)

    timestamp_column: str = ""
    target_column: str = ""

    start_date: str | None = None
    end_date: str | None = None

    missing_values: dict[str, int] = field(
        default_factory=dict
    )

    missing_percentages: dict[str, float] = field(
        default_factory=dict
    )

    duplicate_rows: int = 0
    duplicate_timestamps: int = 0

    invalid_timestamps: int = 0
    invalid_target_values: int = 0
    infinite_target_values: int = 0
    negative_target_values: int = 0

    out_of_order_timestamps: bool = False

    missing_hourly_intervals: int = 0
    irregular_intervals: int = 0

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the report into a JSON-compatible dictionary."""

        return asdict(self)


class DataValidationError(Exception):
    """Raised when a dataset fails critical validation checks."""


# ============================================================
# 4. DATAFRAME VALIDATION
# ============================================================

def validate_dataframe(
    df: pd.DataFrame,
    dataset_name: str = "unknown",
    timestamp_column: str = DEFAULT_TIMESTAMP_COLUMN,
    target_column: str = DEFAULT_TARGET_COLUMN,
    expected_frequency: pd.Timedelta = EXPECTED_FREQUENCY,
    fail_on_gaps: bool = False,
) -> ValidationReport:
    """
    Validate a raw electricity demand DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw electricity demand dataset.

    dataset_name : str
        Name of the dataset being validated.

    timestamp_column : str
        Name of the timestamp column.

    target_column : str
        Name of the electricity demand column.

    expected_frequency : pd.Timedelta
        Expected interval between observations.

    fail_on_gaps : bool
        If True, missing hourly intervals become validation errors.
        Otherwise, they are reported as warnings.

    Returns
    -------
    ValidationReport
        Complete dataset validation report.
    """

    report = ValidationReport(
        dataset_name=dataset_name,
        timestamp_column=timestamp_column,
        target_column=target_column,
    )

    # --------------------------------------------------------
    # 4.1 Basic dataset checks
    # --------------------------------------------------------

    if not isinstance(df, pd.DataFrame):
        report.errors.append(
            "Input data must be a pandas DataFrame."
        )
        return report

    report.row_count = len(df)
    report.column_count = len(df.columns)
    report.columns = df.columns.tolist()

    if df.empty:
        report.errors.append("Dataset is empty.")
        return report

    if df.columns.duplicated().any():
        duplicate_columns = (
            df.columns[df.columns.duplicated()].tolist()
        )

        report.errors.append(
            f"Duplicate column names: {duplicate_columns}"
        )

    # --------------------------------------------------------
    # 4.2 Required column checks
    # --------------------------------------------------------

    required_columns = [
        timestamp_column,
        target_column,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        report.errors.append(
            f"Missing required columns: {missing_columns}"
        )
        return report

    # --------------------------------------------------------
    # 4.3 Missing-value analysis
    # --------------------------------------------------------

    missing_counts = df.isnull().sum()

    report.missing_values = {
        str(column): int(count)
        for column, count in missing_counts.items()
    }

    report.missing_percentages = {
        str(column): round(
            float(count / len(df) * 100), 2
        )
        for column, count in missing_counts.items()
    }

    total_missing = int(missing_counts.sum())

    if total_missing > 0:
        logger.warning(
            "%s contains %s missing values.",
            dataset_name,
            total_missing,
        )

        for column, count in missing_counts.items():
            if count > 0:
                message = (
                    f"Column '{column}' contains "
                    f"{int(count)} missing values "
                    f"({count / len(df) * 100:.2f}%)."
                )

                if column in required_columns:
                    report.errors.append(message)
                else:
                    report.warnings.append(message)

    # --------------------------------------------------------
    # 4.4 Duplicate-row analysis
    # --------------------------------------------------------

    report.duplicate_rows = int(
        df.duplicated().sum()
    )

    if report.duplicate_rows > 0:
        report.errors.append(
            f"Found {report.duplicate_rows} duplicate rows."
        )

    # --------------------------------------------------------
    # 4.5 Timestamp validation
    # --------------------------------------------------------

    raw_timestamps = df[timestamp_column]

    timestamps = pd.to_datetime(
        raw_timestamps,
        errors="coerce",
    )

    report.invalid_timestamps = int(
        timestamps.isna().sum()
    )

    if report.invalid_timestamps > 0:
        report.errors.append(
            f"Found {report.invalid_timestamps} "
            "invalid or unparseable timestamps."
        )

    valid_timestamps = timestamps.dropna()

    if not valid_timestamps.empty:

        report.start_date = str(
            valid_timestamps.min()
        )

        report.end_date = str(
            valid_timestamps.max()
        )

        # Check whether timestamps are already chronological.
        report.out_of_order_timestamps = not (
            valid_timestamps.is_monotonic_increasing
        )

        if report.out_of_order_timestamps:
            report.warnings.append(
                "Timestamps are not in chronological order."
            )

        # Check duplicate timestamps.
        report.duplicate_timestamps = int(
            valid_timestamps.duplicated().sum()
        )

        if report.duplicate_timestamps > 0:
            report.errors.append(
                f"Found {report.duplicate_timestamps} "
                "duplicate timestamps."
            )

        # Check hourly continuity.
        #
        # Sorting is used only for validation.
        # The original DataFrame is not modified.

        sorted_timestamps = valid_timestamps.sort_values()

        time_differences = sorted_timestamps.diff().dropna()

        if not time_differences.empty:

            report.missing_hourly_intervals = int(
                (
                    time_differences > expected_frequency
                ).sum()
            )

            report.irregular_intervals = int(
                (
                    time_differences != expected_frequency
                ).sum()
            )

            if report.missing_hourly_intervals > 0:

                message = (
                    f"Found {report.missing_hourly_intervals} "
                    "gaps longer than the expected hourly interval."
                )

                if fail_on_gaps:
                    report.errors.append(message)
                else:
                    report.warnings.append(message)

            if report.irregular_intervals > (
                report.missing_hourly_intervals
            ):
                report.warnings.append(
                    "Some timestamps have irregular intervals "
                    "shorter than the expected hourly frequency."
                )

    # --------------------------------------------------------
    # 4.6 Electricity demand validation
    # --------------------------------------------------------

    target_values = pd.to_numeric(
        df[target_column],
        errors="coerce",
    )

    # Values that cannot be converted to numbers.
    invalid_mask = (
        df[target_column].notna()
        & target_values.isna()
    )

    report.invalid_target_values = int(
        invalid_mask.sum()
    )

    if report.invalid_target_values > 0:
        report.errors.append(
            f"Found {report.invalid_target_values} "
            "non-numeric electricity demand values."
        )

    # Check infinite values.
    infinite_mask = np.isinf(
        target_values.to_numpy(dtype=float)
    )

    report.infinite_target_values = int(
        infinite_mask.sum()
    )

    if report.infinite_target_values > 0:
        report.errors.append(
            f"Found {report.infinite_target_values} "
            "infinite electricity demand values."
        )

    # Check negative electricity demand.
    finite_values = target_values[
        np.isfinite(target_values)
    ]

    report.negative_target_values = int(
        (finite_values < 0).sum()
    )

    if report.negative_target_values > 0:
        report.errors.append(
            f"Found {report.negative_target_values} "
            "negative electricity demand values."
        )

    # --------------------------------------------------------
    # 4.7 Final validation status
    # --------------------------------------------------------

    report.is_valid = len(report.errors) == 0

    if report.is_valid:
        logger.info(
            "Dataset validation passed: %s",
            dataset_name,
        )
    else:
        logger.error(
            "Dataset validation failed: %s",
            dataset_name,
        )

    return report


# ============================================================
# 5. CSV VALIDATION
# ============================================================

def validate_csv(
    file_path: str | Path,
    timestamp_column: str = DEFAULT_TIMESTAMP_COLUMN,
    target_column: str = DEFAULT_TARGET_COLUMN,
    report_path: str | Path | None = DEFAULT_REPORT_PATH,
    fail_on_gaps: bool = False,
) -> ValidationReport:
    """
    Load and validate an electricity demand CSV file.

    The original CSV file is never modified.
    """

    file_path = Path(file_path)

    logger.info(
        "Starting validation for: %s",
        file_path,
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if not file_path.is_file():
        raise ValueError(
            f"Expected a CSV file, got: {file_path}"
        )

    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            f"Expected a CSV file, got: {file_path.suffix}"
        )

    # Read the raw dataset.
    df = pd.read_csv(
        file_path,
        low_memory=False,
    )

    logger.info(
        "Loaded dataset: %s rows, %s columns",
        len(df),
        len(df.columns),
    )

    # Validate its contents.
    report = validate_dataframe(
        df=df,
        dataset_name=file_path.name,
        timestamp_column=timestamp_column,
        target_column=target_column,
        fail_on_gaps=fail_on_gaps,
    )

    # Save the validation report.
    if report_path is not None:

        report_path = Path(report_path)

        report_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            report_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report.to_dict(),
                file,
                indent=4,
                ensure_ascii=False,
            )

        logger.info(
            "Validation report saved to: %s",
            report_path,
        )

    return report


# ============================================================
# 6. REPORT DISPLAY
# ============================================================

def print_validation_report(
    report: ValidationReport,
) -> None:
    """Print a readable summary of the validation results."""

    print("\n" + "=" * 65)
    print("ELECTRICITY DEMAND DATA VALIDATION REPORT")
    print("=" * 65)

    print(f"Dataset:             {report.dataset_name}")
    print(f"Status:              {'PASSED' if report.is_valid else 'FAILED'}")
    print(f"Rows:                {report.row_count:,}")
    print(f"Columns:             {report.column_count}")
    print(f"Timestamp column:    {report.timestamp_column}")
    print(f"Target column:       {report.target_column}")

    print(f"Start date:          {report.start_date}")
    print(f"End date:            {report.end_date}")

    print("\nDATA QUALITY CHECKS")
    print("-" * 65)

    print(f"Duplicate rows:      {report.duplicate_rows}")
    print(f"Duplicate timestamps:{report.duplicate_timestamps}")
    print(f"Invalid timestamps:  {report.invalid_timestamps}")
    print(f"Invalid target:      {report.invalid_target_values}")
    print(f"Infinite target:     {report.infinite_target_values}")
    print(f"Negative demand:     {report.negative_target_values}")
    print(f"Missing hour gaps:   {report.missing_hourly_intervals}")
    print(f"Irregular intervals: {report.irregular_intervals}")

    if report.errors:

        print("\nERRORS")
        print("-" * 65)

        for error in report.errors:
            print(f"[ERROR] {error}")

    if report.warnings:

        print("\nWARNINGS")
        print("-" * 65)

        for warning in report.warnings:
            print(f"[WARNING] {warning}")

    print("\n" + "=" * 65)


# ============================================================
# 7. COMMAND-LINE INTERFACE
# ============================================================

def main() -> None:
    """Run dataset validation from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Validate hourly electricity demand datasets."
        )
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the input CSV dataset.",
    )

    parser.add_argument(
        "--timestamp-column",
        type=str,
        default=DEFAULT_TIMESTAMP_COLUMN,
        help="Name of the timestamp column.",
    )

    parser.add_argument(
        "--target-column",
        type=str,
        default=DEFAULT_TARGET_COLUMN,
        help="Name of the electricity demand column.",
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Path where the JSON report will be saved.",
    )

    parser.add_argument(
        "--fail-on-gaps",
        action="store_true",
        help="Treat missing hourly intervals as validation errors.",
    )

    args = parser.parse_args()

    try:

        report = validate_csv(
            file_path=args.data,
            timestamp_column=args.timestamp_column,
            target_column=args.target_column,
            report_path=args.report,
            fail_on_gaps=args.fail_on_gaps,
        )

        print_validation_report(report)

        if not report.is_valid:
            raise SystemExit(1)

    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:

        logger.exception(
            "Data validation could not be completed."
        )

        raise SystemExit(1) from error


# ============================================================
# 8. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
