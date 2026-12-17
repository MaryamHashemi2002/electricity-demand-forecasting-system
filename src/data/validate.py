"""Data-quality checks for the PJME hourly demand dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "PJME_hourly.csv"
DEFAULT_REPORT = PROJECT_ROOT / "artifacts" / "reports" / "data_validation_report.json"


def validate_dataframe(df: pd.DataFrame) -> dict:
    report = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "errors": [],
        "warnings": [],
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_timestamps": None,
        "invalid_timestamps": None,
        "missing_target": None,
        "non_numeric_target": None,
        "infinite_target": None,
        "negative_demand": None,
        "missing_hour_gaps": None,
        "short_intervals": None,
    }
    required = {"Datetime", "PJME_MW"}
    missing = sorted(required.difference(df.columns))
    if missing:
        report["errors"].append(f"Missing required columns: {missing}")
        return report

    ts = pd.to_datetime(df["Datetime"], errors="coerce")
    target = pd.to_numeric(df["PJME_MW"], errors="coerce")
    report["invalid_timestamps"] = int(ts.isna().sum())
    report["missing_target"] = int(df["PJME_MW"].isna().sum())
    report["non_numeric_target"] = int(target.isna().sum() - df["PJME_MW"].isna().sum())
    report["infinite_target"] = int(np.isinf(target.dropna()).sum())
    report["negative_demand"] = int((target.dropna() < 0).sum())
    report["duplicate_timestamps"] = int(ts.dropna().duplicated().sum())

    if report["invalid_timestamps"]:
        report["errors"].append("Invalid or missing timestamps detected.")
    if report["non_numeric_target"] or report["missing_target"]:
        report["errors"].append("Missing or non-numeric target values detected.")
    if report["infinite_target"]:
        report["errors"].append("Infinite target values detected.")
    if report["negative_demand"]:
        report["warnings"].append("Negative demand values detected.")
    if report["duplicate_timestamps"]:
        report["warnings"].append("Duplicate timestamps detected; investigate before training.")

    ordered = pd.DataFrame({"datetime": ts}).dropna().sort_values("datetime")
    diffs = ordered["datetime"].diff().dropna()
    report["missing_hour_gaps"] = int((diffs > pd.Timedelta("1h")).sum())
    report["short_intervals"] = int(
        ((diffs > pd.Timedelta(0)) & (diffs < pd.Timedelta("1h"))).sum()
    )
    if report["missing_hour_gaps"]:
        report["warnings"].append("Intervals longer than one hour detected.")
    if report["short_intervals"]:
        report["warnings"].append("Intervals shorter than one hour detected.")
    report["status"] = "FAILED" if report["errors"] else (
        "WARNING" if report["warnings"] else "PASSED"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate raw PJME data.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    input_path = args.input if args.input.is_absolute() else PROJECT_ROOT / args.input
    report_path = args.report if args.report.is_absolute() else PROJECT_ROOT / args.report
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")
    report = validate_dataframe(pd.read_csv(input_path))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
