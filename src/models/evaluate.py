"""Regression metrics and chronological train/test split utilities."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    nonzero = np.abs(y_true) > 1e-12
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100) if nonzero.any() else float("nan")
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_percent": mape,
        "R2": float(r2_score(y_true, y_pred)),
    }


def chronological_split(
    df: pd.DataFrame,
    timestamp_column: str = "datetime",
    test_fraction: float = 0.2,
):
    """Split by time; never randomly shuffle time-series observations."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    ordered = df.sort_values(timestamp_column).reset_index(drop=True)
    split_index = int(len(ordered) * (1 - test_fraction))
    if split_index < 1 or split_index >= len(ordered):
        raise ValueError("Not enough rows for the requested split.")
    return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()


def compare_results(results: list[dict]) -> pd.DataFrame:
    """Convert metric dictionaries into a table sorted by RMSE."""
    frame = pd.DataFrame(results)
    if not frame.empty and "RMSE" in frame:
        frame = frame.sort_values("RMSE").reset_index(drop=True)
    return frame
