import numpy as np
import pandas as pd

from src.features.build_features import add_calendar_features
from src.models.evaluate import regression_metrics, chronological_split


def test_calendar_features_are_created():
    frame = pd.DataFrame({
        "datetime": pd.date_range("2024-01-01", periods=48, freq="h"),
        "mw_energy_consumption": np.arange(48, dtype=float) + 100,
    })
    result = add_calendar_features(frame)
    expected = {
        "year", "month", "hour_of_day", "day_of_week", "season",
        "holidays", "hour_of_day_sin", "hour_of_day_cos",
        "season_sin", "season_cos", "day_of_week_sin", "day_of_week_cos",
    }
    assert expected.issubset(result.columns)
    assert len(result) == len(frame)


def test_regression_metrics_are_finite_for_nonconstant_targets():
    metrics = regression_metrics([10, 20, 30], [11, 19, 31])
    assert metrics["MAE"] == 1.0
    assert metrics["RMSE"] > 0
    assert np.isfinite(metrics["R2"])


def test_chronological_split_keeps_later_rows_in_test():
    frame = pd.DataFrame({
        "datetime": pd.date_range("2024-01-01", periods=10, freq="h"),
        "value": range(10),
    })
    train, test = chronological_split(frame, test_fraction=0.2)
    assert train["datetime"].max() < test["datetime"].min()
    assert len(test) == 2
