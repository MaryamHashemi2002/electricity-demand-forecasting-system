"""Weather feature integration placeholder.

The source Hourly_Energy_Consumption notebook contains no weather dataset,
weather API, geographic mapping, or weather-feature code. This module therefore
does not fabricate weather data. Implement this after choosing a documented
weather source and a PJME-appropriate geographic location.
"""
from __future__ import annotations
import pandas as pd


def merge_weather_features(
    demand: pd.DataFrame,
    weather: pd.DataFrame,
    timestamp_column: str = "datetime",
) -> pd.DataFrame:
    """Merge a supplied weather table onto demand timestamps.

    `weather` must contain the timestamp column and documented weather columns.
    The merge is left-sided so demand observations are not silently discarded.
    """
    if timestamp_column not in demand.columns or timestamp_column not in weather.columns:
        raise ValueError(f"Both dataframes must contain '{timestamp_column}'.")
    demand = demand.copy()
    weather = weather.copy()
    demand[timestamp_column] = pd.to_datetime(demand[timestamp_column], errors="raise")
    weather[timestamp_column] = pd.to_datetime(weather[timestamp_column], errors="raise")
    if weather[timestamp_column].duplicated().any():
        raise ValueError("Weather data has duplicate timestamps; resolve before merging.")
    return demand.merge(weather, on=timestamp_column, how="left", validate="many_to_one")
