"""Train baseline Random Forest and XGBoost models on PJME features.

Adapted from notebook cells 142 and 146. Uses a chronological holdout split.
The notebook's log1p target transform is retained and predictions are inverse-
transformed before metrics are calculated.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from evaluate import chronological_split, regression_metrics
from xgboost_model import create_xgboost_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "PJME_features.csv"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"

DROP_COLUMNS = {
    "datetime", "date", "mw_energy_consumption", "holidays", "season"
}


def prepare_xy(train_df: pd.DataFrame, test_df: pd.DataFrame):
    feature_columns = [
        c for c in train_df.columns
        if c not in DROP_COLUMNS and pd.api.types.is_numeric_dtype(train_df[c])
    ]
    if not feature_columns:
        raise ValueError("No numeric model features found.")
    X_train = train_df[feature_columns].replace([np.inf, -np.inf], np.nan)
    X_test = test_df[feature_columns].replace([np.inf, -np.inf], np.nan)
    # Fit imputation values on training data only.
    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)
    y_train = np.log1p(train_df["mw_energy_consumption"].astype(float))
    y_test = test_df["mw_energy_consumption"].astype(float)
    return X_train, X_test, y_train, y_test, feature_columns, medians


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    args = parser.parse_args()
    data_path = args.data if args.data.is_absolute() else PROJECT_ROOT / args.data
    if not data_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {data_path}")
    df = pd.read_csv(data_path, parse_dates=["datetime"])
    if "mw_energy_consumption" not in df:
        raise ValueError("Target column mw_energy_consumption is missing.")
    train_df, test_df = chronological_split(df, test_fraction=args.test_fraction)
    X_train, X_test, y_train, y_test, feature_columns, medians = prepare_xy(train_df, test_df)

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100, n_jobs=-1, random_state=42
        ),
        "XGBoost": create_xgboost_model(),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        prediction_log = model.predict(X_test)
        prediction = np.expm1(prediction_log)
        metrics = regression_metrics(test_df["mw_energy_consumption"], prediction)
        metrics["model"] = name
        results.append(metrics)
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(
            {
                "model": model,
                "feature_columns": feature_columns,
                "imputation_medians": medians.to_dict(),
                "target_transform": "log1p",
            },
            MODEL_DIR / f"{safe_name}.joblib",
        )
        print(f"{name}: {metrics}")

    results_df = pd.DataFrame(results).sort_values("RMSE")
    results_path = METRICS_DIR / "baseline_model_comparison.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nBest model by holdout RMSE: {results_df.iloc[0]['model']}")
    print(f"Metrics saved to: {results_path}")


if __name__ == "__main__":
    main()
