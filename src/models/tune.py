"""Optuna hyperparameter tuning for Random Forest on chronological validation.

The source notebook used a small random search over Random Forest parameters.
This module replaces that search with Optuna, as planned for this project.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from evaluate import chronological_split
from train import DROP_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "PJME_features.csv"
OUTPUT = PROJECT_ROOT / "artifacts" / "reports" / "random_forest_optuna_study.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    data_path = args.data if args.data.is_absolute() else PROJECT_ROOT / args.data
    df = pd.read_csv(data_path, parse_dates=["datetime"]).sort_values("datetime")
    train_df, valid_df = chronological_split(df, test_fraction=0.2)

    features = [
        c for c in train_df.columns
        if c not in DROP_COLUMNS and pd.api.types.is_numeric_dtype(train_df[c])
    ]
    X_train = train_df[features].replace([np.inf, -np.inf], np.nan)
    X_valid = valid_df[features].replace([np.inf, -np.inf], np.nan)
    medians = X_train.median()
    X_train, X_valid = X_train.fillna(medians), X_valid.fillna(medians)
    y_train = np.log1p(train_df["mw_energy_consumption"].astype(float))
    y_valid = valid_df["mw_energy_consumption"].astype(float).to_numpy()

    def objective(trial):
        model = RandomForestRegressor(
            n_estimators=trial.suggest_int("n_estimators", 200, 1000, step=100),
            max_depth=trial.suggest_categorical("max_depth", [None, 10, 20, 30, 50, 70]),
            max_features=trial.suggest_categorical("max_features", ["sqrt", 0.7, 1.0]),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
            bootstrap=trial.suggest_categorical("bootstrap", [True, False]),
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X_train, y_train)
        pred = np.expm1(model.predict(X_valid))
        rmse = float(np.sqrt(mean_squared_error(y_valid, pred)))
        return rmse

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=args.trials)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    trials_df = study.trials_dataframe()
    trials_df.to_csv(OUTPUT, index=False)
    print(f"Best validation RMSE: {study.best_value:.4f}")
    print(f"Best parameters: {study.best_params}")
    print(f"Trials saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
