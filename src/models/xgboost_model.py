"""XGBoost model factory, using the baseline settings in the source notebook."""
from xgboost import XGBRegressor


def create_xgboost_model(random_state: int = 42) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=100,
        learning_rate=0.01,  # notebook parameter: eta=0.01
        max_depth=10,
        subsample=0.7,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
    )
