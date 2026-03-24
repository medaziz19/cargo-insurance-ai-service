import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None
    from sklearn.ensemble import RandomForestRegressor


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "historical_incidents.csv"
    model_path = root / "app" / "models" / "risk_model.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    df["trip_days"] = (df["date"].diff().dt.days.fillna(7).clip(lower=1)).astype(float)
    df["cargo_value"] = (50000 + (df["loss_amount"].fillna(10000) * 3.5)).clip(lower=10000)
    df["hazardous_materials"] = (df["transport_type"].isin(["maritime", "road"]).astype(float))
    df["temperature_controlled"] = (df["weather_condition"].isin(["fog", "storm"]).astype(float))
    df["weather_risk_index"] = df["weather_condition"].map(
        {
            "clear": 0.1,
            "rain": 0.3,
            "fog": 0.45,
            "storm": 0.75,
            "snow": 0.55,
        }
    ).fillna(0.25)
    df["route_risk_index"] = (df["incident_count"] / (df["incident_count"].max() + 1)).clip(0, 1)
    df["geopolitical_risk_score"] = (0.2 + df["region"].factorize()[0] / max(1, len(df["region"].unique()) * 2)).clip(0, 1)
    df["historical_incident_rate"] = df["incident_count"].rolling(14, min_periods=1).mean()
    df["historical_trend"] = df["incident_count"].diff().fillna(0)
    df["historical_risk_index"] = (
        (df["historical_incident_rate"] / (df["historical_incident_rate"].max() + 1))
        + (df["historical_trend"].clip(lower=0) / (df["historical_trend"].clip(lower=0).max() + 1))
    ).clip(0, 1)

    target = (
        0.35 * df["weather_risk_index"]
        + 0.25 * df["route_risk_index"]
        + 0.2 * df["geopolitical_risk_score"]
        + 0.2 * df["historical_risk_index"]
    ).clip(0, 1)

    features = [
        "cargo_value",
        "trip_days",
        "transport_type",
        "hazardous_materials",
        "temperature_controlled",
        "weather_risk_index",
        "route_risk_index",
        "geopolitical_risk_score",
        "historical_incident_rate",
        "historical_trend",
        "historical_risk_index",
    ]
    X = df[features]

    categorical = ["transport_type"]
    numeric = [col for col in features if col not in categorical]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", numeric),
        ]
    )

    if XGBRegressor is not None:
        model = XGBRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
        )
    else:
        model = RandomForestRegressor(n_estimators=300, random_state=42)

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X, target)

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
