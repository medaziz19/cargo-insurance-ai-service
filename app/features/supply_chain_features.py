from __future__ import annotations

from datetime import date
from typing import Any, Dict

import pandas as pd

TRANSPORT_MODE_MAP = {
    "maritime": "Sea",
    "air": "Air",
    "road": "Road",
    "rail": "Rail",
    "sea": "Sea",
}

WEATHER_CATEGORY_ORDER = ["Clear", "Rain", "Fog", "Storm", "Hurricane"]
TRAIN_FEATURE_COLUMNS = [
    "Transport_Mode",
    "Product_Category",
    "Distance_km",
    "Weight_MT",
    "Fuel_Price_Index",
    "Geopolitical_Risk_Score",
    "Weather_Condition",
    "Carrier_Reliability_Score",
    "Lead_Time_Days",
    "month",
    "dow",
    "quarter",
    "distance_weight_ratio",
    "weight_per_km",
]
CATEGORICAL_COLUMNS = [
    "Transport_Mode",
    "Product_Category",
    "Weather_Condition",
]
NUMERIC_COLUMNS = [col for col in TRAIN_FEATURE_COLUMNS if col not in CATEGORICAL_COLUMNS]


def normalize_transport_mode(value: str | None) -> str:
    if not value:
        return "Road"
    return TRANSPORT_MODE_MAP.get(value.strip().lower(), value.strip().title())


def normalize_weather_condition(value: str | None, weather_risk_index: float | None = None) -> str:
    if value:
        normalized = value.strip().title()
        if normalized in WEATHER_CATEGORY_ORDER:
            return normalized

    risk = weather_risk_index if weather_risk_index is not None else 0.25
    if risk >= 0.8:
        return "Hurricane"
    if risk >= 0.6:
        return "Storm"
    if risk >= 0.4:
        return "Fog"
    if risk >= 0.2:
        return "Rain"
    return "Clear"


def map_supply_chain_feature_row(
    *,
    cargo_value: float,
    transport_type: str,
    origin: str,
    destination: str,
    departure_date: date,
    arrival_date: date,
    route_data: Dict[str, Any],
    geopolitical_data: Dict[str, Any],
    weather_data: Dict[str, Any],
    cargo_type: str | None = None,
    product_category: str | None = None,
    weight_mt: float | None = None,
    fuel_price_index: float | None = None,
    carrier_reliability_score: float | None = None,
) -> Dict[str, Any]:
    trip_days = max(1, (arrival_date - departure_date).days)
    distance_km = float(route_data.get("distance_km", 0.0) or 0.0)
    weather_condition = normalize_weather_condition(
        weather_data.get("weather_condition"),
        weather_data.get("weather_risk_index"),
    )

    cargo_category = product_category or cargo_type or "General"
    resolved_weight = float(weight_mt) if weight_mt is not None else max(1.0, cargo_value / 1000.0)
    resolved_fuel_index = (
        float(fuel_price_index)
        if fuel_price_index is not None
        else round(1.0 + float(route_data.get("route_risk_index", 0.4) or 0.4) * 2.0, 3)
    )
    resolved_carrier_score = float(carrier_reliability_score) if carrier_reliability_score is not None else 0.75
    distance_weight_ratio = round(distance_km / max(resolved_weight, 1e-6), 6)
    weight_per_km = round(resolved_weight / max(distance_km, 1e-6), 6)

    return {
        "Transport_Mode": normalize_transport_mode(transport_type),
        "Product_Category": cargo_category,
        "Distance_km": distance_km,
        "Weight_MT": resolved_weight,
        "Fuel_Price_Index": resolved_fuel_index,
        "Geopolitical_Risk_Score": float(geopolitical_data.get("geopolitical_risk_score", 0.3) or 0.3),
        "Weather_Condition": weather_condition,
        "Carrier_Reliability_Score": resolved_carrier_score,
        "Lead_Time_Days": float(trip_days),
        "month": departure_date.month,
        "dow": departure_date.weekday(),
        "quarter": ((departure_date.month - 1) // 3) + 1,
        "distance_weight_ratio": distance_weight_ratio,
        "weight_per_km": weight_per_km,
    }


def build_training_features(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values("Date").reset_index(drop=True)
    frame["month"] = frame["Date"].dt.month
    frame["dow"] = frame["Date"].dt.dayofweek
    frame["quarter"] = frame["Date"].dt.quarter
    frame["distance_weight_ratio"] = frame["Distance_km"] / frame["Weight_MT"].clip(lower=1e-6)
    frame["weight_per_km"] = frame["Weight_MT"] / frame["Distance_km"].clip(lower=1e-6)
    frame["Transport_Mode"] = frame["Transport_Mode"].astype(str).str.title()
    frame["Weather_Condition"] = frame["Weather_Condition"].astype(str).str.title()
    frame["Product_Category"] = frame["Product_Category"].astype(str)
    return frame[TRAIN_FEATURE_COLUMNS]
