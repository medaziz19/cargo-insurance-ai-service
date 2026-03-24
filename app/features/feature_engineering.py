from datetime import date
from typing import Dict

import pandas as pd

from app.features.risk_indicators import compute_historical_pattern
from app.utils.helpers import compute_trip_days


def build_model_features(
    cargo_value: float,
    transport_type: str,
    hazardous_materials: bool,
    temperature_controlled: bool,
    weather_data: Dict[str, float],
    route_data: Dict[str, float],
    geopolitical_data: Dict[str, float],
    incidents_df: pd.DataFrame,
    region: str,
    departure_date: date,
    arrival_date: date,
) -> Dict[str, float | str]:
    historical = compute_historical_pattern(incidents_df, region=region, transport_type=transport_type)
    trip_days = compute_trip_days(departure_date, arrival_date)

    return {
        "cargo_value": cargo_value,
        "trip_days": float(trip_days),
        "transport_type": transport_type,
        "hazardous_materials": float(hazardous_materials),
        "temperature_controlled": float(temperature_controlled),
        "weather_risk_index": weather_data.get("weather_risk_index", 0.25),
        "route_risk_index": route_data.get("route_risk_index", 0.4),
        "geopolitical_risk_score": geopolitical_data.get("geopolitical_risk_score", 0.3),
        "historical_incident_rate": historical["historical_incident_rate"],
        "historical_trend": historical["historical_trend"],
        "historical_risk_index": historical["historical_risk_index"],
    }


def risk_breakdown(features: Dict[str, float | str]) -> Dict[str, float]:
    geopolitical = float(features.get("geopolitical_risk_score", 0.3))
    weather = float(features.get("weather_risk_index", 0.25))
    route = float(features.get("route_risk_index", 0.4))
    historical = float(features.get("historical_risk_index", 0.3))

    total = geopolitical + weather + route + historical
    if total == 0:
        return {
            "geopolitical": 0.25,
            "weather": 0.25,
            "route": 0.25,
            "historical": 0.25,
        }

    return {
        "geopolitical": round(geopolitical / total, 4),
        "weather": round(weather / total, 4),
        "route": round(route / total, 4),
        "historical": round(historical / total, 4),
    }
