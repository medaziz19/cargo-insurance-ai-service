from datetime import date
from typing import Dict

import pandas as pd

from app.features.risk_indicators import compute_historical_pattern
from app.features.supply_chain_features import map_supply_chain_feature_row
from app.utils.helpers import compute_trip_days


def build_model_features(
    cargo_value: float,
    transport_type: str,
    origin: str,
    destination: str,
    hazardous_materials: bool,
    temperature_controlled: bool,
    weather_data: Dict[str, float],
    route_data: Dict[str, float],
    geopolitical_data: Dict[str, float],
    incidents_df: pd.DataFrame,
    departure_date: date,
    arrival_date: date,
    cargo_type: str | None = None,
    product_category: str | None = None,
    weight_mt: float | None = None,
    fuel_price_index: float | None = None,
    carrier_reliability_score: float | None = None,
) -> Dict[str, float | str]:
    if {"incident_count", "region", "transport_type"}.issubset(incidents_df.columns):
        historical = compute_historical_pattern(incidents_df, region=destination, transport_type=transport_type)
    else:
        historical = {
            "historical_incident_rate": 0.0,
            "historical_trend": 0.0,
            "historical_risk_index": 0.0,
        }
    trip_days = compute_trip_days(departure_date, arrival_date)
    supply_chain_features = map_supply_chain_feature_row(
        cargo_value=cargo_value,
        transport_type=transport_type,
        origin=origin,
        destination=destination,
        departure_date=departure_date,
        arrival_date=arrival_date,
        route_data=route_data,
        geopolitical_data=geopolitical_data,
        weather_data=weather_data,
        cargo_type=cargo_type,
        product_category=product_category,
        weight_mt=weight_mt,
        fuel_price_index=fuel_price_index,
        carrier_reliability_score=carrier_reliability_score,
    )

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
        **supply_chain_features,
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
