import asyncio
import json
import uuid
from datetime import timedelta
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.features.feature_engineering import build_model_features, risk_breakdown
from app.schemas.schemas import (
    ForecastRiskRequest,
    ForecastRiskResponse,
    ForecastSeries,
    HealthResponse,
    MonteCarloMetrics,
    PredictRiskRequest,
    PredictRiskResponse,
    PremiumResponse,
)
from app.services.chronos_garch import ChronosGARCH
from app.services.chronos_garch import ForecastResult
from app.services.gdelt_client import GDELTClient
from app.services.risk_predictor import RiskPredictor
from app.services.route_client import RouteClient
from app.services.serper_client import SerperClient
from app.services.weather_client import WeatherClient
from app.utils.helpers import compute_premium_breakdown, risk_category, utc_now_iso
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

app = FastAPI(
    title="AI Risk Prediction Service",
    version="1.0.0",
    description="FastAPI service for cargo insurance risk prediction, Chronos forecasting, GARCH volatility and Monte Carlo analytics.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

risk_predictor = RiskPredictor()
chronos_garch = ChronosGARCH()
weather_client = WeatherClient()
route_client = RouteClient()
gdelt_client = GDELTClient()
serper_client = SerperClient()

incidents_df = pd.DataFrame()
daily_series = None

PORT_COORDINATES: dict[str, tuple[float, float]] = {
    "shanghai": (31.2304, 121.4737),
    "singapore": (1.3521, 103.8198),
    "hamburg": (53.5511, 9.9937),
    "rotterdam": (51.9244, 4.4777),
    "losangeles": (34.0522, -118.2437),
    "busan": (35.1796, 129.0756),
    "newyork": (40.7128, -74.0060),
    "tunis": (36.8065, 10.1815),
    "tunisia": (36.8065, 10.1815),
    "dubai": (25.2048, 55.2708),
    "uae": (25.2048, 55.2708),
}

GLOBAL_GDELT_ZONES: list[dict[str, object]] = [
    {
        "id": "red-sea-suez",
        "name": "Red Sea / Suez corridor",
        "type": "corridor",
        "origin": "Suez Canal",
        "destination": "Bab el-Mandeb",
        "lat": 22.8,
        "lon": 38.8,
    },
    {
        "id": "black-sea",
        "name": "Black Sea grain corridor",
        "type": "geopolitical",
        "origin": "Odessa",
        "destination": "Istanbul",
        "lat": 43.8,
        "lon": 31.2,
    },
    {
        "id": "taiwan-strait",
        "name": "Taiwan Strait",
        "type": "geopolitical",
        "origin": "Taiwan Strait",
        "destination": "Shanghai",
        "lat": 24.2,
        "lon": 120.8,
    },
    {
        "id": "strait-of-hormuz",
        "name": "Strait of Hormuz",
        "type": "geopolitical",
        "origin": "Strait of Hormuz",
        "destination": "Dubai",
        "lat": 26.6,
        "lon": 56.3,
    },
    {
        "id": "south-china-sea",
        "name": "South China Sea",
        "type": "geopolitical",
        "origin": "South China Sea",
        "destination": "Singapore",
        "lat": 12.0,
        "lon": 114.0,
    },
    {
        "id": "panama-canal",
        "name": "Panama Canal",
        "type": "corridor",
        "origin": "Panama Canal",
        "destination": "Los Angeles",
        "lat": 9.1,
        "lon": -79.7,
    },
    {
        "id": "rotterdam-north-sea",
        "name": "Rotterdam / North Sea",
        "type": "port",
        "origin": "Rotterdam",
        "destination": "North Sea",
        "lat": 52.4,
        "lon": 3.4,
    },
    {
        "id": "singapore-malacca",
        "name": "Singapore / Malacca Strait",
        "type": "corridor",
        "origin": "Singapore",
        "destination": "Malacca Strait",
        "lat": 2.5,
        "lon": 101.0,
    },
    {
        "id": "tunis-mediterranean",
        "name": "Tunis / Central Mediterranean",
        "type": "port",
        "origin": "Tunis",
        "destination": "Central Mediterranean",
        "lat": 36.0,
        "lon": 13.5,
    },
]


def _place_key(value: object) -> str:
    text = str(value or "").strip().lower()
    aliases = {
        "shangai": "shanghai",
        "shanghai port": "shanghai",
        "roterdam": "rotterdam",
        "la": "los angeles",
        "los angeles port": "los angeles",
        "ny": "new york",
        "newyork": "new york",
    }
    text = aliases.get(text, text)
    return "".join(char for char in text if char.isalnum())


def _match_place_mask(data: pd.DataFrame, columns: list[str], query: str) -> pd.Series:
    query_key = _place_key(query)
    mask = pd.Series(False, index=data.index)
    if not query_key:
        return mask

    values: dict[str, str] = {}
    for column in columns:
        if column not in data.columns:
            continue
        normalized = data[column].map(_place_key)
        mask = mask | normalized.str.contains(query_key, na=False) | normalized.map(lambda value: query_key in value)
        for raw_value, key in zip(data[column].astype(str), normalized):
            if key:
                values[key] = raw_value

    if mask.any() or not values:
        return mask

    match = get_close_matches(query_key, list(values.keys()), n=1, cutoff=0.78)
    if not match:
        return mask

    matched_key = match[0]
    fuzzy_mask = pd.Series(False, index=data.index)
    for column in columns:
        if column in data.columns:
            fuzzy_mask = fuzzy_mask | (data[column].map(_place_key) == matched_key)
    return fuzzy_mask


def _resolve_coordinates(place: str | None) -> tuple[float, float] | None:
    key = _place_key(place)
    if not key:
        return None
    if key in PORT_COORDINATES:
        return PORT_COORDINATES[key]
    match = get_close_matches(key, list(PORT_COORDINATES.keys()), n=1, cutoff=0.78)
    return PORT_COORDINATES[match[0]] if match else None


def _payload_coordinates(payload: ForecastRiskRequest, endpoint: str) -> tuple[float, float] | None:
    if endpoint == "origin" and payload.origin_lat is not None and payload.origin_lon is not None:
        return payload.origin_lat, payload.origin_lon
    if endpoint == "destination" and payload.destination_lat is not None and payload.destination_lon is not None:
        return payload.destination_lat, payload.destination_lon
    return None


def _forecast_places(payload: ForecastRiskRequest) -> tuple[str, str]:
    if payload.forecast_type == "route" and payload.route_pattern is not None:
        return payload.route_pattern.origin, payload.route_pattern.destination
    place = payload.region or "global"
    return place, place


def _scoped_incidents(payload: ForecastRiskRequest) -> tuple[pd.DataFrame, str]:
    if incidents_df.empty:
        return incidents_df, "empty"

    data = incidents_df
    if payload.forecast_type == "route" and payload.route_pattern is not None:
        origin_mask = _match_place_mask(data, ["origin", "region"], payload.route_pattern.origin)
        destination_mask = _match_place_mask(data, ["destination", "region"], payload.route_pattern.destination)
        scoped = data[origin_mask & destination_mask]
        if len(scoped) >= 20:
            return scoped, f"route:{payload.route_pattern.origin}->{payload.route_pattern.destination}"

        # Fall back to either endpoint when the exact lane has sparse history.
        partial = data[origin_mask | destination_mask]
        if len(partial) >= 20:
            return partial, f"route_partial:{payload.route_pattern.origin}->{payload.route_pattern.destination}"

    if payload.forecast_type == "regional" and payload.region:
        region_mask = _match_place_mask(data, ["region", "origin", "destination"], payload.region)
        scoped = data[region_mask]
        if len(scoped) >= 20:
            return scoped, f"region:{payload.region}"

    return data, "global_fallback"


def _forecast_engine_for_scope(series: pd.Series) -> ChronosGARCH:
    engine = ChronosGARCH()
    engine.pipeline = chronos_garch.pipeline
    engine.pipeline_kind = chronos_garch.pipeline_kind
    engine.chronos_loaded = chronos_garch.chronos_loaded
    engine.fit_garch(series)
    return engine


async def _external_forecast_signals(payload: ForecastRiskRequest) -> dict[str, object]:
    origin, destination = _forecast_places(payload)
    today = pd.Timestamp.utcnow().date()

    weather_payloads: list[dict[str, object]] = []
    if payload.include_weather:
        coords = [_payload_coordinates(payload, "origin") or _resolve_coordinates(origin)]
        destination_coords = _payload_coordinates(payload, "destination") or _resolve_coordinates(destination)
        if destination != origin and destination_coords is not None:
            coords.append(destination_coords)
        coords = [coord for coord in coords if coord is not None]

        if coords:
            weather_results = await asyncio.gather(
                *[weather_client.get_weather_risk(lat, lon, today) for lat, lon in coords],
                return_exceptions=True,
            )
            for result in weather_results:
                if isinstance(result, Exception):
                    continue
                weather_payloads.append(result)

    if weather_payloads:
        weather_risk = float(
            sum(float(item.get("weather_risk_index", 0.25)) for item in weather_payloads) / len(weather_payloads)
        )
        weather_condition = max(
            weather_payloads,
            key=lambda item: float(item.get("weather_risk_index", 0.25)),
        ).get("weather_condition", "Clear")
    else:
        weather_risk = 0.25
        weather_condition = "Default"

    if payload.include_geopolitical:
        gdelt_data = await gdelt_client.get_geopolitical_risk(origin, destination)
        geopolitical_risk = float(gdelt_data.get("geopolitical_risk_score", 0.3))
    else:
        gdelt_data = gdelt_client._fallback_result()
        geopolitical_risk = 0.3

    weather_component = weather_risk if payload.include_weather else 0.0
    geopolitical_component = geopolitical_risk if payload.include_geopolitical else 0.0
    mean_multiplier = 1.0 + (weather_component * 0.15) + (geopolitical_component * 0.20)
    volatility_multiplier = 1.0 + (weather_component * 0.25) + (geopolitical_component * 0.35)

    return {
        "applied": bool(payload.include_weather or payload.include_geopolitical),
        "weather_enabled": payload.include_weather,
        "geopolitical_enabled": payload.include_geopolitical,
        "weather_risk_index": round(weather_component, 4),
        "weather_condition": str(weather_condition),
        "geopolitical_risk_score": round(geopolitical_component, 4),
        "gdelt_negative_tone": gdelt_data.get("negative_tone"),
        "gdelt_volume_index": gdelt_data.get("volume_index"),
        "mean_multiplier": round(mean_multiplier, 4),
        "volatility_multiplier": round(volatility_multiplier, 4),
        "origin": origin,
        "destination": destination,
    }


def _adjust_forecast(forecast: ForecastResult, signals: dict[str, object]) -> ForecastResult:
    mean_multiplier = float(signals.get("mean_multiplier", 1.0))
    volatility_multiplier = float(signals.get("volatility_multiplier", 1.0))
    mean = [float(np.clip(value * mean_multiplier, 0, 1e6)) for value in forecast.mean]
    volatility = [float(np.clip(value * volatility_multiplier, 0.01, 100.0)) for value in forecast.volatility]
    z_90 = 1.645
    lower = [max(0.0, m - (z_90 * v)) for m, v in zip(mean, volatility)]
    upper = [max(0.0, m + (z_90 * v)) for m, v in zip(mean, volatility)]
    return ForecastResult(mean=mean, lower_90=lower, upper_90=upper, volatility=volatility)


def _monte_carlo_from_forecast(
    forecast: ForecastResult,
    series: np.ndarray | None,
    horizon: int,
    n_sim: int,
) -> dict[str, float | int | dict[str, float]]:
    mean = np.nan_to_num(np.asarray(forecast.mean, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
    vol = np.maximum(np.nan_to_num(np.asarray(forecast.volatility, dtype=float), nan=0.1, posinf=1.0, neginf=0.05), 0.01)
    rng = np.random.default_rng(seed=42)
    paths = np.maximum(0.0, mean + (rng.normal(0.0, 1.0, size=(n_sim, horizon)) * vol))
    totals = paths.sum(axis=1)
    totals_sorted = np.sort(totals)

    var_90 = float(np.percentile(totals_sorted, 90))
    var_95 = float(np.percentile(totals_sorted, 95))
    var_99 = float(np.percentile(totals_sorted, 99))
    tail = totals[totals >= var_95]
    expected_shortfall_95 = float(np.mean(tail)) if len(tail) > 0 else var_95

    if series is not None and len(series) >= horizon:
        rolling_totals = np.convolve(series.astype(float), np.ones(horizon), mode="valid")
        extreme_threshold = float(np.percentile(rolling_totals, 95))
    else:
        extreme_threshold = max(0.1, float(np.mean(mean)) * horizon * 1.5)
    extreme_probability = float(np.mean(totals > extreme_threshold))

    percentiles = {
        "5": float(np.percentile(totals_sorted, 5)),
        "25": float(np.percentile(totals_sorted, 25)),
        "50": float(np.percentile(totals_sorted, 50)),
        "75": float(np.percentile(totals_sorted, 75)),
        "95": float(np.percentile(totals_sorted, 95)),
    }
    return {
        "scenarios": int(n_sim),
        "var_90": float(np.clip(var_90, 0, 1e6)),
        "var_95": float(np.clip(var_95, 0, 1e6)),
        "var_99": float(np.clip(var_99, 0, 1e6)),
        "expected_shortfall_95": float(np.clip(expected_shortfall_95, 0, 1e6)),
        "extreme_probability": float(np.clip(extreme_probability, 0, 1)),
        "percentiles": {key: float(np.clip(value, 0, 1e6)) for key, value in percentiles.items()},
    }


def _forecast_model_status() -> dict[str, object]:
    report_path = Path(settings.forecast_backtest_report_path)
    status: dict[str, object] = {
        "chronos_loaded": chronos_garch.chronos_loaded,
        "chronos_model_name": settings.chronos_model_name,
        "chronos_pipeline": chronos_garch.pipeline_kind,
        "garch_loaded": chronos_garch.garch_fit is not None,
        "report_available": False,
        "quality": "not_evaluated",
        "report_path": str(report_path),
    }

    if not report_path.exists():
        return status

    try:
        with open(report_path, "r", encoding="utf-8") as file:
            report = json.load(file)
    except Exception as exc:
        status["quality"] = "report_unreadable"
        status["error"] = str(exc)
        return status

    summary = report.get("summary", {})
    status.update(
        {
            "report_available": True,
            "quality": report.get("quality_label", "not_evaluated"),
            "generated_at": report.get("generated_at"),
            "horizon_days": report.get("horizon_days"),
            "windows": report.get("windows"),
            "last_backtest_mae": summary.get("chronos_garch", {}).get("mae"),
            "best_baseline_mae": summary.get("best_baseline", {}).get("mae"),
            "interval_coverage_90": summary.get("interval_coverage_90"),
            "monte_carlo_valid": summary.get("monte_carlo_valid"),
        }
    )
    return status


def _gdelt_zone_recommendation(score: float) -> str:
    if score >= 0.7:
        return "Refer cargo bound for this corridor and review political violence and delay clauses."
    if score >= 0.5:
        return "Apply enhanced monitoring and require carrier or route-control validation."
    return "Keep in standard monitoring with normal underwriting controls."


async def _gdelt_zone_payload(zone: dict[str, object]) -> dict[str, object]:
    gdelt_data = await gdelt_client.get_geopolitical_risk(str(zone["origin"]), str(zone["destination"]))
    article_data = await serper_client.get_headline(str(zone["origin"]), str(zone["destination"]), str(zone["name"]))
    score = float(gdelt_data.get("geopolitical_risk_score", 0.3))
    volume = float(gdelt_data.get("volume_index", 0.0))
    tone = float(gdelt_data.get("negative_tone", 0.0))
    trend = float(gdelt_data.get("trend_index", 0.0))

    return {
        **zone,
        "score": round(score, 4),
        "gdelt_negative_tone": round(tone, 4),
        "gdelt_volume_index": round(volume, 4),
        "gdelt_trend_index": round(trend, 4),
        "driver": f"GDELT DOC signal: tone {tone:.2f}, volume {volume:.2f}, trend {trend:.2f}",
        "recommendation": _gdelt_zone_recommendation(score),
        "headline": article_data.get("headline"),
        "article_url": article_data.get("article_url"),
        "article_snippet": article_data.get("article_snippet"),
        "article_source": article_data.get("article_source"),
        "article_published_at": article_data.get("article_published_at"),
        "article_image": article_data.get("article_image"),
        "article_query": article_data.get("article_query"),
        "source": "GDELT DOC 2.0",
        "updated_at": utc_now_iso(),
    }


def _normalize_historical_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    data = raw_df.copy()

    if "date" not in data.columns and "Date" in data.columns:
        data["date"] = pd.to_datetime(data["Date"])
    elif "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"])
    else:
        raise ValueError("Historical dataset must contain either 'date' or 'Date' column")

    if "incident_count" not in data.columns:
        if "Disruption_Occurred" in data.columns:
            data["incident_count"] = pd.to_numeric(data["Disruption_Occurred"], errors="coerce").fillna(0.0)
        else:
            data["incident_count"] = 0.0

    if "region" not in data.columns:
        if "Destination_Port" in data.columns:
            data["region"] = data["Destination_Port"].astype(str)
        else:
            data["region"] = "global"

    if "transport_type" not in data.columns:
        if "Transport_Mode" in data.columns:
            mode_map = {
                "sea": "maritime",
                "maritime": "maritime",
                "air": "air",
                "road": "road",
                "rail": "rail",
            }
            data["transport_type"] = (
                data["Transport_Mode"].astype(str).str.strip().str.lower().map(mode_map).fillna("road")
            )
        else:
            data["transport_type"] = "road"

    if "origin" not in data.columns:
        if "Origin_Port" in data.columns:
            data["origin"] = data["Origin_Port"].astype(str)
        else:
            data["origin"] = "global"

    if "destination" not in data.columns:
        if "Destination_Port" in data.columns:
            data["destination"] = data["Destination_Port"].astype(str)
        else:
            data["destination"] = data["region"]

    normalized = data[["date", "incident_count", "region", "origin", "destination", "transport_type"]].copy()
    normalized = normalized.sort_values("date").reset_index(drop=True)
    return normalized


@app.on_event("startup")
async def startup_event() -> None:
    global incidents_df, daily_series
    raw = pd.read_csv(settings.historical_data_path)
    incidents_df = _normalize_historical_data(raw)

    risk_predictor.load_model()
    chronos_garch.load_chronos()

    daily_series = chronos_garch.prepare_daily_series(incidents_df)
    chronos_garch.fit_garch(daily_series)

    logger.info("Service startup completed with %s historical rows from %s", len(incidents_df), settings.historical_data_path)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=risk_predictor.model_loaded,
        chronos_loaded=chronos_garch.chronos_loaded,
        garch_loaded=chronos_garch.garch_fit is not None,
        data_points=len(incidents_df),
        forecast_model_status=_forecast_model_status(),
    )


@app.get("/gdelt-risk-zones")
async def gdelt_risk_zones(limit: int = 12) -> dict[str, object]:
    bounded_limit = max(1, min(limit, len(GLOBAL_GDELT_ZONES)))
    selected_zones = GLOBAL_GDELT_ZONES[:bounded_limit]
    results = await asyncio.gather(
        *[_gdelt_zone_payload(zone) for zone in selected_zones],
        return_exceptions=True,
    )

    zones: list[dict[str, object]] = []
    for zone, result in zip(selected_zones, results):
        if isinstance(result, Exception):
            logger.warning("GDELT global zone fallback used for %s: %s", zone["id"], result)
            fallback = gdelt_client._fallback_result()
            score = float(fallback["geopolitical_risk_score"])
            zones.append(
                {
                    **zone,
                    "score": round(score, 4),
                    "gdelt_negative_tone": fallback["negative_tone"],
                    "gdelt_volume_index": fallback["volume_index"],
                    "gdelt_trend_index": fallback["trend_index"],
                    "driver": "GDELT fallback signal used after API error",
                    "recommendation": _gdelt_zone_recommendation(score),
                    "headline": f'{zone["name"]} monitoring update',
                    "article_url": "",
                    "article_snippet": f'Live headline enrichment unavailable for {zone["origin"]} to {zone["destination"]}.',
                    "article_source": "GDELT + Serper fallback",
                    "article_published_at": "",
                    "article_image": "",
                    "article_query": f'"{zone["name"]}" news',
                    "source": "GDELT fallback",
                    "updated_at": utc_now_iso(),
                }
            )
        else:
            zones.append(result)

    zones.sort(key=lambda item: float(item.get("score", 0)), reverse=True)
    return {
        "source": "GDELT DOC 2.0",
        "generated_at": utc_now_iso(),
        "zones": zones,
    }


@app.post("/predict-risk", response_model=PredictRiskResponse)
async def predict_risk(payload: PredictRiskRequest) -> PredictRiskResponse:
    request_id = f"pr_{uuid.uuid4().hex[:8]}"
    logger.info(
        "[%s] /predict-risk start origin=%s destination=%s transport=%s include_weather=%s include_geopolitical=%s",
        request_id,
        payload.origin,
        payload.destination,
        payload.transport_type,
        payload.include_weather,
        payload.include_geopolitical,
    )

    weather_task = weather_client.get_weather_risk(payload.origin_lat, payload.origin_lon, payload.departure_date)
    route_task = route_client.get_route_risk(
        payload.origin_lat,
        payload.origin_lon,
        payload.destination_lat,
        payload.destination_lon,
        payload.transport_type,
    )
    gdelt_task = gdelt_client.get_geopolitical_risk(payload.origin, payload.destination)

    weather_data, route_data, gdelt_data = await asyncio.gather(
        weather_task,
        route_task,
        gdelt_task,
        return_exceptions=False,
    )
    logger.info("[%s] Weather payload: %s", request_id, weather_data)
    logger.info("[%s] Route payload: %s", request_id, route_data)
    logger.info("[%s] Geopolitical payload: %s", request_id, gdelt_data)

    if not payload.include_weather:
        weather_data["weather_risk_index"] = 0.25
        weather_data["weather_condition"] = "Clear"
    if not payload.include_geopolitical:
        gdelt_data["geopolitical_risk_score"] = 0.3

    logger.info(
        "[%s] External overrides applied weather=%s geopolitical=%s",
        request_id,
        not payload.include_weather,
        not payload.include_geopolitical,
    )

    features = build_model_features(
        cargo_value=payload.cargo_value,
        transport_type=payload.transport_type,
        origin=payload.origin,
        destination=payload.destination,
        hazardous_materials=payload.hazardous_materials,
        temperature_controlled=payload.temperature_controlled,
        weather_data=weather_data,
        route_data=route_data,
        geopolitical_data=gdelt_data,
        incidents_df=incidents_df,
        departure_date=payload.departure_date,
        arrival_date=payload.arrival_date,
        cargo_type=getattr(payload, "cargo_type", None),
        product_category=getattr(payload, "product_category", None),
        weight_mt=getattr(payload, "weight_mt", None),
        fuel_price_index=getattr(payload, "fuel_price_index", None),
        carrier_reliability_score=getattr(payload, "carrier_reliability_score", None),
    )

    model_feature_snapshot = {
        "Transport_Mode": features.get("Transport_Mode"),
        "Product_Category": features.get("Product_Category"),
        "Weather_Condition": features.get("Weather_Condition"),
        "Distance_km": features.get("Distance_km"),
        "Lead_Time_Days": features.get("Lead_Time_Days"),
        "Geopolitical_Risk_Score": features.get("Geopolitical_Risk_Score"),
        "Fuel_Price_Index": features.get("Fuel_Price_Index"),
        "Carrier_Reliability_Score": features.get("Carrier_Reliability_Score"),
    }
    logger.info("[%s] Model feature snapshot: %s", request_id, model_feature_snapshot)

    score = risk_predictor.predict_risk(features)
    breakdown = risk_breakdown(features)

    horizon_days = max(1, (payload.arrival_date - payload.departure_date).days)
    forecast = chronos_garch.forecast(horizon=horizon_days)
    mc = chronos_garch.monte_carlo(horizon=horizon_days, n_sim=settings.monte_carlo_scenarios)

    predicted_incidents = float(sum(forecast.mean))
    confidence = max(0.5, min(0.98, 1.0 - (float(sum(forecast.volatility)) / (horizon_days * 5.0))))

    premium = compute_premium_breakdown(
        cargo_value=payload.cargo_value,
        base_rate=settings.base_rate,
        trip_days=horizon_days,
        risk_score=score,
    )
    category = risk_category(score)

    logger.info(
        "[%s] Prediction result risk_score=%.4f category=%s predicted_incidents=%.4f",
        request_id,
        score,
        category,
        predicted_incidents,
    )

    return PredictRiskResponse(
        risk_score=round(score, 4),
        risk_category=category,
        predicted_incidents=round(predicted_incidents, 4),
        confidence_score=round(confidence, 4),
        risk_breakdown=breakdown,
        realized_volatility=round(chronos_garch.realized_volatility(window=30), 4),
        forecast_volatility=[round(v, 4) for v in forecast.volatility],
        monte_carlo=MonteCarloMetrics(**mc),
        premium=PremiumResponse(**premium),
        timestamp=utc_now_iso(),
    )


@app.post("/forecast-risk", response_model=ForecastRiskResponse)
async def forecast_risk(payload: ForecastRiskRequest) -> ForecastRiskResponse:
    horizon = payload.horizon_days
    scoped_df, scope_label = _scoped_incidents(payload)
    scoped_series = chronos_garch.prepare_daily_series(scoped_df) if not scoped_df.empty else daily_series
    scoped_engine = _forecast_engine_for_scope(scoped_series) if scoped_series is not None else chronos_garch

    base_forecast = scoped_engine.forecast(horizon=horizon)
    external_signals = await _external_forecast_signals(payload)
    forecast = _adjust_forecast(base_forecast, external_signals)
    mc = _monte_carlo_from_forecast(
        forecast,
        scoped_engine.series,
        horizon=horizon,
        n_sim=settings.monte_carlo_scenarios,
    )
    logger.info(
        "/forecast-risk type=%s region=%s route=%s scope=%s rows=%s weather=%.4f gdelt=%.4f mean_mult=%.4f vol_mult=%.4f",
        payload.forecast_type,
        payload.region,
        payload.route_pattern.model_dump() if payload.route_pattern else None,
        scope_label,
        len(scoped_df),
        external_signals["weather_risk_index"],
        external_signals["geopolitical_risk_score"],
        external_signals["mean_multiplier"],
        external_signals["volatility_multiplier"],
    )

    last_date = incidents_df["date"].max().date() if not incidents_df.empty else pd.Timestamp.utcnow().date()
    dates = [(last_date + timedelta(days=i)).isoformat() for i in range(1, horizon + 1)]

    if len(forecast.mean) > 1 and forecast.mean[-1] > forecast.mean[0]:
        trend_direction = "increasing"
    elif len(forecast.mean) > 1 and forecast.mean[-1] < forecast.mean[0]:
        trend_direction = "decreasing"
    else:
        trend_direction = "stable"

    confidence = max(0.5, min(0.95, 1.0 - (float(sum(forecast.volatility)) / (horizon * 6.0))))
    if scope_label.endswith("fallback"):
        confidence = min(confidence, 0.75)
    elif scope_label.startswith("route_partial"):
        confidence = min(confidence, 0.85)
    vol_cluster = len(forecast.volatility) > 2 and max(forecast.volatility) > (min(forecast.volatility) * 1.2)

    return ForecastRiskResponse(
        forecast_id=f"fc_{uuid.uuid4().hex[:10]}",
        forecast_type=payload.forecast_type,
        horizon_days=horizon,
        forecast_scope=scope_label,
        scope_data_points=int(len(scoped_df)),
        external_signals=external_signals,
        forecast=ForecastSeries(
            dates=dates,
            mean=[round(v, 4) for v in forecast.mean],
            lower_90=[round(v, 4) for v in forecast.lower_90],
            upper_90=[round(v, 4) for v in forecast.upper_90],
            volatility=[round(v, 4) for v in forecast.volatility],
        ),
        monte_carlo=MonteCarloMetrics(**mc),
        trend_direction=trend_direction,
        volatility_clustering=bool(vol_cluster),
        confidence_score=round(confidence, 4),
        timestamp=utc_now_iso(),
    )
