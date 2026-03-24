import asyncio
import uuid
from datetime import timedelta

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
from app.services.gdelt_client import GDELTClient
from app.services.risk_predictor import RiskPredictor
from app.services.route_client import RouteClient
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

incidents_df = pd.DataFrame()
daily_series = None


@app.on_event("startup")
async def startup_event() -> None:
    global incidents_df, daily_series
    incidents_df = pd.read_csv(settings.historical_data_path)
    incidents_df["date"] = pd.to_datetime(incidents_df["date"])
    incidents_df = incidents_df.sort_values("date")

    risk_predictor.load_model()
    chronos_garch.load_chronos()

    daily_series = chronos_garch.prepare_daily_series(incidents_df)
    chronos_garch.fit_garch(daily_series)

    logger.info("Service startup completed with %s historical rows", len(incidents_df))


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=risk_predictor.model_loaded,
        chronos_loaded=chronos_garch.chronos_loaded,
        data_points=len(incidents_df),
    )


@app.post("/predict-risk", response_model=PredictRiskResponse)
async def predict_risk(payload: PredictRiskRequest) -> PredictRiskResponse:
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

    if not payload.include_weather:
        weather_data["weather_risk_index"] = 0.25
    if not payload.include_geopolitical:
        gdelt_data["geopolitical_risk_score"] = 0.3

    features = build_model_features(
        cargo_value=payload.cargo_value,
        transport_type=payload.transport_type,
        hazardous_materials=payload.hazardous_materials,
        temperature_controlled=payload.temperature_controlled,
        weather_data=weather_data,
        route_data=route_data,
        geopolitical_data=gdelt_data,
        incidents_df=incidents_df,
        region=payload.destination,
        departure_date=payload.departure_date,
        arrival_date=payload.arrival_date,
    )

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

    return PredictRiskResponse(
        risk_score=round(score, 4),
        risk_category=risk_category(score),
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
    forecast = chronos_garch.forecast(horizon=horizon)
    mc = chronos_garch.monte_carlo(horizon=horizon, n_sim=settings.monte_carlo_scenarios)

    last_date = incidents_df["date"].max().date() if not incidents_df.empty else pd.Timestamp.utcnow().date()
    dates = [(last_date + timedelta(days=i)).isoformat() for i in range(1, horizon + 1)]

    if len(forecast.mean) > 1 and forecast.mean[-1] > forecast.mean[0]:
        trend_direction = "increasing"
    elif len(forecast.mean) > 1 and forecast.mean[-1] < forecast.mean[0]:
        trend_direction = "decreasing"
    else:
        trend_direction = "stable"

    confidence = max(0.5, min(0.95, 1.0 - (float(sum(forecast.volatility)) / (horizon * 6.0))))
    vol_cluster = len(forecast.volatility) > 2 and max(forecast.volatility) > (min(forecast.volatility) * 1.2)

    return ForecastRiskResponse(
        forecast_id=f"fc_{uuid.uuid4().hex[:10]}",
        forecast_type=payload.forecast_type,
        horizon_days=horizon,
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
