from datetime import date
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class PredictRiskRequest(BaseModel):
    cargo_value: float = Field(..., gt=0)
    transport_type: Literal["maritime", "air", "road", "rail"]
    origin: str
    destination: str
    cargo_type: Optional[str] = None
    product_category: Optional[str] = None
    weight_mt: Optional[float] = Field(default=None, gt=0)
    fuel_price_index: Optional[float] = Field(default=None, ge=0)
    carrier_reliability_score: Optional[float] = Field(default=None, ge=0, le=1)
    origin_lat: float
    origin_lon: float
    destination_lat: float
    destination_lon: float
    departure_date: date
    arrival_date: date
    hazardous_materials: bool = False
    temperature_controlled: bool = False
    include_geopolitical: bool = True
    include_weather: bool = True


class ForecastRoutePattern(BaseModel):
    origin: str
    destination: str


class ForecastRiskRequest(BaseModel):
    region: Optional[str] = "global"
    route_pattern: Optional[ForecastRoutePattern] = None
    origin_lat: Optional[float] = None
    origin_lon: Optional[float] = None
    destination_lat: Optional[float] = None
    destination_lon: Optional[float] = None
    horizon_days: int = Field(default=30, ge=1, le=365)
    forecast_type: Literal["regional", "route", "global"] = "regional"
    include_weather: bool = True
    include_geopolitical: bool = True


class MonteCarloMetrics(BaseModel):
    scenarios: int
    var_90: float
    var_95: float
    var_99: float
    expected_shortfall_95: float
    extreme_probability: float
    percentiles: Dict[str, float]


class PremiumResponse(BaseModel):
    base_premium: float
    risk_multiplier: float
    total_premium: float
    deductibles: Dict[str, float]
    coverage_options: Dict[str, float]


class PredictRiskResponse(BaseModel):
    risk_score: float
    risk_category: str
    predicted_incidents: float
    confidence_score: float
    risk_breakdown: Dict[str, float]
    realized_volatility: float
    forecast_volatility: List[float]
    monte_carlo: MonteCarloMetrics
    premium: PremiumResponse
    timestamp: str


class ForecastSeries(BaseModel):
    dates: List[str]
    mean: List[float]
    lower_90: List[float]
    upper_90: List[float]
    volatility: List[float]


class ForecastRiskResponse(BaseModel):
    forecast_id: str
    forecast_type: str
    horizon_days: int
    forecast_scope: str = "global"
    scope_data_points: int = 0
    external_signals: Dict[str, object] = Field(default_factory=dict)
    forecast: ForecastSeries
    monte_carlo: MonteCarloMetrics
    trend_direction: str
    volatility_clustering: bool
    confidence_score: float
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    chronos_loaded: bool
    garch_loaded: bool
    data_points: int
    forecast_model_status: Dict[str, object]
