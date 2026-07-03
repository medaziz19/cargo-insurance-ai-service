from datetime import date, datetime
from typing import Dict


def clamp(value: float, min_value: float = 0.0, max_value: float = 1.0) -> float:
    return max(min_value, min(max_value, value))


def compute_trip_days(departure_date: date, arrival_date: date) -> int:
    return max(1, (arrival_date - departure_date).days)


def annualized_base_premium(cargo_value: float, base_rate: float, trip_days: int) -> float:
    return cargo_value * base_rate * (trip_days / 365.0)


def compute_premium_breakdown(cargo_value: float, base_rate: float, trip_days: int, risk_score: float) -> Dict[str, float | dict]:
    base_premium = annualized_base_premium(cargo_value, base_rate, trip_days)
    risk_multiplier = 1.0 + (risk_score * 2.0)
    total_premium = base_premium * risk_multiplier

    deductibles = {
        "standard": round(total_premium * 0.05, 2),
        "low": round(total_premium * 0.02, 2),
        "high": round(total_premium * 0.10, 2),
    }
    coverage_options = {
        "basic": 0.8,
        "standard": 1.0,
        "premium": 1.2,
    }

    return {
        "base_premium": round(base_premium, 2),
        "risk_multiplier": round(risk_multiplier, 4),
        "total_premium": round(total_premium, 2),
        "deductibles": deductibles,
        "coverage_options": coverage_options,
    }


def risk_category(score: float) -> str:
    # Empirical thresholds from XGBoost retrained model score distribution.
    # min=0.491, p33=0.5883, p66=0.6316, max=0.7302
    if score < 0.5883:
        return "low"
    if score < 0.6316:
        return "medium"
    return "high"


def utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
