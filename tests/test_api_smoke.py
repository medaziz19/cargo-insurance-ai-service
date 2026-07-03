import importlib
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client() -> TestClient:
    root = Path(__file__).resolve().parents[1]
    os.environ["ENABLE_CHRONOS"] = "false"
    os.environ["HISTORICAL_DATA_PATH"] = str(root / "data" / "global_supply_chain_risk_2026.csv")
    os.environ["MODEL_PATH"] = str(root / "app" / "models" / "risk_model.pkl")
    os.environ["OPENWEATHER_API_KEY"] = ""
    os.environ["OPENROUTESERVICE_API_KEY"] = ""

    from app.config import get_settings

    get_settings.cache_clear()
    main = importlib.import_module("app.main")
    main = importlib.reload(main)

    with TestClient(main.app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model_loaded" in body
    assert "chronos_loaded" in body
    assert "garch_loaded" in body
    assert "forecast_model_status" in body
    assert body["data_points"] > 0


def test_predict_risk(client: TestClient) -> None:
    payload = {
        "cargo_value": 100000,
        "transport_type": "maritime",
        "origin": "Shanghai",
        "destination": "Rotterdam",
        "origin_lat": 31.2304,
        "origin_lon": 121.4737,
        "destination_lat": 51.9225,
        "destination_lon": 4.4792,
        "departure_date": "2026-04-01",
        "arrival_date": "2026-04-20",
        "hazardous_materials": False,
        "temperature_controlled": True,
        "include_geopolitical": True,
        "include_weather": True,
    }
    response = client.post("/predict-risk", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["risk_score"] <= 1
    assert body["risk_category"] in {"low", "medium", "high"}
    assert "monte_carlo" in body
    assert "premium" in body


def test_forecast_risk(client: TestClient) -> None:
    payload = {
        "region": "North Atlantic",
        "route_pattern": {"origin": "Shanghai", "destination": "Rotterdam"},
        "horizon_days": 30,
        "forecast_type": "regional",
    }
    response = client.post("/forecast-risk", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["forecast_type"] == "regional"
    assert len(body["forecast"]["dates"]) == 30
    assert "monte_carlo" in body
