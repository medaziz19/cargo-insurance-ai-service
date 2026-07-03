# AI Risk Prediction Service (FastAPI)

Python AI service for cargo insurance risk prediction, forecasting, and premium pricing.
Designed to integrate directly with a NestJS backend and Flutter mobile/web clients via JSON REST APIs.

## Features
- `POST /predict-risk` for point risk score, premium, volatility, and Monte Carlo metrics.
- `POST /forecast-risk` for horizon forecasts and probabilistic scenario analysis.
- `GET /health` for service readiness checks.
- XGBoost model for point risk prediction.
- Chronos-2 (`amazon/chronos-2`) forecasting (with fallback statistical forecast).
- GARCH(1,1) volatility modeling using Chronos residuals.
- Monte Carlo simulation for VaR, ES, and tail risk.
- Async external clients: GDELT, Serper.dev, OpenWeatherMap, OpenRouteService with resilient fallbacks.

## Project Structure
- `app/main.py`: FastAPI app and endpoints.
- `app/services/chronos_garch.py`: Chronos + GARCH + Monte Carlo engine.
- `app/services/risk_predictor.py`: XGBoost model inference.
- `app/services/*.py`: External API clients.
- `app/features/*.py`: Feature engineering and risk indicators.
- `scripts/train_xgboost.py`: Initial model training pipeline.
- `data/global_supply_chain_risk_2026.csv`: Supply-chain disruption dataset used for training and historical runtime context.

## Environment Variables
Copy `.env.example` to `.env` and set values:

```env
PORT=8000
BASE_RATE=0.02
OPENWEATHER_API_KEY=
OPENROUTESERVICE_API_KEY=
SERPER_API_KEY=
MODEL_PATH=./app/models/risk_model.pkl
HISTORICAL_DATA_PATH=./data/global_supply_chain_risk_2026.csv
CHRONOS_MODEL_NAME=amazon/chronos-2
CHRONOS_LOCAL_FILES_ONLY=false
MONTE_CARLO_SCENARIOS=10000
EXTERNAL_API_TIMEOUT_SECONDS=10
EXTERNAL_API_RETRIES=2
EXTERNAL_API_BACKOFF_SECONDS=0.5
ENABLE_CHRONOS=true
```

`SERPER_API_KEY` is used only to enrich the dashboard with live article titles and snippets. GDELT remains the source of the risk score and recommendation logic.

## Local Setup
1. Create/activate venv.
2. Install deps:
   - `pip install -r requirements.txt`
3. Train initial model:
   - `.\.venv\Scripts\python.exe scripts\train_xgboost.py`
4. Run API:
   - `.\scripts\run_dev.ps1`
   - Or directly: `.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`

Swagger docs:
- `http://localhost:8000/docs`

## Docker
Build:
- `docker build -t ai-risk-service .`

Run:
- `docker run --rm -p 8000:8000 --env-file .env ai-risk-service`

## Smoke Tests
Install test dependencies:
- `pip install -r requirements-dev.txt`

Run smoke tests:
- `pytest tests/test_api_smoke.py -q`

## OpenAPI Export
Generate a static OpenAPI schema for NestJS DTO/codegen workflows:
- `python scripts/export_openapi.py`

Generated file:
- `openapi/openapi.json`

## NestJS Integration Notes
- Endpoints return JSON with stable snake_case fields.
- CORS is enabled (`*`) so NestJS gateway and Flutter clients can consume directly.
- Suggested NestJS call pattern:
  - `POST /predict-risk` before premium finalization.
  - `POST /forecast-risk` for analytics dashboards.

## Flutter Compatibility Notes
- Response payloads are deterministic and typed, suitable for Dart models.
- Numeric fields are plain JSON numbers (`double` compatible).
- Date fields in requests and forecast outputs use ISO format.

## Example Request
```bash
curl -X POST http://localhost:8000/predict-risk \
  -H "Content-Type: application/json" \
  -d '{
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
    "hazardous_materials": false,
    "temperature_controlled": true,
    "include_geopolitical": true,
    "include_weather": true
  }'
```

## Important Production Notes
- Chronos model loading can be heavy. Keep one singleton instance per process.
- Add Redis cache if you need distributed caching for GDELT.
- Tune risk weights and premium multipliers against your actuarial rules.
