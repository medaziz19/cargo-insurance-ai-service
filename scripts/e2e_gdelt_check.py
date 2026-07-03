import asyncio
import json

import httpx

from app.services.gdelt_client import GDELTClient


async def main() -> None:
    gdelt = GDELTClient()

    route_a = await gdelt.get_geopolitical_risk("tunis", "marseille")
    route_b = await gdelt.get_geopolitical_risk("casablanca", "rotterdam")

    async with httpx.AsyncClient(timeout=120) as client:
        health = await client.get("http://127.0.0.1:8000/health")
        payload = {
            "cargo_value": 250000,
            "transport_type": "maritime",
            "origin": "tunis",
            "destination": "marseille",
            "origin_lat": 36.8065,
            "origin_lon": 10.1815,
            "destination_lat": 43.2965,
            "destination_lon": 5.3698,
            "departure_date": "2026-03-27",
            "arrival_date": "2026-03-31",
            "hazardous_materials": False,
            "temperature_controlled": False,
            "include_geopolitical": True,
            "include_weather": True,
        }
        prediction = await client.post("http://127.0.0.1:8000/predict-risk", json=payload)

    print("GDELT tunis->marseille:", json.dumps(route_a, indent=2))
    print("GDELT casablanca->rotterdam:", json.dumps(route_b, indent=2))
    print("HEALTH:", health.status_code, health.text)

    body = prediction.json()
    summary = {
        "status_code": prediction.status_code,
        "risk_score": body.get("risk_score"),
        "risk_category": body.get("risk_category"),
        "confidence_score": body.get("confidence_score"),
        "predicted_incidents": body.get("predicted_incidents"),
        "total_premium": body.get("premium", {}).get("total_premium"),
    }
    print("PREDICT SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
