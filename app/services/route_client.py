from typing import Dict

from app.config import get_settings
from app.utils.http_retry import request_json_with_retry
from app.utils.logger import get_logger

logger = get_logger(__name__)


class RouteClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.base_url = "https://api.openrouteservice.org/v2/directions"

    async def get_route_risk(
        self,
        origin_lat: float,
        origin_lon: float,
        destination_lat: float,
        destination_lon: float,
        transport_type: str,
    ) -> Dict[str, float]:
        if not self.settings.openrouteservice_api_key:
            return self._default_route()

        profile_map = {
            "road": "driving-car",
            "rail": "driving-hgv",
            "air": "driving-car",
            "maritime": "driving-car",
        }
        profile = profile_map.get(transport_type, "driving-car")
        url = f"{self.base_url}/{profile}"
        body = {
            "coordinates": [[origin_lon, origin_lat], [destination_lon, destination_lat]],
            "instructions": False,
        }

        headers = {
            "Authorization": self.settings.openrouteservice_api_key,
            "Content-Type": "application/json",
        }

        try:
            data = await request_json_with_retry(
                "POST",
                url,
                timeout_seconds=self.settings.external_api_timeout_seconds,
                retries=self.settings.external_api_retries,
                backoff_seconds=self.settings.external_api_backoff_seconds,
                headers=headers,
                json_body=body,
            )

            summary = data.get("routes", [{}])[0].get("summary", {})
            distance_km = float(summary.get("distance", 0.0)) / 1000.0
            duration_h = float(summary.get("duration", 0.0)) / 3600.0

            distance_risk = min(1.0, distance_km / 12000.0)
            duration_risk = min(1.0, duration_h / 240.0)
            complexity = min(1.0, (distance_risk * 0.6) + (duration_risk * 0.4))

            return {
                "distance_km": round(distance_km, 2),
                "duration_hours": round(duration_h, 2),
                "border_crossings": 1 if distance_km > 700 else 0,
                "route_complexity": round(complexity, 4),
                "route_risk_index": round((distance_risk + duration_risk + complexity) / 3.0, 4),
            }
        except Exception as exc:
            logger.warning("Route API fallback used: %s", exc)
            return self._default_route()

    def _default_route(self) -> Dict[str, float]:
        return {
            "distance_km": 5000.0,
            "duration_hours": 180.0,
            "border_crossings": 2,
            "route_complexity": 0.45,
            "route_risk_index": 0.4,
        }
