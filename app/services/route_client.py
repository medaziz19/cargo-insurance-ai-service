import math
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
        transport = (transport_type or "road").lower()

        # For air and maritime shipments, road routing APIs are not representative.
        if transport in {"air", "maritime"}:
            result = self._estimate_non_road_route(
                origin_lat,
                origin_lon,
                destination_lat,
                destination_lon,
                transport,
            )
            logger.info(
                "Route risk estimated (non-road) transport=%s distance_km=%.2f duration_h=%.2f risk=%.4f",
                transport,
                result["distance_km"],
                result["duration_hours"],
                result["route_risk_index"],
            )
            return result

        api_key = (self.settings.openrouteservice_api_key or "").strip()
        if not api_key:
            result = self._default_route()
            logger.info("Route API disabled (missing key), using default payload")
            return result

        profile_map = {
            "road": "driving-car",
            "rail": "driving-hgv",
        }
        profile = profile_map.get(transport, "driving-car")
        url = f"{self.base_url}/{profile}"
        body = {
            "coordinates": [[origin_lon, origin_lat], [destination_lon, destination_lat]],
            "instructions": False,
        }

        headers = {
            "Authorization": api_key,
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

            result = {
                "distance_km": round(distance_km, 2),
                "duration_hours": round(duration_h, 2),
                "border_crossings": 1 if distance_km > 700 else 0,
                "route_complexity": round(complexity, 4),
                "route_risk_index": round((distance_risk + duration_risk + complexity) / 3.0, 4),
            }
            logger.info(
                "Route API success transport=%s distance_km=%.2f duration_h=%.2f risk=%.4f",
                transport,
                result["distance_km"],
                result["duration_hours"],
                result["route_risk_index"],
            )
            return result
        except Exception as exc:
            logger.warning("Route API fallback used: %s", exc)
            return self._default_route()

    def _estimate_non_road_route(
        self,
        origin_lat: float,
        origin_lon: float,
        destination_lat: float,
        destination_lon: float,
        transport_type: str,
    ) -> Dict[str, float]:
        distance_km = self._haversine_km(origin_lat, origin_lon, destination_lat, destination_lon)

        # Conservative average operational speeds including handling overhead.
        speed_kmh = 780.0 if transport_type == "air" else 32.0
        duration_h = max(1.0, distance_km / speed_kmh)

        # Maritime routes are usually more operationally complex than air corridors.
        base_complexity = 0.38 if transport_type == "air" else 0.52
        distance_risk = min(1.0, distance_km / 12000.0)
        duration_risk = min(1.0, duration_h / 240.0)
        complexity = min(1.0, base_complexity + (distance_risk * 0.2) + (duration_risk * 0.1))

        return {
            "distance_km": round(distance_km, 2),
            "duration_hours": round(duration_h, 2),
            "border_crossings": 1 if distance_km > 700 else 0,
            "route_complexity": round(complexity, 4),
            "route_risk_index": round((distance_risk + duration_risk + complexity) / 3.0, 4),
        }

    def _haversine_km(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
    ) -> float:
        radius_km = 6371.0
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlambda = math.radians(lon2 - lon1)

        a = (
            math.sin(dphi / 2) ** 2
            + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
        )
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return max(1.0, radius_km * c)

    def _default_route(self) -> Dict[str, float]:
        return {
            "distance_km": 5000.0,
            "duration_hours": 180.0,
            "border_crossings": 2,
            "route_complexity": 0.45,
            "route_risk_index": 0.4,
        }
