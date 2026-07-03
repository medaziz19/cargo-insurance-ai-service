from datetime import date
from typing import Dict

from app.config import get_settings
from app.utils.http_retry import request_json_with_retry
from app.utils.logger import get_logger

logger = get_logger(__name__)


class WeatherClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.base_url = "https://api.openweathermap.org/data/2.5"

    async def get_weather_risk(self, lat: float, lon: float, departure_date: date) -> Dict[str, float]:
        if not self.settings.openweather_api_key:
            result = self._default_weather()
            logger.info("Weather API disabled (missing key), using default payload")
            return result

        params = {
            "lat": lat,
            "lon": lon,
            "appid": self.settings.openweather_api_key,
            "units": "metric",
        }

        try:
            data = await request_json_with_retry(
                "GET",
                f"{self.base_url}/weather",
                timeout_seconds=self.settings.external_api_timeout_seconds,
                retries=self.settings.external_api_retries,
                backoff_seconds=self.settings.external_api_backoff_seconds,
                params=params,
            )

            temp = float(data.get("main", {}).get("temp", 20.0))
            wind = float(data.get("wind", {}).get("speed", 3.0))
            visibility_m = float(data.get("visibility", 10000.0))
            rain_1h = float(data.get("rain", {}).get("1h", 0.0))

            temp_risk = min(1.0, abs(temp - 20.0) / 30.0)
            wind_risk = min(1.0, wind / 25.0)
            vis_risk = min(1.0, max(0.0, (10000.0 - visibility_m) / 10000.0))
            rain_risk = min(1.0, rain_1h / 20.0)

            risk_index = round((temp_risk * 0.2) + (wind_risk * 0.3) + (vis_risk * 0.25) + (rain_risk * 0.25), 4)
            result = {
                "temperature": temp,
                "wind_speed": wind,
                "visibility": visibility_m,
                "precipitation": rain_1h,
                "weather_condition": self._condition_from_weather(wind, visibility_m, rain_1h),
                "weather_risk_index": risk_index,
            }
            logger.info(
                "Weather API success lat=%.4f lon=%.4f dep=%s condition=%s risk=%.4f",
                lat,
                lon,
                departure_date.isoformat(),
                result["weather_condition"],
                result["weather_risk_index"],
            )
            return result
        except Exception as exc:
            logger.warning("Weather API fallback used: %s", exc)
            return self._default_weather()

    def _default_weather(self) -> Dict[str, float]:
        return {
            "temperature": 20.0,
            "wind_speed": 5.0,
            "visibility": 9000.0,
            "precipitation": 0.0,
            "weather_condition": "Clear",
            "weather_risk_index": 0.25,
        }

    def _condition_from_weather(self, wind_speed: float, visibility_m: float, rain_1h: float) -> str:
        if rain_1h >= 10 or wind_speed >= 18:
            return "Hurricane"
        if rain_1h >= 5 or wind_speed >= 12:
            return "Storm"
        if visibility_m < 2000:
            return "Fog"
        if rain_1h > 0:
            return "Rain"
        return "Clear"
