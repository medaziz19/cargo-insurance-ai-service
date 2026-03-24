from datetime import datetime, timedelta
from typing import Dict

from app.config import get_settings
from app.utils.http_retry import request_json_with_retry
from app.utils.logger import get_logger

logger = get_logger(__name__)


class GDELTClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.base_url = "https://api.gdeltproject.org/api/v2/doc/doc"
        self._cache: dict[str, tuple[datetime, Dict[str, float]]] = {}

    async def get_geopolitical_risk(self, origin: str, destination: str) -> Dict[str, float]:
        key = f"{origin.lower()}::{destination.lower()}"
        now = datetime.utcnow()

        cached = self._cache.get(key)
        if cached and cached[0] > now:
            return cached[1]

        query = f"(\"{origin}\" OR \"{destination}\") sourcecountry:{origin}"
        params = {
            "query": query,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": 50,
            "sort": "datedesc",
        }

        try:
            data = await request_json_with_retry(
                "GET",
                self.base_url,
                timeout_seconds=self.settings.external_api_timeout_seconds,
                retries=self.settings.external_api_retries,
                backoff_seconds=self.settings.external_api_backoff_seconds,
                params=params,
            )

            articles = data.get("articles", [])
            volume = len(articles)
            tone_proxy = min(1.0, volume / 60.0)
            trend_proxy = 0.6 if volume > 20 else 0.4
            geopolitical_score = round((tone_proxy * 0.7) + (trend_proxy * 0.3), 4)

            result = {
                "negative_tone": round(tone_proxy, 4),
                "volume_index": round(min(1.0, volume / 100.0), 4),
                "trend_index": trend_proxy,
                "geopolitical_risk_score": geopolitical_score,
            }
        except Exception as exc:
            logger.warning("GDELT fallback used: %s", exc)
            result = {
                "negative_tone": 0.3,
                "volume_index": 0.25,
                "trend_index": 0.35,
                "geopolitical_risk_score": 0.3,
            }

        expiry = now + timedelta(seconds=self.settings.gdelt_cache_ttl_seconds)
        self._cache[key] = (expiry, result)
        return result
