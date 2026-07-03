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
        self._rate_limited_until: datetime | None = None

    async def get_geopolitical_risk(self, origin: str, destination: str) -> Dict[str, float]:
        key = f"{origin.lower()}::{destination.lower()}"
        now = datetime.utcnow()

        cached = self._cache.get(key)
        if cached and cached[0] > now:
            logger.info("GDELT cache hit route=%s score=%.4f", key, cached[1]["geopolitical_risk_score"])
            return cached[1]

        if self._rate_limited_until and self._rate_limited_until > now:
            logger.info("GDELT cooldown active until %s, using fallback", self._rate_limited_until.isoformat())
            result = self._fallback_result()
            self._cache[key] = (now + timedelta(seconds=self.settings.gdelt_cache_ttl_seconds), result)
            return result

        # DOC 2.0 query: phrase search over route endpoints with explicit time window.
        # Query fallback strategy based on DOC API guidance:
        # 1) precise phrase OR query over 1 week window
        # 2) broader keyword query over 3 days with smaller record count
        query_variants = [
            {
                "query": f"(\"{origin}\" OR \"{destination}\")",
                "mode": "artlist",
                "format": "json",
                "maxrecords": 20,
                "timespan": "1week",
                "sort": "datedesc",
            },
            {
                "query": f"({origin} OR {destination})",
                "mode": "artlist",
                "format": "json",
                "maxrecords": 10,
                "timespan": "3days",
                "sort": "datedesc",
            },
        ]

        try:
            data = await self._request_with_query_fallback(query_variants)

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
            logger.info(
                "GDELT API success route=%s articles=%s score=%.4f",
                key,
                volume,
                result["geopolitical_risk_score"],
            )
        except Exception as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code == 429:
                headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
                retry_after = headers.get("Retry-After")
                wait_seconds = 600
                if isinstance(retry_after, str) and retry_after.isdigit():
                    wait_seconds = max(60, int(retry_after))
                self._rate_limited_until = now + timedelta(seconds=wait_seconds)
            logger.warning("GDELT fallback used: %s", exc)
            result = self._fallback_result()

        expiry = now + timedelta(seconds=self.settings.gdelt_cache_ttl_seconds)
        self._cache[key] = (expiry, result)
        return result

    async def _request_with_query_fallback(self, query_variants: list[Dict[str, str | int]]) -> Dict[str, object]:
        last_error: Exception | None = None

        for params in query_variants:
            try:
                data = await request_json_with_retry(
                    "GET",
                    self.base_url,
                    timeout_seconds=self.settings.external_api_timeout_seconds,
                    retries=self.settings.external_api_retries,
                    backoff_seconds=self.settings.external_api_backoff_seconds,
                    params=params,
                )
                return data
            except Exception as exc:
                last_error = exc
                continue

        if last_error is not None:
            raise last_error
        raise RuntimeError("GDELT query fallback failed without explicit error")

    def _fallback_result(self) -> Dict[str, float]:
        return {
            "negative_tone": 0.3,
            "volume_index": 0.25,
            "trend_index": 0.35,
            "geopolitical_risk_score": 0.3,
        }
