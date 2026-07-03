from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict

from app.config import get_settings
from app.utils.http_retry import request_json_with_retry
from app.utils.logger import get_logger

logger = get_logger(__name__)


class SerperClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.base_url = "https://google.serper.dev/news"
        self._cache: dict[str, tuple[datetime, Dict[str, Any]]] = {}

    async def get_headline(self, origin: str, destination: str, zone_name: str) -> Dict[str, Any]:
        api_key = (self.settings.serper_api_key or "").strip()
        cache_key = f"{zone_name.lower()}::{origin.lower()}::{destination.lower()}"
        now = datetime.utcnow()

        cached = self._cache.get(cache_key)
        if cached and cached[0] > now:
            return cached[1]

        if not api_key:
            result = self._fallback_result(zone_name, origin, destination)
            self._cache[cache_key] = (now + timedelta(seconds=self.settings.serper_cache_ttl_seconds), result)
            return result

        query_variants = [
            f'"{zone_name}" news',
            f'"{origin}" "{destination}" shipping news',
            f'"{origin}" OR "{destination}" logistics news',
        ]

        headers = {
            "X-API-KEY": api_key,
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        for query in query_variants:
            try:
                data = await request_json_with_retry(
                    "POST",
                    self.base_url,
                    timeout_seconds=self.settings.external_api_timeout_seconds,
                    retries=self.settings.external_api_retries,
                    backoff_seconds=self.settings.external_api_backoff_seconds,
                    headers=headers,
                    json_body={"q": query, "gl": "us", "hl": "en", "num": 3},
                )
                news_items = data.get("news") or []
                if news_items:
                    item = news_items[0]
                    result = {
                        "headline": item.get("title") or zone_name,
                        "article_url": item.get("link") or "",
                        "article_snippet": item.get("snippet") or "",
                        "article_source": item.get("source") or "Serper.dev",
                        "article_published_at": item.get("date") or "",
                        "article_image": item.get("imageUrl") or "",
                        "article_query": query,
                    }
                    self._cache[cache_key] = (
                        now + timedelta(seconds=self.settings.serper_cache_ttl_seconds),
                        result,
                    )
                    return result
            except Exception as exc:
                last_error = exc

        if last_error is not None:
            logger.warning("Serper headline lookup failed for %s: %s", cache_key, last_error)

        result = self._fallback_result(zone_name, origin, destination)
        self._cache[cache_key] = (now + timedelta(seconds=self.settings.serper_cache_ttl_seconds), result)
        return result

    def _fallback_result(self, zone_name: str, origin: str, destination: str) -> Dict[str, Any]:
        return {
            "headline": f"{zone_name} monitoring update",
            "article_url": "",
            "article_snippet": f"Live headline enrichment unavailable for {origin} to {destination}.",
            "article_source": "GDELT + Serper fallback",
            "article_published_at": "",
            "article_image": "",
            "article_query": f'"{zone_name}" news',
        }