import asyncio
from typing import Any, Dict, Optional

import httpx


RETRY_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}


async def request_json_with_retry(
    method: str,
    url: str,
    *,
    timeout_seconds: float,
    retries: int,
    backoff_seconds: float,
    headers: Optional[Dict[str, str]] = None,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        try:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                response = await client.request(method, url, headers=headers, params=params, json=json_body)

            if response.status_code in RETRY_STATUS_CODES and attempt < retries:
                await asyncio.sleep(backoff_seconds * (2**attempt))
                continue

            response.raise_for_status()
            return response.json()
        except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            await asyncio.sleep(backoff_seconds * (2**attempt))

    if last_error is None:
        raise RuntimeError("Unknown HTTP retry failure")
    raise last_error
