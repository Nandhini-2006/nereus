"""Abstract fetcher with rate limiting, retries, and attribution enforcement."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import requests

from neuromind.schemas import DocumentRecord
from neuromind.utils.logging_utils import get_logger
from neuromind.utils.security import DEFAULT_ALLOWED_HOSTS, validate_url


class AbstractSourceFetcher(ABC):
    """Base class for HTTP or local literature source fetchers."""

    source_name: str = "unknown"

    def __init__(
        self,
        rate_limit_seconds: float = 0.4,
        timeout_seconds: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.rate_limit_seconds = rate_limit_seconds
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._last_request_ts = 0.0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "NeuroMind-Research/0.1 (educational)"})
        self.logger = get_logger(f"neuromind.sources.{self.source_name}")

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.rate_limit_seconds:
            time.sleep(self.rate_limit_seconds - elapsed)
        self._last_request_ts = time.monotonic()

    def _get(self, url: str, params: dict[str, Any] | None = None) -> requests.Response:
        validate_url(url, allowed_hosts=DEFAULT_ALLOWED_HOSTS, require_https=True)
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout_seconds)
                if resp.status_code == 429:
                    wait = min(8.0, 1.5**attempt)
                    self.logger.warning("Rate limited (429); backing off %.1fs", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                wait = min(6.0, 1.2**attempt)
                self.logger.warning(
                    "HTTP request failed (attempt %d/%d): %s; retrying in %.1fs",
                    attempt,
                    self.max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)
        raise RuntimeError(f"Failed GET {url} after {self.max_retries} attempts: {last_exc}")

    @abstractmethod
    def fetch_disease(self, disease_key: str, query: str, max_records: int) -> list[DocumentRecord]:
        """Fetch neurological literature records for a single disease."""
