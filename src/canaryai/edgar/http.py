"""The single HTTP layer for all SEC traffic.

Enforces SEC fair-access rules: a `User-Agent` with a contact email on every
request, at most 5 requests/second (SEC's limit is 10), and retries with
exponential backoff on 429 and transient 5xx responses.

Share one `EdgarHttp` instance per process: the rate limit is per instance.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

DEFAULT_RATE_PER_SEC = 5.0
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


class EdgarError(Exception):
    """Base error for EDGAR access."""


class EdgarHTTPError(EdgarError):
    def __init__(self, status_code: int, url: str, attempts: int) -> None:
        super().__init__(f"HTTP {status_code} for {url} after {attempts} attempt(s)")
        self.status_code = status_code
        self.url = url
        self.attempts = attempts


class Clock(Protocol):
    def monotonic(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class RateLimiter:
    """Spaces calls at least `1/rate` seconds apart. Thread-safe.

    Even spacing (rather than bursting up to the limit) keeps us well clear of
    SEC's 10 req/s threshold even if their window boundaries differ from ours.
    """

    def __init__(self, rate_per_sec: float, clock: Clock) -> None:
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        self._interval = 1.0 / rate_per_sec
        self._clock = clock
        self._next_allowed = float("-inf")
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = self._clock.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                self._clock.sleep(wait)
                now = self._next_allowed
            self._next_allowed = now + self._interval


def build_user_agent(contact_email: str) -> str:
    return f"CanaryAI {contact_email}"


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """Parse a Retry-After header (delta-seconds or HTTP-date) into seconds."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    now = now or datetime.now(UTC)
    return max(0.0, (when - now).total_seconds())


class EdgarHttp:
    def __init__(
        self,
        contact_email: str,
        *,
        rate_per_sec: float = DEFAULT_RATE_PER_SEC,
        max_attempts: int = 5,
        backoff_base: float = 1.0,
        backoff_max: float = 60.0,
        timeout: float = 30.0,
        clock: Clock | None = None,
        transport: httpx.BaseTransport | None = None,
        rng: random.Random | None = None,
    ) -> None:
        if not contact_email or "@" not in contact_email:
            raise ValueError("A contact email is required for the SEC User-Agent")
        if rate_per_sec > 10:
            raise ValueError("SEC allows at most 10 requests/second")
        self._clock = clock or SystemClock()
        self._limiter = RateLimiter(rate_per_sec, self._clock)
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base
        self._backoff_max = backoff_max
        self._rng = rng or random.Random()
        self.user_agent = build_user_agent(contact_email)
        self._client = httpx.Client(
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=timeout,
            transport=transport,
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> EdgarHttp:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _backoff(self, attempt: int) -> float:
        """Exponential backoff with 'equal jitter': half fixed, half random."""
        delay = min(self._backoff_max, self._backoff_base * 2 ** (attempt - 1))
        return delay / 2 + self._rng.uniform(0, delay / 2)

    def _send(self, url: str, headers: Mapping[str, str] | None, *, stream: bool) -> httpx.Response:
        request = self._client.build_request("GET", url, headers=headers)
        for attempt in range(1, self._max_attempts + 1):
            self._limiter.acquire()
            try:
                response = self._client.send(request, stream=stream)
            except httpx.TransportError as exc:
                if attempt == self._max_attempts:
                    raise EdgarError(f"Network error for {url}: {exc}") from exc
                delay = self._backoff(attempt)
                logger.warning("Network error on %s (%s); retry in %.1fs", url, exc, delay)
                self._clock.sleep(delay)
                continue

            status = response.status_code
            if status in RETRY_STATUSES and attempt < self._max_attempts:
                response.close()
                retry_after = parse_retry_after(response.headers.get("Retry-After"))
                if retry_after is None:
                    retry_after = self._backoff(attempt)
                delay = min(self._backoff_max, retry_after)
                logger.warning("HTTP %d on %s; retry %d in %.1fs", status, url, attempt, delay)
                self._clock.sleep(delay)
                continue
            if status >= 400:
                response.close()
                raise EdgarHTTPError(status, url, attempt)
            return response
        raise AssertionError("unreachable")  # pragma: no cover

    def get(self, url: str, *, headers: Mapping[str, str] | None = None) -> httpx.Response:
        """GET with rate limiting and retries. Raises EdgarHTTPError on 4xx/5xx."""
        return self._send(url, headers, stream=False)

    @contextmanager
    def stream(
        self, url: str, *, headers: Mapping[str, str] | None = None
    ) -> Iterator[httpx.Response]:
        """Streaming GET for large files (bulk zips). The body is not preloaded."""
        response = self._send(url, headers, stream=True)
        try:
            yield response
        finally:
            response.close()
