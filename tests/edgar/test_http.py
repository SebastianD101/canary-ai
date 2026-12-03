from __future__ import annotations

import random
from datetime import UTC, datetime

import httpx
import pytest

from canaryai.config import MissingSettingError, Settings
from canaryai.edgar.http import (
    EdgarError,
    EdgarHttp,
    EdgarHTTPError,
    RateLimiter,
    parse_retry_after,
)
from tests.conftest import FakeClock

URL = "https://data.sec.gov/submissions/CIK0000320193.json"


def make_http(clock: FakeClock, handler, **kwargs) -> EdgarHttp:
    return EdgarHttp(
        "analyst@example.com",
        clock=clock,
        transport=httpx.MockTransport(handler),
        rng=random.Random(0),
        **kwargs,
    )


def scripted(responses: list[httpx.Response | Exception]):
    """Handler that returns the given responses in order and records requests."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = responses[min(len(seen), len(responses)) - 1]
        if isinstance(item, Exception):
            raise item
        return item

    return handler, seen


# --- User-Agent -------------------------------------------------------------


def test_every_request_sends_user_agent_with_contact_email(clock):
    handler, seen = scripted([httpx.Response(200, json={})])
    http = make_http(clock, handler)
    http.get(URL)
    http.get(URL)
    assert [r.headers["User-Agent"] for r in seen] == ["CanaryAI analyst@example.com"] * 2


def test_rejects_missing_contact_email():
    with pytest.raises(ValueError, match="contact email"):
        EdgarHttp("")


def test_rejects_rate_above_sec_limit():
    with pytest.raises(ValueError, match="10 requests"):
        EdgarHttp("a@example.com", rate_per_sec=11)


def test_settings_require_email_fails_clearly(monkeypatch, tmp_path):
    monkeypatch.delenv("SEC_CONTACT_EMAIL", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    with pytest.raises(MissingSettingError, match="SEC_CONTACT_EMAIL"):
        Settings().require_sec_contact_email()


def test_settings_read_dotenv_with_bom(monkeypatch, tmp_path):
    monkeypatch.delenv("SEC_CONTACT_EMAIL", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_bytes(b"\xef\xbb\xbfSEC_CONTACT_EMAIL=a@example.com\n")
    assert Settings().require_sec_contact_email() == "a@example.com"


# --- Rate limiting ----------------------------------------------------------


def test_rate_limiter_spaces_calls_at_5_per_second(clock):
    limiter = RateLimiter(5.0, clock)
    start = clock.monotonic()
    for _ in range(20):
        limiter.acquire()
    # 20 calls -> 19 gaps of 0.2s; the first call is immediate.
    assert clock.monotonic() - start == pytest.approx(19 * 0.2)


def test_rate_limiter_does_not_sleep_when_calls_are_already_slow(clock):
    limiter = RateLimiter(5.0, clock)
    for _ in range(3):
        limiter.acquire()
        clock.now += 1.0
    assert clock.sleeps == []


def test_http_get_is_rate_limited(clock):
    handler, seen = scripted([httpx.Response(200, json={})])
    http = make_http(clock, handler)
    start = clock.monotonic()
    for _ in range(10):
        http.get(URL)
    assert len(seen) == 10
    assert clock.monotonic() - start >= 9 * 0.2 - 1e-9


# --- Retries ----------------------------------------------------------------


def test_retries_429_then_succeeds(clock):
    handler, seen = scripted([httpx.Response(429), httpx.Response(200, json={"ok": True})])
    http = make_http(clock, handler)
    assert http.get(URL).json() == {"ok": True}
    assert len(seen) == 2


def test_honors_retry_after_seconds(clock):
    handler, _ = scripted([httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200)])
    make_http(clock, handler).get(URL)
    assert 7.0 in clock.sleeps


def test_backoff_grows_exponentially(clock):
    handler, _ = scripted([httpx.Response(503)] * 3 + [httpx.Response(200)])
    make_http(clock, handler, backoff_base=1.0).get(URL)
    backoffs = [s for s in clock.sleeps if s > 0.2]  # ignore rate-limit spacing
    # Equal jitter: attempt n sleeps within [2^(n-1)/2, 2^(n-1)].
    assert len(backoffs) == 3
    for n, s in enumerate(backoffs, start=1):
        assert 2 ** (n - 1) / 2 <= s <= 2 ** (n - 1)


def test_gives_up_after_max_attempts(clock):
    handler, seen = scripted([httpx.Response(429)])
    http = make_http(clock, handler, max_attempts=3)
    with pytest.raises(EdgarHTTPError) as err:
        http.get(URL)
    assert err.value.status_code == 429
    assert err.value.attempts == 3
    assert len(seen) == 3


def test_does_not_retry_404(clock):
    handler, seen = scripted([httpx.Response(404)])
    with pytest.raises(EdgarHTTPError):
        make_http(clock, handler).get(URL)
    assert len(seen) == 1


def test_retries_network_errors(clock):
    handler, seen = scripted([httpx.ConnectError("boom"), httpx.Response(200)])
    make_http(clock, handler).get(URL)
    assert len(seen) == 2


def test_network_error_after_max_attempts_raises_edgar_error(clock):
    handler, _ = scripted([httpx.ConnectError("boom")])
    with pytest.raises(EdgarError, match="Network error"):
        make_http(clock, handler, max_attempts=2).get(URL)


def test_streaming_get_retries_too(clock):
    handler, seen = scripted([httpx.Response(429), httpx.Response(200, content=b"zipbytes")])
    http = make_http(clock, handler)
    with http.stream(URL) as resp:
        assert b"".join(resp.iter_bytes()) == b"zipbytes"
    assert len(seen) == 2


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("", None),
        ("12", 12.0),
        ("Wed, 02 Dec 2026 00:00:30 GMT", 30.0),
        ("garbage", None),
    ],
)
def test_parse_retry_after(header, expected):
    now = datetime(2026, 12, 2, 0, 0, 0, tzinfo=UTC)
    assert parse_retry_after(header, now=now) == expected
