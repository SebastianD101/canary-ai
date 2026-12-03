"""Checks against the real SEC API. Skipped by default and never run in CI.

uv run pytest -m live
"""

from __future__ import annotations

import pytest

from canaryai.config import Settings
from canaryai.edgar.cache import FileCache
from canaryai.edgar.client import EdgarClient
from canaryai.edgar.http import EdgarHttp

pytestmark = pytest.mark.live


def test_real_api_ticker_and_submissions(tmp_path):
    settings = Settings()
    http = EdgarHttp(settings.require_sec_contact_email())
    with EdgarClient(http, FileCache(tmp_path)) as client:
        cik = client.ticker_to_cik("AAPL")
        subs = client.get_submissions(cik, include_older=False)
    assert cik == 320193
    assert any(f.form == "10-K" for f in subs.filings)


@pytest.mark.parametrize("name", ["submissions", "companyfacts"])
def test_bulk_urls_serve_zips(name):
    """Opens the stream and closes it at once: checks the URL, downloads nothing."""
    from canaryai.edgar.bulk import bulk_url

    with (
        EdgarHttp(Settings().require_sec_contact_email()) as http,
        http.stream(bulk_url(name)) as response,
    ):
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/zip"
