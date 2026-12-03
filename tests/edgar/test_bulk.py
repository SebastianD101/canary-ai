from __future__ import annotations

import io
import zipfile
from datetime import date
from pathlib import Path

import httpx
import pytest

from canaryai.edgar.bulk import bulk_url, download_bulk, iter_company_facts, iter_submissions
from canaryai.edgar.http import EdgarHttp
from tests.conftest import FIXTURES, FakeClock

SUBS = FIXTURES / "edgar" / "data.sec.gov" / "submissions"
FACTS = FIXTURES / "edgar" / "data.sec.gov" / "api" / "xbrl" / "companyfacts"


def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


@pytest.fixture
def submissions_zip(tmp_path) -> Path:
    members = {p.name: p.read_bytes() for p in SUBS.glob("*.json")}
    members["CIK0000000099.json"] = b"{not json"  # corrupt member must be skipped
    return make_zip(tmp_path / "submissions.zip", members)


def test_iter_submissions_merges_pages_and_skips_bad_members(submissions_zip):
    companies = {c.cik: c for c in iter_submissions(submissions_zip)}
    assert set(companies) == {320193, 1813756}
    apple = companies[320193]
    # The older page is merged in, so the earliest filing predates 2016.
    assert apple.filings[0].filing_date < date(2016, 1, 1)
    wework = companies[1813756]
    assert any("1.03" in f.items for f in wework.filings)


def test_iter_company_facts(tmp_path):
    zpath = make_zip(
        tmp_path / "companyfacts.zip",
        {
            "CIK0000320193.json": (FACTS / "CIK0000320193.json").read_bytes(),
            "CIK0000000001.json": b"{}",  # filers with no facts are skipped
        },
    )
    [apple] = list(iter_company_facts(zpath))
    assert apple.cik == 320193
    assert next(apple.facts(["Assets"])).concept == "Assets"


def zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("CIK0000000001.json", "{}")
    return buf.getvalue()


def test_download_then_skip_when_not_modified(tmp_path):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if "If-Modified-Since" in request.headers:
            return httpx.Response(304)
        return httpx.Response(200, content=zip_bytes())

    http = EdgarHttp("a@example.com", clock=FakeClock(), transport=httpx.MockTransport(handler))
    path, downloaded = download_bulk(http, "submissions", tmp_path)
    assert downloaded
    assert zipfile.is_zipfile(path)
    assert "If-Modified-Since" not in seen[0].headers

    path2, downloaded2 = download_bulk(http, "submissions", tmp_path)
    assert (path2, downloaded2) == (path, False)
    assert str(seen[1].url) == bulk_url("submissions")
    assert not list(tmp_path.glob("*.part"))


def test_download_rejects_non_zip_and_keeps_old_copy(tmp_path):
    old = make_zip(tmp_path / "companyfacts.zip", {"a.json": b"{}"})
    old_bytes = old.read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>maintenance</html>")

    http = EdgarHttp("a@example.com", clock=FakeClock(), transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="not a valid zip"):
        download_bulk(http, "companyfacts", tmp_path)
    assert old.read_bytes() == old_bytes
    assert not list(tmp_path.glob("*.part"))
