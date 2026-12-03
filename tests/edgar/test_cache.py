from __future__ import annotations

import pytest

from canaryai.edgar.cache import ONE_DAY, FileCache


class Now:
    def __init__(self, t: float = 1_700_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_path_mirrors_url(tmp_path):
    cache = FileCache(tmp_path)
    path = cache.path_for("https://data.sec.gov/submissions/CIK0000320193.json")
    assert path == tmp_path / "data.sec.gov" / "submissions" / "CIK0000320193.json"


def test_query_strings_get_distinct_paths(tmp_path):
    cache = FileCache(tmp_path)
    a = cache.path_for("https://www.sec.gov/cgi-bin/browse?a=1")
    b = cache.path_for("https://www.sec.gov/cgi-bin/browse?a=2")
    assert a != b
    assert a.parent == b.parent


def test_directory_urls_and_unsafe_characters(tmp_path):
    cache = FileCache(tmp_path)
    assert cache.path_for("https://www.sec.gov/Archives/").name == "index"
    assert ":" not in cache.path_for("https://www.sec.gov/a:b.htm").name


def test_rejects_path_traversal(tmp_path):
    with pytest.raises(ValueError, match="relative"):
        FileCache(tmp_path).path_for("https://www.sec.gov/../../etc/passwd")


def test_roundtrip_and_miss(tmp_path):
    cache = FileCache(tmp_path)
    url = "https://www.sec.gov/Archives/edgar/data/1/0001/doc.htm"
    assert cache.get(url) is None
    cache.put(url, b"<html>filing</html>")
    assert cache.get(url) == b"<html>filing</html>"
    assert not list(tmp_path.rglob("*.tmp"))


def test_max_age_expiry(tmp_path):
    now = Now()
    cache = FileCache(tmp_path, now=now)
    url = "https://data.sec.gov/submissions/CIK0000000001.json"
    cache.put(url, b"{}")

    now.t += ONE_DAY - 1
    assert cache.get(url, max_age=ONE_DAY) == b"{}"
    now.t += 2
    assert cache.get(url, max_age=ONE_DAY) is None
    # Immutable entries (max_age=None) never expire.
    assert cache.get(url) == b"{}"
