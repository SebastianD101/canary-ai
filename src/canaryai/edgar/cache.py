"""Local file cache for SEC responses, keyed by URL.

Layout mirrors the URL so the cache is easy to inspect by hand:
    https://data.sec.gov/submissions/CIK0000320193.json
    -> <root>/data.sec.gov/submissions/CIK0000320193.json
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

# Characters that are illegal in Windows file names.
_UNSAFE = re.compile(r'[<>:"\\|?*\x00-\x1f]')

ONE_DAY = 24 * 60 * 60.0


class FileCache:
    def __init__(self, root: Path, *, now: Callable[[], float] = time.time) -> None:
        self.root = Path(root)
        self._now = now

    def path_for(self, url: str) -> Path:
        parts = urlsplit(url)
        segments = [s for s in parts.path.split("/") if s]
        if any(s in (".", "..") for s in segments):
            raise ValueError(f"Refusing to cache URL with relative segments: {url}")
        segments = [_UNSAFE.sub("_", s) for s in segments]
        if not segments or parts.path.endswith("/"):
            segments.append("index")
        if parts.query:
            digest = hashlib.sha256(parts.query.encode()).hexdigest()[:12]
            segments[-1] = f"{segments[-1]}.q-{digest}"
        return self.root.joinpath(_UNSAFE.sub("_", parts.netloc), *segments)

    def get(self, url: str, *, max_age: float | None = None) -> bytes | None:
        """Return cached bytes, or None if missing or older than `max_age` seconds.

        `max_age=None` means the entry never expires (immutable filings).
        """
        path = self.path_for(url)
        try:
            if max_age is not None and self._now() - path.stat().st_mtime > max_age:
                return None
            return path.read_bytes()
        except FileNotFoundError:
            return None

    def put(self, url: str, data: bytes) -> Path:
        """Write atomically, so a crash never leaves a half-written entry."""
        path = self.path_for(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        # mtime is the freshness clock; set it from our (injectable) clock.
        stamp = self._now()
        os.utime(path, (stamp, stamp))
        return path
