"""Show credit signals for one company.

uv run python -m canaryai.signals WE --since 2023-01-01
uv run python -m canaryai.signals 1813756 --min-severity high --no-text
"""

from __future__ import annotations

import argparse
from datetime import date

from canaryai.edgar.client import EdgarClient
from canaryai.signals.detect import detect_signals
from canaryai.signals.enrich import enrich_signals
from canaryai.signals.items import Severity

_EXCERPT_CHARS = 240


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Show credit signals for one company.")
    parser.add_argument("company", help="ticker (e.g. AAPL) or CIK")
    parser.add_argument("--since", type=date.fromisoformat, help="YYYY-MM-DD")
    parser.add_argument(
        "--min-severity", choices=[str(s) for s in Severity], default=str(Severity.LOW)
    )
    parser.add_argument("--no-text", action="store_true", help="metadata only; fetch no 8-Ks")
    args = parser.parse_args(argv)

    with EdgarClient.from_settings() as client:
        cik = int(args.company) if args.company.isdigit() else client.ticker_to_cik(args.company)
        company = client.get_submissions(cik)
        signals = detect_signals(
            company, since=args.since, min_severity=Severity[args.min_severity.upper()]
        )
        if not args.no_text:
            signals = enrich_signals(signals, lambda url: client.fetch_bytes(url, max_age=None))

    print(f"{company.name} (CIK {company.cik}): {len(signals)} signal(s)\n")
    for s in signals:
        amended = " (amended)" if s.is_amendment else ""
        print(f"{s.filing_date}  {s.severity!s:<8} {s.code:<8} {s.title}{amended}")
        if s.tags:
            print(f"{'':12}tags: {', '.join(s.tags)}")
        if s.excerpt:
            excerpt = " ".join(s.excerpt.split())
            print(
                f"{'':12}{excerpt[:_EXCERPT_CHARS]}{'...' if len(excerpt) > _EXCERPT_CHARS else ''}"
            )
        print(f"{'':12}{s.source_url}")


if __name__ == "__main__":
    main()
