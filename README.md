# CanaryAI

An agent that monitors SEC EDGAR filings for a watchlist of public companies, flags credit-relevant events, scores distress risk with an explainable model, and drafts a short credit memo that a human analyst approves or rejects.

> **Not investment advice. Automated draft.** Everything this project produces is an automated draft built from public SEC filings.

🚧 Work in progress. The full README (architecture, eval results, costs, limitations) comes in the final milestone.

## Development

Requires [uv](https://docs.astral.sh/uv/) and GNU Make.

```sh
make install   # create .venv and install dependencies (uv sync)
make lint      # ruff check + ruff format --check
make format    # ruff format + autofix lint
make test      # pytest
make check     # lint + test (what CI runs)
```

These hit the real SEC API (rate-limited to 5 req/s) and never run in CI:

```sh
make test-live      # a few live API checks
make bulk-download  # ~3 GB of EDGAR bulk zips into data/bulk/
make fixtures       # re-record the trimmed test fixtures
```

Copy `.env.example` to `.env` and fill in your values. Never commit `.env`.

## License

MIT. See [LICENSE](LICENSE).
