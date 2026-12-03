# Every target is a thin wrapper around a `uv run` command,
# so it also works on machines without make.

.PHONY: install lint format test test-live check bulk-download fixtures

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

check: lint test

# The targets below hit the real SEC API (need SEC_CONTACT_EMAIL in .env). Never run in CI.
test-live:
	uv run pytest -m live

# ~3 GB into data/bulk/; skipped if the SEC copy hasn't changed.
bulk-download:
	uv run python -m canaryai.edgar.bulk download all

fixtures:
	uv run python scripts/record_fixtures.py
