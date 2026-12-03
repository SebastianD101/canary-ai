# Every target is a thin wrapper around a `uv run` command,
# so it also works on machines without make.

.PHONY: install lint format test check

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
