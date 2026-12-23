.PHONY: all format lint test sync-examples check-examples
all: lint check-examples test

format:
	uv run ruff check --fix tests hooks scripts
	uv run ruff format tests hooks scripts

lint:
	uv run ruff check tests hooks scripts
	uv run ruff format --check tests hooks scripts
	uv run pyright

test:
	uv run pytest

sync-examples:
	uv run python scripts/sync_examples.py

check-examples:
	uv run --locked python scripts/sync_examples.py --check
