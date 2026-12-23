export MLFLOW_TRACKING_URI ?= sqlite:///mlflow.db

.PHONY: all format lint test
all: lint test

format:
	uv run ruff check --fix .
	uv run ruff format .

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run pyright

test:
	uv run pytest
