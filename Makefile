.PHONY: install test lint format run data evaluate process docker clean

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	ruff check src tests

format:
	ruff check --fix src tests && ruff format src tests

run:
	uvicorn claimflow.api:app --reload --port 8000

data:
	claimflow generate --out data

evaluate:
	python -m claimflow.evaluate --json reports/metrics.json

process:
	claimflow process data/claims/CLM-001

docker:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
