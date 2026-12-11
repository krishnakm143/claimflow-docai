.PHONY: install test lint format run demo data evaluate adversarial process docker clean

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

demo:  ## API + reviewer UI at http://127.0.0.1:8000/ui, preloaded with the shipped packets
	claimflow serve --port 8000 --seed data/claims

data:
	claimflow generate --out data

evaluate:
	python -m claimflow.evaluate --json reports/metrics.json

adversarial:
	python -m claimflow.adversarial --json reports/adversarial.json

process:
	claimflow process data/claims/CLM-001

docker:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
