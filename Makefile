.PHONY: install test lint format smoke data benchmark reel audit clean

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests examples scripts

format:
	ruff format src tests examples scripts

smoke:
	python scripts/ci_smoke.py

data:
	python -m blockwatch generate --root data/blockwatch_v1 --episodes 420 --seed 2024 --overwrite

benchmark:
	python -m blockwatch benchmark --dataset data/blockwatch_v1 --out runs/benchmark --force

reel:
	python -m blockwatch reel --dataset data/blockwatch_v1 \
		--checkpoint runs/benchmark/models/tcn-seed0.pt --out artifacts/reel

audit:
	python -m blockwatch verify-labels --dataset data/blockwatch_v1 --n 50 \
		--out artifacts/label_audit.csv

clean:
	rm -rf runs artifacts .pytest_cache .ruff_cache
