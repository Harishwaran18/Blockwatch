#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
python -m blockwatch generate --root data/blockwatch_v1 --episodes 420 --seed 2024 --overwrite
python -m blockwatch benchmark --dataset data/blockwatch_v1 --out runs/benchmark --force
python -m blockwatch reel --dataset data/blockwatch_v1 --checkpoint runs/benchmark/models/tcn-seed0.pt --out artifacts/reel
python -m blockwatch verify-labels --dataset data/blockwatch_v1 --n 50 --out artifacts/label_audit.csv
