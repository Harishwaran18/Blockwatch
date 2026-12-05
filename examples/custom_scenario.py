"""Generate a custom scenario: wide road, fast pedestrian, 8 beams.

PYTHONPATH=src python examples/custom_scenario.py
"""

from __future__ import annotations

from blockwatch.config import (
    DatasetConfig,
    LabelConfig,
    PhysicsConfig,
    RenderConfig,
    ScenarioConfig,
)
from blockwatch.data.dataset import generate_dataset
from blockwatch.evaluate import evaluate_split, load_checkpoint
from blockwatch.train import train_model


def main() -> None:
    cfg = DatasetConfig(
        root="data/custom",
        physics=PhysicsConfig(carrier_ghz=39.0, n_beams=8, bs_height_m=(2.5, 3.0)),
        scenario=ScenarioConfig(
            n_episodes=80,
            seed=42,
            duration_ms=4000.0,
            crossing_prob=0.9,
            vehicle_prob=0.0,
            parallel_prob=0.0,
            n_beams=8,
            sector_deg=90.0,
        ),
        labels=LabelConfig(onset_db=8.0, min_duration_ms=80.0),
        render=RenderConfig(enabled=False),
    )
    ds = generate_dataset(cfg, overwrite=True, hash_files=False, progress=True)
    print(ds.summary())

    res = train_model(ds, "tcn", seed=0, out_dir="runs/custom", verbose=True)
    model, _ = load_checkpoint(res.checkpoint)
    for lead in (50, 100, 200):
        ev = evaluate_split(model, ds, "test", lead_ms=lead, threshold=res.threshold)
        print(f"lead {lead:3d} ms  AUC {ev['auc']:.3f}  TPR@1%FPR {ev['tpr']:.3f}")


if __name__ == "__main__":
    main()
