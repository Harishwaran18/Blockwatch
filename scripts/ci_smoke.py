#!/usr/bin/env python3
"""CPU smoke test for CI: generate -> train -> evaluate -> policy.

Keeps the full pipeline honest without needing a dataset download, a GPU or a
CARLA server.  Exits non-zero if any stage produces non-finite metrics.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from blockwatch.config import (
    DatasetConfig,
    LabelConfig,
    PhysicsConfig,
    PolicyConfig,
    RenderConfig,
    ScenarioConfig,
    TrainConfig,
)
from blockwatch.data.dataset import generate_dataset
from blockwatch.evaluate import evaluate_split, load_checkpoint
from blockwatch.policy import simulate_episode, summarise
from blockwatch.train import train_model


def main() -> int:
    import torch

    torch.set_num_threads(2)
    print("plumbing check only: 24 episodes, 1 epoch, untrained model")
    print("quality metrics below are meaningless by construction; see BENCHMARK.md")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        cfg = DatasetConfig(
            root=str(root),
            physics=PhysicsConfig(),
            scenario=ScenarioConfig(n_episodes=24, seed=7),
            labels=LabelConfig(),
            render=RenderConfig(enabled=False),
        )
        ds = generate_dataset(cfg, overwrite=True, hash_files=False, progress=False)
        assert ds.manifest["provenance"]["kind"] == "generated"
        assert ds.manifest["n_episodes"] == 24
        print(f"generated {ds.manifest['n_episodes']} episodes, {ds.summary()['n_events']} events")

        res = train_model(
            ds,
            "tcn",
            seed=0,
            cfg=TrainConfig(
                epochs=1, batch_size=64, max_train_windows=600, max_val_windows=300, stride=8
            ),
            out_dir=Path(tmp) / "runs",
            verbose=False,
        )
        assert np.isfinite(res.val_metrics["ap"])
        print(f"trained tcn: {res.n_params} params, val AP {res.val_metrics['ap']:.3f}")

        model, payload = load_checkpoint(res.checkpoint)
        ev = evaluate_split(model, ds, "test", lead_ms=100.0, threshold=res.threshold, stride=10)
        assert np.isfinite(ev["auc"]) and np.isfinite(ev["tpr"])
        print(f"evaluated: AUC {ev['auc']:.3f}, TPR@1%FPR {ev['tpr']:.3f}")

        episodes = [e for e in ds.split_indices("test") if ds.events(e)]
        assert episodes, "no test episodes with events"
        ep = episodes[0]
        probs = np.zeros(ds.episodes[ep]["n_samples"])
        events = ds.events(ep)
        summary = {}
        for mode in ("reactive", "proactive"):
            out, counters = simulate_episode(
                ds.episode_snr(ep),
                probs,
                [e.onset_ms for e in events],
                [e.duration_ms for e in events],
                ds.sample_period_ms,
                PolicyConfig(),
                mode=mode,
                episode=ep,
                alarm_threshold=float(payload["threshold"]),
            )
            summary[mode] = summarise(out, [counters], PolicyConfig())
            assert np.isfinite(summary[mode]["median_interruption_ms"])
        assert (
            summary["proactive"]["median_interruption_ms"]
            <= summary["reactive"]["median_interruption_ms"] + 1e-9
        )
        print(
            "policy: reactive "
            f"{summary['reactive']['median_interruption_ms']:.1f} ms, "
            f"proactive {summary['proactive']['median_interruption_ms']:.1f} ms"
        )
    print("smoke test OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
