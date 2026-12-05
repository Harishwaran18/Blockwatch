"""Shared fixtures: a tiny generated dataset and a tiny trained model."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from blockwatch.config import (
    DatasetConfig,
    LabelConfig,
    PhysicsConfig,
    RenderConfig,
    ScenarioConfig,
)
from blockwatch.data.dataset import generate_dataset


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("blockwatch_data")
    cfg = DatasetConfig(
        root=str(root),
        physics=PhysicsConfig(),
        scenario=ScenarioConfig(n_episodes=16, seed=5),
        labels=LabelConfig(),
        render=RenderConfig(enabled=True, height=32, width=32),
    )
    return generate_dataset(cfg, overwrite=True, hash_files=False, progress=False)


@pytest.fixture(scope="session")
def tiny_model(tiny_dataset, tmp_path_factory):
    import torch

    from blockwatch.config import TrainConfig
    from blockwatch.train import train_model

    torch.set_num_threads(2)
    out = tmp_path_factory.mktemp("blockwatch_runs")
    cfg = TrainConfig(epochs=2, batch_size=64, max_train_windows=400, max_val_windows=200, stride=8)
    return train_model(tiny_dataset, "tcn", seed=0, cfg=cfg, out_dir=out, verbose=False)


@pytest.fixture(scope="session")
def snr_window():
    rng = np.random.default_rng(0)
    return rng.normal(20.0, 2.0, size=(64, 16)).astype(np.float32)
