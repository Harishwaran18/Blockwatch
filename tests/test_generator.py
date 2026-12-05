import json

import numpy as np

from blockwatch.config import (
    DatasetConfig,
    LabelConfig,
    PhysicsConfig,
    RenderConfig,
    ScenarioConfig,
)
from blockwatch.data.dataset import generate_dataset


def _cfg(**kwargs):
    return DatasetConfig(
        physics=PhysicsConfig(),
        scenario=ScenarioConfig(**kwargs),
        labels=LabelConfig(),
        render=RenderConfig(enabled=False),
    )


def test_generation_is_deterministic(tmp_path):
    cfg = _cfg(n_episodes=4, seed=11)
    a = generate_dataset(cfg, root=tmp_path / "a", overwrite=True, hash_files=False, progress=False)
    b = generate_dataset(cfg, root=tmp_path / "b", overwrite=True, hash_files=False, progress=False)
    assert np.array_equal(a.snr, b.snr)
    assert np.array_equal(a.atten, b.atten)
    assert a.episodes[0]["events"] == b.episodes[0]["events"]


def test_manifest_and_schema(tiny_dataset):
    ds = tiny_dataset
    m = ds.manifest
    assert m["provenance"]["kind"] == "generated"
    assert m["n_beams"] == 16
    assert m["sample_period_ms"] == 5.0
    assert set(m["splits"]) == {"train", "val", "test"}
    assert sum(m["splits"].values()) == m["n_episodes"]
    assert ds.snr.shape == (m["n_samples"], 16)
    assert ds.atten.shape == (m["n_samples"],)
    assert ds.images is not None and ds.images.shape[1:] == (32, 32, 3)
    assert (ds.root / "DATASET_CARD.md").exists()
    assert json.loads((ds.root / "manifest.json").read_text())["config_hash"] == m["config_hash"]


def test_splits_are_disjoint(tiny_dataset):
    ds = tiny_dataset
    train = set(ds.split_indices("train"))
    val = set(ds.split_indices("val"))
    test = set(ds.split_indices("test"))
    assert not (train & val) and not (train & test) and not (val & test)
    assert len(train | val | test) == len(ds)


def test_events_are_physical(tiny_dataset):
    ds = tiny_dataset
    for i in range(len(ds)):
        for ev in ds.events(i):
            assert ev.onset_ms >= 0
            assert ev.end_ms > ev.onset_ms
            assert ev.peak_db >= 10.0
            assert ev.duration_ms >= 55.0
            assert ev.end_index < ds.episodes[i]["n_samples"]


def test_export_npz(tiny_dataset, tmp_path):
    path = tiny_dataset.export_npz(0, tmp_path / "ep0.npz")
    data = np.load(path, allow_pickle=True)
    assert data["snr_db"].shape[1] == 16
    assert data["atten_db"].ndim == 1
