import numpy as np

from blockwatch.adapters.deepsense import (
    DeepSenseAdapter,
    load_deepsense_scenario,
    resample_trace,
    write_deepsense_fixture,
)


def test_fixture_roundtrip(tmp_path):
    dirs = write_deepsense_fixture(tmp_path, n_scenarios=1, seed=0)
    scen = load_deepsense_scenario(dirs[0])
    assert scen.n_beams == 64
    assert scen.n_samples > 100
    assert len(scen.events) >= 1
    assert scen.meta["label_source"].startswith("derived")


def test_resample_preserves_scale():
    rng = np.random.default_rng(0)
    trace = rng.normal(20, 2, size=(100, 8))
    out = resample_trace(trace, 33.333, 5.0)
    assert out.shape[1] == 8
    assert out.shape[0] > 100
    assert abs(out.mean() - trace.mean()) < 0.5


class _Dummy:
    history_samples = 64
    threshold = 0.5

    def predict_proba(self, windows, lead_ms=100.0):
        return np.clip(windows[:, -1, :].mean(axis=1) / 40.0, 0, 1)


def test_adapter_evaluate(tmp_path):
    dirs = write_deepsense_fixture(tmp_path, n_scenarios=1, seed=1)
    scen = load_deepsense_scenario(dirs[0])
    result = DeepSenseAdapter(scen, _Dummy(), lead_ms=100.0).evaluate()
    assert 0.0 <= result["event_recall"] <= 1.0
    assert result["n_events"] == len(scen.events)
    assert result["provenance"].startswith("real")


def test_single_beam_layout(tmp_path):
    root = tmp_path / "scenario1"
    (root / "unit1").mkdir(parents=True)
    rows = ["index,unit1_pwr_60ghz"]
    for i in range(200):
        rows.append(f"{i},{20 - (20 if 90 <= i < 130 else 0)}")
    (root / "scenario1.csv").write_text("\n".join(rows))
    scen = load_deepsense_scenario(root)
    assert scen.n_beams == 1
    assert scen.meta["single_beam"] is True
