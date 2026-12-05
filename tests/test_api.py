import numpy as np
import pytest

import blockwatch
from blockwatch import BlockagePredictor, Prediction, generate_dataset
from blockwatch.evaluate import load_checkpoint
from blockwatch.predictor import StreamingPredictor


def test_public_exports():
    assert blockwatch.__version__
    assert callable(generate_dataset)
    assert BlockagePredictor is blockwatch.BlockagePredictor


def test_predictor_roundtrip(tiny_model, snr_window):
    model, payload = load_checkpoint(tiny_model.checkpoint)
    predictor = BlockagePredictor(model, payload)
    pred = predictor.predict(snr_window, lead_ms=100.0)
    assert isinstance(pred, Prediction)
    assert 0.0 <= pred.probability <= 1.0
    assert pred.lead_ms == 100.0
    assert isinstance(pred.alarm, bool)
    assert 0 <= pred.serving_beam < 16
    assert "probability" in pred.to_dict()


def test_predict_proba_batch(tiny_model):
    model, payload = load_checkpoint(tiny_model.checkpoint)
    predictor = BlockagePredictor(model, payload)
    windows = np.random.default_rng(0).normal(20, 2, size=(7, 64, 16)).astype(np.float32)
    probs = predictor.predict_proba(windows, lead_ms=100.0)
    assert probs.shape == (7,)
    assert np.all((probs >= 0) & (probs <= 1))


def test_predictor_accepts_single_beam_and_short_history(tiny_model):
    model, payload = load_checkpoint(tiny_model.checkpoint)
    predictor = BlockagePredictor(model, payload)
    pred = predictor.predict(np.full(20, 18.0), lead_ms=100.0)
    assert 0.0 <= pred.probability <= 1.0
    with pytest.raises(ValueError):
        predictor.predict(np.zeros(3), lead_ms=100.0)


def test_streaming(tiny_model):
    model, payload = load_checkpoint(tiny_model.checkpoint)
    predictor = BlockagePredictor(model, payload)
    stream = predictor.stream(lead_ms=100.0)
    assert isinstance(stream, StreamingPredictor)
    rng = np.random.default_rng(0)
    out = None
    for _ in range(80):
        out = stream.update(rng.normal(20, 1, size=16))
    assert out is not None
    assert 0.0 <= out.probability <= 1.0
    stream.reset()
    assert len(stream.buffer) == 0


def test_from_pretrained_if_bundled():
    try:
        predictor = BlockagePredictor.from_pretrained()
    except FileNotFoundError:
        pytest.skip("no bundled checkpoint in this checkout")
    pred = predictor.predict(np.full((64, 16), 20.0), lead_ms=100.0)
    assert 0.0 <= pred.probability <= 1.0
