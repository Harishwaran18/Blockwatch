import numpy as np
import pytest
import torch

from blockwatch.data.features import features_from_snr
from blockwatch.models.net import build_model, count_parameters, snr_features


@pytest.mark.parametrize("arch", ["tcn", "gru", "fusion"])
def test_forward_shapes(arch):
    model = build_model(arch)
    x = torch.randn(3, 64, 16)
    lead = torch.tensor([50.0, 100.0, 300.0])
    images = torch.rand(3, 4, 3, 32, 32) if arch == "fusion" else None
    logits, tto = model(x, lead, images)
    assert logits.shape == (3,)
    assert tto.shape == (3,)


@pytest.mark.parametrize("n_beams", [1, 4, 64])
def test_beam_count_agnostic(n_beams):
    model = build_model("tcn")
    x = torch.randn(2, 64, n_beams)
    logits, _ = model(x, torch.tensor([100.0, 100.0]))
    assert logits.shape == (2,)


def test_feature_parity():
    rng = np.random.default_rng(0)
    x = rng.normal(20, 3, size=(4, 64, 16)).astype(np.float32)
    a = np.stack([features_from_snr(x[i]) for i in range(4)])
    b = snr_features(torch.from_numpy(x)).numpy()
    assert np.allclose(a, b, atol=1e-5)


def test_parameter_budget():
    assert 10_000 < count_parameters(build_model("tcn")) < 200_000
    assert 10_000 < count_parameters(build_model("gru")) < 200_000


def test_fusion_requires_images():
    model = build_model("fusion")
    with pytest.raises(ValueError):
        model(torch.randn(1, 64, 16), torch.tensor([100.0]))
