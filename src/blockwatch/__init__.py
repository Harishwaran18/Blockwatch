"""BlockWatch — proactive 28 GHz mmWave blockage prediction.

Quick start
-----------
>>> from blockwatch import BlockagePredictor, generate_dataset   # doctest: +SKIP
>>> ds = generate_dataset(root="data/demo", n_episodes=20)
>>> predictor = BlockagePredictor.from_pretrained()
>>> predictor.predict(ds.episode_snr(0)[-64:], lead_ms=100).to_dict()
"""

from __future__ import annotations

__version__ = "0.1.0"

from .config import (
    BlockWatchConfig,
    DatasetConfig,
    LabelConfig,
    ModelConfig,
    PhysicsConfig,
    PolicyConfig,
    RenderConfig,
    ScenarioConfig,
    TrainConfig,
)
from .data.dataset import GeneratedDataset, generate_dataset
from .labeling import BlockageEvent, detect_events
from .predictor import BlockagePredictor, Prediction, StreamingPredictor

__all__ = [
    "BlockWatchConfig",
    "BlockageEvent",
    "BlockagePredictor",
    "DatasetConfig",
    "GeneratedDataset",
    "LabelConfig",
    "ModelConfig",
    "PhysicsConfig",
    "PolicyConfig",
    "Prediction",
    "RenderConfig",
    "ScenarioConfig",
    "StreamingPredictor",
    "TrainConfig",
    "__version__",
    "detect_events",
    "generate_dataset",
]
