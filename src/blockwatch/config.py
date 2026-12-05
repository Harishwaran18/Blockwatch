"""Typed, hashable configuration objects for every pipeline stage."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _to_jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(value).items()}
    if isinstance(value, (tuple, list)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _coerce(value: Any, default: Any) -> Any:
    if isinstance(default, tuple) and isinstance(value, list):
        return tuple(value)
    return value


def _from_dict(cls, data: dict | None):
    if data is None:
        return cls()
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in data:
            kwargs[f.name] = _coerce(data[f.name], f.default)
    return cls(**kwargs)


def config_hash(cfg: Any) -> str:
    """Stable SHA-256 of a configuration object."""
    payload = json.dumps(_to_jsonable(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def to_dict(cfg: Any) -> dict:
    return _to_jsonable(cfg)


@dataclass(frozen=True)
class PhysicsConfig:
    """Radio and channel parameters (28 GHz small cell)."""

    carrier_ghz: float = 28.0
    bandwidth_mhz: float = 100.0
    tx_power_dbm: float = 23.0
    noise_figure_db: float = 7.0
    bs_height_m: tuple = (1.7, 2.1)
    ue_height_m: float = 1.5
    distance_m: tuple = (10.0, 40.0)
    target_snr_db: float = 20.0
    shadowing_sigma_db: float = 2.0
    k_factor_db: float = 9.0
    coherence_ms: float = 18.0
    mp_floor_db: tuple = (22.0, 34.0)
    measurement_noise_db: float = 0.35
    quant_db: float = 0.5
    dropout_prob: float = 0.002
    edge_softening_m: float = 0.03
    ground_loss_db: tuple = (13.0, 20.0)
    wall_loss_db: tuple = (8.0, 14.0)
    wall_offset_m: tuple = (6.0, 11.0)
    sample_period_ms: float = 5.0

    @classmethod
    def from_dict(cls, d: dict | None) -> PhysicsConfig:
        return _from_dict(cls, d)


@dataclass(frozen=True)
class ScenarioConfig:
    """Episode mix and scene sampling."""

    n_episodes: int = 500
    seed: int = 2024
    duration_ms: float = 3000.0
    crossing_prob: float = 0.82
    vehicle_prob: float = 0.08
    parallel_prob: float = 0.06
    no_blocker_prob: float = 0.04
    n_beams: int = 16
    sector_deg: float = 120.0

    def __post_init__(self) -> None:
        total = self.crossing_prob + self.vehicle_prob + self.parallel_prob + self.no_blocker_prob
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"scenario probabilities must sum to 1, got {total}")

    @classmethod
    def from_dict(cls, d: dict | None) -> ScenarioConfig:
        return _from_dict(cls, d)


@dataclass(frozen=True)
class LabelConfig:
    """Blockage-event definition and lead-time supervision."""

    onset_db: float = 10.0
    min_duration_ms: float = 60.0
    min_gap_ms: float = 100.0
    refractory_ms: float = 120.0
    guard_db: float = 6.0
    lead_times_ms: tuple = (50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 500.0)
    history_samples: int = 64

    @classmethod
    def from_dict(cls, d: dict | None) -> LabelConfig:
        return _from_dict(cls, d)


@dataclass(frozen=True)
class RenderConfig:
    enabled: bool = True
    height: int = 48
    width: int = 48
    frame_period_ms: float = 33.333
    fusion_frames: int = 4
    fusion_frame_stride_ms: float = 100.0

    @classmethod
    def from_dict(cls, d: dict | None) -> RenderConfig:
        return _from_dict(cls, d)


@dataclass(frozen=True)
class DatasetConfig:
    root: str = "data/blockwatch_v1"
    name: str = "blockwatch_v1"
    splits: tuple = (0.7, 0.15, 0.15)
    compress_images: bool = False
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    @classmethod
    def from_dict(cls, d: dict | None) -> DatasetConfig:
        d = d or {}
        return cls(
            root=d.get("root", "data/blockwatch_v1"),
            name=d.get("name", "blockwatch_v1"),
            splits=tuple(d.get("splits", (0.7, 0.15, 0.15))),
            compress_images=bool(d.get("compress_images", False)),
            physics=PhysicsConfig.from_dict(d.get("physics")),
            scenario=ScenarioConfig.from_dict(d.get("scenario")),
            labels=LabelConfig.from_dict(d.get("labels")),
            render=RenderConfig.from_dict(d.get("render")),
        )


@dataclass(frozen=True)
class ModelConfig:
    arch: str = "tcn"  # tcn | gru | fusion
    hidden: int = 64
    dropout: float = 0.1
    history_samples: int = 64
    n_beams: int = 16
    fusion_frames: int = 4
    image_size: int = 48
    use_derivatives: bool = True

    @classmethod
    def from_dict(cls, d: dict | None) -> ModelConfig:
        return _from_dict(cls, d)


@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 40
    dropout: float = 0.1
    epochs: int = 8
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-4
    seeds: tuple = (0, 1, 2)
    device: str = "cpu"
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    stride: int = 4
    max_train_windows: int = 12000
    max_val_windows: int = 5000
    num_workers: int = 0
    early_stop_patience: int = 4
    aux_tto_weight: float = 0.1
    target_fpr: float = 1e-2

    @classmethod
    def from_dict(cls, d: dict | None) -> TrainConfig:
        return _from_dict(cls, d)


@dataclass(frozen=True)
class PolicyConfig:
    bfd_instances: int = 2
    bfd_timer_ms: float = 80.0
    sweep_ms: float = 20.0
    rach_ms: float = 20.0
    beam_switch_ms: float = 2.0
    dc_activation_ms: float = 1.0
    serving_floor_db: float = 0.0
    alt_floor_db: float = 3.0
    guard_ms: float = 5.0
    rlf_budget_ms: float = 50.0
    react_threshold_db: float = 0.0
    react_drop_db: float = 6.0
    react_confirm_samples: int = 2
    # How early before an onset an alarm is still attributable to that event.
    # A longer window inflates event-level detection with chance alarms.
    max_lead_ms: float = 100.0

    @classmethod
    def from_dict(cls, d: dict | None) -> PolicyConfig:
        return _from_dict(cls, d)


@dataclass(frozen=True)
class BlockWatchConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)

    @classmethod
    def from_dict(cls, d: dict | None) -> BlockWatchConfig:
        d = d or {}
        return cls(
            dataset=DatasetConfig.from_dict(d.get("dataset")),
            model=ModelConfig.from_dict(d.get("model")),
            train=TrainConfig.from_dict(d.get("train")),
            policy=PolicyConfig.from_dict(d.get("policy")),
        )

    @classmethod
    def load(cls, path: str | Path) -> BlockWatchConfig:
        import yaml

        text = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(text) if str(path).endswith((".yaml", ".yml")) else json.loads(text)
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(to_dict(self), indent=2) + "\n", encoding="utf-8")
