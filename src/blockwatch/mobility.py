"""Blocker trajectories (analytic stand-in for the CARLA choreography layer)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Blocker:
    """A rigid box moving through the scene.

    Attributes
    ----------
    centre: ``(T, 3)`` world-space centre of the box, metres.
    half_width, half_depth, half_height: box half-extents, metres.
    heading_rad: ``(T,)`` yaw angle of the box's width axis.
    kind: ``"pedestrian"``, ``"vehicle"`` or ``"none"``.
    """

    centre: np.ndarray
    half_width: float
    half_depth: float
    half_height: float
    heading_rad: np.ndarray
    kind: str = "pedestrian"

    def __post_init__(self) -> None:
        self.centre = np.asarray(self.centre, dtype=np.float64)
        self.heading_rad = np.asarray(self.heading_rad, dtype=np.float64)

    @property
    def n_samples(self) -> int:
        return int(self.centre.shape[0])


def _time_axis(duration_ms: float, sample_period_ms: float) -> np.ndarray:
    n = int(round(duration_ms / sample_period_ms))
    return np.arange(n, dtype=np.float64) * sample_period_ms / 1000.0


def crossing_trajectory(
    rng: np.random.Generator,
    bs: np.ndarray,
    ue: np.ndarray,
    duration_ms: float,
    sample_period_ms: float,
    kind: str = "pedestrian",
    crossing_fraction: float | None = None,
    speed_mps: float | None = None,
    lateral_sign: float | None = None,
    drift_mps: float = 0.0,
    cross_time_ms: float | None = None,
) -> Blocker:
    """A blocker crossing the BS-UE link perpendicular to it."""
    t = _time_axis(duration_ms, sample_period_ms)
    bs_xy = np.asarray(bs[:2], dtype=np.float64)
    ue_xy = np.asarray(ue[:2], dtype=np.float64)
    delta = ue_xy - bs_xy
    length = float(np.linalg.norm(delta))
    if length < 1e-6:
        raise ValueError("BS and UE must be separated")
    along = delta / length
    normal = np.array([-along[1], along[0]])

    frac = float(rng.uniform(0.2, 0.8)) if crossing_fraction is None else crossing_fraction
    point = bs_xy + frac * delta
    sign = float(rng.choice([-1.0, 1.0])) if lateral_sign is None else lateral_sign

    if kind == "vehicle":
        speed = float(rng.uniform(8.0, 14.0)) if speed_mps is None else speed_mps
        half_h = float(rng.choice([0.75, 1.10]))
        half_w, half_d = 0.9, 2.2
        height = half_h
        heading = np.arctan2(normal[1] * sign, normal[0] * sign)
    else:
        speed = float(rng.uniform(0.9, 1.4)) if speed_mps is None else speed_mps
        half_w, half_d, half_h = 0.25, 0.15, 0.9
        height = half_h
        heading = np.arctan2(normal[1] * sign, normal[0] * sign)

    if cross_time_ms is None:
        cross_time_ms = float(rng.uniform(0.38, 0.60)) * duration_ms
    lead_in = speed * cross_time_ms / 1000.0
    start = point - sign * normal * lead_in
    pos = start[None, :] + (sign * speed) * t[:, None] * normal[None, :]
    pos = pos + (drift_mps * t)[:, None] * along[None, :]
    centre = np.concatenate([pos, np.full((t.size, 1), height)], axis=1)
    return Blocker(
        centre=centre,
        half_width=half_w,
        half_depth=half_d,
        half_height=half_h,
        heading_rad=np.full(t.size, heading),
        kind=kind,
    )


def parallel_trajectory(
    rng: np.random.Generator,
    bs: np.ndarray,
    ue: np.ndarray,
    duration_ms: float,
    sample_period_ms: float,
    kind: str = "pedestrian",
) -> Blocker:
    """A blocker walking parallel to the link, never entering the Fresnel zone."""
    t = _time_axis(duration_ms, sample_period_ms)
    bs_xy = np.asarray(bs[:2], dtype=np.float64)
    ue_xy = np.asarray(ue[:2], dtype=np.float64)
    delta = ue_xy - bs_xy
    length = float(np.linalg.norm(delta))
    along = delta / length
    normal = np.array([-along[1], along[0]])

    offset = float(rng.uniform(3.0, 7.0)) * float(rng.choice([-1.0, 1.0]))
    speed = float(rng.uniform(1.0, 1.6)) if kind == "pedestrian" else float(rng.uniform(6.0, 10.0))
    start = bs_xy + along * float(rng.uniform(0.2, 0.6)) * length + normal * offset
    pos = start[None, :] + (speed * t[:, None]) * along[None, :]

    half_w, half_d, half_h = (0.24, 0.15, 0.9) if kind == "pedestrian" else (0.9, 2.2, 0.75)
    heading = float(np.arctan2(along[1], along[0]))
    centre = np.concatenate([pos, np.full((t.size, 1), half_h)], axis=1)
    return Blocker(
        centre=centre,
        half_width=half_w,
        half_depth=half_d,
        half_height=half_h,
        heading_rad=np.full(t.size, heading),
        kind=kind,
    )


def stationary_trajectory(
    centre_xy: np.ndarray, duration_ms: float, sample_period_ms: float, kind: str = "pedestrian"
) -> Blocker:
    """A stationary blocker far from the link (negative-control episode)."""
    t = _time_axis(duration_ms, sample_period_ms)
    half_w, half_d, half_h = (0.24, 0.15, 0.9) if kind == "pedestrian" else (0.9, 2.2, 0.75)
    centre = np.concatenate(
        [
            np.repeat(np.asarray(centre_xy, dtype=np.float64)[None, :2], t.size, axis=0),
            np.full((t.size, 1), half_h),
        ],
        axis=1,
    )
    return Blocker(
        centre=centre,
        half_width=half_w,
        half_depth=half_d,
        half_height=half_h,
        heading_rad=np.zeros(t.size),
        kind=kind,
    )
