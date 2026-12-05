"""Single-episode 28 GHz multi-beam blockage simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .codebook import make_codebook
from .config import DatasetConfig
from .geometry import build_paths, path_clearance
from .labeling import BlockageEvent, detect_events
from .mobility import Blocker, crossing_trajectory, parallel_trajectory, stationary_trajectory
from .physics import (
    fspl_db,
    rectangle_power_gain,
    rician_power_gain,
    thermal_noise_dbm,
    wavelength_m,
)
from .renderer import Box, build_camera, build_static_scene, render_episode


@dataclass
class Episode:
    """One simulated episode (traces + optional camera frames)."""

    snr_db: np.ndarray
    atten_db: np.ndarray
    t_ms: np.ndarray
    events: list[BlockageEvent]
    images: np.ndarray | None
    meta: dict = field(default_factory=dict)
    los_clearance: dict | None = None

    @property
    def n_samples(self) -> int:
        return int(self.snr_db.shape[0])

    @property
    def n_beams(self) -> int:
        return int(self.snr_db.shape[1])

    @property
    def n_frames(self) -> int:
        return 0 if self.images is None else int(self.images.shape[0])


def _sample_kind(rng: np.random.Generator, cfg: DatasetConfig) -> str:
    sc = cfg.scenario
    probs = np.array(
        [sc.crossing_prob, sc.vehicle_prob, sc.parallel_prob, sc.no_blocker_prob],
        dtype=np.float64,
    )
    probs = probs / probs.sum()
    return str(rng.choice(["crossing", "vehicle", "parallel", "none"], p=probs))


def _make_blocker(
    rng: np.random.Generator, cfg: DatasetConfig, kind: str, bs: np.ndarray, ue: np.ndarray
) -> Blocker:
    sc = cfg.scenario
    ph = cfg.physics
    if kind == "crossing":
        return crossing_trajectory(
            rng,
            bs,
            ue,
            sc.duration_ms,
            ph.sample_period_ms,
            kind="pedestrian",
            crossing_fraction=float(rng.uniform(0.45, 0.90)),
            drift_mps=float(rng.normal(0.0, 0.08)),
        )
    if kind == "vehicle":
        return crossing_trajectory(
            rng,
            bs,
            ue,
            sc.duration_ms,
            ph.sample_period_ms,
            kind="vehicle",
            crossing_fraction=float(rng.uniform(0.25, 0.75)),
        )
    if kind == "parallel":
        return parallel_trajectory(
            rng, bs, ue, sc.duration_ms, ph.sample_period_ms, kind="pedestrian"
        )
    far = np.array([bs[0] + 0.5 * (ue[0] - bs[0]), 30.0])
    return stationary_trajectory(far, sc.duration_ms, ph.sample_period_ms, kind="pedestrian")


def _blocker_boxes(blocker: Blocker, colour: tuple[int, int, int]) -> list[Box]:
    boxes = []
    for i in range(blocker.n_samples):
        boxes.append(
            Box(
                centre=blocker.centre[i],
                half=np.array([blocker.half_width, blocker.half_depth, blocker.half_height]),
                yaw=float(blocker.heading_rad[i]),
                colour=colour,
                name=blocker.kind,
            )
        )
    return boxes


def simulate_episode(cfg: DatasetConfig, seed: int, episode_id: int = 0) -> Episode:
    """Simulate one episode with a pinned seed.

    The channel is the separable 2-D Fresnel aperture model of
    :mod:`blockwatch.physics`, evaluated on every multipath component.  The
    resulting per-beam SNR traces are what the predictors see; the LOS
    attenuation series is what the labeller sees.
    """
    rng = np.random.default_rng(seed)
    ph = cfg.physics
    sc = cfg.scenario
    lb = cfg.labels
    lam = wavelength_m(ph.carrier_ghz)
    n = int(round(sc.duration_ms / ph.sample_period_ms))
    t_ms = np.arange(n, dtype=np.float64) * ph.sample_period_ms

    distance = float(rng.uniform(*ph.distance_m))
    bs_height = float(rng.uniform(*ph.bs_height_m))
    bs = np.array([0.0, 0.0, bs_height])
    ue = np.array([distance, 0.0, ph.ue_height_m])
    wall_y = float(rng.uniform(*ph.wall_offset_m))
    ground_loss = float(rng.uniform(*ph.ground_loss_db))
    wall_loss = float(rng.uniform(*ph.wall_loss_db))
    mp_floor_db = float(rng.uniform(*ph.mp_floor_db))
    paths = build_paths(bs, ue, wall_y, ground_loss, wall_loss)

    kind = _sample_kind(rng, cfg)
    blocker = _make_blocker(rng, cfg, kind, bs, ue)

    codebook = make_codebook(
        n_beams=sc.n_beams,
        sector_deg=sc.sector_deg,
        boresight_deg=float(rng.normal(0.0, 2.0)),
    )
    angles = np.array([p.departure_deg for p in paths])
    gains = codebook.gains_dbi(angles)  # (K, P)
    gains = gains + rng.normal(0.0, 0.35, size=gains.shape)

    path_power = np.zeros((len(paths), n), dtype=np.float64)
    los_d2 = np.ones(n, dtype=np.float64)
    los_clear: dict | None = None
    for pi, path in enumerate(paths):
        cl = path_clearance(
            path,
            blocker.centre,
            blocker.half_width,
            blocker.half_depth,
            blocker.half_height,
            blocker.heading_rad,
        )
        k = np.sqrt(2.0 * (1.0 / np.maximum(cl["d1"], 1e-2) + 1.0 / cl["d2"]) / lam)
        d2 = (
            0.25
            * rectangle_power_gain(
                (cl["u1"] - ph.edge_softening_m) * k,
                (cl["u2"] - ph.edge_softening_m) * k,
                cl["w1"] * k,
                cl["w2"] * k,
            )
            + 0.5 * rectangle_power_gain(cl["u1"] * k, cl["u2"] * k, cl["w1"] * k, cl["w2"] * k)
            + 0.25
            * rectangle_power_gain(
                (cl["u1"] + ph.edge_softening_m) * k,
                (cl["u2"] + ph.edge_softening_m) * k,
                cl["w1"] * k,
                cl["w2"] * k,
            )
        )
        d2 = np.clip(d2, 1e-9, 1.0)
        shadow = float(rng.normal(0.0, ph.shadowing_sigma_db))
        pl = float(fspl_db(path.length_m, ph.carrier_ghz)) + path.extra_loss_db + shadow
        path_power[pi] = 10.0 ** ((ph.tx_power_dbm - pl) / 10.0) * d2
        if path.kind == "los":
            los_d2 = d2
            los_clear = cl

    rx_power = np.einsum("kp,pt->tk", 10.0 ** (gains / 10.0), path_power)
    noise_dbm = thermal_noise_dbm(ph.bandwidth_mhz, ph.noise_figure_db)
    snr_raw = 10.0 * np.log10(np.maximum(rx_power, 1e-30)) - noise_dbm
    offset = float(ph.target_snr_db - np.median(snr_raw.max(axis=1)))
    rx_power = rx_power * 10.0 ** (offset / 10.0)

    fading = rician_power_gain(
        rng,
        n_samples=n,
        n_streams=sc.n_beams,
        k_factor_db=ph.k_factor_db,
        coherence_ms=ph.coherence_ms,
        sample_period_ms=ph.sample_period_ms,
    )
    rx_power = rx_power * fading
    snr = 10.0 * np.log10(np.maximum(rx_power, 1e-30)) - noise_dbm
    snr = snr + rng.normal(0.0, ph.measurement_noise_db, size=snr.shape)
    if ph.quant_db > 0:
        snr = np.round(snr / ph.quant_db) * ph.quant_db
    if ph.dropout_prob > 0:
        drop = rng.random(snr.shape) < ph.dropout_prob
        held = np.vstack([snr[:1], snr[:-1]])
        snr = np.where(drop, held, snr)

    eps = 10.0 ** (-mp_floor_db / 10.0)
    atten = 10.0 * np.log10((1.0 + eps) / (los_d2 + eps))
    events = detect_events(
        atten,
        sample_period_ms=ph.sample_period_ms,
        onset_db=lb.onset_db,
        min_duration_ms=lb.min_duration_ms,
        min_gap_ms=lb.min_gap_ms,
    )

    images = None
    if cfg.render.enabled:
        cam = build_camera(bs, ue, wall_y, rng)
        static = build_static_scene(bs, ue, wall_y, rng)
        if kind == "none":
            blocker_boxes: list[Box] = []
        else:
            colour = (58, 92, 168) if kind == "vehicle" else (196, 118, 92)
            blocker_boxes = _blocker_boxes(blocker, colour)
        n_frames = int(np.floor(sc.duration_ms / cfg.render.frame_period_ms)) + 1
        images = render_episode(
            cam,
            static,
            blocker_boxes,
            n_frames=n_frames,
            frame_period_ms=cfg.render.frame_period_ms,
            sample_period_ms=ph.sample_period_ms,
            size=(cfg.render.height, cfg.render.width),
            rng=rng,
        )

    meta = {
        "episode_id": int(episode_id),
        "seed": int(seed),
        "kind": kind,
        "distance_m": round(distance, 3),
        "bs_height_m": round(bs_height, 3),
        "ue_height_m": ph.ue_height_m,
        "wall_y": round(wall_y, 3),
        "mp_floor_db": round(mp_floor_db, 3),
        "ground_loss_db": round(ground_loss, 3),
        "wall_loss_db": round(wall_loss, 3),
        "n_beams": int(sc.n_beams),
        "n_paths": len(paths),
        "path_kinds": [p.kind for p in paths],
        "path_departure_deg": [round(float(a), 3) for a in angles],
        "path_length_m": [round(float(p.length_m), 3) for p in paths],
        "sample_period_ms": ph.sample_period_ms,
        "snr_offset_db": round(offset, 3),
        "snr_median_db": round(float(np.median(snr.max(axis=1))), 3),
        "snr_p05_db": round(float(np.percentile(snr.max(axis=1), 5)), 3),
        "atten_peak_db": round(float(atten.max()), 3),
        "blocker_speed_mps": round(
            float(np.linalg.norm(blocker.centre[min(5, n - 1), :2] - blocker.centre[0, :2]))
            / (5.0 * ph.sample_period_ms / 1000.0),
            3,
        ),
        "events": [e.to_dict() for e in events],
    }
    return Episode(
        snr_db=snr.astype(np.float32),
        atten_db=atten.astype(np.float32),
        t_ms=t_ms.astype(np.float32),
        events=events,
        images=images,
        meta=meta,
        los_clearance=los_clear,
    )
