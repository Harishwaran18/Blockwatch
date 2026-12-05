"""Link geometry: multipath construction and blocker clearances."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Path:
    """A piecewise-linear propagation path from the gNB to the UE."""

    points: np.ndarray
    kind: str = "los"
    extra_loss_db: float = 0.0
    departure_deg: float = 0.0
    length_m: float = 0.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[0] < 2 or self.points.shape[1] != 3:
            raise ValueError("points must be (M>=2, 3)")
        self.length_m = float(np.sum(np.linalg.norm(np.diff(self.points, axis=0), axis=1)))
        if self.departure_deg == 0.0:
            delta = self.points[1] - self.points[0]
            self.departure_deg = float(np.rad2deg(np.arctan2(delta[1], delta[0])))


def make_los(bs, ue) -> Path:
    return Path(points=np.vstack([bs, ue]), kind="los", extra_loss_db=0.0)


def make_ground_reflection(bs, ue, extra_loss_db: float) -> Path:
    """Specular ground bounce (image method), reflected at z = 0."""
    bs = np.asarray(bs, dtype=np.float64)
    ue = np.asarray(ue, dtype=np.float64)
    ue_img = ue.copy()
    ue_img[2] = -ue[2]
    denom = bs[2] - ue_img[2]
    f = bs[2] / denom if abs(denom) > 1e-9 else 0.5
    ground = bs + f * (ue_img - bs)
    ground[2] = 0.0
    return Path(
        points=np.vstack([bs, ground, ue]),
        kind="ground",
        extra_loss_db=float(extra_loss_db),
        meta={"reflection_point": ground.tolist()},
    )


def make_wall_reflection(bs, ue, wall_y: float, extra_loss_db: float) -> Path | None:
    """Specular reflection off a vertical facade at ``y = wall_y``."""
    bs = np.asarray(bs, dtype=np.float64)
    ue = np.asarray(ue, dtype=np.float64)
    ue_img = ue.copy()
    ue_img[1] = 2.0 * wall_y - ue[1]
    denom = ue_img[1] - bs[1]
    if abs(denom) < 1e-9:
        return None
    f = (wall_y - bs[1]) / denom
    if not 0.0 < f < 1.0:
        return None
    refl = bs + f * (ue_img - bs)
    refl[1] = wall_y
    if refl[2] < 0.2 or refl[2] > 12.0:
        return None
    return Path(
        points=np.vstack([bs, refl, ue]),
        kind="wall",
        extra_loss_db=float(extra_loss_db),
        meta={"reflection_point": refl.tolist(), "wall_y": float(wall_y)},
    )


def _segment_geometry(points: np.ndarray, p: np.ndarray):
    """Closest point on a polyline for every sample in ``p`` (T, 3)."""
    n_seg = points.shape[0] - 1
    best_d2 = np.full(p.shape[0], np.inf)
    best_q = np.zeros_like(p)
    best_seg = np.zeros(p.shape[0], dtype=int)
    best_s = np.zeros(p.shape[0])
    for i in range(n_seg):
        a = points[i]
        b = points[i + 1]
        ab = b - a
        denom = float(ab @ ab)
        if denom < 1e-12:
            continue
        s = np.clip(((p - a) @ ab) / denom, 0.0, 1.0)
        q = a + s[:, None] * ab
        d2 = np.sum((p - q) ** 2, axis=1)
        better = d2 < best_d2
        best_d2 = np.where(better, d2, best_d2)
        best_q[better] = q[better]
        best_seg[better] = i
        best_s[better] = s[better]
    return best_q, best_seg, best_s, np.sqrt(best_d2)


def path_clearance(
    path: Path,
    centre: np.ndarray,
    half_width: float,
    half_depth: float,
    half_height: float,
    heading_rad: np.ndarray,
) -> dict:
    """Blocked Fresnel intervals of a moving box on a propagation path.

    Returns the horizontal blocked interval ``[u1, u2]`` (metres, signed
    perpendicular to the path) and the vertical blocked interval ``[w1, w2]``
    (metres, relative to the ray height at the closest point).  Converting each
    interval to Fresnel units yields the separable 2-D aperture model in
    :mod:`blockwatch.physics`.
    """
    pts = path.points
    p = np.asarray(centre, dtype=np.float64)
    q, seg, s, dperp = _segment_geometry(pts, p)

    seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    d1 = cum[seg] + s * seg_len[seg]
    d2 = np.maximum(path.length_m - d1, 1e-3)

    tangents = np.diff(pts, axis=0)
    tangents = tangents / np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)
    tangent = tangents[seg]
    normal = np.stack([-tangent[:, 1], tangent[:, 0], np.zeros(tangent.shape[0])], axis=1)

    d = p - q
    dh_vec = d.copy()
    dh_vec[:, 2] = 0.0
    offset = np.sum(dh_vec * normal, axis=1)

    heading = np.asarray(heading_rad, dtype=np.float64)
    hvec = np.stack([np.cos(heading), np.sin(heading), np.zeros_like(heading)], axis=1)
    sign = np.where(offset >= 0.0, 1.0, -1.0)
    e = sign[:, None] * normal
    hperp = np.stack([-hvec[:, 1], hvec[:, 0], np.zeros_like(heading)], axis=1)
    r_h = np.abs(half_width * np.sum(hvec * e, axis=1)) + np.abs(
        half_depth * np.sum(hperp * e, axis=1)
    )
    u1 = offset - r_h
    u2 = offset + r_h

    z_ray = q[:, 2]
    z0 = p[:, 2] - half_height
    z1 = p[:, 2] + half_height
    w1 = z0 - z_ray
    w2 = z1 - z_ray

    return {
        "u1": u1,
        "u2": u2,
        "w1": w1,
        "w2": w2,
        "offset": offset,
        "d1": d1,
        "d2": d2,
        "dperp": dperp,
        "segment": seg,
    }


def build_paths(
    bs: np.ndarray,
    ue: np.ndarray,
    wall_y: float | None = None,
    ground_loss_db: float = 16.0,
    wall_loss_db: float = 10.0,
) -> list[Path]:
    paths = [make_los(bs, ue)]
    if ground_loss_db < 60.0:
        paths.append(make_ground_reflection(bs, ue, ground_loss_db))
    if wall_y is not None and wall_loss_db < 60.0:
        wall = make_wall_reflection(bs, ue, wall_y, wall_loss_db)
        if wall is not None:
            paths.append(wall)
    return paths
