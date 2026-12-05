"""A tiny CPU rasteriser used as the camera channel when CARLA is absent.

The renderer draws axis-aligned boxes with a pinhole camera, painter's-algorithm
depth sorting, Lambert shading, distance fog, motion blur and sensor noise.  It
is deliberately simple: the camera branch only needs a *plausible* view of a
blocker approaching the link, and every render is reproducible from the seed.

The CARLA adapter (:mod:`blockwatch.adapters.carla_adapter`) can replace this
renderer with photorealistic frames; the dataset schema is identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Box:
    centre: np.ndarray
    half: np.ndarray
    yaw: float
    colour: tuple[int, int, int]
    name: str = "box"

    def __post_init__(self) -> None:
        self.centre = np.asarray(self.centre, dtype=np.float64)
        self.half = np.asarray(self.half, dtype=np.float64)

    def corners(self) -> np.ndarray:
        sx, sy, sz = self.half
        signs = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ],
            dtype=np.float64,
        )
        local = signs * np.array([sx, sy, sz])
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return local @ rot.T + self.centre

    def faces(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Return ``(vertex_indices, face_normal, face_centre)`` for 6 faces."""
        idx = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ]
        normals = [
            np.array([0, 0, -1.0]),
            np.array([0, 0, 1.0]),
            np.array([0, -1.0, 0]),
            np.array([1.0, 0, 0]),
            np.array([0, 1.0, 0]),
            np.array([-1.0, 0, 0]),
        ]
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        corners = self.corners()
        out = []
        for face_idx, n in zip(idx, normals):
            verts = corners[face_idx]
            out.append((verts, rot @ n, verts.mean(axis=0)))
        return out


@dataclass
class Camera:
    pos: np.ndarray
    look_at: np.ndarray
    fov_deg: float = 70.0
    roll_deg: float = 0.0
    meta: dict = field(default_factory=dict)

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = np.asarray(self.pos, dtype=np.float64)
        forward = np.asarray(self.look_at, dtype=np.float64) - pos
        forward /= max(np.linalg.norm(forward), 1e-9)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        roll = np.deg2rad(self.roll_deg)
        right, up = (
            np.cos(roll) * right + np.sin(roll) * up,
            -np.sin(roll) * right + np.cos(roll) * up,
        )
        return right, up, forward


def project(points: np.ndarray, cam: Camera, size: tuple[int, int]):
    """Project world points to pixels; returns ``(uv, depth, valid)``."""
    h, w = size
    right, up, forward = cam.basis()
    d = np.asarray(points, dtype=np.float64) - np.asarray(cam.pos, dtype=np.float64)
    x = d @ right
    y = d @ up
    z = d @ forward
    fx = 0.5 * w / np.tan(np.deg2rad(cam.fov_deg) / 2.0)
    fy = fx
    valid = z > 0.25
    zz = np.where(valid, z, 1.0)
    u = w / 2.0 + fx * x / zz
    v = h / 2.0 - fy * y / zz
    return np.stack([u, v], axis=-1), z, valid


def _shade(colour, normal, view_dir, light_dir, fog: float):
    lam = max(0.0, float(normal @ light_dir))
    shade = 0.45 + 0.55 * lam
    base = np.array(colour, dtype=np.float64) * shade
    haze = np.array([188.0, 202.0, 214.0])
    out = base * (1.0 - fog) + haze * fog
    return tuple(int(np.clip(c, 0, 255)) for c in out)


def render_frame(
    cam: Camera,
    boxes: list[Box],
    size: tuple[int, int] = (48, 48),
    rng: np.random.Generator | None = None,
    blur_px: float = 0.0,
    noise_sigma: float = 2.0,
    exposure: float = 1.0,
) -> np.ndarray:
    """Render one RGB frame as ``uint8 (H, W, 3)``."""
    from PIL import Image, ImageDraw, ImageFilter

    h, w = size
    img = Image.new("RGB", (w, h), (188, 202, 214))
    draw = ImageDraw.Draw(img)

    # Sky gradient (cheap, two bands).
    for y in range(h):
        f = y / max(h - 1, 1)
        c = (int(150 + 60 * f), int(175 + 45 * f), int(210 + 20 * f))
        draw.line([(0, y), (w, y)], fill=c)

    light = np.array([-0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)

    polygons = []
    for box in boxes:
        for verts, normal, centre in box.faces():
            to_cam = np.asarray(cam.pos) - centre
            if normal @ to_cam <= 0.0:
                continue
            uv, depth, valid = project(verts, cam, size)
            if not np.all(valid):
                continue
            if np.all(uv[:, 0] < -w) or np.all(uv[:, 0] > 2 * w):
                continue
            if np.all(uv[:, 1] < -h) or np.all(uv[:, 1] > 2 * h):
                continue
            fog = float(1.0 - np.exp(-float(depth.mean()) / 80.0))
            colour = _shade(box.colour, normal, to_cam, light, fog)
            polygons.append((float(depth.mean()), uv, colour))

    polygons.sort(key=lambda p: -p[0])
    for _, uv, colour in polygons:
        pts = [(float(x), float(y)) for x, y in uv]
        draw.polygon(pts, fill=colour)
        draw.line(pts + [pts[0]], fill=tuple(int(c * 0.75) for c in colour), width=1)

    arr = np.asarray(img, dtype=np.float32)
    if blur_px > 0.05:
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_px))
        arr = np.asarray(img, dtype=np.float32)
    arr *= exposure
    if rng is not None and noise_sigma > 0:
        arr += rng.normal(0.0, noise_sigma, size=arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def build_static_scene(
    bs: np.ndarray, ue: np.ndarray, wall_y: float, rng: np.random.Generator
) -> list[Box]:
    """Buildings, road, gNB mast and UE vehicle."""
    bs = np.asarray(bs, dtype=np.float64)
    ue = np.asarray(ue, dtype=np.float64)
    link = ue[:2] - bs[:2]
    length = float(np.linalg.norm(link))
    along = link / max(length, 1e-9)
    normal = np.array([-along[1], along[0]])

    boxes: list[Box] = []
    road_c = bs[:2] + 0.5 * link
    boxes.append(
        Box(
            np.array([road_c[0], road_c[1], -0.05]),
            np.array([length / 2 + 25, 4.0, 0.05]),
            0.0,
            (62, 64, 70),
            "road",
        )
    )
    for side in (-1.0, 1.0):
        for i in range(4):
            centre_along = bs[:2] + along * (length * (0.15 + 0.25 * i))
            width = float(rng.uniform(4.0, 7.0))
            height = float(rng.uniform(7.0, 15.0))
            offset = (wall_y if side > 0 else -wall_y) + side * width
            c = centre_along + normal * offset
            shade = int(rng.integers(110, 170))
            boxes.append(
                Box(
                    np.array([c[0], c[1], height / 2]),
                    np.array([width, width * 0.6, height / 2]),
                    float(np.arctan2(along[1], along[0])),
                    (shade, shade - 10, shade - 25),
                    f"building{side}_{i}",
                )
            )
    boxes.append(
        Box(
            np.array([bs[0], bs[1], bs[2] / 2]),
            np.array([0.18, 0.18, bs[2] / 2]),
            0.0,
            (40, 40, 44),
            "gnb_mast",
        )
    )
    boxes.append(
        Box(
            np.array([bs[0], bs[1], bs[2]]),
            np.array([0.35, 0.35, 0.55]),
            0.0,
            (235, 235, 240),
            "gnb_head",
        )
    )
    boxes.append(
        Box(
            np.array([ue[0], ue[1], 0.75]),
            np.array([2.1, 0.9, 0.75]),
            float(np.arctan2(along[1], along[0])),
            (200, 60, 55),
            "ue_vehicle",
        )
    )
    return boxes


def build_camera(bs: np.ndarray, ue: np.ndarray, wall_y: float, rng: np.random.Generator) -> Camera:
    """Roadside camera looking at the mid-link crossing zone."""
    bs = np.asarray(bs, dtype=np.float64)
    ue = np.asarray(ue, dtype=np.float64)
    link = ue[:2] - bs[:2]
    length = float(np.linalg.norm(link))
    along = link / max(length, 1e-9)
    normal = np.array([-along[1], along[0]])
    frac = float(rng.uniform(0.35, 0.65))
    target = bs[:2] + frac * link
    side = -1.0 if wall_y > 0 else 1.0
    cam_xy = (
        target + normal * side * float(rng.uniform(2.5, 4.0)) - along * float(rng.uniform(3.5, 5.5))
    )
    pos = np.array([cam_xy[0], cam_xy[1], float(rng.uniform(3.0, 4.5))])
    look = np.array([target[0], target[1], 1.0])
    return Camera(
        pos=pos,
        look_at=look,
        fov_deg=float(rng.uniform(60.0, 80.0)),
        roll_deg=float(rng.normal(0.0, 1.0)),
    )


def render_episode(
    cam: Camera,
    static_boxes: list[Box],
    blocker_boxes: list[Box],
    n_frames: int,
    frame_period_ms: float,
    sample_period_ms: float,
    size: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Render ``n_frames`` frames, sampling the blocker at the frame times."""
    frames = np.empty((n_frames, size[0], size[1], 3), dtype=np.uint8)
    base_exposure = float(rng.uniform(0.92, 1.08))
    blur = float(rng.uniform(0.0, 0.7))
    sigma = float(rng.uniform(1.5, 4.0))
    for i in range(n_frames):
        t_ms = i * frame_period_ms
        idx = int(round(t_ms / sample_period_ms))
        idx = min(idx, max(len(blocker_boxes) - 1, 0))
        boxes = static_boxes + [blocker_boxes[idx]] if blocker_boxes else static_boxes
        frames[i] = render_frame(
            cam,
            boxes,
            size=size,
            rng=rng,
            blur_px=blur,
            noise_sigma=sigma,
            exposure=base_exposure * float(rng.normal(1.0, 0.02)),
        )
    return frames
