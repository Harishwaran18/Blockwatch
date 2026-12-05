import numpy as np

from blockwatch.geometry import (
    build_paths,
    make_ground_reflection,
    make_los,
    make_wall_reflection,
    path_clearance,
)
from blockwatch.mobility import crossing_trajectory


def test_los_length():
    bs = np.array([0.0, 0.0, 2.0])
    ue = np.array([10.0, 0.0, 1.5])
    path = make_los(bs, ue)
    assert path.length_m == np.hypot(10.0, 0.5)
    assert path.departure_deg == 0.0


def test_ground_reflection_geometry():
    bs = np.array([0.0, 0.0, 2.0])
    ue = np.array([10.0, 0.0, 1.5])
    path = make_ground_reflection(bs, ue, 15.0)
    assert path.points.shape == (3, 3)
    assert path.points[1, 2] == 0.0
    assert path.length_m > make_los(bs, ue).length_m


def test_wall_reflection_geometry():
    bs = np.array([0.0, 0.0, 2.0])
    ue = np.array([10.0, 0.0, 1.5])
    wall = make_wall_reflection(bs, ue, 8.0, 10.0)
    assert wall is not None
    assert wall.points[1, 1] == 8.0
    assert make_wall_reflection(bs, ue, -8.0, 10.0).points[1, 1] == -8.0


def test_build_paths_order():
    bs = np.array([0.0, 0.0, 2.0])
    ue = np.array([20.0, 0.0, 1.5])
    paths = build_paths(bs, ue, 8.0, 15.0, 10.0)
    assert paths[0].kind == "los"
    assert len(paths) == 3


def test_clearance_sign_and_consistency():
    bs = np.array([0.0, 0.0, 1.9])
    ue = np.array([20.0, 0.0, 1.5])
    path = make_los(bs, ue)
    rng = np.random.default_rng(0)
    blocker = crossing_trajectory(rng, bs, ue, 3000, 5.0, crossing_fraction=0.5, speed_mps=1.2)
    cl = path_clearance(
        path,
        blocker.centre,
        blocker.half_width,
        blocker.half_depth,
        blocker.half_height,
        blocker.heading_rad,
    )
    assert cl["u1"][0] > 0 or cl["u2"][0] < 0
    idx = int(np.argmin(np.abs(cl["offset"])))
    assert cl["u1"][idx] < 0 < cl["u2"][idx]
    assert cl["w1"][idx] < 0 < cl["w2"][idx]
    assert np.allclose(cl["d1"] + cl["d2"], path.length_m, atol=1e-6)
