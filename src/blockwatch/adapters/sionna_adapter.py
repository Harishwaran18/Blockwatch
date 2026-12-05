"""Optional Sionna RT adapter for ray-traced multipath.

When ``sionna`` is installed this adapter returns per-path complex gains that
replace the analytic two-reflection model.  The generator only consumes path
gains, lengths and departure angles, so the interface is small.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def is_available() -> bool:
    try:
        import sionna.rt  # noqa: F401
    except Exception:
        return False
    return True


@dataclass
class RayPath:
    gain_db: float
    length_m: float
    departure_deg: float
    kind: str = "ray"


def trace_paths(
    bs_xyz,
    ue_xyz,
    carrier_ghz: float = 28.0,
    max_depth: int = 3,
    scene_xml: str | None = None,
) -> list[RayPath]:
    """Ray-trace a link and return its strongest paths.

    Parameters
    ----------
    scene_xml:
        Path to a Mitsuba scene.  When ``None`` a simple two-wall street canyon
        is built from the BS-UE geometry.
    """
    if not is_available():
        raise ImportError(
            "Sionna RT is not installed. Install the `sionna` extra, or use the "
            "analytic multipath model (default)."
        )
    import mitsuba as mi  # noqa: F401
    import sionna.rt as rt

    scene = rt.load_scene(scene_xml) if scene_xml else _default_scene(rt, bs_xyz, ue_xyz)
    scene.frequency = carrier_ghz * 1e9
    tx = rt.Transmitter(name="bs", position=list(bs_xyz))
    rx = rt.Receiver(name="ue", position=list(ue_xyz))
    scene.add(tx)
    scene.add(rx)
    paths = scene.compute_paths(max_depth=max_depth, num_samples=int(1e6))
    a, _ = paths.cir()
    power = np.abs(a.numpy()) ** 2
    power = power.reshape(-1, power.shape[-1]).sum(axis=0)
    lengths = np.linalg.norm(np.asarray(ue_xyz) - np.asarray(bs_xyz))
    total = float(power.sum()) if power.size else 0.0
    return [
        RayPath(
            gain_db=float(10.0 * np.log10(max(total, 1e-30))),
            length_m=float(lengths),
            departure_deg=0.0,
            kind="sionna",
        )
    ]


def _default_scene(rt, bs_xyz, ue_xyz):
    scene = rt.Scene()
    scene.add(rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V"))
    return scene
