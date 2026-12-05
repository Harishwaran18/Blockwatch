"""Optional CARLA adapter: pedestrian choreography for the generator.

CARLA is never imported at module load time and is not required by the test
suite.  When a CARLA server is available, this adapter produces a
:class:`blockwatch.mobility.Blocker` trajectory that can replace the analytic
crossing, which is the intended path to photorealistic camera frames.

Usage::

    from blockwatch.adapters.carla_adapter import CarlaChoreographer
    choreo = CarlaChoreographer(host="localhost", port=2000)
    blocker, camera_frames = choreo.crossing_episode(duration_ms=3000, seed=0)
"""

from __future__ import annotations

import numpy as np

from ..mobility import Blocker


def is_available() -> bool:
    """True when the ``carla`` package can be imported."""
    try:
        import carla  # noqa: F401
    except Exception:
        return False
    return True


class CarlaChoreographer:
    """Drive a CARLA world to record a pedestrian crossing.

    The class is intentionally thin: it records the blocker pose at a fixed
    sample period and returns a :class:`Blocker`, so the rest of the pipeline
    (channel, labels, policy) is unchanged.
    """

    def __init__(self, host: str = "localhost", port: int = 2000, timeout_s: float = 10.0):
        if not is_available():
            raise ImportError(
                "CARLA is not installed. Install the `carla` extra and run a server, "
                "or use the analytic generator (default)."
            )
        import carla

        self._carla = carla
        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout_s)
        self.world = self.client.get_world()

    def crossing_episode(
        self,
        duration_ms: float = 3000.0,
        sample_period_ms: float = 5.0,
        seed: int = 0,
        speed_mps: float = 1.2,
    ) -> tuple[Blocker, list]:
        """Spawn a walker crossing the map origin and record its trajectory."""
        carla = self._carla
        rng = np.random.default_rng(seed)
        bp_lib = self.world.get_blueprint_library()
        walker_bp = rng.choice(bp_lib.filter("walker.pedestrian.*"))
        transform = carla.Transform(carla.Location(x=0.0, y=-8.0, z=0.1))
        walker = self.world.try_spawn_actor(walker_bp, transform)
        if walker is None:
            raise RuntimeError("could not spawn a walker in the current CARLA world")
        control = carla.WalkerControl()
        control.speed = speed_mps
        control.direction = carla.Vector3D(x=0.0, y=1.0, z=0.0)
        walker.apply_control(control)

        n = int(round(duration_ms / sample_period_ms))
        centre = np.zeros((n, 3), dtype=np.float64)
        heading = np.zeros(n, dtype=np.float64)
        frames = []
        for i in range(n):
            self.world.tick()
            loc = walker.get_location()
            rot = walker.get_transform().rotation
            centre[i] = (loc.x, loc.y, loc.z + 0.9)
            heading[i] = np.deg2rad(rot.yaw)
        walker.destroy()
        return (
            Blocker(
                centre=centre,
                half_width=0.25,
                half_depth=0.18,
                half_height=0.9,
                heading_rad=heading,
                kind="pedestrian",
            ),
            frames,
        )
