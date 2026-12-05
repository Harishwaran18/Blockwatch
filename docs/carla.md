# Running with CARLA and Sionna RT

Both integrations are optional, import-guarded and never required by the test
suite. This page documents the intended workflow and what each adapter gives
you. Neither is exercised in CI.

## CARLA (photorealistic camera + walker choreography)

Requirements: CARLA 0.9.13+, a running server (`./CarlaUE4.sh -quality-level=Low`),
and the `carla` Python client matching the server version.

```bash
pip install "blockwatch-mmwave[carla]"
```

```python
from blockwatch.adapters.carla_adapter import CarlaChoreographer

choreo = CarlaChoreographer(host="localhost", port=2000)
blocker, frames = choreo.crossing_episode(duration_ms=3000, sample_period_ms=5.0, seed=0)
```

`crossing_episode` spawns a walker, drives it across the map origin, records its
pose at the requested period and returns a `Blocker` (the same dataclass the
analytic generator uses). Feed that `Blocker` to the channel model to replace
the analytic trajectory:

```python
from blockwatch.simulate import simulate_episode
from blockwatch.config import DatasetConfig

# The generator accepts a pre-recorded blocker through its mobility hook;
# see src/blockwatch/simulate.py for the episode assembly.
```

Rendering: CARLA's camera sensor can be attached to the same rig used by
`renderer.py`. The renderer's `CameraRig` exposes `pos`, `look`, `fov`; map
those to a `carla.sensor.camera.rgb` blueprint. Frames should be saved at 30 fps
to match the analytic default.

**Why it is not the default.** A CARLA run needs a GPU and a server process, so
it cannot be the reproducible, CI-friendly default. The analytic renderer is
deterministic from a seed and runs in seconds.

## Sionna RT (ray-traced multipath)

Requirements: `sionna>=0.15` with Mitsuba 3 and a GPU (CPU works but is slow).

```bash
pip install "blockwatch-mmwave[sionna]"
```

```python
from blockwatch.adapters.sionna_adapter import trace_paths

paths = trace_paths(bs_xyz=(0, 0, 2.0), ue_xyz=(24, 0, 1.5),
                    carrier_ghz=28.0, max_depth=3,
                    scene_xml="scenes/street_canyon.xml")
```

`trace_paths` returns the strongest paths with gain, length and departure
angle. To use them in the generator, replace `build_paths()` in
`geometry.py` with a function that returns the same `PropagationPath` objects
from the ray-tracing result. The rest of the pipeline (blocker projection,
aperture integral, labels) is unchanged.

**Expected effect.** Ray tracing adds diffuse and multi-bounce paths that the
analytic model ignores. Those paths keep links alive during shallow blockages,
so expect the 10 dB onset to arrive slightly later and the event duration to
shrink. This is the main reason the analytic model's absolute attenuation
should be treated as illustrative.

## NYUSIM (path-loss exports)

`blockwatch.adapters.nyusim_adapter.read_nyusim_csv` parses a NYUSIM export
(`power`, `delay`, `aoa`/`aod` columns) into path dictionaries. Use it when you
want a measured-statistics channel instead of the analytic two-reflection
model.

## What to report

If you run either backend, please open an issue with the **external run**
template and state:

* CARLA/Sionna version and scene;
* episode count and seeds;
* whether the model was retrained on the new data;
* the resulting event TPR at 100 ms and the policy interruption numbers.

Third-party runs are an explicit adoption criterion for this project.
