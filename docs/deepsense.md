# DeepSense 6G adapter (real data)

BlockWatch ships an adapter for the **DeepSense 6G** dataset (Alkhateeb et al.,
Arizona State University). The adapter only *reads* the dataset; no DeepSense
data is redistributed with this repository.

## Why it matters

Generated data proves the method works under the generator's assumptions.
DeepSense proves it survives contact with reality: different hardware, a 60 GHz
carrier, a 64-beam codebook, real pedestrians and vehicles, real camera images.
The transfer number is reported separately from all generated-data results.

## Layout the adapter understands

```
scenarioXX/
├── scenarioXX.csv            # manifest: one row per sample
├── unit1/                    # fixed unit (base station)
│   ├── rgb_data/*.png
│   ├── lidar_data/*.npy
│   └── radar_data/*.npy
└── unit2/                    # mobile unit
    └── ...
```

Three beam layouts are recognised:

1. one column per beam (`unit1_beamSNR_1 ... _64` or `beam_snr_1 ...`);
2. a separate beam-SNR CSV next to the manifest;
3. a single serving-beam power column (`unit1_pwr_60ghz`), which yields a
   single-beam trace. Results from this layout are labelled `single_beam: true`
   and must not be compared like-for-like with the 16-beam generated data.

## Derived labels

DeepSense does not label blockage events. The adapter derives them exactly as
for the generated data:

1. take the per-sample maximum over beams;
2. compute a **causal** rolling median (default 1 s) as the baseline;
3. attenuation = baseline − max-beam SNR;
4. onsets where attenuation crosses 10 dB for at least 60 ms.

This is stated in every output row (`label_source: derived`). Derived labels on
real data are weaker evidence than measured labels, and the benchmark says so.

## Evaluation protocol

* Resample the trace from the DeepSense frame period (typically 30–100 ms) to
  the 5 ms training grid with linear interpolation.
* Build 64-sample windows, run the frozen model at 100 ms lead.
* Report event recall at two thresholds:
  * **frozen** — the threshold calibrated on generated validation data. This is
    the honest zero-shot number.
  * **scenario-quantile** — the 99th percentile of the scenario's own scores.
    This isolates ranking quality from threshold shift.
* No fine-tuning, no retraining, no per-scenario calibration of weights.

## Running it

```bash
# 1. download one scenario from the DeepSense 6G website (link in their repo)
# 2. run
blockwatch deepsense-eval --root /data/deepsense/scenario31 \
    --checkpoint runs/benchmark/models/tcn-seed0.pt --lead 100
```

Offline, without the dataset:

```bash
blockwatch deepsense-eval --fixture --checkpoint runs/benchmark/models/tcn-seed0.pt
```

`--fixture` writes a schema-faithful **synthetic** file tree and runs the
adapter end to end. The output is marked `synthetic fixture` and must never be
reported as a DeepSense result.

## Current status

| item | status |
| --- | --- |
| Adapter, parser, resampling, derived labels | implemented, tested |
| Fixture end-to-end run | in `BENCHMARK.md` §6 |
| Real-data transfer number | **pending dataset download** |

The success criterion is >60% event recall at 100 ms lead with the frozen
threshold. Until a real scenario is run, this row is marked `open` in the
benchmark rather than estimated.
