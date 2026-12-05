# Architecture

BlockWatch is four layers that can be used independently.

```
                     ┌──────────────────────────────┐
  scenario config ──▶│  generator (analytic 28 GHz) │──▶ paired dataset
                     │  geometry → Fresnel → SNR    │    (sensor frames,
                     └──────────────────────────────┘     per-beam SNR,
                                                          onset timestamps)
                                     │
                                     ▼
                     ┌──────────────────────────────┐
  DeepSense 6G ─────▶│  windows + features          │
  (adapter)          │  Δ, slope, rolling stats     │
                     └──────────────────────────────┘
                                     │
                                     ▼
                     ┌──────────────────────────────┐
                     │  predictors                  │
                     │  RF-TCN / RF-GRU / FusionNet │──▶ p(blockage), t̂_to
                     └──────────────────────────────┘
                                     │
                                     ▼
                     ┌──────────────────────────────┐
                     │  link-level policy           │──▶ interruption ms,
                     │  reactive BFR vs proactive   │    RLF rate
                     └──────────────────────────────┘
```

## 1. Generator

Each episode draws a street-canyon geometry (BS height 1.7–2.1 m, UE 10–55 m
away, walls 6–12 m to each side) and a choreography (crossing pedestrian,
crossing vehicle, parallel pedestrian, or no blocker). The channel is built
from three paths:

| path | model |
| --- | --- |
| LOS | free-space path loss at 28 GHz |
| ground reflection | two-ray with the Fresnel reflection coefficient |
| wall reflection | image method against the nearer wall, 10 dB loss |

At every 5 ms sample the blocker's rectangular cross-section is projected into
the LOS Fresnel coordinates `(u, w)` and the field is reduced by the aperture
integral over the remaining unobstructed area (ITU-R P.526 knife-edge
formulation in two dimensions). The reflected paths use the same obstruction
test on their own cross-section. A per-path Rician fading term and a thermal
noise floor complete the link.

Beam SNR is synthesised for a 16-beam codebook: per-beam antenna gain plus a
per-beam Rician fade. The strongest beam's SNR is recorded together with the
LOS attenuation (the label source).

**Labels.** An event starts when the LOS attenuation crosses `onset_db` (10 dB)
with linear interpolation between samples and lasts until it falls back below.
Events shorter than 60 ms are dropped; events separated by less than 100 ms are
merged. `lead_labels` marks a window positive when an onset falls in
`(t, t+L]` for lead `L`.

**Why not CARLA by default.** CARLA needs a GPU-class renderer and a server; a
generator that cannot run on a laptop or in CI is not a usable open dataset
generator. The analytic renderer produces the camera channel with a pinhole
projection of the same scene, so the paired data is self-consistent and
reproducible from a seed. `blockwatch.adapters.carla_adapter` provides the hook
for photorealistic runs when a CARLA server is available.

## 2. Features

The model never sees raw dB values only. For each of the `K` beams the feature
stack is

```
snr            current SNR (dB, scaled by 0.1)
Δsnr           first difference
Δ²snr          second difference
level          snr − mean of the first 8 samples of the window
slope          least-squares slope over the last 8 samples
std8           rolling standard deviation over 8 samples
drop8          mean(first 8) − mean(last 8)
```

plus two broadcast channels: the lead time (normalised) and time (normalised).
The baseline is the mean of the first 8 samples rather than a global statistic,
so the features are causal and can be computed in a streaming loop.

## 3. Predictors

| model | trunk | parameters |
| --- | --- | --- |
| `tcn` | 4 depthwise-separable temporal blocks + attention pool over beams | ~35 k |
| `gru` | bidirectional GRU + attention pool over beams | ~40 k |
| `fusion` | RF-TCN + small CNN over 4 RGB frames, concatenated before the head | ~70 k |

All models output a logit (blockage within the lead) and a regression head for
time-to-onset. The same weights accept any number of beams, so a 1-beam
DeepSense trace or a 64-beam codebook both work.

## 4. Policy

The link simulator replays measured beam-SNR traces and the predictor's
per-sample alarm probability. Reactive recovery follows TS 38.321 (BFD
confirmation, detection timer, candidate sweep, random access). Proactive modes
switch to the best measured alternative beam, or activate a dual-connectivity
leg when no alternative clears the quality floor. See `docs/policy.md`.
