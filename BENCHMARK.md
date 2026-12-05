# BlockWatch benchmark

> **Generated data.** Every number in sections 1-6 comes from the BlockWatch analytic 28 GHz generator. Section 7 covers DeepSense 6G (real data) and is never pooled with the generated results.

- Generated (UTC): 2026-12-05T14:59:23+00:00
- Git revision: `933ac51`
- Dataset: `blockwatch_v1` — 420 episodes, 215 events, 16 beams, config hash `90880c4795d28683`
- Split: {'train': 294, 'val': 63, 'test': 63}
- Median event duration: 188 ms; median peak attenuation: 15.5 dB

## Protocol

Windows of 64 samples (320 ms) of per-beam SNR are labelled positive when a blockage onset falls in `(t, t+L]`.  Splits are by episode.  The operating threshold is selected on validation at a window false-positive rate of 1% and frozen for test.  **Event TPR** counts an event as detected if any alarm falls in `[onset-L, onset)`; **window FPR** is the fraction of negative windows above the threshold.  The ambiguous band `[6, 10)` dB of LOS attenuation is excluded from the negative class (near-miss crossings are not clean negatives).  **Chance TPR** is `1 - (1 - FPR)^(L/dt)`, the event TPR a memoryless alarm at the same window FPR would reach; event TPR must be read against it because longer windows give chance more opportunities to fire.

## 1. Lead-time curves (RF-only and fused)

| Model | Lead (ms) | Event TPR | Chance TPR | Window TPR | Window FPR | AUC | FA / min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF-TCN | 50 | 0.941 ± 0.000 | 0.095 | 0.899 ± 0.006 | 0.0100 | 0.970 | 28.1 |
| RF-TCN | 100 | 0.941 ± 0.000 | 0.181 | 0.705 ± 0.008 | 0.0099 | 0.949 | 28.4 |
| RF-TCN | 150 | 0.941 ± 0.000 | 0.258 | 0.560 ± 0.002 | 0.0099 | 0.871 | 28.5 |
| RF-TCN | 200 | 0.971 ± 0.000 | 0.328 | 0.456 ± 0.004 | 0.0099 | 0.813 | 28.3 |
| RF-TCN | 300 | 0.971 ± 0.000 | 0.451 | 0.318 ± 0.003 | 0.0100 | 0.754 | 27.9 |
| RF-TCN | 400 | 0.971 ± 0.000 | 0.549 | 0.237 ± 0.004 | 0.0099 | 0.711 | 27.1 |
| RF-TCN | 500 | 0.971 ± 0.000 | 0.628 | 0.189 ± 0.002 | 0.0099 | 0.686 | 26.3 |
| RF-GRU | 50 | 0.941 ± 0.000 | 0.095 | 0.908 ± 0.000 | 0.0100 | 0.972 | 28.1 |
| RF-GRU | 100 | 0.941 ± 0.000 | 0.181 | 0.734 ± 0.014 | 0.0099 | 0.956 | 28.4 |
| RF-GRU | 150 | 0.941 ± 0.000 | 0.258 | 0.569 ± 0.009 | 0.0099 | 0.882 | 28.3 |
| RF-GRU | 200 | 0.961 ± 0.014 | 0.328 | 0.469 ± 0.003 | 0.0099 | 0.822 | 28.3 |
| RF-GRU | 300 | 0.961 ± 0.014 | 0.451 | 0.334 ± 0.004 | 0.0100 | 0.763 | 27.9 |
| RF-GRU | 400 | 0.971 ± 0.000 | 0.549 | 0.248 ± 0.004 | 0.0099 | 0.721 | 27.1 |
| RF-GRU | 500 | 0.971 ± 0.000 | 0.628 | 0.197 ± 0.002 | 0.0099 | 0.692 | 26.3 |
| FusionNet (RGB+RF) | 50 | 0.931 ± 0.014 | 0.095 | 0.899 ± 0.006 | 0.0100 | 0.966 | 28.1 |
| FusionNet (RGB+RF) | 100 | 0.941 ± 0.000 | 0.181 | 0.711 ± 0.008 | 0.0099 | 0.947 | 28.4 |
| FusionNet (RGB+RF) | 150 | 0.941 ± 0.000 | 0.258 | 0.560 ± 0.002 | 0.0099 | 0.868 | 28.5 |
| FusionNet (RGB+RF) | 200 | 0.971 ± 0.000 | 0.328 | 0.455 ± 0.005 | 0.0099 | 0.816 | 28.3 |
| FusionNet (RGB+RF) | 300 | 0.971 ± 0.000 | 0.451 | 0.319 ± 0.003 | 0.0100 | 0.753 | 27.9 |
| FusionNet (RGB+RF) | 400 | 0.971 ± 0.000 | 0.549 | 0.235 ± 0.002 | 0.0099 | 0.712 | 27.1 |
| FusionNet (RGB+RF) | 500 | 0.971 ± 0.000 | 0.628 | 0.189 ± 0.002 | 0.0099 | 0.688 | 26.3 |

![Lead-time curves](assets/lead_time_curve.png)

## 2. Baselines at 100 ms lead

| Detector | Event TPR | Window TPR | Window FPR | AUC | FA / min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence (no alarm) | 0.000 | 0.000 | 0.0000 | 0.500 | 0.0 |
| Reactive drop | 0.618 | 0.429 | 0.0102 | 0.880 | 15.1 |
| Trend extrapolation | 0.206 | 0.091 | 0.0100 | 0.809 | 14.7 |
| RF-TCN (this work) | 0.941 | 0.705 | 0.0100 | 0.949 | — |
| RF-GRU (this work) | 0.941 | 0.734 | 0.0100 | 0.956 | — |

![ROC at 100 ms](assets/roc_100ms.png)

## 3. Confusion matrix at 100 ms lead (RF-TCN, seed 0, frozen threshold)

| | Predicted alarm | Predicted quiet |
| --- | ---: | ---: |
| **Blockage within 100 ms** | 103 (TP) | 55 (FN) |
| **No blockage** | 53 (FP) | 7295 (TN) |

Expected calibration error (10 bins): 0.028

## 4. Link-level policy

Reactive follows TS 38.321: BFD confirmation, 80 ms detection timer, 20 ms candidate-beam sweep, 20 ms RACH.  Proactive switches to the best measured alternative beam; proactive+DC activates a secondary leg when no alternative beam clears the quality floor.  `RLF` counts events whose interruption exceeds the 50 ms URLLC outage budget; `BFR failure` counts events with no usable alternative beam.

| Policy | Median interruption | p95 | RLF rate | BFR failure | False switches / min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reactive BFR (TS 38.321) | 130.0 ms | 145.0 ms | 100.0% | 0.0% | 0.00 |
| Proactive beam switch | 2.0 ms | 2.0 ms | 2.9% | 0.0% | 7.88 |
| Proactive + dual connectivity | 1.0 ms | 1.0 ms | 2.9% | 0.0% | 7.88 |

![Interruption CDF](assets/interruption_cdf.png)

| Outage budget | Reactive RLF | Proactive RLF | Proactive+DC RLF |
| ---: | ---: | ---: | ---: |
| 25 ms | 100.0% | 2.9% | 2.9% |
| 50 ms | 100.0% | 2.9% | 2.9% |
| 100 ms | 82.4% | 0.0% | 0.0% |
| 200 ms | 0.0% | 0.0% | 0.0% |

## 5. Ablations at 100 ms lead

| Variant | Event TPR | Window TPR | AUC |
| --- | ---: | ---: | ---: |
| FusionNet (RGB+RF) | 0.941 | 0.709 | 0.951 |
| RF-TCN (RF only) | 0.941 | 0.696 | 0.952 |
| FusionNet (camera only) | 0.000 | 0.000 | 0.532 |

![Example trace](assets/example_trace.png)

## 6. DeepSense 6G transfer (real data)

Status: **adapter validated on synthetic fixture; real-data run pending**

> The rows below are from a *schema-faithful synthetic fixture*, not from DeepSense 6G. They validate the adapter end-to-end and are reported separately from any real-data claim.

| Scenario | Beams | Samples | Events | Recall (frozen thr.) | Recall (scenario quantile) | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| scenario90 | 64 | 7394 | 1 | 0.000 | 0.000 | — ms |
| scenario91 | 64 | 5467 | 1 | 1.000 | 0.000 | 111 ms |

Recall here measures adapter plumbing on the fixture only. The fixture is random noise plus one injected dip, so it says nothing about DeepSense 6G accuracy; that row stays `open` until the real scenarios are evaluated.

Real DeepSense 6G scenarios are not bundled with this repository. To reproduce the real-data transfer number, download a scenario and run:

```bash
blockwatch deepsense-eval --root /path/to/scenarioXX --checkpoint runs/benchmark/models/tcn-seed0.pt
```

The adapter resamples the 60 GHz, 64-beam trace to the 5 ms training grid, uses the same causal features, and derives blockage onsets from a causal rolling-median attenuation threshold (DeepSense provides no blockage labels).

## 7. Success criteria

| Criterion | Target | Measured | Status |
| --- | --- | --- | --- |
| Event TPR at 100 ms, FPR 1% (RF-only, generated) | ≥ 80% | 94.1% | met |
| RLF reduction vs reactive | ≥ 50% | 97.1% | met |
| Median interruption (proactive) | < 10 ms | 2.0 ms | met |
| DeepSense 6G event recall (real, no fine-tuning) | > 60% | pending dataset download | open |
| External adoption | ≥ 1 issue/PR or third-party run | tracked in release issue | open |

## 8. Reproduction

```bash
bash scripts/reproduce.sh
```

All randomness is seeded; the dataset manifest records the configuration hash and per-file SHA-256. See `docs/limitations.md` for the scene and camera assumptions behind these numbers.

