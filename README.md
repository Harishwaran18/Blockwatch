# BlockWatch

**Proactive 28 GHz mmWave blockage prediction and beam-failure avoidance.**

A pedestrian crossing a millimetre-wave line-of-sight path removes 20–40 dB for
100–500 ms. 3GPP beam-failure recovery (TS 38.321 BFD/BFRQ) is reactive: it
waits for the link to die, then spends ~100 ms on detection, sweep and random
access. For URLLC that is already too late.

BlockWatch is an open, offline toolkit that predicts the blockage **before**
impact from beam-SNR history (and optionally camera frames), then uses that
prediction to switch beams or bring up a secondary link before the outage
starts.

- **Paired-data generator** — a physically grounded 28 GHz simulator
  (street-canyon geometry, Fresnel diffraction, Rician multipath, 16-beam
  codebook, rendered camera frames) that auto-labels blockage onsets and exports
  a self-describing dataset.
- **Predictors** — lead-time-conditioned temporal CNN and GRU on beam-SNR
  history, plus an RGB+RF early-fusion model.
- **Policy layer** — a link-level simulator comparing reactive BFR with
  proactive beam switching and dual connectivity, in interruption ms and RLF
  rate.
- **DeepSense 6G adapter** — zero-shot evaluation on real multi-modal data, kept
  strictly separate from generated results.

```
pip install blockwatch-mmwave
```

```python
from blockwatch import BlockagePredictor

predictor = BlockagePredictor.from_pretrained()
pred = predictor.predict(beam_snr_db, lead_ms=100)   # (T, K) in dB
if pred.alarm:
    switch_beam(pred.serving_beam, pred.time_to_blockage_ms)
```

---

## Results

All numbers below are on the **generated** benchmark (`BENCHMARK.md`), 420
episodes, 215 events, 16 beams, splits by episode, threshold frozen at a 1%
window false-alarm rate.

### Lead-time curves (event TPR at window FPR = 1%)

| Lead | RF-TCN | RF-GRU | FusionNet (RGB+RF) | Chance |
| ---: | ---: | ---: | ---: | ---: |
| 50 ms | 0.941 | 0.941 | 0.931 | 0.095 |
| 100 ms | **0.941** | **0.941** | 0.941 | 0.181 |
| 200 ms | 0.971 | 0.961 | 0.971 | 0.328 |
| 300 ms | 0.971 | 0.961 | 0.971 | 0.451 |
| 500 ms | 0.971 | 0.971 | 0.971 | 0.628 |

"Chance" is the event TPR a memoryless alarm reaches at the same window FPR —
event TPR must be read against it, because a long window gives chance more
opportunities to fire. Window-level TPR falls from 0.90 at 50 ms to 0.19 at
500 ms; the event metric saturates because one alarm anywhere in the window is
enough.

### Link-level policy (test split, 68 events, 50 ms URLLC outage budget)

| Policy | Median interruption | p95 | RLF rate | False switches / min |
| --- | ---: | ---: | ---: | ---: |
| Reactive BFR (TS 38.321) | 130.0 ms | 145.0 ms | 100.0% | 0.00 |
| Proactive beam switch | **2.0 ms** | 2.0 ms | **2.9%** | 7.9 |
| Proactive + dual connectivity | **1.0 ms** | 1.0 ms | **2.9%** | 7.9 |

Reactive recovery cannot meet a 50 ms URLLC budget — the 80 ms detection timer
alone exceeds it. Prediction removes the detection delay and leaves only the
2 ms switch; the residual 2.9% RLF is the two events the 100 ms detector misses.

See `BENCHMARK.md` for the full tables, confusion matrices, outage-budget sweep,
ablations and the label audit, and `RELEASE_REPORT.md` for the narrative
release report.

![Lead-time curves](docs/assets/lead_time_curve.png)

### Qualitative reel

![Top-k events](docs/assets/topk_montage.png)

`docs/assets/blockwatch_demo.gif` shows the top-6 events with the camera frame,
the live beam-SNR trace, the predicted probability and a countdown to the true
onset. Each still above is the frame at `onset - 100 ms`: three of the six have
armed the proactive switch, the other three are the misses counted in the RLF
number.

---

## Quickstart

```bash
git clone https://github.com/Harishwaran18/Blockwatch
cd Blockwatch
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### 1. Generate a dataset

```python
from blockwatch import generate_dataset

ds = generate_dataset(root="data/demo", n_episodes=50, seed=7)
print(ds.summary())
# {'n_episodes': 50, 'n_events': 24, 'positive_fraction': 0.46, ...}
```

```bash
blockwatch generate --root data/blockwatch_v1 --episodes 420 --seed 2024
```

### 2. Predict

```python
from blockwatch import BlockagePredictor

predictor = BlockagePredictor.from_pretrained()   # bundled RF-TCN checkpoint
prediction = predictor.predict(ds.episode_snr(0)[-64:], lead_ms=100)
print(prediction.to_dict())
# {'probability': 0.87, 'alarm': True, 'lead_ms': 100.0,
#  'time_to_blockage_ms': 74.0, 'serving_beam': 6, ...}
```

Streaming, one measurement at a time, with hysteresis and a refractory period:

```python
stream = predictor.stream(lead_ms=100)
for row in live_beam_snr:            # (K,) per 5 ms
    pred = stream.update(row)
    if pred and pred.alarm:
        trigger_proactive_switch(pred)
```

### 3. Compare policies

```bash
blockwatch benchmark --dataset data/blockwatch_v1 --out runs/benchmark
```

This trains every architecture with three seeds, evaluates all lead times,
simulates reactive/proactive/DC policies, writes `BENCHMARK.md`, and renders the
figures in `docs/assets/`.

---

## Repository layout

```
src/blockwatch/
├── config.py          # dataclass configuration (physics, scenario, labels, train, policy)
├── physics.py         # FSPL, Fresnel, knife-edge/aperture integrals, Rician
├── geometry.py        # paths, image method, ray/box clearance in Fresnel coords
├── mobility.py        # pedestrian/vehicle trajectories
├── simulate.py        # episode assembly -> SNR, attenuation, clearance, frames
├── labeling.py        # onset detection, lead labels, geometric audit
├── renderer.py        # pinhole camera frames
├── predictor.py       # BlockagePredictor, Prediction, StreamingPredictor
├── train.py           # training loop
├── evaluate.py        # metrics, checkpoints, per-episode probabilities
├── benchmark.py       # full benchmark -> BENCHMARK.md + figures
├── render.py          # qualitative reel with countdown overlay
├── audit.py           # independent geometric label audit
├── metrics.py         # AUC, AP, fixed-FPR operating point, ECE
├── cli.py             # blockwatch command
├── data/              # dataset format, features, windowing
├── models/            # TCN, GRU, fusion, classical baselines
├── policy/            # link-level simulator
└── adapters/          # DeepSense 6G, CARLA, Sionna RT, NYUSIM
```

## The physics in one paragraph

Each episode places a base station 1.7–2.1 m high and a car 10–55 m away in a
street canyon. Three paths are traced: LOS, ground reflection, one wall
reflection. At every 5 ms the blocker's rectangular cross-section is projected
into the LOS Fresnel coordinates and the field is reduced by the aperture
integral over the unobstructed area (the ITU-R P.526 knife-edge formulation in
two dimensions). Reflected paths get the same obstruction test on their own
cross-section. A per-path Rician term and a thermal noise floor complete the
link, and a 16-beam codebook is synthesised on top. A blockage event starts when
LOS attenuation crosses 10 dB with sample interpolation, lasts at least 60 ms,
and is merged across gaps shorter than 100 ms.

## Honest limitations

The generator is analytic, not ray-traced; the camera is a rendered box world;
labels are model-derived; the scene set is narrow; the policy simulator is
optimistic about switching latency. Read
[`docs/limitations.md`](docs/limitations.md) before quoting any number, and note
that **generated and real (DeepSense 6G) results are never pooled**.

## Documentation

| page | contents |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | system design and data flow |
| [docs/dataset.md](docs/dataset.md) | dataset schema and provenance |
| [docs/model.md](docs/model.md) | architectures, training, checkpoints |
| [docs/policy.md](docs/policy.md) | link simulator and assumptions |
| [docs/deepsense.md](docs/deepsense.md) | real-data adapter and protocol |
| [docs/reproducibility.md](docs/reproducibility.md) | one-command reproduction |
| [docs/limitations.md](docs/limitations.md) | what these numbers are not |
| [docs/faq.md](docs/faq.md) | common questions |
| [docs/carla.md](docs/carla.md) | CARLA and Sionna RT backends |
| [BENCHMARK.md](BENCHMARK.md) | all tables and figures |
| [PLAN.md](PLAN.md) | research plan and paper trail |
| [RELEASE_REPORT.md](RELEASE_REPORT.md) | v0.1.0 release report |

## Development

```bash
make test     # pytest
make lint     # ruff
make smoke    # CPU end-to-end smoke test
make data     # regenerate the benchmark dataset
make benchmark
```

CI runs lint, the test suite on Python 3.10–3.13, the smoke test and a wheel
build. CARLA and Sionna are optional extras and are not installed in CI.

## Citation

```bibtex
@software{blockwatch2026,
  title  = {BlockWatch: proactive 28 GHz mmWave blockage prediction and
            beam-failure avoidance},
  author = {BlockWatch contributors},
  year   = {2026},
  url    = {https://github.com/Harishwaran18/Blockwatch},
  license = {Apache-2.0}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## References

- G. R. MacCartney, T. S. Rappaport, S. Sun, S. Deng, "Indoor office wideband
  millimeter-wave propagation measurements and channel models at 28 and 73 GHz
  for ultra-dense 5G wireless networks," *IEEE Access*, 2015.
- 3GPP TR 37.817, "Study on enhancement for data collection for NR and EN-DC."
- 3GPP TS 38.321, "Medium Access Control (MAC) protocol specification."
- A. Alkhateeb et al., "DeepSense 6G: A large-scale real-world multi-modal
  sensing and communication dataset," arXiv:2211.09769, 2022.
- ITU-R P.526, "Propagation by diffraction."
