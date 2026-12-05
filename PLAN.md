# BlockWatch — Technical Plan (Phase 1)

Status: **living document**. Decisions are appended in `PROGRESS.md` with timestamps.
Owner: BlockWatch maintainers. License: Apache-2.0.

---

## 1. Problem statement

A pedestrian or vehicle crossing a 28 GHz line-of-sight (LOS) link attenuates the
LOS component by **20–40 dB** for **100–500 ms** [1][2]. 3GPP beam-failure recovery
(BFD → BFRQ in TS 38.321) is *reactive*: the UE only declares a beam failure after
the link is already unusable, then runs a recovery timer plus candidate-beam sweep
and random access [3][4]. For URLLC (99.999 % reliability, ~1 ms budget) the
recovery window is a hard outage.

If the crossing can be detected **≥100 ms before** the deep fade, the gNB can
pre-emptively switch to an alternative beam (a reflected path, or a neighbouring
TRP) and the outage collapses from ~100 ms to a few ms. The open questions are:

1. **Is there a causal RF signature before the fade?** Yes in principle: the
   blocker enters the first Fresnel zone before it reaches the LOS ray, producing a
   smooth 2–8 dB roll-off (knife-edge diffraction), i.e. a *pre-onset ramp*.
2. **Can a learned model exploit it at low false-alarm rate**, and how does the
   achievable lead time trade against TPR?
3. **Does adding a camera help**, and does a model trained on synthetic data
   transfer to real measurements (DeepSense 6G)?

BlockWatch answers these with an offline, reproducible pipeline: a physics-based
paired-data generator, RF-only and camera-fused predictors, a link-level policy
simulator, and an evaluation harness that keeps generated and real data strictly
separate.

---

## 2. Literature and standards review

### 2.1 Human blockage at mmWave

| Source | Finding used in BlockWatch |
| --- | --- |
| MacCartney, Rappaport & Rangan, *Rapid fading due to human blockage in pedestrian crowds at 5G mmWave frequencies*, GLOBECOM 2017 [1] | Human bodies produce rapid 20–40 dB LOS fades with durations of tens to hundreds of ms; the LOS MPC fades while secondary reflected MPCs remain largely unaffected. Motivates (a) attenuation floor of 20–40 dB, not −∞, and (b) an alternative-beam escape route. |
| MacCartney, *Millimeter-Wave Base Station Diversity and Human Blockage…*, NYU WIRELESS TR 2018-002 [2] | Reports 30–40 dB LOS attenuation with omnidirectional antennas, >20 dB fading of the LOS MPC, and 12–25 dB events in an open square. Uses the **DKED** (double knife-edge diffraction) model to fit blockage. |
| ITU-R P.526 [5] / METIS DKED model | Knife-edge diffraction is the standard way to convert blocker geometry into dB attenuation; it predicts the gradual onset (Fresnel-zone penetration) that BlockWatch relies on. |
| 3GPP TR 38.901 [6] | UMi path loss and Rician K-factor ranges at 28 GHz for baseline SNR. |

**Design consequence.** The channel model is *not* a step attenuator. It is a
Fresnel–Kirchhoff diffraction integral over the unblocked aperture, blended with a
residual multipath floor. This is what creates a physically legitimate pre-onset
signature; the predictor is not reading a label leak.

### 2.2 Standards: what is reactive today

| Spec | Relevance |
| --- | --- |
| TS 38.321 §5.17 [3] | MAC BFD/BFR: `beamFailureDetectionTimer`, `beamFailureInstanceMaxCount`, `BFRQ`; recovery after failure is declared. This is the **reactive baseline** in our link simulator. |
| TS 38.213 §6 [4] | Beam-failure detection RS and hypothetical PDCCH BLER criterion (threshold-based). |
| TS 38.331 | RLF declaration and RRC re-establishment — the failure mode we count as RLF. |
| TR 37.817 [7] | Rel-17 study on **data collection** for AI/ML in NG-RAN (framework, not beam prediction). |
| TR 38.843 [8] | Rel-18 AI/ML for the NR air interface; **beam management** is one of the three use cases (beam prediction in time/spatial domain). This is the correct citation for "AI beam prediction" — see correction below. |
| TR 38.802 / TS 38.214 | Beam management procedures and SSB measurement timing (our 5 ms sampling grid is consistent with SSB-based measurement). |

> **Citation correction (logged in PROGRESS.md).** The brief cites "TR 37.817 beam
> prediction". TR 37.817 is *Study on enhancement for data collection for NR and
> EN-DC* (RAN3) and does **not** define beam prediction. The beam-prediction use
> case is in **TR 38.843** (RAN1, Rel-18 AI/ML for NR air interface). BlockWatch
> cites both, with the correct scopes.

### 2.3 Datasets and simulators

| Source | Use |
| --- | --- |
| DeepSense 6G, Alkhateeb et al., arXiv:2211.09769 [9] | Real multi-modal mmWave data (camera, radar, LiDAR, GPS, 64-beam power vectors at 60 GHz). Used **only** for transfer evaluation, in its own section. |
| CARLA [10] | Pedestrian/vehicle choreography for the generator's *scenario* layer. Import-guarded, never required for tests. |
| Sionna RT [11] | Optional ray-traced multipath; import-guarded. |
| NYUSIM [12] | Optional statistical channel; import-guarded. |

### 2.4 Gap and contribution

No open, pip-installable package provides (i) a paired sensor+RF blockage dataset
generator with auto-labelled onset times, (ii) trained lead-time-aware predictors
with TPR@FPR curves, and (iii) a link-level policy evaluation for proactive beam
switching. BlockWatch contributes all three, plus a DeepSense 6G adapter.

---

## 3. Architecture

```
                 ┌───────────────────────────────────────────────────────────┐
                 │                     blockwatch (pip)                     │
                 └───────────────────────────────────────────────────────────┘
   ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────────────┐
   │  SCENARIO LAYER  │   │  CHANNEL LAYER   │   │      LABEL LAYER         │
   │ mobility.py      │──▶│ geometry.py      │──▶│ labeling.py              │
   │ carla_adapter.py │   │ channel.py (28GHz│   │  onset / lead-time masks │
   │ (optional CARLA) │   │  Fresnel + DKED) │   │  audit (independent geom)│
   └──────────────────┘   │ sionna_adapter.py│   └───────────┬──────────────┘
                          │ nyusim_adapter.py│               │
                          └──────────────────┘               ▼
   ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────────────┐
   │  SENSOR LAYER    │   │    DATASET       │   │        MODELS            │
   │ render.py (CPU   │──▶│ dataset.py (npz) │──▶│ rf_cnn / rf_gru          │
   │  rasterizer)     │   │ features.py      │   │ fusion (RGB+RF)          │
   └──────────────────┘   └──────────────────┘   │ baselines (persistence)  │
                                                 └───────────┬──────────────┘
                                                             │ p(blockage)
   ┌─────────────────────────────────────────────────────────▼──────────────┐
   │  POLICY LAYER  policy/link_sim.py                                       │
   │   reactive BFR (TS 38.321) │ proactive switch │ dual connectivity        │
   │   → interruption ms, RLF rate                                           │
   └─────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Physics: 28 GHz blockage channel

- Geometry: gNB at `h_bs`, UE at `h_ue`, horizontal separation `d ∈ [20, 120] m`.
- Paths: 1 LOS + `N_mp` specular reflections (ground + building façades) with
  Fresnel reflection coefficients and per-path azimuth/elevation.
- Blocker: rectangular absorbing screen (width 0.4–0.6 m, height 1.6–2.0 m for
  pedestrians; 1.8 × 4.5 m for vehicles), moving on a linear or CARLA-provided
  trajectory.
- LOS power multiplier: `|D(t)|²`, where `D(t)` is the Fresnel–Kirchhoff
  diffraction coefficient averaged over the unblocked aperture in the transverse
  plane. Implemented with the complex Fresnel integrals `C(v), S(v)` (scipy
  `fresnel`), vectorised over time.
- Residual floor: diffuse multipath power `P_mp` at −20…−35 dB relative to LOS.
  With `|D|²→0`, attenuation saturates at `10log10(1 + P_LOS/P_mp) ∈ [20, 35] dB`,
  matching [1][2]. The floor is what makes deep blockage 20–40 dB rather than
  infinite, and it is randomised per episode.
- Beams: 3GPP-style DFT codebook, `N_beam ∈ {8, 16, 32}` azimuth × 1 elevation,
  element pattern + array factor (sinc-shaped, HPBW ≈ 102°/N_beam).
  Per-beam SNR = `P_tx + G_k(θ_p) + G_ue − PL_p + …` summed over paths in linear
  power, then log.
- Impairments: lognormal shadowing (σ 2–4 dB), Rician small-scale fading with
  time correlation, AWGN with configurable noise figure, 1 dB measurement
  quantisation, occasional beam-measurement dropouts.
- Sampling: `sample_period_ms = 5` (configurable to 1 ms). Episodes 2–4 s.

**Why this is defensible.** Each term maps to a measurement or a standard:
20–40 dB depth and residual multipath [1][2], knife-edge diffraction [5], UMi
path loss and K-factor [6], DFT codebook [13]. Sionna RT can replace the analytic
multipath when installed; CARLA can replace the analytic trajectory.

### 3.2 Labels

A **blockage event** = maximal interval where LOS attenuation ≥ `onset_db`
(default 10 dB) lasting ≥ `min_duration_ms` (default 50 ms). Onset = first sample
of that interval, with sub-sample refinement by linear interpolation of the
attenuation curve to `onset_db`.

Supervision is *lead-time aware*: for a window ending at `t`, label
`y(t, L) = 1` iff an onset exists in `(t, t+L]`. Training samples windows with
`L` drawn uniformly from the lead-time grid, so one model serves all leads; the
evaluation sweeps `L ∈ {50,100,150,200,300,400,500} ms`.

**Audit.** `blockwatch verify-labels` recomputes onsets with a *geometrically
independent* criterion (first transverse intersection of the blocker rectangle
with the 60 %-radius first Fresnel ellipse) and reports agreement within ±1
sample on 50 randomly chosen events, with per-event plots for human review.

### 3.3 Models

| Model | Input | Notes |
| --- | --- | --- |
| Persistence | — | always "no blockage"; TPR 0 by construction, the floor baseline. |
| Reactive BFR | current SNR | threshold detector; zero lead; used in the link simulator. |
| `RF-TCN` | `K × T` beam-SNR history (+ Δ, Δ²) | dilated causal conv net, ~60 k params. |
| `RF-GRU` | same | 1-layer GRU, ~40 k params. |
| `FusionNet` | `K × T` + RGB frames `T_c × 32 × 32` | early fusion: RF encoder ⊕ CNN embedding → MLP head. |

Training: binary cross-entropy with positive weighting, AdamW, cosine schedule,
early stopping on validation PR-AUC, fixed seeds, 3 seeds per model for
mean ± std. Calibration reported via ECE and reliability curves; the operating
threshold is chosen on **validation** at FPR = 1e-2 and frozen for test.

### 3.4 Link-level policy layer

Event-driven simulator over the generated SNR traces:

- **Reactive (TS 38.321):** BFD counter (2 instances), `beamFailureDetectionTimer`
  80 ms, then candidate-beam sweep 20 ms + RACH 20 ms. Interruption = detection +
  timer + recovery, capped by the blockage duration.
- **Proactive:** if `p(t) ≥ τ` and predicted time-to-onset `≥ guard`, switch to the
  best alternative beam at `t_switch = t_onset − guard`. Interruption = beam-switch
  overhead (2 ms) or DC activation (1 ms).
- **Proactive + DC:** if no alternative beam exceeds a quality floor, activate the
  secondary leg (sub-6/LTE or second TRP) for the predicted window.
- **RLF:** declared when the outage exceeds `rlf_threshold_ms` (default 200 ms) or
  the serving link is not restored before the next event. Metrics: interruption
  distribution (median, p95), RLF rate, false-switch rate (cost of FPR).

### 3.5 Data contract

```
dataset/
  manifest.json           # generator version, git sha, config, seeds, sha256 per shard
  episodes/
    ep_00000.npz          # snr_db (T,K) float32, atten_db (T,), t_ms (T,),
                          # geom (T,3), images (T_c,32,32,3) uint8, meta json
  labels.parquet?         # no: labels.jsonl (portable, no pyarrow)
  DATASET_CARD.md
```

`manifest.json` carries `provenance.kind = "generated"`; the DeepSense adapter
writes `provenance.kind = "real"`. Loaders refuse to mix them unless
`allow_mixed=True`, and the benchmark prints them in separate sections.

---

## 4. Evaluation protocol

- Split by **episode**, never by window: 70 / 15 / 15 train/val/test, disjoint
  seeds. Test set is touched once, at the end, by `scripts/reproduce.sh`.
- Primary metric: **TPR at FPR ≤ 1e-2** per lead time, with bootstrap 95 % CI
  (1000 resamples over episodes).
- Secondary: PR-AUC, ROC-AUC, ECE, confusion matrix at the frozen threshold,
  time-to-onset MAE (regression head ablation), false-alarm rate per minute.
- Link level: interruption median/p95, RLF rate, false-switch rate, compared to
  reactive BFR with paired bootstrap over episodes.
- Generated vs real: separate sections; no pooled numbers anywhere.

## 5. Success criteria → how they are checked

| Criterion | Check |
| --- | --- |
| ≥80 % TPR @ ≤1 % FPR, ≥100 ms lead (RF-only, generated) | `benchmark.py` table 1 |
| ≥50 % RLF reduction vs reactive | `benchmark.py` table 4 |
| Median interruption < 10 ms (from ~100 ms) | table 4 |
| >60 % of DeepSense blockage events flagged, no fine-tuning | `blockwatch deepsense-eval` (separate section) |
| Generator adopted externally | release checklist; issue template "Generator usage" |

## 6. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Synthetic pre-onset ramp is unrealistically clean → inflated TPR | Impairments, multipath floor, random K-factor, quantisation, dropouts; sensitivity sweep over SNR; explicit limitation in BENCHMARK.md. |
| CARLA/Sionna unavailable offline/CI | Hard separation: analytic engine is the default and is unit-tested; adapters are import-guarded and tested with fakes. |
| DeepSense is 60 GHz, not 28 GHz | Frequency-normalised features (Δ-SNR, ratios), documented domain gap, no fine-tuning claim. |
| Label leakage from images (blocker drawn only when near LOS) | Renderer draws all scene actors at all times; ablations with camera-only and RF-only. |
| Overfitting the test set during development | Frozen test split; threshold chosen on validation; single final run logged in PROGRESS.md. |

## 7. Roadmap

- **v0.1.0** (this release): analytic generator, RF-only + fusion models, policy
  layer, DeepSense adapter, benchmark.
- **v0.2.0**: sub-6 fallback coordination (DC with LTE leg, handover interplay),
  crowdsourced blockage maps (per-cell prior), Sionna RT material calibration,
  CARLA Town-scale scenes, ONNX/TFLite export, real DeepSense transfer numbers.

## 8. References

1. G. R. MacCartney, T. S. Rappaport, S. Rangan, "Rapid fading due to human
   blockage in pedestrian crowds at 5G millimeter-wave frequencies," IEEE
   GLOBECOM 2017.
2. G. R. MacCartney, "Millimeter-wave base station diversity and human blockage
   in dense urban environments for coordinated multipoint (CoMP)," Ph.D. thesis /
   NYU WIRELESS TR 2018-002, 2018.
3. 3GPP TS 38.321, "NR; Medium Access Control (MAC) protocol specification,"
   §5.17 (beam failure detection and recovery).
4. 3GPP TS 38.213, "NR; Physical layer procedures for control," §6.
5. ITU-R P.526, "Propagation by diffraction."
6. 3GPP TR 38.901, "Study on channel model for frequencies from 0.5 to 100 GHz."
7. 3GPP TR 37.817, "Study on enhancement for data collection for NR and EN-DC,"
   V17.0.0, 2022.
8. 3GPP TR 38.843, "Study on Artificial Intelligence (AI)/Machine Learning (ML)
   for NR air interface," V18.0.0, 2023.
9. A. Alkhateeb et al., "DeepSense 6G: A large-scale real-world multi-modal
   sensing and communication dataset," arXiv:2211.09769, 2022.
10. A. Dosovitskiy et al., "CARLA: An open urban driving simulator," CoRL 2017.
11. M. Hoydis et al., "Sionna RT: Differentiable ray tracing for radio
    propagation modeling," 2022.
12. S. Sun, G. R. MacCartney, T. S. Rappaport, "A novel millimeter-wave channel
    simulator and applications to 5G wireless system design" (NYUSIM), 2017.
13. 3GPP TR 38.802, "Study on New Radio access technology physical layer aspects."
