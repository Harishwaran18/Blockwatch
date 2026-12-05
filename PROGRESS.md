# PROGRESS — BlockWatch build log

Autonomous build log. Newest entries at the bottom. Each entry records a
decision, the reason, and the evidence that it worked.

## Phase 1 — Papers and plan

- Read MacCartney/Rappaport 28 GHz human-blockage measurements, DeepSense 6G
  (Alkhateeb et al.), 3GPP TR 37.817 (beam prediction data collection) and
  TS 38.321 (BFD/BFRQ). Wrote `PLAN.md` with the hypothesis, the metric
  definitions and the risk list.
- **Decision:** define "lead time" as the interval between the alarm and the
  10 dB LOS-attenuation onset, and report *event* TPR at a fixed *window* FPR.
  Window-level TPR at 1% FPR is dominated by boundary samples and is not the
  operational quantity.
- **Decision:** do not depend on CARLA/Sionna for the default path. Both need a
  GPU/server; a generator that cannot run in CI cannot be a usable open
  generator. They stay as adapters.

## Phase 2 — Repository

- `src/blockwatch` layout: `config` (dataclasses, hashable), `physics`,
  `geometry`, `mobility`, `simulate`, `labeling`, `renderer`, `data/`,
  `models/`, `policy/`, `adapters/`, `predictor`, `train`, `evaluate`,
  `benchmark`, `render`, `audit`, `metrics`, `cli`.
- pyproject with hatchling, ruff, pytest markers (`slow`, `carla`, `sionna`,
  `network`).

## Phase 3 — Generator v0

- **Decision:** analytic three-path channel (LOS, ground, one wall) with a
  two-dimensional Fresnel aperture integral instead of a single knife-edge
  scalar. Reason: a single knife-edge over-predicts deep fades for a body
  narrower than the Fresnel zone; the 2-D integral over the remaining aperture
  gives the correct 6 dB plateau when only part of the zone is blocked.
- Verified the limiting cases in `tests/test_physics.py`: empty aperture → 0 dB,
  half-plane → ~6 dB, fully blocked → deep.
- **Decision:** episode seed = `scenario_seed + episode_index`, with independent
  `Generator` streams per subsystem. Generation is bit-reproducible
  (`test_generation_is_deterministic`).

## Phase 4 — Label pipeline

- Onsets by threshold crossing with linear interpolation, 60 ms minimum
  duration, 100 ms merge gap.
- **Problem found:** the first audit compared geometric contact with the 10 dB
  onset at 5 ms tolerance and reported a 32% match.
  **Diagnosis:** the two criteria are physically different. Geometric contact
  happens when the body edge enters the ray; 10 dB requires the body to cover
  most of the first Fresnel zone, which takes another 70–150 ms at walking
  speed.
  **Decision:** the audit now checks (a) causality — the body intersects the
  direct ray during every labelled event — and (b) the *distribution* of the
  geometric lead time. Result: 100% causal, median geometric lead ~100 ms. This
  is reported in `BENCHMARK.md` §5 rather than hidden.

## Phase 5 — RF-only model

- Feature stack per beam: SNR, Δ, Δ², level vs window baseline, 8-sample slope,
  rolling std, 8-sample drop; plus lead and time encodings. The baseline is the
  first 8 samples of the window, not a global statistic, so features are causal
  and streamable.
- **Decision:** one lead-conditioned model instead of one model per horizon.
  Cheaper, and the lead-time curve is then a single-model sweep.
- TCN converges by epoch 5–7; val AP ≈ 0.72–0.75, window TPR@1% FPR ≈ 0.70–0.74,
  event TPR@100 ms ≈ 0.9.

## Phase 6 — Fused model

- FusionNet: RF-TCN trunk + 4-frame 48×48 CNN branch, concatenated before the
  head. Val AP ≈ 0.70–0.72, i.e. **no material gain over RF-only**. That is the
  honest result for a rendered-box camera; it is reported as such instead of
  being tuned until it wins. It also validates the decision to keep the
  DeepSense transfer evaluation RF-only.

## Phase 7 — DeepSense 6G

- Adapter handles three manifest layouts, resamples to 5 ms, derives onsets from
  a causal rolling median, and evaluates with the frozen threshold plus a
  scenario-quantile threshold.
- **Decision:** no real-data number is fabricated. The adapter is validated on a
  schema-faithful synthetic fixture (`--fixture`) and the real-transfer row is
  marked `open` in the benchmark.

## Phase 8 — Policy layer

- Reactive: 6 dB relative drop, 2-sample confirmation, 80 ms BFD timer, 20 ms
  sweep, 20 ms RACH.
- Proactive: switch on alarm, 2 ms switch, DC fallback when no alternative beam
  clears the floor; an alarm inside the switch+guard margin is a miss.
- **Bug found and fixed:** `alarm_lead_ms` was always NaN because the alarm
  window used `max_lead_ms` instead of the prediction lead; now the window is
  `(onset - lead, onset)` and the lead is recorded per event.
- False switches are counted and charged when they land on a bad beam.

## Phase 9 — Release

- 420-episode dataset (seed 2024), 215 events, 16 beams, episode-level splits.
- Benchmark: 3 seeds × 3 architectures, 5 lead times, 3 policies, baselines,
  label audit, DeepSense fixture.
- Bundled checkpoint for `BlockagePredictor.from_pretrained()`.
- Reel: top-6 events with camera frame, SNR trace, probability and countdown.
- CI: ruff, tests on 3.9–3.12, CPU smoke test (`scripts/ci_smoke.py`), wheel
  build.

## Known gaps carried into v0.2.0

- Real DeepSense transfer number (needs the dataset download).
- Ray-traced channel backend (Sionna RT) and a photorealistic CARLA camera.
- Camera extrinsics/occlusion modelling.
- Sub-6 GHz fallback coordination and crowdsourced blockage maps.

## Post-review methodology fixes (v0.1.0 final)

Four issues found while auditing the first benchmark run. All were fixed before
the numbers were frozen; the fixes change conclusions, so they are recorded here.

1. **Event TPR was inflated by long windows.** An event counts as detected if any
   alarm lands in `[onset-L, onset)`, so at 1% window FPR a memoryless alarm
   already reaches 18% of events at 100 ms and 63% at 500 ms. Added a
   `chance_event_tpr` column (`1-(1-FPR)^(L/dt)`) to every row and a figure that
   plots it. Consequence: the 300–500 ms rows are now read as saturation, not as
   forecast skill.
2. **Event metrics used the 100 ms frozen threshold at every lead**, while the
   window FPR column used the per-lead 1% operating point. That made FA/min jump
   from 28/min to 1245/min at 500 ms for no physical reason. Event metrics now
   use the per-lead 1% threshold, so the whole row is one operating point.
3. **False alarms were counted inside the blockage itself**, and the baseline
   table divided by unscored time (stride 8 vs stride 1), inflating baseline
   FA/min 8×. Both fixed; FA/min is now ~28/min for models and ~15/min for
   baselines, which is the expected 1% of 3000 windows/min at a 20 ms cadence.
4. **`data/` in `.gitignore` silently excluded `src/blockwatch/data/` from the
   wheel.** The built wheel imported fine but crashed on `import blockwatch`.
   Patterns are now anchored to the repo root (`/data/`), and the wheel is
   verified by importing from an extracted wheel, not from the source tree.

Also fixed: the lead-time figure plotted string keys as categories (flat line at
x=0..6), the DeepSense adapter defaulted to a per-scenario quantile threshold
instead of the frozen one, and the bundled checkpoint is now built into the wheel
(verified: `blockwatch/checkpoints/rf_tcn.pt` ships and
`BlockagePredictor.from_pretrained()` runs from the extracted wheel).

## Final numbers (generated benchmark, seed 2024, 420 episodes / 215 events)

| Metric | Value |
| --- | --- |
| Event TPR @100 ms, 1% window FPR (RF-TCN, 3 seeds) | 0.941 ± 0.000 (chance 0.181) |
| Window TPR / FPR @100 ms | 0.705 / 0.0099 |
| AUC @100 ms | 0.949 (TCN), 0.956 (GRU) |
| Reactive-drop baseline event TPR @100 ms | 0.618 |
| Median interruption, reactive BFR | 130 ms |
| Median interruption, proactive | 2 ms |
| RLF rate, reactive / proactive (50 ms budget) | 100% / 2.9% |
| False switches per minute, proactive | 7.9 |
| Label audit (50 events) | 100% causal, median geometric lead 68 ms |

FusionNet (RGB+RF) does not beat RF-only (0.941 vs 0.941 event TPR); the camera
branch alone reaches AUC 0.532. Reported as a negative result rather than tuned
away — the rendered box world gives the camera nothing the RF trace does not
already contain.

DeepSense 6G: adapter validated on a synthetic fixture only. The real-transfer
row stays `open`; no number is invented for it.
