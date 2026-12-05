# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Planned (v0.2.0)
- Sub-6 GHz fallback coordination in the policy layer.
- Crowdsourced blockage maps (federated event aggregation).
- Sionna RT channel backend for the generator.
- Real DeepSense 6G transfer numbers in `BENCHMARK.md`.

## [0.1.0] - 2026-12-05

### Added
- Analytic 28 GHz paired-data generator: street-canyon geometry, Fresnel
  aperture diffraction, Rician multipath, 16-beam codebook, rendered camera
  frames, auto-labelled blockage onsets.
- Dataset schema with manifest, configuration hash, per-file SHA-256 and an
  auto-generated dataset card.
- Feature pipeline: per-beam SNR dynamics, slopes, rolling statistics, lead and
  time encodings; causal windows for streaming.
- Predictors: `RF-TCN`, `RF-GRU`, `FusionNet (RGB+RF)`, all lead-time
  conditioned with a time-to-onset regression head.
- Baselines: persistence, reactive drop, trend extrapolation.
- Metrics: ROC AUC, AP, threshold at fixed FPR, confusion matrix, ECE.
- Link-level policy layer: TS 38.321-style reactive BFR vs proactive beam
  switch and dual connectivity, with interruption and RLF statistics.
- DeepSense 6G adapter with derived labels, resampling and zero-shot evaluation;
  schema-faithful synthetic fixture for offline testing.
- CARLA, Sionna RT and NYUSIM adapters (optional, import-guarded).
- `BlockagePredictor` public API with batching and a streaming wrapper.
- CLI: `generate`, `train`, `evaluate`, `benchmark`, `reel`,
  `deepsense-eval`, `verify-labels`, `doctor`.
- Independent geometric label audit.
- Test suite (physics invariants, geometry, labelling, generator determinism,
  models, metrics, policy, adapters, API, CLI).
- CI (lint, tests on 3.9-3.12, CPU smoke test, wheel build).
- Documentation: architecture, dataset format, models, policy, DeepSense,
  reproducibility, limitations, FAQ, CARLA guide.
