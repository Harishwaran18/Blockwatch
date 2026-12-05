# Dataset format

`generate_dataset` writes a self-describing directory. Everything needed to
reproduce the data — the configuration, the seeds, the code version and the
file hashes — is in `manifest.json`.

```
<root>/
├── manifest.json          # schema, config, seeds, splits, hashes, provenance
├── DATASET_CARD.md        # human-readable card, auto-generated
├── snr.npy                # (n_samples, n_beams) float32, dB
├── atten.npy              # (n_samples,) float32, LOS attenuation in dB
├── episodes.json          # per-episode offsets, events, camera metadata
├── images.npy             # (n_frames, H, W, 3) uint8, RGB camera frames
└── images_ep<idx>.npz      # optional per-episode export (export_npz)
```

## manifest.json

| field | meaning |
| --- | --- |
| `format_version` | dataset schema version |
| `provenance.kind` | `generated` — never `real` |
| `config` | full `DatasetConfig` used to generate the data |
| `config_hash` | SHA-256 of the canonical config JSON |
| `seed` | scenario seed |
| `n_episodes`, `n_samples`, `n_frames`, `n_beams` | sizes |
| `duration_ms`, `sample_period_ms`, `image_size`, `carrier_ghz` | acquisition parameters |
| `labels` | label rule (`onset_db`, `min_duration_ms`, `min_gap_ms`, `history_samples`) |
| `splits` | episode indices for train/val/test |
| `files` | per-file SHA-256 (omitted with `hash_files=False`) |
| `generator` | writer name and version |
| `created_utc` | creation timestamp |

## episodes.json

```json
[
  {
    "episode_id": 9,
    "seed": 2024006081,
    "kind": "vehicle",
    "distance_m": 30.62,
    "bs_height_m": 2.09,
    "ue_height_m": 1.5,
    "wall_y": 6.81,
    "mp_floor_db": 30.23,
    "n_beams": 16,
    "n_paths": 3,
    "path_kinds": ["los", "ground"],
    "sample_period_ms": 5.0,
    "snr_median_db": 20.0,
    "atten_peak_db": 22.26,
    "events": [
      {"onset_ms": 1318.55, "end_ms": 1428.39, "duration_ms": 109.84,
       "peak_db": 22.26, "onset_index": 264, "end_index": 285}
    ],
    "split": "test",
    "snr_offset": 5400,
    "img_offset": 819,
    "n_samples": 600,
    "n_frames": 91
  }
]
```

`snr_offset` and `img_offset` are row offsets into `snr.npy` and `images.npy`.
Event indices are absolute sample indices within the episode, and `onset_ms` /
`end_ms` are relative to the episode start. Frames are 30 fps, so frame `i`
corresponds to `i * 33.3 ms`.

## Splits

Episodes are shuffled with the scenario seed and split 70/15/15 by episode, so
no window from the same scene appears in both train and test. The split is
stored in the manifest and `split_indices()` reads it; there is no runtime
reshuffling.

## Loading

```python
from blockwatch import GeneratedDataset

ds = GeneratedDataset.load("data/blockwatch_v1")
ds.summary()             # counts, durations, provenance
ds.episode_snr(3)        # (T, K)
ds.episode_atten(3)      # (T,)
ds.episode_images(3)     # (F, H, W, 3) or None
ds.events(3)             # [BlockageEvent, ...]
ds.split_indices("test") # episode ids
ds.export_npz(3, "ep3.npz")
```

## Exporting a single episode

```python
ds.export_npz(0, "ep0.npz")
# keys: snr_db, atten_db, images, events (structured), meta
```

## What the dataset is *not*

* It is not measured data. Every number is produced by the analytic model in
  `src/blockwatch/physics.py`.
* The camera frames are rendered boxes, not photorealistic imagery. Models
  trained on them will not transfer to real cameras without fine-tuning; this
  is stated in `docs/limitations.md` and in `BENCHMARK.md`.
* Generated and real (DeepSense 6G) data are never pooled. The adapter reports
  real-data results in their own section.
