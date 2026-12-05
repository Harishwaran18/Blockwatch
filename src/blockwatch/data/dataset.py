"""On-disk dataset format, writer and reader.

Layout (one directory per dataset version)::

    manifest.json        provenance, config hash, file hashes, label stats
    episodes.jsonl       one record per episode (offsets, split, metadata)
    snr.f32.npy          memmap (N_total, K) float32, dB
    atten.f32.npy        memmap (N_total,) float32, LOS attenuation dB
    images.u8.npy        memmap (F_total, H, W, 3) uint8 (optional)
    DATASET_CARD.md      human-readable card

Flat memmaps keep random window access cheap and avoid per-file overhead, and
the format needs only NumPy.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..config import DatasetConfig, config_hash, to_dict
from ..labeling import BlockageEvent
from ..simulate import Episode, simulate_episode

__all__ = ["GENERATOR_VERSION", "GeneratedDataset", "generate_dataset"]

GENERATOR_VERSION = "0.1.0"


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _split_labels(n: int, splits: tuple, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = int(round(splits[0] * n))
    n_val = int(round(splits[1] * n))
    labels = ["train"] * n
    for j, idx in enumerate(order):
        if j >= n_train + n_val:
            labels[int(idx)] = "test"
        elif j >= n_train:
            labels[int(idx)] = "val"
    return labels


@dataclass
class GeneratedDataset:
    """Read-only view over a generated dataset directory."""

    root: Path
    manifest: dict
    episodes: list[dict]

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self._snr = None
        self._atten = None
        self._images = None

    @classmethod
    def load(cls, root: str | Path) -> GeneratedDataset:
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        episodes = [
            json.loads(line)
            for line in (root / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(root=root, manifest=manifest, episodes=episodes)

    # -- memmaps ---------------------------------------------------------
    @property
    def snr(self) -> np.ndarray:
        if self._snr is None:
            self._snr = np.load(self.root / "snr.f32.npy", mmap_mode="r")
        return self._snr

    @property
    def atten(self) -> np.ndarray:
        if self._atten is None:
            self._atten = np.load(self.root / "atten.f32.npy", mmap_mode="r")
        return self._atten

    @property
    def images(self) -> np.ndarray | None:
        if self._images is None and (self.root / "images.u8.npy").exists():
            self._images = np.load(self.root / "images.u8.npy", mmap_mode="r")
        return self._images

    # -- accessors -------------------------------------------------------
    def __len__(self) -> int:
        return len(self.episodes)

    @property
    def n_beams(self) -> int:
        return int(self.manifest["n_beams"])

    @property
    def sample_period_ms(self) -> float:
        return float(self.manifest["sample_period_ms"])

    @property
    def history_samples(self) -> int:
        return int(self.manifest["config"]["labels"]["history_samples"])

    def split_indices(self, split: str) -> list[int]:
        if split == "all":
            return list(range(len(self.episodes)))
        return [i for i, e in enumerate(self.episodes) if e["split"] == split]

    def episode_snr(self, i: int) -> np.ndarray:
        e = self.episodes[i]
        return np.array(self.snr[e["snr_offset"] : e["snr_offset"] + e["n_samples"]])

    def episode_atten(self, i: int) -> np.ndarray:
        e = self.episodes[i]
        return np.array(self.atten[e["snr_offset"] : e["snr_offset"] + e["n_samples"]])

    def episode_images(self, i: int) -> np.ndarray | None:
        imgs = self.images
        if imgs is None:
            return None
        e = self.episodes[i]
        return np.array(imgs[e["img_offset"] : e["img_offset"] + e["n_frames"]])

    def events(self, i: int) -> list[BlockageEvent]:
        return [
            BlockageEvent(
                onset_ms=d["onset_ms"],
                end_ms=d["end_ms"],
                peak_db=d["peak_db"],
                onset_index=d["onset_index"],
                end_index=d["end_index"],
            )
            for d in self.episodes[i]["events"]
        ]

    def export_npz(self, i: int, path: str | Path) -> Path:
        path = Path(path)
        np.savez_compressed(
            path,
            snr_db=self.episode_snr(i),
            atten_db=self.episode_atten(i),
            images=self.episode_images(i) if self.images is not None else np.zeros((0,), np.uint8),
            meta=json.dumps(self.episodes[i]),
        )
        return path

    def summary(self) -> dict:
        n_pos = sum(1 for e in self.episodes if e["events"])
        n_events = sum(len(e["events"]) for e in self.episodes)
        durs = [ev["duration_ms"] for e in self.episodes for ev in e["events"]]
        peaks = [ev["peak_db"] for e in self.episodes for ev in e["events"]]
        return {
            "name": self.manifest["name"],
            "n_episodes": len(self.episodes),
            "n_events": n_events,
            "positive_episodes": n_pos,
            "positive_fraction": n_pos / max(len(self.episodes), 1),
            "splits": self.manifest["splits"],
            "n_beams": self.n_beams,
            "duration_ms": self.manifest["duration_ms"],
            "median_duration_ms": float(np.median(durs)) if durs else 0.0,
            "median_peak_db": float(np.median(peaks)) if peaks else 0.0,
            "provenance": self.manifest["provenance"]["kind"],
        }

    def __repr__(self) -> str:
        return f"GeneratedDataset(root={str(self.root)!r}, n_episodes={len(self)})"


def generate_dataset(
    config: DatasetConfig | None = None,
    root: str | Path | None = None,
    n_episodes: int | None = None,
    seed: int | None = None,
    overwrite: bool = False,
    hash_files: bool = True,
    progress: bool = True,
) -> GeneratedDataset:
    """Generate a paired sensor + RF blockage dataset.

    Parameters
    ----------
    config:
        Full generator configuration.  Defaults are tuned for a street-level
        28 GHz small cell with pedestrian crossings.
    root:
        Output directory (defaults to ``config.root``).
    n_episodes, seed:
        Convenience overrides for the scenario settings.
    overwrite:
        Regenerate even if the directory already contains a dataset.
    hash_files:
        Compute SHA-256 digests for the manifest (adds a few seconds).
    progress:
        Print a progress line every 10 % of episodes.
    """
    cfg = config or DatasetConfig()
    if n_episodes is not None or seed is not None:
        sc = cfg.scenario
        cfg = DatasetConfig(
            root=cfg.root,
            name=cfg.name,
            splits=cfg.splits,
            compress_images=cfg.compress_images,
            physics=cfg.physics,
            scenario=type(sc)(
                n_episodes=n_episodes if n_episodes is not None else sc.n_episodes,
                seed=seed if seed is not None else sc.seed,
                duration_ms=sc.duration_ms,
                crossing_prob=sc.crossing_prob,
                vehicle_prob=sc.vehicle_prob,
                parallel_prob=sc.parallel_prob,
                no_blocker_prob=sc.no_blocker_prob,
                n_beams=sc.n_beams,
                sector_deg=sc.sector_deg,
            ),
            labels=cfg.labels,
            render=cfg.render,
        )

    out = Path(root) if root is not None else Path(cfg.root)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists() and not overwrite:
        return GeneratedDataset.load(out)

    n = cfg.scenario.n_episodes
    ph = cfg.physics
    n_samples = int(round(cfg.scenario.duration_ms / ph.sample_period_ms))
    n_frames = (
        int(np.floor(cfg.scenario.duration_ms / cfg.render.frame_period_ms)) + 1
        if cfg.render.enabled
        else 0
    )
    splits = _split_labels(n, cfg.splits, cfg.scenario.seed)

    snr_mm = np.lib.format.open_memmap(
        out / "snr.f32.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n * n_samples, cfg.scenario.n_beams),
    )
    atten_mm = np.lib.format.open_memmap(
        out / "atten.f32.npy", mode="w+", dtype=np.float32, shape=(n * n_samples,)
    )
    images_mm = None
    if cfg.render.enabled:
        images_mm = np.lib.format.open_memmap(
            out / "images.u8.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(n * n_frames, cfg.render.height, cfg.render.width, 3),
        )

    records: list[dict] = []
    base_seed = cfg.scenario.seed * 1_000_003
    for i in range(n):
        ep: Episode = simulate_episode(cfg, seed=base_seed + i, episode_id=i)
        s0, s1 = i * n_samples, (i + 1) * n_samples
        snr_mm[s0:s1] = ep.snr_db
        atten_mm[s0:s1] = ep.atten_db
        if images_mm is not None and ep.images is not None:
            f0, f1 = i * n_frames, (i + 1) * n_frames
            images_mm[f0:f1] = ep.images[:n_frames]
        rec = dict(ep.meta)
        rec.update(
            {
                "split": splits[i],
                "snr_offset": s0,
                "img_offset": i * n_frames,
                "n_samples": n_samples,
                "n_frames": n_frames if cfg.render.enabled else 0,
            }
        )
        records.append(rec)
        if progress and (i + 1) % max(1, n // 10) == 0:
            print(f"  generated {i + 1}/{n} episodes", flush=True)

    snr_mm.flush()
    atten_mm.flush()
    del snr_mm, atten_mm
    if images_mm is not None:
        images_mm.flush()
        del images_mm

    with (out / "episodes.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    files = {}
    for name in ("snr.f32.npy", "atten.f32.npy", "images.u8.npy", "episodes.jsonl"):
        p = out / name
        if p.exists():
            files[name] = {
                "bytes": p.stat().st_size,
                "sha256": _sha256(p) if hash_files else None,
            }

    n_events = sum(len(r["events"]) for r in records)
    n_pos = sum(1 for r in records if r["events"])
    durs = [e["duration_ms"] for r in records for e in r["events"]]
    manifest = {
        "format_version": 1,
        "name": cfg.name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": {"name": "blockwatch", "version": GENERATOR_VERSION},
        "provenance": {
            "kind": "generated",
            "simulator": "blockwatch.simulate (analytic 28 GHz Fresnel aperture)",
            "note": "Synthetic data. Never pool with real measurements.",
        },
        "config": to_dict(cfg),
        "config_hash": config_hash(cfg),
        "n_episodes": n,
        "n_beams": cfg.scenario.n_beams,
        "sample_period_ms": ph.sample_period_ms,
        "duration_ms": cfg.scenario.duration_ms,
        "carrier_ghz": ph.carrier_ghz,
        "n_samples": n * n_samples,
        "n_frames": n * n_frames if cfg.render.enabled else 0,
        "image_size": [cfg.render.height, cfg.render.width] if cfg.render.enabled else None,
        "splits": {s: sum(1 for x in splits if x == s) for s in ("train", "val", "test")},
        "labels": {
            "n_events": n_events,
            "positive_episodes": n_pos,
            "onset_db": cfg.labels.onset_db,
            "median_duration_ms": float(np.median(durs)) if durs else 0.0,
        },
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "DATASET_CARD.md").write_text(_dataset_card(manifest), encoding="utf-8")
    return GeneratedDataset.load(out)


def _dataset_card(manifest: dict) -> str:
    cfg = manifest["config"]
    ph = cfg["physics"]
    sc = cfg["scenario"]
    lab = cfg["labels"]
    return (
        f"""# Dataset card — {manifest["name"]}

> **Provenance: `{manifest["provenance"]["kind"]}` (synthetic).** This dataset is
> produced by the BlockWatch analytic 28 GHz simulator. It is not a measurement
> dataset and must never be pooled with DeepSense 6G or any other real data.

## At a glance

| Field | Value |
| --- | --- |
| Generator | blockwatch {manifest["generator"]["version"]} |
| Created (UTC) | {manifest["created_utc"]} |
| Config hash | `{manifest["config_hash"]}` |
| Episodes | {manifest["n_episodes"]} ({manifest["splits"]}) |
| Beams | {manifest["n_beams"]} |
| Carrier | {manifest["carrier_ghz"]} GHz, {ph["bandwidth_mhz"]} MHz |
| Sampling | {manifest["sample_period_ms"]} ms per beam-SNR sample |
| Episode length | {manifest["duration_ms"]} ms |
| Camera | {manifest["image_size"]} RGB @ {cfg["render"]["frame_period_ms"]:.2f} ms |
| Events | {manifest["labels"]["n_events"]} onsets, {manifest["labels"]["positive_episodes"]} positive episodes |
| Median event duration | {manifest["labels"]["median_duration_ms"]:.0f} ms |

## Scene

* gNB height {ph["bs_height_m"]} m (street-level small cell), UE height {ph["ue_height_m"]} m.
* Link distance {ph["distance_m"]} m; one LOS path plus ground and facade reflections.
* Blockers: pedestrians ({sc["crossing_prob"]:.0%}), vehicles ({sc["vehicle_prob"]:.0%}),
  parallel walkers ({sc["parallel_prob"]:.0%}), none ({sc["no_blocker_prob"]:.0%}).
* Camera: roadside view of the crossing zone (see `docs/limitations.md`).

## Channel model

Separable 2-D Fresnel aperture model over a rectangular blocker
(`E = 1 - (j/2) I_x I_y`), with 20–{ph["mp_floor_db"][1]:.0f} dB residual
multipath floor, Rician fading (K = {ph["k_factor_db"]} dB), lognormal
shadowing (σ = {ph["shadowing_sigma_db"]} dB), {ph["quant_db"]} dB quantisation
and {ph["dropout_prob"]:.1%} stale-measurement dropouts.

## Labels

An event is a run with LOS attenuation ≥ {lab["onset_db"]} dB lasting
≥ {lab["min_duration_ms"]} ms; runs closer than {lab["min_gap_ms"]} ms are merged.
Onsets are refined by linear interpolation. Lead-time supervision uses
{list(lab["lead_times_ms"])} ms.

## Files

| File | Bytes | SHA-256 |
| --- | --- | --- |
"""
        + "\n".join(
            f"| `{name}` | {meta['bytes']} | `{meta['sha256']}` |"
            for name, meta in manifest["files"].items()
        )
        + """

## Intended use

Training and ablating blockage predictors, and reproducing `BENCHMARK.md`.
Not for claims about field performance. See `docs/limitations.md`.
"""
    )
