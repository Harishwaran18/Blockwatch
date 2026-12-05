"""Feature construction and windowed PyTorch datasets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..labeling import time_to_onset, valid_mask

FEATURE_CLIP = 8.0


def features_from_snr(snr: np.ndarray) -> np.ndarray:
    """Turn a ``(T, K)`` dB history into ``(T, K, 4)`` model features.

    Channels are (absolute level, deviation from a causal early-window
    baseline, first difference, second difference).  Subtracting the baseline
    makes the representation robust to absolute calibration offsets, which is
    what allows zero-shot transfer to DeepSense 6G.
    """
    snr = np.asarray(snr, dtype=np.float32)
    base = snr[: min(8, snr.shape[0])].mean(axis=0, keepdims=True)
    d1 = np.diff(snr, axis=0, prepend=snr[:1])
    d2 = np.diff(d1, axis=0, prepend=d1[:1])
    feats = np.stack(
        [
            (snr - 20.0) / 10.0,
            (snr - base) / 5.0,
            d1 / 1.5,
            d2 / 0.5,
        ],
        axis=-1,
    )
    return np.clip(feats, -FEATURE_CLIP, FEATURE_CLIP).astype(np.float32)


@dataclass
class WindowIndex:
    """A flat list of ``(episode, end_sample, lead_ms)`` supervision windows."""

    episodes: np.ndarray
    ends: np.ndarray
    leads: np.ndarray

    def __len__(self) -> int:
        return int(self.episodes.size)

    def subset(self, idx) -> WindowIndex:
        return WindowIndex(self.episodes[idx], self.ends[idx], self.leads[idx])


def build_window_index(
    dataset,
    split: str,
    history: int,
    stride: int,
    leads_ms,
    seed: int = 0,
    valid_only: bool = True,
    max_windows: int | None = None,
    refractory_ms: float = 120.0,
    guard_db: float | None = None,
) -> WindowIndex:
    """Enumerate supervised windows for one split.

    ``leads_ms`` may be a sequence (every window is expanded for each lead, used
    for evaluation) or ``"random"`` (one lead per window, used for training).

    A window is kept when it is outside any blockage and its refractory tail,
    and either it is positive for its lead or its LOS attenuation is below
    ``guard_db``.  The second condition drops the ambiguous near-miss band,
    which would otherwise dominate the low-false-alarm operating point.
    """
    rng = np.random.default_rng(seed)
    dt = dataset.sample_period_ms
    lead_grid = np.asarray(
        dataset.manifest["config"]["labels"]["lead_times_ms"] if leads_ms == "random" else leads_ms,
        dtype=np.float32,
    )
    eps: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    leads: list[np.ndarray] = []
    for ep in dataset.split_indices(split):
        n = dataset.episodes[ep]["n_samples"]
        events = dataset.events(ep)
        atten = dataset.episode_atten(ep)
        mask = (
            valid_mask(atten, events, dt, refractory_ms)
            if valid_only
            else np.ones(n, bool)
        )
        t_idx = np.arange(history - 1, n, stride)
        t_idx = t_idx[mask[t_idx]]
        if t_idx.size == 0:
            continue
        tto = time_to_onset(events, n, dt)[t_idx]
        has_future = np.isfinite(tto)
        clean = atten[t_idx] < (guard_db if guard_db is not None else np.inf)
        if leads_ms == "random":
            lead = rng.choice(lead_grid, size=t_idx.size).astype(np.float32)
            y = has_future & (tto <= lead)
            keep = y | clean
            if np.any(keep):
                eps.append(np.full(int(keep.sum()), ep, dtype=np.int32))
                ends.append(t_idx[keep].astype(np.int32))
                leads.append(lead[keep])
        else:
            y = has_future[:, None] & (tto[:, None] <= lead_grid[None, :])
            keep = y | clean[:, None]
            ee, tt, ll = [], [], []
            for j, lead in enumerate(lead_grid):
                sel = keep[:, j]
                ee.append(np.full(int(sel.sum()), ep, dtype=np.int32))
                tt.append(t_idx[sel].astype(np.int32))
                ll.append(np.full(int(sel.sum()), lead, dtype=np.float32))
            if any(a.size for a in ee):
                eps.append(np.concatenate(ee))
                ends.append(np.concatenate(tt))
                leads.append(np.concatenate(ll))
    if not eps:
        return WindowIndex(
            np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
        )
    index = WindowIndex(np.concatenate(eps), np.concatenate(ends), np.concatenate(leads))
    if max_windows is not None and len(index) > max_windows:
        keep = rng.choice(len(index), size=max_windows, replace=False)
        keep.sort()
        index = index.subset(keep)
    return index


def window_labels(dataset, index: WindowIndex, refractory_ms: float = 120.0):
    """Compute ``(y, tto)`` for every window in ``index``."""
    y = np.zeros(len(index), dtype=np.float32)
    tto = np.full(len(index), np.nan, dtype=np.float32)
    dt = dataset.sample_period_ms
    cache: dict[int, np.ndarray] = {}
    for j in range(len(index)):
        ep = int(index.episodes[j])
        if ep not in cache:
            cache[ep] = time_to_onset(dataset.events(ep), dataset.episodes[ep]["n_samples"], dt)
        t = int(index.ends[j])
        tto[j] = cache[ep][t]
        y[j] = 1.0 if np.isfinite(tto[j]) and tto[j] <= float(index.leads[j]) else 0.0
    return y, tto


def frame_indices_for_window(
    dataset, ep: int, end_sample: int, n_frames: int, stride_ms: float
) -> np.ndarray:
    """Frame indices ending at a window's last sample."""
    rec = dataset.episodes[ep]
    if rec.get("n_frames", 0) == 0:
        return np.zeros(n_frames, dtype=np.int64)
    frame_period = float(dataset.manifest["config"]["render"]["frame_period_ms"])
    dt = dataset.sample_period_ms
    end_ms = end_sample * dt
    times = end_ms - (n_frames - 1 - np.arange(n_frames)) * stride_ms
    idx = np.clip(np.round(times / frame_period).astype(np.int64), 0, rec["n_frames"] - 1)
    return idx


def gather_windows(dataset, index: WindowIndex, history: int) -> np.ndarray:
    """Materialise raw dB windows ``(N, history, K)`` with one gather per episode."""
    k = dataset.n_beams
    out = np.empty((len(index), history, k), dtype=np.float32)
    if len(index) == 0:
        return out
    eps = index.episodes
    ends = index.ends
    order = np.argsort(eps, kind="stable")
    offsets = np.arange(history)[None, :] - history + 1
    start = 0
    while start < order.size:
        ep = int(eps[order[start]])
        stop = start
        while stop < order.size and int(eps[order[stop]]) == ep:
            stop += 1
        rows = order[start:stop]
        rec = dataset.episodes[ep]
        idx = rec["snr_offset"] + ends[rows][:, None] + offsets
        out[rows] = np.asarray(dataset.snr[idx], dtype=np.float32)
        start = stop
    return out


def gather_frames(dataset, index: WindowIndex, n_frames: int, stride_ms: float) -> np.ndarray:
    """Frame indices for every window, shape ``(N, n_frames)``."""
    out = np.zeros((len(index), n_frames), dtype=np.int32)
    for i in range(len(index)):
        out[i] = frame_indices_for_window(
            dataset, int(index.episodes[i]), int(index.ends[i]), n_frames, stride_ms
        )
    return out


class WindowTensorDataset:
    """Map-style dataset over pre-gathered windows (fast on CPU)."""

    def __init__(
        self,
        windows: np.ndarray,
        y: np.ndarray,
        tto: np.ndarray,
        leads: np.ndarray,
        episodes: np.ndarray,
        ends: np.ndarray,
        dataset=None,
        frame_idx: np.ndarray | None = None,
    ) -> None:
        self.windows = windows
        self.y = y
        self.tto = tto
        self.leads = leads
        self.episodes = episodes
        self.ends = ends
        self.dataset = dataset
        self.frame_idx = frame_idx

    def __len__(self) -> int:
        return int(self.windows.shape[0])

    def __getitem__(self, i: int) -> dict:
        item = {
            "x": self.windows[i],
            "y": np.float32(self.y[i]),
            "tto": np.float32(self.tto[i]),
            "lead": np.float32(self.leads[i]),
            "episode": np.int32(self.episodes[i]),
            "end_sample": np.int32(self.ends[i]),
        }
        if self.frame_idx is not None and self.dataset is not None:
            imgs = self.dataset.images
            rec = self.dataset.episodes[int(self.episodes[i])]
            if imgs is None:
                item["images"] = np.zeros((self.frame_idx.shape[1], 3, 48, 48), dtype=np.float32)
            else:
                frames = np.asarray(imgs[rec["img_offset"] + self.frame_idx[i]], dtype=np.float32) / 255.0
                item["images"] = np.transpose(frames, (0, 3, 1, 2))
        return item


def make_loader(
    dataset,
    index: WindowIndex,
    history: int,
    use_images: bool = False,
    batch_size: int = 128,
    shuffle: bool = False,
    num_workers: int = 0,
):
    import torch
    from torch.utils.data import DataLoader

    y, tto = window_labels(dataset, index)
    windows = gather_windows(dataset, index, history)
    frame_idx = None
    if use_images:
        frame_idx = gather_frames(
            dataset,
            index,
            int(dataset.manifest["config"]["render"]["fusion_frames"]),
            float(dataset.manifest["config"]["render"]["fusion_frame_stride_ms"]),
        )
    ds = WindowTensorDataset(
        windows, y, tto, index.leads, index.episodes, index.ends, dataset, frame_idx
    )

    def collate(batch):
        return {key: torch.from_numpy(np.stack([b[key] for b in batch])) for key in batch[0]}

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate,
        drop_last=False,
    )
