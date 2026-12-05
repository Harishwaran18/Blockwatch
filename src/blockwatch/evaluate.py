"""Inference and evaluation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data.features import WindowIndex, build_window_index, gather_windows, window_labels
from .labeling import valid_mask
from .metrics import average_precision, operating_point, roc_auc
from .models.net import build_model


def load_checkpoint(path: str | Path, device: str = "cpu"):
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    model = build_model(
        payload["arch"],
        hidden=payload.get("hidden", 40),
        dropout=payload.get("dropout", 0.1),
        in_frames=payload.get("in_frames", 4),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


@torch.no_grad()
def score_arrays(
    model,
    dataset,
    index: WindowIndex,
    windows: np.ndarray,
    batch_size: int = 512,
    device: str = "cpu",
    use_images: bool = False,
) -> np.ndarray:
    """Score pre-materialised windows ``(N, T, K)``."""
    model.eval()
    scores = np.empty(len(index), dtype=np.float32)
    frame_idx = None
    if use_images:
        from .data.features import gather_frames

        frame_idx = gather_frames(
            dataset,
            index,
            int(dataset.manifest["config"]["render"]["fusion_frames"]),
            float(dataset.manifest["config"]["render"]["fusion_frame_stride_ms"]),
        )
    for start in range(0, len(index), batch_size):
        stop = min(start + batch_size, len(index))
        x = torch.from_numpy(windows[start:stop]).to(device)
        lead = torch.from_numpy(index.leads[start:stop]).to(device)
        images = None
        if use_images and frame_idx is not None and dataset.images is not None:
            batch_frames = np.empty((stop - start, frame_idx.shape[1], 48, 48, 3), np.float32)
            for j, i in enumerate(range(start, stop)):
                rec = dataset.episodes[int(index.episodes[i])]
                frames = (
                    np.asarray(dataset.images[rec["img_offset"] + frame_idx[i]], dtype=np.float32)
                    / 255.0
                )
                batch_frames[j] = frames
            images = torch.from_numpy(np.transpose(batch_frames, (0, 1, 4, 2, 3))).to(device)
        logits, _ = model(x, lead, images)
        scores[start:stop] = torch.sigmoid(logits).cpu().numpy()
    return scores


@torch.no_grad()
def score_windows(
    model,
    dataset,
    index: WindowIndex,
    history: int,
    batch_size: int = 512,
    device: str = "cpu",
    use_images: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Scores and labels for a window index (batched, no grad)."""
    windows = gather_windows(dataset, index, history)
    y, _ = window_labels(dataset, index)
    scores = score_arrays(
        model, dataset, index, windows, batch_size=batch_size, device=device, use_images=use_images
    )
    return scores, y


def evaluate_split(
    model,
    dataset,
    split: str = "test",
    lead_ms: float = 100.0,
    history: int | None = None,
    stride: int = 8,
    max_windows: int | None = None,
    batch_size: int = 512,
    threshold: float | None = None,
    target_fpr: float = 1e-2,
) -> dict:
    history = history or int(dataset.manifest["config"]["labels"]["history_samples"])
    index = build_window_index(
        dataset,
        split,
        history=history,
        stride=stride,
        leads_ms=(lead_ms,),
        seed=0,
        max_windows=max_windows,
        guard_db=float(dataset.manifest["config"]["labels"].get("guard_db", 6.0)),
    )
    scores, y = score_windows(
        model,
        dataset,
        index,
        history,
        batch_size=batch_size,
        use_images=getattr(model, "camera", None) is not None,
    )
    op = operating_point(y, scores, target_fpr)
    thr = op["threshold"] if threshold is None else threshold
    from .metrics import confusion_matrix

    cm = confusion_matrix(y, scores, thr)
    return {
        "lead_ms": lead_ms,
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "auc": roc_auc(y, scores),
        "ap": average_precision(y, scores),
        "tpr": op["tpr"],
        "fpr": op["fpr"],
        "threshold": float(thr),
        "confusion": cm,
        "scores": scores,
        "labels": y,
        "episodes": index.episodes,
        "ends": index.ends,
    }


def episode_probabilities(
    model,
    dataset,
    episode: int,
    lead_ms: float = 100.0,
    history: int | None = None,
    batch_size: int = 512,
    valid_only: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample blockage probabilities for one episode.

    Returns ``(probs, t_ms)`` with ``nan`` at samples that are inside a blockage
    or its refractory tail (the predictor is only trained for pre-onset).
    """
    history = history or int(dataset.manifest["config"]["labels"]["history_samples"])
    n = dataset.episodes[episode]["n_samples"]
    dt = dataset.sample_period_ms
    t_idx = np.arange(history - 1, n)
    probs = np.full(n, np.nan, dtype=np.float32)
    if t_idx.size == 0:
        return probs, np.arange(n) * dt
    index = WindowIndex(
        np.full(t_idx.size, episode, np.int32),
        t_idx.astype(np.int32),
        np.full(t_idx.size, float(lead_ms), np.float32),
    )
    scores, _ = score_windows(
        model,
        dataset,
        index,
        history,
        batch_size=batch_size,
        use_images=getattr(model, "camera", None) is not None,
    )
    probs[t_idx] = scores
    if valid_only:
        mask = valid_mask(dataset.episode_atten(episode), dataset.events(episode), dt, 120.0)
        probs[~mask] = np.nan
    return probs, np.arange(n) * dt


def predict_episode_batch(
    model, dataset, episodes, lead_ms: float, history: int | None = None
) -> dict[int, np.ndarray]:
    return {ep: episode_probabilities(model, dataset, ep, lead_ms, history)[0] for ep in episodes}


def event_level_eval(
    model,
    dataset,
    split: str = "test",
    lead_ms: float = 100.0,
    threshold: float | None = None,
    history: int | None = None,
    stride: int = 2,
    target_fpr: float = 1e-2,
    batch_size: int = 512,
) -> dict:
    """Event-level recall at a window-level false-alarm rate.

    An event counts as detected if any alarm falls in ``[onset - lead, onset)``.
    The threshold is chosen so that the fraction of *negative* windows above it
    equals ``target_fpr``.  False alarms are also reported per minute.
    """
    history = history or int(dataset.manifest["config"]["labels"]["history_samples"])
    index = build_window_index(
        dataset,
        split,
        history=history,
        stride=stride,
        leads_ms=(lead_ms,),
        seed=0,
        guard_db=float(dataset.manifest["config"]["labels"].get("guard_db", 6.0)),
    )
    scores, y = score_windows(
        model,
        dataset,
        index,
        history,
        batch_size=batch_size,
        use_images=getattr(model, "camera", None) is not None,
    )
    op = operating_point(y, scores, target_fpr)
    thr = op["threshold"] if threshold is None else float(threshold)
    dt = dataset.sample_period_ms
    detected = 0
    total = 0
    lead_times = []
    false_alarms = 0
    neg_minutes = 0.0
    for ep in dataset.split_indices(split):
        n = dataset.episodes[ep]["n_samples"]
        arr = np.full(n, np.nan, dtype=np.float32)
        m = index.episodes == ep
        arr[index.ends[m]] = scores[m]
        arr = np.nan_to_num(arr, nan=-1.0)
        alarms = arr >= thr
        used = np.zeros(n, dtype=bool)
        for ev in dataset.events(ep):
            total += 1
            lo = max(0, int(np.floor((ev.onset_ms - lead_ms) / dt)))
            hi = max(0, int(np.ceil(ev.onset_ms / dt)) - 1)
            hit = np.flatnonzero(alarms[lo : hi + 1])
            used[lo : hi + 1] = True
            used[hi + 1 : min(int(np.ceil((ev.onset_ms + ev.duration_ms) / dt)) + 1, n)] = True
            if hit.size:
                detected += 1
                first = lo + int(hit[0])
                lead_times.append(ev.onset_ms - first * dt)
        false_alarms += int(np.sum(alarms & ~used))
        neg_minutes += n * dt / 60000.0
    window_len = max(1, int(np.ceil(lead_ms / dt)))
    chance = 1.0 - (1.0 - op["fpr"]) ** window_len
    return {
        "lead_ms": lead_ms,
        "n_events": total,
        "chance_event_tpr": chance,
        "n_detected": detected,
        "event_tpr": detected / total if total else float("nan"),
        "window_tpr": op["tpr"],
        "window_fpr": op["fpr"],
        "threshold": thr,
        "false_alarms": false_alarms,
        "false_alarms_per_min": false_alarms / neg_minutes if neg_minutes else float("nan"),
        "median_detection_lead_ms": float(np.median(lead_times)) if lead_times else float("nan"),
    }
