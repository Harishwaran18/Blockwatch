"""Detection metrics used by the benchmark."""

from __future__ import annotations

import itertools

import numpy as np


def _as_arrays(y, scores):
    y = np.asarray(y, dtype=np.float64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.size != s.size:
        raise ValueError("y and scores must have the same length")
    return y, s


def roc_auc(y, scores) -> float:
    """Rank-based ROC AUC (ties get average ranks)."""
    y, s = _as_arrays(y, scores)
    n_pos = y.sum()
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(s)
    ranks[order] = np.arange(1, s.size + 1, dtype=np.float64)
    # average ties
    sorted_s = s[order]
    i = 0
    while i < sorted_s.size:
        j = i
        while j + 1 < sorted_s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = 0.5 * (i + 1 + j + 1)
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y, scores) -> float:
    y, s = _as_arrays(y, scores)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, y.size + 1)
    return float((precision * y).sum() / y.sum())


def threshold_at_fpr(y, scores, target_fpr: float = 1e-2) -> float:
    """Highest threshold whose empirical FPR does not exceed ``target_fpr``."""
    y, s = _as_arrays(y, scores)
    n_neg = max(int((y == 0).sum()), 1)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    fp = np.cumsum(1.0 - y_sorted)
    fpr = fp / n_neg
    ok = fpr <= target_fpr + 1e-12
    if not np.any(ok):
        return float(s.max() + 1.0)
    idx = np.flatnonzero(ok)[-1]
    return float(s_sorted[idx])


def operating_point(y, scores, target_fpr: float = 1e-2) -> dict:
    """Threshold, TPR, FPR and counts at the target FPR."""
    y, s = _as_arrays(y, scores)
    thr = threshold_at_fpr(y, s, target_fpr)
    pred = s >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    return {
        "threshold": thr,
        "tpr": tp / pos if pos else float("nan"),
        "fpr": fp / neg if neg else float("nan"),
        "tp": tp,
        "fp": fp,
        "fn": pos - tp,
        "tn": neg - fp,
        "n_pos": pos,
        "n_neg": neg,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
    }


def confusion_matrix(y, scores, threshold: float) -> dict:
    y, s = _as_arrays(y, scores)
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def expected_calibration_error(y, probs, bins: int = 10) -> float:
    y, p = _as_arrays(y, probs)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in itertools.pairwise(edges):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if not np.any(mask):
            continue
        ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def bootstrap_ci(
    y,
    scores,
    groups,
    stat: str = "tpr",
    target_fpr: float = 1e-2,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Episode-level bootstrap CI for TPR at a fixed FPR or for AUC."""
    y, s = _as_arrays(y, scores)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        yy, ss = y[idx], s[idx]
        if yy.sum() == 0 or yy.sum() == yy.size:
            continue
        if stat == "tpr":
            stats.append(operating_point(yy, ss, target_fpr)["tpr"])
        elif stat == "auc":
            stats.append(roc_auc(yy, ss))
        else:
            raise ValueError(f"unknown stat {stat!r}")
    if not stats:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_diff_ci(
    y,
    scores_a,
    scores_b,
    groups,
    target_fpr: float = 1e-2,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for ``TPR(a) - TPR(b)`` at a fixed FPR."""
    y, sa, sb = _as_arrays(y, scores_a)[0], _as_arrays(y, scores_a)[1], _as_arrays(y, scores_b)[1]
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == yy.size:
            continue
        diffs.append(
            operating_point(yy, sa[idx], target_fpr)["tpr"]
            - operating_point(yy, sb[idx], target_fpr)["tpr"]
        )
    if not diffs:
        return (float("nan"), float("nan"), float("nan"))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.mean(diffs)), float(lo), float(hi)


def interruption_summary(interruptions_ms) -> dict:
    arr = np.asarray(interruptions_ms, dtype=np.float64)
    if arr.size == 0:
        return {"median": float("nan"), "p95": float("nan"), "mean": float("nan"), "n": 0}
    return {
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "mean": float(np.mean(arr)),
        "n": int(arr.size),
    }
