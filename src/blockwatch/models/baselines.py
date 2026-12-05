"""Classical baselines that do not require training."""

from __future__ import annotations

import numpy as np


def _serving(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Serving beam index and baseline level for each window."""
    base = windows[:, :8, :].mean(axis=1)
    serving = base.argmax(axis=1)
    rows = np.arange(windows.shape[0])
    return serving, base[rows, serving]


def persistence_scores(windows: np.ndarray) -> np.ndarray:
    """'No blockage' persistence baseline: never raises an alarm."""
    return np.zeros(windows.shape[0], dtype=np.float32)


def reactive_scores(windows: np.ndarray) -> np.ndarray:
    """Zero-lead detector: current drop of the serving beam."""
    serving, base = _serving(windows)
    rows = np.arange(windows.shape[0])
    current = windows[rows, -4:, serving].mean(axis=1)
    return (base - current).astype(np.float32)


def trend_scores(windows: np.ndarray, lead_ms: float, sample_period_ms: float = 5.0) -> np.ndarray:
    """Linear extrapolation of the serving beam's recent slope."""
    serving, base = _serving(windows)
    rows = np.arange(windows.shape[0])
    recent = windows[rows, -8:, serving]  # (N, 8)
    t = np.arange(8, dtype=np.float64) * sample_period_ms
    t = t - t.mean()
    slope = (recent - recent.mean(axis=1, keepdims=True)) @ t / (t @ t)
    current = recent[:, -1]
    predicted = current + slope * lead_ms
    return (base - predicted).astype(np.float32)
