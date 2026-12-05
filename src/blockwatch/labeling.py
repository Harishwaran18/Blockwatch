"""Blockage-event labelling, lead-time supervision and label auditing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlockageEvent:
    """A contiguous interval with LOS attenuation above the onset threshold."""

    onset_ms: float
    end_ms: float
    peak_db: float
    onset_index: int
    end_index: int

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.onset_ms

    def to_dict(self) -> dict:
        return {
            "onset_ms": round(self.onset_ms, 3),
            "end_ms": round(self.end_ms, 3),
            "duration_ms": round(self.duration_ms, 3),
            "peak_db": round(self.peak_db, 3),
            "onset_index": self.onset_index,
            "end_index": self.end_index,
        }


def detect_events(
    atten_db: np.ndarray,
    sample_period_ms: float,
    onset_db: float = 10.0,
    min_duration_ms: float = 50.0,
    min_gap_ms: float = 40.0,
) -> list[BlockageEvent]:
    """Detect blockage events from an LOS-attenuation series.

    An event is a maximal run above ``onset_db`` lasting at least
    ``min_duration_ms``; runs separated by less than ``min_gap_ms`` are merged.
    Onset times are refined by linear interpolation of the attenuation curve.
    """
    atten = np.asarray(atten_db, dtype=np.float64)
    above = atten >= onset_db
    if not np.any(above):
        return []

    idx = np.flatnonzero(np.diff(np.concatenate([[0], above.astype(np.int8), [0]])))
    starts, ends = idx[0::2], idx[1::2] - 1

    runs = []
    for s, e in zip(starts, ends):
        if (e - s + 1) * sample_period_ms >= min_duration_ms - 1e-9:
            runs.append([int(s), int(e)])
    if not runs:
        return []

    merged = [runs[0]]
    for s, e in runs[1:]:
        if (s - merged[-1][1] - 1) * sample_period_ms < min_gap_ms:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    events: list[BlockageEvent] = []
    for s, e in merged:
        onset_ms = s * sample_period_ms
        if s > 0:
            lo, hi = atten[s - 1], atten[s]
            if hi > lo:
                frac = (onset_db - lo) / (hi - lo)
                onset_ms = (s - 1 + np.clip(frac, 0.0, 1.0)) * sample_period_ms
        end_ms = (e + 1) * sample_period_ms
        if e + 1 < atten.size and atten[e] >= onset_db > atten[e + 1]:
            lo, hi = atten[e], atten[e + 1]
            if lo > hi:
                frac = (lo - onset_db) / (lo - hi)
                end_ms = (e + np.clip(frac, 0.0, 1.0)) * sample_period_ms
        events.append(
            BlockageEvent(
                onset_ms=float(onset_ms),
                end_ms=float(end_ms),
                peak_db=float(atten[s : e + 1].max()),
                onset_index=int(s),
                end_index=int(e),
            )
        )
    return events


def onset_array(events: list[BlockageEvent]) -> np.ndarray:
    return np.array([e.onset_ms for e in events], dtype=np.float64)


def lead_labels(
    events: list[BlockageEvent],
    n_samples: int,
    sample_period_ms: float,
    lead_ms: float,
) -> np.ndarray:
    """``y[t] = 1`` iff an onset falls in ``(t, t + lead_ms]``."""
    y = np.zeros(n_samples, dtype=np.float32)
    for ev in events:
        # t in [onset - lead, onset)
        lo = int(np.ceil((ev.onset_ms - lead_ms) / sample_period_ms - 1e-9))
        hi = int(np.ceil(ev.onset_ms / sample_period_ms - 1e-9)) - 1
        lo = max(lo, 0)
        hi = min(hi, n_samples - 1)
        if hi >= lo:
            y[lo : hi + 1] = 1.0
    return y


def time_to_onset(
    events: list[BlockageEvent], n_samples: int, sample_period_ms: float
) -> np.ndarray:
    """Milliseconds to the next onset (``nan`` when none remains)."""
    tto = np.full(n_samples, np.inf, dtype=np.float64)
    t_ms = np.arange(n_samples, dtype=np.float64) * sample_period_ms
    for ev in events:
        delta = ev.onset_ms - t_ms
        mask = delta > 0
        tto[mask] = np.minimum(tto[mask], delta[mask])
    return np.where(np.isfinite(tto), tto, np.nan).astype(np.float32)


def valid_mask(
    atten_db: np.ndarray,
    events: list[BlockageEvent],
    sample_period_ms: float,
    refractory_ms: float = 120.0,
    guard_db: float | None = None,
) -> np.ndarray:
    """Samples usable for onset prediction.

    Excludes samples inside an event, its refractory tail, and (when
    ``guard_db`` is given) the ambiguous band ``[guard_db, onset_db)`` where a
    blocker is present but does not qualify as an event.  Those near-miss
    samples are neither clean negatives nor positives and would otherwise
    dominate the low-false-alarm operating point.
    """
    atten = np.asarray(atten_db)
    mask = np.ones(atten.size, dtype=bool)
    for ev in events:
        lo = int(np.floor(ev.onset_ms / sample_period_ms))
        hi = int(np.ceil((ev.end_ms + refractory_ms) / sample_period_ms))
        mask[max(lo, 0) : min(hi, mask.size)] = False
    if guard_db is not None:
        mask &= atten < guard_db
    return mask


def detect_events_geometric(
    u1: np.ndarray,
    u2: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    sample_period_ms: float,
    min_duration_ms: float = 50.0,
    min_gap_ms: float = 40.0,
) -> list[BlockageEvent]:
    """Independent onset detector based on direct ray-body intersection.

    Used only by the label audit: it ignores the diffraction model entirely and
    declares an event while the direct ray is inside the blocker cross-section.
    """
    inside = (np.asarray(u1) <= 0.0) & (np.asarray(u2) >= 0.0)
    inside &= (np.asarray(w1) <= 0.0) & (np.asarray(w2) >= 0.0)
    atten = inside.astype(np.float64) * 100.0
    return detect_events(
        atten,
        sample_period_ms=sample_period_ms,
        onset_db=50.0,
        min_duration_ms=min_duration_ms,
        min_gap_ms=min_gap_ms,
    )


@dataclass
class AuditResult:
    n_events: int
    matched: int
    within_one_sample: int
    mean_abs_error_ms: float
    max_abs_error_ms: float
    rows: list[dict]

    @property
    def match_rate(self) -> float:
        return self.matched / self.n_events if self.n_events else 0.0

    @property
    def within_one_sample_rate(self) -> float:
        return self.within_one_sample / self.n_events if self.n_events else 0.0

    def to_dict(self) -> dict:
        return {
            "n_events": self.n_events,
            "matched": self.matched,
            "match_rate": self.match_rate,
            "within_one_sample": self.within_one_sample,
            "within_one_sample_rate": self.within_one_sample_rate,
            "mean_abs_error_ms": self.mean_abs_error_ms,
            "max_abs_error_ms": self.max_abs_error_ms,
            "rows": self.rows,
        }


def audit_events(
    events: list[BlockageEvent],
    geometric: list[BlockageEvent],
    sample_period_ms: float,
    tolerance_ms: float | None = None,
    max_events: int = 50,
) -> AuditResult:
    """Match channel-model onsets against the geometric onsets."""
    tol = sample_period_ms if tolerance_ms is None else tolerance_ms
    rows = []
    matched = 0
    within_one = 0
    errors = []
    used: set[int] = set()
    for ev in events[:max_events]:
        best_i, best_err = -1, np.inf
        for i, g in enumerate(geometric):
            if i in used:
                continue
            err = abs(g.onset_ms - ev.onset_ms)
            if err < best_err:
                best_i, best_err = i, err
        if best_i >= 0 and best_err <= max(tol * 4.0, 60.0):
            used.add(best_i)
            matched += 1
            errors.append(best_err)
            if best_err <= tol:
                within_one += 1
            rows.append(
                {
                    "channel_onset_ms": round(ev.onset_ms, 2),
                    "geometric_onset_ms": round(geometric[best_i].onset_ms, 2),
                    "error_ms": round(float(best_err), 2),
                    "within_one_sample": bool(best_err <= tol),
                }
            )
        else:
            rows.append(
                {
                    "channel_onset_ms": round(ev.onset_ms, 2),
                    "geometric_onset_ms": None,
                    "error_ms": None,
                    "within_one_sample": False,
                }
            )
    return AuditResult(
        n_events=min(len(events), max_events),
        matched=matched,
        within_one_sample=within_one,
        mean_abs_error_ms=float(np.mean(errors)) if errors else float("nan"),
        max_abs_error_ms=float(np.max(errors)) if errors else float("nan"),
        rows=rows,
    )
