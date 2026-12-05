"""Link-level policy simulation: reactive BFR vs proactive switching.

The simulator consumes per-episode beam-SNR traces, blockage events and the
predictor's per-sample alarm probability, and reports service interruption and
radio-link-failure statistics.

Reactive baseline follows the TS 38.321 beam-failure procedure: detection after
the serving beam falls below a threshold for a few consecutive measurements, a
beam-failure-detection timer, then candidate-beam sweep and random access.

Proactive modes act on the predictor's alarm before the event starts and either
switch to the best alternative beam or activate a dual-connectivity leg.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import PolicyConfig


@dataclass
class EventOutcome:
    episode: int
    onset_ms: float
    duration_ms: float
    detected: bool
    mode: str
    interruption_ms: float
    recovered: bool
    used_dc: bool
    alarm_lead_ms: float

    def to_dict(self) -> dict:
        return {
            "episode": self.episode,
            "onset_ms": round(self.onset_ms, 2),
            "duration_ms": round(self.duration_ms, 2),
            "detected": self.detected,
            "mode": self.mode,
            "interruption_ms": round(self.interruption_ms, 2),
            "recovered": self.recovered,
            "used_dc": self.used_dc,
            "alarm_lead_ms": round(self.alarm_lead_ms, 2),
        }


def _serving_beam(snr: np.ndarray, upto: int) -> int:
    lo = max(0, upto - 40)
    segment = snr[lo : max(upto, 1)]
    if segment.size == 0:
        segment = snr[:1]
    return int(np.argmax(segment.mean(axis=0)))


def _alt_quality(snr: np.ndarray, serving: int, lo: int, hi: int) -> float:
    if hi <= lo:
        hi = min(lo + 1, snr.shape[0])
    window = snr[lo:hi]
    if window.shape[0] == 0:
        return -np.inf
    others = np.delete(window, serving, axis=1)
    if others.shape[1] == 0:
        return -np.inf
    return float(np.median(others.max(axis=1)))


def _reactive_delay(
    snr: np.ndarray,
    serving: int,
    onset_idx: int,
    dt: float,
    cfg: PolicyConfig,
    baseline_db: float,
) -> float:
    """Detection delay (ms) after onset until the serving beam is declared failed.

    BFD is a relative test: the serving beam must fall ``react_drop_db`` below its
    pre-event baseline (and below the absolute floor) for consecutive samples.
    """
    thresh = max(baseline_db - cfg.react_drop_db, cfg.react_threshold_db)
    run = 0
    for i in range(onset_idx, snr.shape[0]):
        if snr[i, serving] < thresh:
            run += 1
            if run >= cfg.react_confirm_samples:
                return (i - onset_idx + 1) * dt
        else:
            run = 0
    return np.inf


def simulate_episode(
    snr: np.ndarray,
    probs: np.ndarray,
    onsets_ms: list[float],
    durations_ms: list[float],
    dt: float,
    cfg: PolicyConfig,
    mode: str = "reactive",
    episode: int = 0,
    alarm_threshold: float = 0.5,
) -> tuple[list[EventOutcome], dict]:
    """Simulate one episode for one policy mode.

    ``mode`` is ``"reactive"``, ``"proactive"`` or ``"proactive_dc"``.
    Returns per-event outcomes and episode-level counters.
    """
    snr = np.asarray(snr, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    n = snr.shape[0]
    alarms = np.nan_to_num(probs, nan=-1.0) >= alarm_threshold
    outcomes: list[EventOutcome] = []
    used_alarm = np.zeros(n, dtype=bool)

    for onset_ms, duration_ms in zip(onsets_ms, durations_ms):
        onset_idx = int(round(onset_ms / dt))
        end_idx = int(round((onset_ms + duration_ms) / dt))
        onset_idx = min(max(onset_idx, 1), n - 1)
        end_idx = min(max(end_idx, onset_idx + 1), n)
        serving = _serving_beam(snr, onset_idx)
        alt = _alt_quality(snr, serving, onset_idx, end_idx)
        has_escape = alt >= cfg.alt_floor_db

        baseline = float(np.median(snr[max(0, onset_idx - 40) : onset_idx, serving]))
        react_delay = _reactive_delay(snr, serving, onset_idx, dt, cfg, baseline)
        recovery_ms = cfg.bfd_timer_ms + cfg.sweep_ms + cfg.rach_ms
        if np.isfinite(react_delay):
            if has_escape:
                reactive_interrupt = min(react_delay + recovery_ms, duration_ms)
                recovered = True
            else:
                reactive_interrupt = duration_ms + 500.0
                recovered = False
        else:
            reactive_interrupt = 0.0
            recovered = True

        detected = False
        lead = float("nan")
        interruption = reactive_interrupt
        used_dc = False
        recovered_flag = recovered

        if mode != "reactive":
            lo = max(0, int(np.floor((onset_ms - cfg.max_lead_ms) / dt)))
            hi = max(0, int(np.ceil(onset_ms / dt)) - 1)
            window = np.flatnonzero(alarms[lo : hi + 1])
            if window.size:
                first = lo + int(window[0])
                lead = onset_ms - first * dt
                switch_delay = cfg.beam_switch_ms if mode == "proactive" else cfg.dc_activation_ms
                if lead >= switch_delay + cfg.guard_ms:
                    detected = True
                    used_alarm[lo : hi + 1] = True
                    if has_escape and mode == "proactive":
                        interruption = cfg.beam_switch_ms
                        recovered_flag = True
                    else:
                        interruption = cfg.dc_activation_ms
                        used_dc = mode == "proactive_dc" or not has_escape
                        recovered_flag = True

        outcomes.append(
            EventOutcome(
                episode=episode,
                onset_ms=onset_ms,
                duration_ms=duration_ms,
                detected=detected,
                mode=mode,
                interruption_ms=float(interruption),
                recovered=bool(recovered_flag),
                used_dc=bool(used_dc),
                alarm_lead_ms=float(lead),
            )
        )

    # False alarms: alarm runs outside every lead window.
    extra_interrupt = 0.0
    false_switches = 0
    if mode != "reactive":
        idx = 0
        while idx < n:
            if alarms[idx] and not used_alarm[idx]:
                j = idx
                while j + 1 < n and alarms[j + 1] and not used_alarm[j + 1]:
                    j += 1
                false_switches += 1
                serving = _serving_beam(snr, idx)
                alt = _alt_quality(snr, serving, idx, min(idx + 20, n))
                if alt < cfg.alt_floor_db:
                    extra_interrupt += cfg.bfd_timer_ms + cfg.sweep_ms + cfg.rach_ms
                idx = j + 1
            else:
                idx += 1

    episode_metrics = {
        "false_switches": false_switches,
        "false_switch_interrupt_ms": extra_interrupt,
        "episode_ms": n * dt,
    }
    return outcomes, episode_metrics


def _nanmedian(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")


def summarise(outcomes: list[EventOutcome], episode_metrics: list[dict], cfg: PolicyConfig) -> dict:
    interruptions = np.array([o.interruption_ms for o in outcomes], dtype=np.float64)
    total_extra = sum(m["false_switch_interrupt_ms"] for m in episode_metrics)
    false_switches = sum(m["false_switches"] for m in episode_metrics)
    minutes = sum(m["episode_ms"] for m in episode_metrics) / 60000.0
    n = len(outcomes)
    rlf = int(np.sum(interruptions > cfg.rlf_budget_ms))
    bfr_fail = int(np.sum([not o.recovered for o in outcomes]))
    detected = int(np.sum([o.detected for o in outcomes]))
    return {
        "n_events": n,
        "detected": detected,
        "detection_rate": detected / n if n else float("nan"),
        "median_interruption_ms": float(np.median(interruptions)) if n else float("nan"),
        "p95_interruption_ms": float(np.percentile(interruptions, 95)) if n else float("nan"),
        "mean_interruption_ms": float(np.mean(interruptions)) if n else float("nan"),
        "rlf_count": rlf,
        "rlf_rate": rlf / n if n else float("nan"),
        "bfr_failure_count": bfr_fail,
        "bfr_failure_rate": bfr_fail / n if n else float("nan"),
        "false_switches": false_switches,
        "false_switches_per_min": false_switches / minutes if minutes else float("nan"),
        "false_switch_interrupt_ms": total_extra,
        "median_alarm_lead_ms": _nanmedian([o.alarm_lead_ms for o in outcomes]),
    }
