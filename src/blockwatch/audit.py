"""Independent audit of auto-generated blockage labels.

The audit re-simulates each episode from its stored seed and recomputes contact
with a purely geometric criterion: the direct ray intersects the blocker volume
(``u1 < 0 < u2`` and ``w1 < 0 < w2``).  That criterion ignores diffraction, the
multipath floor and the attenuation threshold.

Two things are checked for every labelled event:

* **causality** — the body is actually on the direct ray at some point during
  ``[onset, end]`` (a 10 dB Fresnel-zone onset cannot happen without it);
* **timing** — geometric first contact precedes the 10 dB onset by a bounded
  interval.  A systematic lead is expected and physical: the Fresnel-zone
  attenuation builds up before the body is fully inside the ray, so the audit
  reports the distribution rather than demanding sample-level equality.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .config import DatasetConfig
from .labeling import detect_events, detect_events_geometric
from .simulate import simulate_episode


def verify_labels(
    dataset,
    n_events: int = 50,
    out_csv: str | Path | None = None,
    max_lead_ms: float = 300.0,
) -> dict:
    """Audit up to ``n_events`` labelled onsets against blocker geometry."""
    cfg = DatasetConfig.from_dict(dataset.manifest["config"])
    cfg = DatasetConfig(
        root=cfg.root,
        name=cfg.name,
        splits=cfg.splits,
        compress_images=cfg.compress_images,
        physics=cfg.physics,
        scenario=cfg.scenario,
        labels=cfg.labels,
        render=type(cfg.render)(enabled=False),
    )
    labels = cfg.labels
    dt = cfg.physics.sample_period_ms
    rows = []
    n_checked = 0
    for idx, rec in enumerate(dataset.episodes):
        if n_checked >= n_events:
            break
        if not rec["events"]:
            continue
        episode = simulate_episode(cfg, seed=int(rec["seed"]), episode_id=idx)
        channel_events = detect_events(
            episode.atten_db,
            sample_period_ms=dt,
            onset_db=labels.onset_db,
            min_duration_ms=labels.min_duration_ms,
            min_gap_ms=labels.min_gap_ms,
        )
        cl = episode.los_clearance
        geometric = detect_events_geometric(
            cl["u1"],
            cl["u2"],
            cl["w1"],
            cl["w2"],
            sample_period_ms=dt,
            min_duration_ms=labels.min_duration_ms,
            min_gap_ms=labels.min_gap_ms,
        )
        for ev in channel_events:
            if n_checked >= n_events:
                break
            overlap = [
                g
                for g in geometric
                if g.onset_ms < ev.end_ms + 50.0 and g.end_ms > ev.onset_ms - max_lead_ms
            ]
            before = [g for g in overlap if g.onset_ms <= ev.onset_ms]
            lead = (ev.onset_ms - max(g.onset_ms for g in before)) if before else None
            rows.append(
                {
                    "episode": idx,
                    "seed": int(rec["seed"]),
                    "kind": rec.get("kind"),
                    "channel_onset_ms": round(ev.onset_ms, 2),
                    "channel_end_ms": round(ev.end_ms, 2),
                    "channel_peak_db": round(ev.peak_db, 2),
                    "n_geometric_overlaps": len(overlap),
                    "geometric_lead_ms": None if lead is None else round(lead, 2),
                    "causal": bool(overlap),
                }
            )
            n_checked += 1
    causal = [r for r in rows if r["causal"]]
    leads = np.array([r["geometric_lead_ms"] for r in rows if r["geometric_lead_ms"] is not None])
    result = {
        "n_events": len(rows),
        "n_causal": len(causal),
        "causal_rate": len(causal) / len(rows) if rows else float("nan"),
        "n_with_prior_contact": int(leads.size),
        "median_geometric_lead_ms": float(np.median(leads)) if leads.size else float("nan"),
        "p10_geometric_lead_ms": float(np.percentile(leads, 10)) if leads.size else float("nan"),
        "p90_geometric_lead_ms": float(np.percentile(leads, 90)) if leads.size else float("nan"),
        "max_lead_ms": max_lead_ms,
        "rows": rows,
    }
    if out_csv is not None:
        path = Path(out_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["episode"])
            writer.writeheader()
            writer.writerows(rows)
    return result
