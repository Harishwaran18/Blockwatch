"""DeepSense 6G adapter (real multi-modal mmWave data, used read-only).

DeepSense 6G [1]_ ships one folder per scenario with ``unit1/`` (the fixed
base station) and ``unit2/`` (the mobile unit), a CSV manifest that indexes the
samples, and per-sample camera/radar/LiDAR/GPS files.  Beam power is recorded
for a 64-beam codebook at 60 GHz.

This adapter only *reads* the dataset; nothing is redistributed.  It supports
three common layouts:

1. a wide CSV with one column per beam (e.g. ``unit1_beamSNR_1 ... _64``);
2. a separate beam-SNR CSV (``unit1_beamSNR.csv`` / ``beam_snr.csv``);
3. a serving-beam power column (``unit1_pwr_60ghz``) plus a beam index, which
   yields a single-beam trace and is reported as such.

Because DeepSense has no blockage-onset labels, the adapter derives them with
the same attenuation-threshold rule used for the generated data, from a causal
rolling baseline.  This is stated explicitly in the benchmark: real-data labels
are *derived*, not measured.

.. [1] A. Alkhateeb et al., "DeepSense 6G: A large-scale real-world multi-modal
   sensing and communication dataset," arXiv:2211.09769, 2022.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..labeling import BlockageEvent, detect_events

BEAM_PATTERNS = [
    re.compile(r"^unit\d+_beam_?snr_?(\d+)$", re.I),
    re.compile(r"^beam_?snr_?(\d+)$", re.I),
    re.compile(r"^beam_?pwr_?(\d+)$", re.I),
    re.compile(r"^unit\d+_pwr_?60ghz_?(\d+)$", re.I),
]
SERVING_PATTERNS = [
    re.compile(r"^unit\d+_pwr_?60ghz$", re.I),
    re.compile(r"^unit\d+_pwr_?60ghz$", re.I),
    re.compile(r"^unit\d+_beam_?pwr$", re.I),
    re.compile(r"^unit\d+_rsrp$", re.I),
]
TIME_COLUMNS = ("time", "timestamp", "utc", "datetime", "frame", "sample_index")


@dataclass
class DeepSenseScenario:
    """A parsed DeepSense 6G scenario."""

    root: Path
    name: str
    snr_db: np.ndarray
    t_ms: np.ndarray
    sample_period_ms: float
    image_paths: list[list[str]] = field(default_factory=list)
    events: list[BlockageEvent] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.snr_db.shape[0])

    @property
    def n_beams(self) -> int:
        return int(self.snr_db.shape[1])

    def summary(self) -> dict:
        return {
            "name": self.name,
            "n_samples": self.n_samples,
            "n_beams": self.n_beams,
            "duration_s": round(self.n_samples * self.sample_period_ms / 1000.0, 2),
            "n_events": len(self.events),
            "median_event_ms": float(np.median([e.duration_ms for e in self.events]))
            if self.events
            else 0.0,
            "provenance": "real (DeepSense 6G)",
            **self.meta,
        }


def _read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    """Read a CSV without pandas (numeric columns only)."""
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        header_line = fh.readline()
        sep = "," if header_line.count(",") >= header_line.count(";") else ";"
        header = [h.strip().strip('"') for h in header_line.rstrip("\n").split(sep)]
        rows = []
        for line in fh:
            parts = line.rstrip("\n").split(sep)
            if len(parts) != len(header):
                continue
            rows.append(parts)
    return header, np.array(rows, dtype=object)


def _numeric(column: np.ndarray) -> np.ndarray | None:
    out = np.full(column.shape[0], np.nan, dtype=np.float64)
    ok = 0
    for i, value in enumerate(column):
        try:
            out[i] = float(value)
            ok += 1
        except (TypeError, ValueError):
            continue
    if ok < 0.5 * column.shape[0]:
        return None
    return out


def _to_db(values: np.ndarray) -> np.ndarray:
    """Convert linear power to dB when the values look linear."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return values
    if finite.min() >= 0.0 and np.percentile(finite, 99) > 50.0:
        return 10.0 * np.log10(np.maximum(values, 1e-12))
    return values


def _find_manifest(root: Path) -> Path:
    candidates = sorted(root.glob("*.csv")) + sorted(root.glob("scenario*/*.csv"))
    for path in candidates:
        header, _ = _read_csv(path)
        lowered = [h.lower() for h in header]
        if any("unit1" in h or "beam" in h for h in lowered):
            return path
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"no DeepSense CSV manifest found under {root}")


def load_deepsense_scenario(
    root: str | Path,
    name: str | None = None,
    frame_period_ms: float | None = None,
    onset_db: float = 10.0,
    min_duration_ms: float = 60.0,
    baseline_ms: float = 1000.0,
) -> DeepSenseScenario:
    """Parse one DeepSense 6G scenario directory."""
    root = Path(root)
    manifest = _find_manifest(root)
    header, table = _read_csv(manifest)

    # --- beam columns ---------------------------------------------------
    beam_cols: list[int] = []
    beam_ids: list[int] = []
    for j, col in enumerate(header):
        for pattern in BEAM_PATTERNS:
            m = pattern.match(col.strip())
            if m:
                beam_cols.append(j)
                beam_ids.append(int(m.group(1)))
                break
    serving_col = None
    if not beam_cols:
        for j, col in enumerate(header):
            if any(p.match(col.strip()) for p in SERVING_PATTERNS):
                serving_col = j
                break

    if beam_cols:
        order = np.argsort(beam_ids)
        matrix = np.stack([_numeric(table[:, beam_cols[i]]) for i in order], axis=1)
    elif serving_col is not None:
        matrix = _numeric(table[:, serving_col])[:, None]
    else:
        raise ValueError(f"no beam-SNR columns recognised in {manifest}; header={header[:8]}...")

    valid = np.isfinite(matrix).all(axis=1)
    matrix = matrix[valid]
    matrix = _to_db(matrix)

    # --- time axis ------------------------------------------------------
    period = frame_period_ms
    if period is None:
        period = 33.333
        for j, col in enumerate(header):
            if col.strip().lower() in ("time", "timestamp", "utc", "datetime"):
                parsed = _parse_times(table[:, j])
                if parsed is not None and parsed.size > 2:
                    diffs = np.diff(parsed)
                    diffs = diffs[diffs > 0]
                    if diffs.size:
                        period = float(np.median(diffs) * 1000.0)
                break
    t_ms = np.arange(matrix.shape[0], dtype=np.float64) * period

    # --- images ---------------------------------------------------------
    image_paths: list[list[str]] = []
    image_cols = [j for j, col in enumerate(header) if re.search(r"unit\d+_rgb", col, re.I)]
    if image_cols:
        for i in range(matrix.shape[0]):
            paths = []
            for j in image_cols:
                raw = str(table[i, j]).strip()
                if raw and raw.lower() not in ("nan", "none", ""):
                    candidate = Path(raw)
                    paths.append(str(candidate if candidate.is_absolute() else root / candidate))
            image_paths.append(paths)

    # --- derived blockage labels ---------------------------------------
    baseline_samples = max(1, int(round(baseline_ms / period)))
    trace = matrix.max(axis=1)
    baseline = _rolling_median_causal(trace, baseline_samples)
    atten = baseline - trace
    events = detect_events(
        atten,
        sample_period_ms=period,
        onset_db=onset_db,
        min_duration_ms=min_duration_ms,
        min_gap_ms=100.0,
    )

    meta = {
        "manifest": str(manifest),
        "label_source": "derived (causal rolling-median attenuation threshold)",
        "frame_period_ms": round(period, 3),
        "beam_columns": len(beam_cols) if beam_cols else (1 if serving_col is not None else 0),
        "single_beam": bool(not beam_cols),
        "baseline_ms": baseline_ms,
        "onset_db": onset_db,
    }
    return DeepSenseScenario(
        root=root,
        name=name or manifest.stem,
        snr_db=matrix.astype(np.float32),
        t_ms=t_ms,
        sample_period_ms=period,
        image_paths=image_paths,
        events=events,
        meta=meta,
    )


def _parse_times(column: np.ndarray) -> np.ndarray | None:
    import datetime as _dt

    out = []
    for value in column[: min(len(column), 500)]:
        text = str(value).strip()
        if not text:
            continue
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%H:%M:%S.%f"):
            try:
                out.append(_dt.datetime.strptime(text, fmt).timestamp())
                break
            except ValueError:
                continue
    if len(out) < 3:
        return None
    return np.asarray(out)


def _rolling_median_causal(x: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling median with a shrinking window at the start."""
    out = np.empty_like(x)
    for i in range(x.size):
        lo = max(0, i - window + 1)
        out[i] = np.median(x[lo : i + 1])
    return out


def resample_trace(
    snr_db: np.ndarray, src_period_ms: float, dst_period_ms: float = 5.0
) -> np.ndarray:
    """Linear resampling to the training sample period."""
    if abs(src_period_ms - dst_period_ms) < 1e-9:
        return snr_db
    n_src = snr_db.shape[0]
    src_t = np.arange(n_src) * src_period_ms
    dst_t = np.arange(0.0, src_t[-1] + 1e-9, dst_period_ms)
    out = np.empty((dst_t.size, snr_db.shape[1]), dtype=np.float32)
    for k in range(snr_db.shape[1]):
        out[:, k] = np.interp(dst_t, src_t, snr_db[:, k])
    return out


@dataclass
class DeepSenseAdapter:
    """Zero-shot transfer evaluation of a trained predictor on DeepSense 6G."""

    scenario: DeepSenseScenario
    predictor: object
    lead_ms: float = 100.0
    dst_period_ms: float = 5.0

    def evaluate(self, target_fpr: float | None = None) -> dict:
        from ..data.features import WindowIndex, gather_windows

        trace = resample_trace(
            self.scenario.snr_db, self.scenario.sample_period_ms, self.dst_period_ms
        )
        history = self.predictor.history_samples
        n = trace.shape[0]
        if n <= history:
            raise ValueError("scenario shorter than the model history")
        idx = WindowIndex(
            np.zeros(n - history + 1, np.int32),
            np.arange(history - 1, n, dtype=np.int32),
            np.full(n - history + 1, self.lead_ms, np.float32),
        )
        windows = gather_windows(_ArrayDataset(trace), idx, history)
        probs = self.predictor.predict_proba(windows, lead_ms=self.lead_ms)
        probs_full = np.full(n, np.nan, dtype=np.float32)
        probs_full[idx.ends] = probs

        thr = float(self.predictor.threshold)
        adaptive_thr = None
        if target_fpr is not None:
            finite = probs[np.isfinite(probs)]
            adaptive_thr = float(np.quantile(finite, 1.0 - target_fpr))
        dt = self.dst_period_ms
        detected = 0
        detected_adaptive = 0
        leads = []
        for ev in self.scenario.events:
            lo = max(
                0, int(np.floor((ev.onset_ms - self.lead_ms) / self.scenario.sample_period_ms))
            )
            hi = max(0, int(np.ceil(ev.onset_ms / self.scenario.sample_period_ms)) - 1)
            lo_r = int(round(lo * self.scenario.sample_period_ms / dt))
            hi_r = int(round(hi * self.scenario.sample_period_ms / dt))
            seg = np.nan_to_num(probs_full[lo_r : hi_r + 1], nan=-1.0)
            hit = np.flatnonzero(seg >= thr)
            if hit.size:
                detected += 1
                leads.append(ev.onset_ms - (lo_r + int(hit[0])) * dt)
            if adaptive_thr is not None and np.any(seg >= adaptive_thr):
                detected_adaptive += 1
        return {
            "scenario": self.scenario.name,
            "n_events": len(self.scenario.events),
            "n_detected": detected,
            "event_recall": detected / len(self.scenario.events)
            if self.scenario.events
            else float("nan"),
            "threshold": thr,
            "threshold_mode": "frozen",
            "adaptive_threshold": adaptive_thr,
            "event_recall_adaptive": detected_adaptive / len(self.scenario.events)
            if self.scenario.events
            else float("nan"),
            "target_fpr": target_fpr,
            "median_detection_lead_ms": float(np.median(leads)) if leads else float("nan"),
            "n_beams": self.scenario.n_beams,
            "n_samples": int(n),
            "sample_period_ms": float(self.scenario.sample_period_ms),
            "single_beam": bool(self.scenario.meta.get("single_beam", False)),
            "provenance": "real (DeepSense 6G)",
        }


class _ArrayDataset:
    """Minimal stand-in for :class:`GeneratedDataset` used by the adapter."""

    def __init__(self, snr: np.ndarray):
        self.snr = snr
        self.episodes = [{"snr_offset": 0, "n_samples": snr.shape[0], "events": [], "n_frames": 0}]

    @property
    def n_beams(self) -> int:
        return int(self.snr.shape[1])

    def events(self, i):
        return []

    def episode_atten(self, i):
        return np.zeros(self.snr.shape[0], dtype=np.float32)

    @property
    def images(self):
        return None


def write_deepsense_fixture(root: str | Path, n_scenarios: int = 2, seed: int = 0) -> list[Path]:
    """Write a schema-faithful *synthetic* DeepSense-format fixture.

    The files mimic the real layout (scenario folder, ``unit1/``, CSV manifest,
    64 beam columns) so the adapter can be tested offline.  They are **not**
    real DeepSense data and must not be reported as such.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for s in range(n_scenarios):
        scen = root / f"scenario{90 + s}"
        (scen / "unit1" / "rgb_data").mkdir(parents=True, exist_ok=True)
        n = int(rng.integers(600, 1200))
        beams = 64
        base = rng.normal(0.0, 1.0, size=(n, 1)) + np.linspace(-6, 6, beams)[None, :]
        beam_snr = 20.0 + base + rng.normal(0.0, 0.8, size=(n, beams))
        onset = int(rng.integers(n // 3, 2 * n // 3))
        width = int(rng.integers(150, 400))
        beam_snr[onset : onset + width] -= np.linspace(25, 8, width)[:, None]
        header = ["index"] + [f"unit1_beamSNR_{i + 1}" for i in range(beams)] + ["unit1_rgb_1"]
        csv = scen / f"scenario{90 + s}.csv"
        with csv.open("w", encoding="utf-8") as fh:
            fh.write(",".join(header) + "\n")
            for i in range(n):
                row = [str(i)] + [f"{v:.3f}" for v in beam_snr[i]]
                row.append(f"unit1/rgb_data/{i:05d}.png")
                fh.write(",".join(row) + "\n")
        for i in range(0, n, 100):
            (scen / "unit1" / "rgb_data" / f"{i:05d}.png").write_bytes(b"")
        paths.append(scen)
    (root / "README_FIXTURE.md").write_text(
        "# Synthetic DeepSense-format fixture\n\n"
        "Generated by `blockwatch.adapters.deepsense.write_deepsense_fixture`.\n"
        "This is NOT DeepSense 6G data; it only matches the file layout so the\n"
        "adapter can be tested offline.\n",
        encoding="utf-8",
    )
    return paths
