"""Public inference API: :class:`BlockagePredictor`."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .models.net import build_model

DEFAULT_CHECKPOINT = Path(__file__).parent / "checkpoints" / "rf_tcn.pt"


@dataclass
class Prediction:
    """One prediction for one beam-SNR window."""

    probability: float
    threshold: float
    alarm: bool
    lead_ms: float
    time_to_blockage_ms: float | None
    serving_beam: int

    def to_dict(self) -> dict:
        return {
            "probability": round(self.probability, 4),
            "threshold": round(self.threshold, 4),
            "alarm": self.alarm,
            "lead_ms": self.lead_ms,
            "time_to_blockage_ms": None
            if self.time_to_blockage_ms is None
            else round(self.time_to_blockage_ms, 1),
            "serving_beam": self.serving_beam,
        }


class BlockagePredictor:
    """Lead-time-conditioned mmWave blockage predictor.

    Examples
    --------
    >>> from blockwatch import BlockagePredictor          # doctest: +SKIP
    >>> predictor = BlockagePredictor.from_pretrained()
    >>> prediction = predictor.predict(beam_snr_db, lead_ms=100)   # (T, K)
    >>> prediction.alarm, prediction.time_to_blockage_ms
    """

    def __init__(self, model, payload: dict, device: str = "cpu") -> None:
        self.model = model.to(device).eval()
        self.payload = payload
        self.device = device
        self.history_samples = int(payload["history_samples"])
        self.threshold = float(payload["threshold"])
        self.n_beams = int(payload.get("n_beams", 16))
        self.arch = payload["arch"]

    # -- construction ----------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> BlockagePredictor:
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        model = build_model(
            payload["arch"],
            hidden=payload.get("hidden", 40),
            dropout=payload.get("dropout", 0.1),
            in_frames=payload.get("in_frames", 4),
        )
        model.load_state_dict(payload["state_dict"])
        return cls(model, payload, device=device)

    @classmethod
    def from_pretrained(cls, name: str = "rf_tcn", device: str = "cpu") -> BlockagePredictor:
        """Load a checkpoint bundled with the package.

        Available: ``rf_tcn`` (RF-only, default).
        """
        path = Path(__file__).parent / "checkpoints" / f"{name}.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"bundled checkpoint {path.name!r} not found; "
                "pass an explicit path to BlockagePredictor.load()"
            )
        return cls.load(path, device=device)

    # -- inference -------------------------------------------------------
    def _prepare(self, snr_db, lead_ms: float):
        x = np.asarray(snr_db, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2:
            raise ValueError("snr_db must be (T,) or (T, K)")
        if x.shape[0] < 8:
            raise ValueError(f"need at least 8 samples, got {x.shape[0]}")
        if x.shape[0] > self.history_samples:
            x = x[-self.history_samples :]
        elif x.shape[0] < self.history_samples:
            pad = np.repeat(x[:1], self.history_samples - x.shape[0], axis=0)
            x = np.concatenate([pad, x], axis=0)
        tensor = torch.from_numpy(x[None]).to(self.device)
        lead = torch.tensor([float(lead_ms)], device=self.device)
        return tensor, lead, x

    @torch.no_grad()
    def predict(self, snr_db, lead_ms: float = 100.0) -> Prediction:
        """Predict whether a blockage starts within ``lead_ms``."""
        tensor, lead, x = self._prepare(snr_db, lead_ms)
        logits, tto = self.model(tensor, lead)
        prob = float(torch.sigmoid(logits).item())
        tto_ms = float(tto.item())
        return Prediction(
            probability=prob,
            threshold=self.threshold,
            alarm=prob >= self.threshold,
            lead_ms=float(lead_ms),
            time_to_blockage_ms=max(tto_ms, 0.0) if prob >= self.threshold else None,
            serving_beam=int(np.argmax(x[-4:].mean(axis=0))),
        )

    @torch.no_grad()
    def predict_proba(self, windows, lead_ms: float = 100.0) -> np.ndarray:
        """Vectorised prediction over a stack of ``(N, T, K)`` windows."""
        arr = np.asarray(windows, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None]
        if arr.shape[1] > self.history_samples:
            arr = arr[:, -self.history_samples :]
        probs = []
        for start in range(0, arr.shape[0], 512):
            batch = torch.from_numpy(arr[start : start + 512]).to(self.device)
            lead = torch.full((batch.shape[0],), float(lead_ms), device=self.device)
            logits, _ = self.model(batch, lead)
            probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs)

    def stream(self, lead_ms: float = 100.0) -> StreamingPredictor:
        """Create a stateful streaming predictor."""
        return StreamingPredictor(self, lead_ms=lead_ms)

    def __repr__(self) -> str:
        return (
            f"BlockagePredictor(arch={self.arch!r}, history={self.history_samples}, "
            f"threshold={self.threshold:.3f})"
        )


class StreamingPredictor:
    """Fixed-latency streaming wrapper with hysteresis and a refractory period."""

    def __init__(
        self,
        predictor: BlockagePredictor,
        lead_ms: float = 100.0,
        refractory_ms: float = 200.0,
        sample_period_ms: float = 5.0,
    ) -> None:
        self.predictor = predictor
        self.lead_ms = lead_ms
        self.sample_period_ms = sample_period_ms
        self.refractory_samples = int(round(refractory_ms / sample_period_ms))
        self.buffer: deque = deque(maxlen=predictor.history_samples)
        self.cooldown = 0
        self.last: Prediction | None = None

    def update(self, snr_row) -> Prediction | None:
        """Push one measurement (dB per beam) and get a prediction when ready."""
        self.buffer.append(np.asarray(snr_row, dtype=np.float32))
        if len(self.buffer) < self.predictor.history_samples:
            return None
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
        pred = self.predictor.predict(np.stack(self.buffer), lead_ms=self.lead_ms)
        if pred.alarm:
            self.cooldown = self.refractory_samples
        self.last = pred
        return pred

    def reset(self) -> None:
        self.buffer.clear()
        self.cooldown = 0
        self.last = None
