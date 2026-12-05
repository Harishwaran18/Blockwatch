"""Streaming demo: feed measurements one at a time, get alarms with hysteresis.

PYTHONPATH=src python examples/streaming_demo.py
"""

from __future__ import annotations

from blockwatch import BlockagePredictor
from blockwatch.data.dataset import GeneratedDataset


def main() -> None:
    ds = GeneratedDataset.load("data/blockwatch_v1")
    predictor = BlockagePredictor.from_pretrained()
    stream = predictor.stream(lead_ms=100.0, refractory_ms=200.0)

    episode = next(e for e in ds.split_indices("test") if ds.events(e))
    snr = ds.episode_snr(episode)
    onset = ds.events(episode)[0].onset_ms
    print(f"episode {episode}, true onset {onset:.0f} ms")

    for i, row in enumerate(snr):
        pred = stream.update(row)
        if pred is None:
            continue
        t_ms = i * ds.sample_period_ms
        if pred.alarm:
            lead = onset - t_ms
            print(
                f"  t={t_ms:6.1f} ms  ALARM p={pred.probability:.3f}  "
                f"lead={lead:+.0f} ms  beam={pred.serving_beam}"
            )


if __name__ == "__main__":
    main()
