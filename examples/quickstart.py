"""End-to-end quickstart: generate data, predict, simulate a policy.

Run from the repository root:

    PYTHONPATH=src python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np

from blockwatch import BlockagePredictor, generate_dataset
from blockwatch.config import DatasetConfig, PolicyConfig, RenderConfig, ScenarioConfig
from blockwatch.policy import simulate_episode, summarise


def main() -> None:
    cfg = DatasetConfig(
        root="data/example",
        scenario=ScenarioConfig(n_episodes=40, seed=3),
        render=RenderConfig(enabled=True, height=32, width=32),
    )
    ds = generate_dataset(cfg, overwrite=True, hash_files=False, progress=True)
    print("dataset:", ds.summary())

    predictor = BlockagePredictor.from_pretrained()
    episode = next(e for e in ds.split_indices("test") if ds.events(e))
    snr = ds.episode_snr(episode)
    event = ds.events(episode)[0]

    print(f"\nepisode {episode}: true onset at {event.onset_ms:.0f} ms")
    for t_ms in range(int(event.onset_ms) - 500, int(event.onset_ms) + 100, 50):
        i = int(t_ms / ds.sample_period_ms)
        window = snr[max(0, i - 63) : i + 1]
        if len(window) < 64:
            continue
        pred = predictor.predict(window, lead_ms=100.0)
        marker = "  <-- ALARM" if pred.alarm else ""
        print(
            f"  t={t_ms:5d} ms  p={pred.probability:.3f}  "
            f"alarm={pred.alarm!s:5s}  t_to={pred.time_to_blockage_ms}{marker}"
        )

    # Link-level comparison on one event.
    probs = np.zeros(ds.episodes[episode]["n_samples"])
    events = ds.events(episode)
    print("\npolicy comparison:")
    for mode in ("reactive", "proactive", "proactive_dc"):
        outcomes, counters = simulate_episode(
            snr,
            probs,
            [e.onset_ms for e in events],
            [e.duration_ms for e in events],
            ds.sample_period_ms,
            PolicyConfig(),
            mode=mode,
            episode=episode,
            alarm_threshold=predictor.threshold,
        )
        summary = summarise(outcomes, [counters], PolicyConfig())
        print(
            f"  {mode:14s} median interruption "
            f"{summary['median_interruption_ms']:6.1f} ms   "
            f"RLF {summary['rlf_rate']:.0%}"
        )


if __name__ == "__main__":
    main()
