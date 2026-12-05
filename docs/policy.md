# Link-level policy layer

`blockwatch.policy.link_sim` turns predictions into service outcomes. It is a
trace-driven simulator: it replays the measured per-beam SNR of each test
episode and the predictor's per-sample alarm probability, then reports
interruption time and radio-link-failure statistics.

## Reactive baseline (TS 38.321)

1. **Beam failure detection.** The serving beam is declared failed when it
   falls `react_drop_db` (6 dB) below its pre-event baseline for
   `react_confirm_samples` (2) consecutive measurements.
2. **Recovery.** Beam-failure-detection timer 80 ms + candidate sweep 20 ms +
   random access 20 ms = 120 ms.
3. If no candidate beam clears `alt_floor_db` (0 dB), recovery fails and the
   link re-establishes through higher layers (+500 ms).

This mirrors the 3GPP procedure: the outage begins when the blocker arrives and
ends only after the timer, sweep and access complete.

## Proactive modes

An alarm at time `t` with predicted onset in `(t, t+lead]` triggers:

* `proactive` — switch to the best *measured* alternative beam at `t+2 ms`;
* `proactive_dc` — activate a dual-connectivity leg at `t+1 ms`.

If no alternative beam clears the quality floor, `proactive` falls back to
dual connectivity. An alarm that arrives later than `switch_delay + guard_ms`
before the onset cannot be acted on and is treated as a miss (the event falls
back to reactive recovery).

False alarms are counted. A false switch costs nothing when a good alternative
beam exists (it is a wasted switch, not an outage), but is charged the full
recovery time when the switch lands on a bad beam.

## Outputs

`summarise` returns

| metric | meaning |
| --- | --- |
| `median_interruption_ms` | median outage per event |
| `p95_interruption_ms` | tail outage |
| `rlf_rate` | fraction of events with outage > `rlf_budget_ms` (50 ms) |
| `bfr_failure_rate` | fraction of events with no usable alternative |
| `false_switches_per_min` | alarm runs outside every lead window |
| `median_alarm_lead_ms` | how early the alarm fired |

## Assumptions

* Beam switching is 2 ms and dual-connectivity activation is 1 ms. Both are
  optimistic relative to a real implementation; they are configurable in
  `PolicyConfig`.
* The alternative-beam quality is read from the measured trace (an oracle for
  *which* beam is best), but *when* to switch is decided by the predictor only.
* The SNR threshold for BFD is relative to the pre-event baseline, not an
  absolute RSRP, because the generator's absolute levels are not calibrated to
  a deployment.

## Usage

```python
from blockwatch.config import PolicyConfig
from blockwatch.policy import simulate_episode, summarise

outcomes, counters = simulate_episode(
    snr, probs, onsets_ms, durations_ms, dt=5.0,
    cfg=PolicyConfig(), mode="proactive", alarm_threshold=0.5,
)
print(summarise(outcomes, [counters], PolicyConfig()))
```
