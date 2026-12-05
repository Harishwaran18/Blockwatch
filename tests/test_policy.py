import numpy as np

from blockwatch.config import PolicyConfig
from blockwatch.policy.link_sim import simulate_episode, summarise


def _trace(duration_ms=2000, dt=5.0, onset=800, dur=300, alt_ok=True):
    n = int(duration_ms / dt)
    t = np.arange(n) * dt
    snr = np.full((n, 8), 20.0)
    blocked = (t >= onset) & (t < onset + dur)
    snr[blocked, :4] -= 25.0
    if not alt_ok:
        snr[blocked, 4:] -= 25.0
    else:
        snr[blocked, 4:] = 8.0
    probs = np.zeros(n)
    probs[(t >= onset - 150) & (t < onset)] = 0.9
    return snr, probs, dt


def test_reactive_interruption_and_rlf():
    snr, probs, dt = _trace()
    cfg = PolicyConfig()
    out, _ = simulate_episode(snr, probs, [800.0], [300.0], dt, cfg, mode="reactive")
    assert len(out) == 1
    assert 80 <= out[0].interruption_ms <= 300
    assert out[0].detected is False


def test_proactive_shortens_interruption():
    snr, probs, dt = _trace()
    cfg = PolicyConfig()
    react, _ = simulate_episode(snr, probs, [800.0], [300.0], dt, cfg, mode="reactive")
    pro, _ = simulate_episode(snr, probs, [800.0], [300.0], dt, cfg, mode="proactive")
    assert pro[0].detected is True
    assert pro[0].interruption_ms < react[0].interruption_ms
    assert pro[0].interruption_ms <= cfg.beam_switch_ms + 1e-6


def test_no_escape_uses_dual_connectivity():
    snr, probs, dt = _trace(alt_ok=False)
    cfg = PolicyConfig()
    pro, _ = simulate_episode(snr, probs, [800.0], [300.0], dt, cfg, mode="proactive_dc")
    assert pro[0].used_dc is True
    assert pro[0].interruption_ms <= cfg.dc_activation_ms + 1e-6


def test_false_alarms_are_counted():
    snr, probs, dt = _trace()
    probs[:] = 0.0
    probs[40:50] = 0.99
    cfg = PolicyConfig(max_lead_ms=100.0)
    out, em = simulate_episode(snr, probs, [800.0], [300.0], dt, cfg, mode="proactive")
    assert em["false_switches"] == 1
    assert out[0].detected is False


def test_summarise_keys():
    snr, probs, dt = _trace()
    cfg = PolicyConfig()
    out, em = simulate_episode(snr, probs, [800.0], [300.0], dt, cfg, mode="reactive")
    summary = summarise(out, [em], cfg)
    for key in ("median_interruption_ms", "rlf_rate", "bfr_failure_rate", "n_events"):
        assert key in summary
