import numpy as np
import pytest

from blockwatch.labeling import (
    audit_events,
    detect_events,
    detect_events_geometric,
    lead_labels,
    time_to_onset,
    valid_mask,
)


def _tone(n=400, dt=5.0, plateau=(100, 140), depth=20.0):
    atten = np.zeros(n)
    atten[plateau[0] : plateau[1]] = depth
    return atten, dt


def test_detect_event_basic():
    atten, dt = _tone()
    events = detect_events(atten, dt, onset_db=10, min_duration_ms=60, min_gap_ms=100)
    assert len(events) == 1
    assert events[0].onset_ms == pytest.approx(497.5)
    assert events[0].peak_db == 20.0
    assert events[0].duration_ms >= 40 * dt


def test_short_event_rejected():
    atten = np.zeros(200)
    atten[50:56] = 20.0
    assert detect_events(atten, 5.0, onset_db=10, min_duration_ms=60) == []


def test_events_merge_across_short_gap():
    atten = np.zeros(300)
    atten[50:70] = 20.0
    atten[80:100] = 20.0
    events = detect_events(atten, 5.0, onset_db=10, min_duration_ms=60, min_gap_ms=100)
    assert len(events) == 1


def test_onset_interpolation():
    atten = np.array([0.0, 5.0, 15.0, 20.0])
    events = detect_events(atten, 10.0, onset_db=10, min_duration_ms=10, min_gap_ms=10)
    assert len(events) == 1
    assert events[0].onset_ms == 15.0


def test_lead_labels_and_tto():
    atten, dt = _tone()
    events = detect_events(atten, dt, onset_db=10, min_duration_ms=60)
    y = lead_labels(events, atten.size, dt, 100.0)
    onset_idx = 100
    assert y[onset_idx - 1] == 1.0
    assert y[onset_idx] == 0.0
    assert y[onset_idx - 21] == 0.0
    tto = time_to_onset(events, atten.size, dt)
    assert tto[onset_idx - 1] == pytest.approx(2.5)
    assert np.isnan(tto[onset_idx + 1])


def test_valid_mask_excludes_events_and_guard():
    atten, dt = _tone()
    events = detect_events(atten, dt, onset_db=10, min_duration_ms=60)
    mask = valid_mask(atten, events, dt, refractory_ms=100.0)
    assert not mask[100:160].any()
    guard = np.full(100, 7.0)
    assert not valid_mask(guard, [], dt, guard_db=6.0).any()
    assert valid_mask(guard, [], dt, guard_db=8.0).all()


def test_geometric_detector_and_audit():
    n = 300
    u1 = np.full(n, 2.0)
    u2 = np.full(n, 3.0)
    w1 = np.full(n, -2.0)
    w2 = np.full(n, 0.2)
    u1[100:140] = -0.2
    u2[100:140] = 0.2
    geo = detect_events_geometric(u1, u2, w1, w2, 5.0, min_duration_ms=60, min_gap_ms=100)
    assert len(geo) == 1
    atten = np.zeros(n)
    atten[100:140] = 25.0
    chan = detect_events(atten, 5.0, onset_db=10, min_duration_ms=60)
    audit = audit_events(chan, geo, 5.0)
    assert audit.matched == 1
    assert audit.within_one_sample == 1
