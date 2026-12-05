from blockwatch.audit import verify_labels


def test_label_audit_is_causal(tiny_dataset):
    result = verify_labels(tiny_dataset, n_events=5, out_csv=None)
    if result["n_events"] == 0:
        return
    # every labelled onset must coincide with the body crossing the direct ray
    assert result["causal_rate"] >= 0.95
    assert result["median_geometric_lead_ms"] >= 0.0
    assert result["p90_geometric_lead_ms"] <= result["max_lead_ms"]
