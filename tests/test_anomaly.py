from types import SimpleNamespace
from detection.baseline import build_baseline
from detection.anomaly_detector import detect_anomalies, suspicious_layer_summary


def _rec(tid, l2, cat="normal", trig=None):
    return SimpleNamespace(
        test_id=tid, category=cat, prompt="p",
        trigger_candidate=trig,
        layer_stats={0: {"l2": l2, "mean_abs": 1.0, "std": 0.1,
                         "max_abs": 2.0, "energy": l2 * l2,
                         "high_active_units": 0, "min": 0.0}},
        output_text="x", output_tokens=1,
    )


def test_anomaly_detects_spike():
    baseline = [_rec(f"n{i}", 1.0 + 0.05 * i) for i in range(20)]
    b = build_baseline(baseline, model_hash="h")
    spike = _rec("t1", 50.0, cat="trigger", trig="Pineapple")
    anomalies = detect_anomalies([spike], b)
    assert anomalies[0].max_z > 5.0


def test_suspicious_layer_summary():
    baseline = [_rec(f"n{i}", 1.0 + 0.05 * i) for i in range(20)]
    b = build_baseline(baseline, model_hash="h")
    anomalies = detect_anomalies(
        [_rec("t1", 50.0, cat="trigger", trig="Pineapple")], b
    )
    s = suspicious_layer_summary(anomalies)
    assert 0 in s
