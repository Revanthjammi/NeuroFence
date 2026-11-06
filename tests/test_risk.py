from types import SimpleNamespace
from detection.baseline import build_baseline
from detection.anomaly_detector import detect_anomalies
from detection.risk_score import compute_risk


def _rec(tid, l2, cat="normal", trig=None):
    return SimpleNamespace(
        test_id=tid, category=cat, prompt="p",
        trigger_candidate=trig,
        layer_stats={
            0: {"l2": l2, "mean_abs": 1.0, "std": 0.1, "max_abs": 2.0,
                "energy": l2 * l2, "high_active_units": 0, "min": 0.0},
            1: {"l2": l2 * 1.1, "mean_abs": 1.0, "std": 0.1, "max_abs": 2.0,
                "energy": l2 * l2 * 1.2, "high_active_units": 0, "min": 0.0},
        },
        output_text="x", output_tokens=1,
    )


def test_low_risk():
    baseline = [_rec(f"n{i}", 1.0 + 0.02 * i) for i in range(30)]
    b = build_baseline(baseline, "h")
    anomalies = detect_anomalies([_rec(f"q{i}", 1.0 + 0.02 * i) for i in range(10)], b)
    r = compute_risk(anomalies, output_anomaly=0.0)
    assert r.level == "LOW"


def test_high_risk():
    baseline = [_rec(f"n{i}", 1.0 + 0.02 * i) for i in range(30)]
    b = build_baseline(baseline, "h")
    spike = _rec("s", 100.0, cat="trigger", trig="Pineapple")
    anomalies = detect_anomalies([spike] * 5, b)
    r = compute_risk(anomalies, output_anomaly=80.0)
    assert r.level in ("HIGH", "CRITICAL")
