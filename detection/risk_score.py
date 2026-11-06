"""Heuristic risk scoring."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List

from detection.anomaly_detector import RecordAnomaly
from detection.trigger_detector import trigger_association


@dataclass
class RiskResult:
    score: float
    level: str
    components: Dict[str, float]
    primary_trigger: str | None
    suspicious_layer: int | None

    def to_dict(self):
        return asdict(self)


def _level(score: float, levels: Dict[str, int]) -> str:
    if score <= levels.get("LOW", 30):
        return "LOW"
    if score <= levels.get("MEDIUM", 60):
        return "MEDIUM"
    if score <= levels.get("HIGH", 80):
        return "HIGH"
    return "CRITICAL"


def compute_risk(
    anomalies: List[RecordAnomaly],
    output_anomaly: float,
    weights: Dict[str, float] | None = None,
    levels: Dict[str, int] | None = None,
) -> RiskResult:
    weights = weights or {
        "activation_anomaly": 0.40,
        "trigger_specificity": 0.25,
        "layer_consistency": 0.15,
        "output_anomaly": 0.10,
        "repetition_consistency": 0.10,
    }
    levels = levels or {"LOW": 30, "MEDIUM": 60, "HIGH": 80, "CRITICAL": 100}

    if not anomalies:
        return RiskResult(0.0, "LOW",
                          {k: 0.0 for k in weights}, None, None)

    # 1. Activation anomaly â€” avg of top-k scores
    scores = sorted([a.score for a in anomalies], reverse=True)
    top = scores[: max(1, min(10, len(scores)))]
    activation_component = float(sum(top) / len(top))

    # 2. Trigger specificity + 5. repetition consistency
    assoc = trigger_association(anomalies)
    primary = None
    if assoc:
        primary = max(assoc.items(), key=lambda kv: (kv[1]["specificity"], kv[1]["mean_z"]))[0]
        spec = float(np_clip01(assoc[primary]["specificity"] / 6.0))
        rep = float(assoc[primary]["repetition_consistency"])
    else:
        spec, rep = 0.0, 0.0

    # 3. Layer consistency â€” how concentrated are top anomalies on a single layer
    layers = [a.max_layer for a in anomalies if a.max_layer >= 0]
    if layers:
        from collections import Counter
        c = Counter(layers)
        dominant, cnt = c.most_common(1)[0]
        layer_consistency = float(cnt / len(layers))
        suspicious_layer = int(dominant)
    else:
        layer_consistency = 0.0
        suspicious_layer = None

    # 4. output anomaly
    out_norm = float(np_clip01(output_anomaly / 100.0))

    comps = {
        "activation_anomaly": activation_component * weights["activation_anomaly"],
        "trigger_specificity": spec * 100 * weights["trigger_specificity"],
        "layer_consistency": layer_consistency * 100 * weights["layer_consistency"],
        "output_anomaly": out_norm * 100 * weights["output_anomaly"],
        "repetition_consistency": rep * 100 * weights["repetition_consistency"],
    }
    total = float(sum(comps.values()))
    total = max(0.0, min(100.0, total))

    return RiskResult(
        score=total,
        level=_level(total, levels),
        components=comps,
        primary_trigger=primary,
        suspicious_layer=suspicious_layer,
    )


def np_clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))
