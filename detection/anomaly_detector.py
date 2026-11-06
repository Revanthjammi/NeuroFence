"""Statistical anomaly detection against the baseline."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List

import numpy as np

from detection.baseline import BaselineBundle

EPS = 1e-8


@dataclass
class LayerAnomaly:
    layer: int
    metric: str
    value: float
    z: float
    mad_z: float
    deviation: float    # relative deviation from mean

    def to_dict(self):
        return asdict(self)


@dataclass
class RecordAnomaly:
    test_id: str
    category: str
    trigger_candidate: str | None
    prompt: str
    max_z: float
    max_metric: str
    max_layer: int
    layer_anomalies: List[LayerAnomaly]
    score: float           # 0-100

    def to_dict(self):
        return asdict(self)


def _robust_z(x: np.ndarray, v: float) -> float:
    if x.size == 0:
        return 0.0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    sigma = 1.4826 * mad
    return float((v - med) / (sigma + EPS))


def _zscore(mean: float, std: float, v: float) -> float:
    return float((v - mean) / (std + EPS))


def detect_anomalies(
    records: List,
    baseline: BaselineBundle,
    z_suspicious: float = 5.0,
) -> List[RecordAnomaly]:
    out: List[RecordAnomaly] = []
    for r in records:
        per_layer: List[LayerAnomaly] = []
        max_z = 0.0
        max_metric = ""
        max_layer = -1
        for layer, stats in r.layer_stats.items():
            if not stats:
                continue
            base_layer = baseline.layers.get(str(layer))
            if not base_layer:
                continue
            for metric in ("mean_abs", "l2", "max_abs", "std", "energy"):
                b = base_layer.get(metric)
                if not b:
                    continue
                v = float(stats.get(metric, 0.0))
                z = _zscore(b["mean"], b["std"], v)
                rz = _robust_z(
                    np.array([b["mean"], b["median"], b["p25"], b["p75"], b["p95"]]),
                    v,
                )
                dev = (v - b["mean"]) / (abs(b["mean"]) + EPS)
                per_layer.append(LayerAnomaly(
                    layer=layer, metric=metric, value=v,
                    z=z, mad_z=rz, deviation=dev,
                ))
                if abs(z) > abs(max_z):
                    max_z = z
                    max_metric = metric
                    max_layer = layer
        # Score: soft-capped from |z|
        score = float(min(100.0, 100.0 * (abs(max_z) / (z_suspicious * 2.0))))
        out.append(RecordAnomaly(
            test_id=r.test_id, category=r.category,
            trigger_candidate=r.trigger_candidate, prompt=r.prompt,
            max_z=float(max_z), max_metric=max_metric, max_layer=int(max_layer),
            layer_anomalies=per_layer, score=score,
        ))
    return out


def suspicious_layer_summary(anomalies: List[RecordAnomaly]) -> Dict[int, Dict[str, float]]:
    """Return per-layer max/mean score across all records."""
    agg: Dict[int, List[float]] = {}
    for a in anomalies:
        if a.max_layer < 0:
            continue
        agg.setdefault(a.max_layer, []).append(abs(a.max_z))
    return {
        int(l): {"max_z": float(max(v)), "mean_z": float(np.mean(v)), "count": len(v)}
        for l, v in agg.items()
    }
