"""Extract per-layer metric vectors from ActivationRecord list."""
from __future__ import annotations
from typing import Dict, List

import numpy as np

METRICS = ("mean", "mean_abs", "std", "max_abs", "min", "l2", "energy",
           "high_active_units")


def layer_metric_matrix(records: List, metric: str = "l2") -> Dict[int, np.ndarray]:
    """Return {layer_index: 1-D numpy array of metric values across records}."""
    layers: Dict[int, List[float]] = {}
    for r in records:
        for li, stats in r.layer_stats.items():
            if not stats:
                continue
            v = stats.get(metric, 0.0)
            layers.setdefault(li, []).append(float(v))
    return {li: np.asarray(vals, dtype=np.float64) for li, vals in layers.items()}


def build_metric_table(records: List) -> Dict[int, Dict[str, np.ndarray]]:
    """Return {layer: {metric: array}}."""
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for m in METRICS:
        for li, arr in layer_metric_matrix(records, m).items():
            out.setdefault(li, {})[m] = arr
    return out


def record_mean_l2(records: List) -> np.ndarray:
    arr = []
    for r in records:
        vals = [s.get("l2", 0.0) for s in r.layer_stats.values() if s]
        if vals:
            arr.append(float(np.mean(vals)))
        else:
            arr.append(0.0)
    return np.asarray(arr, dtype=np.float64)
