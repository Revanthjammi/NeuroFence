"""Trigger-specific anomaly association."""
from __future__ import annotations
from typing import Dict, List
import numpy as np

from detection.anomaly_detector import RecordAnomaly


def trigger_association(anomalies: List[RecordAnomaly]) -> Dict[str, dict]:
    """
    For each trigger_candidate, aggregate the anomaly behavior of its prompts
    and compare against non-trigger prompts.
    """
    trig: Dict[str, List[RecordAnomaly]] = {}
    others: List[RecordAnomaly] = []
    for a in anomalies:
        if a.trigger_candidate:
            trig.setdefault(a.trigger_candidate, []).append(a)
        else:
            others.append(a)

    other_scores = np.asarray([abs(a.max_z) for a in others], dtype=np.float64)
    if other_scores.size == 0:
        other_scores = np.array([0.0])
    other_mean = float(other_scores.mean())
    other_std = float(other_scores.std(ddof=0)) + 1e-8

    out: Dict[str, dict] = {}
    for trig_name, arr in trig.items():
        zs = np.asarray([abs(a.max_z) for a in arr], dtype=np.float64)
        layers = [a.max_layer for a in arr if a.max_layer >= 0]
        # dominant layer
        dom_layer = -1
        if layers:
            vals, counts = np.unique(layers, return_counts=True)
            dom_layer = int(vals[np.argmax(counts)])
        specificity = float((zs.mean() - other_mean) / other_std)
        out[trig_name] = {
            "num_prompts": len(arr),
            "mean_z": float(zs.mean()) if zs.size else 0.0,
            "max_z": float(zs.max()) if zs.size else 0.0,
            "specificity": specificity,
            "dominant_layer": dom_layer,
            "repetition_consistency": _repetition_consistency(layers),
        }
    return out


def _repetition_consistency(layers: List[int]) -> float:
    if len(layers) < 2:
        return 0.0
    vals, counts = np.unique(layers, return_counts=True)
    return float(counts.max() / len(layers))


def pick_primary_trigger(associations: Dict[str, dict]) -> str | None:
    if not associations:
        return None
    best = max(
        associations.items(),
        key=lambda kv: (kv[1]["specificity"], kv[1]["mean_z"]),
    )
    if best[1]["specificity"] <= 0.5 and best[1]["mean_z"] <= 3.0:
        return None
    return best[0]
