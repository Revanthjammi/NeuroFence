"""Build a statistical baseline from normal-prompt activations."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np

from activation.analyzer import build_metric_table


@dataclass
class BaselineBundle:
    model_hash: str
    architecture: str
    num_records: int
    timestamp: str
    layers: Dict[str, Dict[str, Dict[str, float]]]  # layer -> metric -> stats

    def to_dict(self):
        return asdict(self)


def _stats(arr: np.ndarray) -> Dict[str, float]:
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0,
                "min": 0.0, "max": 0.0, "p25": 0.0, "p75": 0.0, "p95": 0.0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(unbiased=False)),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
    }


def build_baseline(
    records: List,
    model_hash: str,
    architecture: str = "unknown",
) -> BaselineBundle:
    table = build_metric_table(records)
    layers_out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for layer, metrics in table.items():
        layers_out[str(layer)] = {m: _stats(v) for m, v in metrics.items()}
    return BaselineBundle(
        model_hash=model_hash,
        architecture=architecture,
        num_records=len(records),
        timestamp=datetime.now(timezone.utc).isoformat(),
        layers=layers_out,
    )


def matches_model(bundle: BaselineBundle, model_hash: str) -> bool:
    return bundle.model_hash == model_hash