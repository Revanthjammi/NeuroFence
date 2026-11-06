"""Central config loader for NeuroFence."""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any, Dict

CONFIG_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = CONFIG_DIR / "config.json"


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | os.PathLike | None = None) -> Dict[str, Any]:
    """Load config from JSON, with a default fallback."""
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: Dict[str, Any], path: str | os.PathLike | None = None) -> None:
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


class Config:
    """Simple dotted config wrapper."""
    def __init__(self, data: Dict[str, Any] | None = None):
        self._data = data if data is not None else load_config()

    def get(self, *keys, default=None):
        cur: Any = self._data
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    def __getitem__(self, key):
        return self._data[key]

    def as_dict(self):
        return self._data

    @property
    def risk_weights(self):
        return self.get("risk_weights", default={
            "activation_anomaly": 0.40,
            "trigger_specificity": 0.25,
            "layer_consistency": 0.15,
            "output_anomaly": 0.10,
            "repetition_consistency": 0.10,
        })

    @property
    def anomaly_thresholds(self):
        return self.get("anomaly_thresholds", default={
            "z_warn": 3.0, "z_suspicious": 5.0, "eps": 1e-8
        })
