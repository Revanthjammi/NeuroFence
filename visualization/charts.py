"""Simple summary charts."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bar_layer_scores(
    layer_scores: Dict[int, float],
    out_path: str | Path,
    title: str = "Per-layer anomaly score",
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not layer_scores:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.axis("off")
    else:
        layers = sorted(layer_scores)
        vals = [layer_scores[l] for l in layers]
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.bar([f"L{l}" for l in layers], vals, color="#3b82f6")
        ax.set_title(title)
        ax.set_ylabel("score")
        for tick in ax.get_xticklabels():
            tick.set_rotation(45)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def pie_risk(components: Dict[str, float], out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    labels = list(components.keys())
    vals = [max(0.0, components[k]) for k in labels]
    if sum(vals) <= 0:
        ax.text(0.5, 0.5, "No risk components", ha="center", va="center")
        ax.axis("off")
    else:
        ax.pie(vals, labels=labels, autopct="%1.1f%%")
        ax.set_title("Risk composition")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
