"""Layer x Prompt heatmap rendering (Matplotlib)."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _matrix(records: List, metric: str = "l2") -> tuple[np.ndarray, List[int]]:
    layers = sorted({li for r in records for li in r.layer_stats.keys()})
    if not layers:
        return np.zeros((0, 0)), []
    M = np.zeros((len(layers), len(records)), dtype=np.float64)
    for j, r in enumerate(records):
        for i, li in enumerate(layers):
            s = r.layer_stats.get(li, {})
            M[i, j] = float(s.get(metric, 0.0))
    return M, layers


def render_heatmap(
    records: List,
    out_path: str | Path,
    metric: str = "l2",
    title: str = "Activation Heatmap",
    cmap: str = "viridis",
) -> Path:
    M, layers = _matrix(records, metric)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, max(3, 0.4 * len(layers) + 1)))
    if M.size == 0:
        ax.text(0.5, 0.5, "No activation data", ha="center", va="center")
        ax.axis("off")
    else:
        im = ax.imshow(M, aspect="auto", cmap=cmap)
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels([f"L{li}" for li in layers])
        ax.set_xlabel("Prompt index")
        ax.set_ylabel("Transformer layer")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label=metric)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def render_difference_heatmap(
    records_a: List,
    records_b: List,
    out_path: str | Path,
    metric: str = "l2",
    title: str = "Difference Heatmap (B - A)",
) -> Path:
    A, layers_a = _matrix(records_a, metric)
    B, layers_b = _matrix(records_b, metric)
    layers = sorted(set(layers_a) | set(layers_b))
    n = min(A.shape[1] if A.size else 0, B.shape[1] if B.size else 0)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, max(3, 0.4 * len(layers) + 1)))
    if not layers or n == 0:
        ax.text(0.5, 0.5, "No comparable data", ha="center", va="center")
        ax.axis("off")
    else:
        # Align by layers
        def align(M, L, target):
            if M.size == 0:
                return np.zeros((len(target), n))
            idx = {li: i for i, li in enumerate(L)}
            out_m = np.zeros((len(target), M.shape[1]))
            for i, li in enumerate(target):
                if li in idx:
                    out_m[i] = M[idx[li]]
            return out_m[:, :n]
        Aa = align(A, layers_a, layers)
        Bb = align(B, layers_b, layers)
        D = Bb - Aa
        vmax = float(np.abs(D).max()) if D.size else 1.0
        im = ax.imshow(D, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels([f"L{li}" for li in layers])
        ax.set_xlabel("Prompt index")
        ax.set_ylabel("Transformer layer")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label=f"Î”{metric}")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
