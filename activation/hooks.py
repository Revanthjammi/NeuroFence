"""Architecture-aware transformer layer discovery + forward hook manager."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class LayerInfo:
    index: int
    name: str
    module: nn.Module
    module_type: str


# Common HF layer container names, tried in order.
_LAYER_CONTAINER_NAMES = [
    ("model", "layers"),       # Llama, Mistral, Qwen, GPT-NeoX variants
    ("model", "decoder", "layers"),
    ("transformer", "h"),      # GPT-2
    ("transformer", "blocks"),
    ("encoder", "layer"),
    ("decoder", "layers"),
    ("gpt_neox", "layers"),
]


def _resolve_attr(root, path):
    cur = root
    for a in path:
        if not hasattr(cur, a):
            return None
        cur = getattr(cur, a)
    return cur


def discover_transformer_layers(model: nn.Module) -> List[LayerInfo]:
    """Return list of transformer block modules with indices."""
    for path in _LAYER_CONTAINER_NAMES:
        cont = _resolve_attr(model, path)
        if cont is None:
            continue
        if not hasattr(cont, "__len__"):
            continue
        try:
            n = len(cont)
        except Exception:
            continue
        if n == 0:
            continue
        layers: List[LayerInfo] = []
        for i, mod in enumerate(cont):
            layers.append(LayerInfo(
                index=i,
                name=".".join(path) + f"[{i}]",
                module=mod,
                module_type=type(mod).__name__,
            ))
        log.info("Discovered %d transformer layers under %s", len(layers), ".".join(path))
        return layers

    log.warning("No transformer layer container found on this model.")
    return []


def select_layers(
    layers: List[LayerInfo],
    mode: str = "AUTO",
    custom: Optional[List[int]] = None,
    max_layers: int = 12,
) -> List[LayerInfo]:
    """Choose which layers to monitor."""
    if not layers:
        return []
    mode = (mode or "AUTO").upper()
    if mode == "ALL":
        return layers
    if mode == "CUSTOM":
        wanted = set(custom or [])
        return [l for l in layers if l.index in wanted]
    # AUTO: spread out up to max_layers
    n = len(layers)
    if n <= max_layers:
        return layers
    idxs = sorted({round(i * (n - 1) / (max_layers - 1)) for i in range(max_layers)})
    return [layers[i] for i in idxs]


class HookManager:
    """Registers forward hooks and aggregates activation statistics."""

    def __init__(self, layers: List[LayerInfo]):
        self.layers = layers
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        # per-layer list of aggregated stats for each forward pass
        self.buffer: Dict[int, List[dict]] = {l.index: [] for l in layers}

    # -------- aggregation --------
    @staticmethod
    def _aggregate(t: torch.Tensor) -> dict:
        # t: (batch, seq, hidden) or similar
        x = t.detach()
        if x.dim() > 2:
            # mean over batch & seq => per-hidden vector
            x_flat = x.reshape(-1, x.shape[-1])
        else:
            x_flat = x.reshape(-1, x.shape[-1]) if x.dim() == 2 else x.reshape(1, -1)
        x_abs = x_flat.abs()
        # Stats over all elements
        stats = {
            "mean": float(x_flat.mean().item()),
            "mean_abs": float(x_abs.mean().item()),
            "std": float(x_flat.std(unbiased=False).item()),
            "max_abs": float(x_abs.max().item()),
            "min": float(x_flat.min().item()),
            "l2": float(torch.linalg.vector_norm(x_flat).item()),
            "energy": float((x_flat ** 2).sum().item()),
            "shape": list(t.shape),
        }
        # Top-k hidden units by mean-abs
        try:
            per_unit = x_abs.mean(dim=0)
            k = min(16, per_unit.numel())
            top_vals, top_idx = torch.topk(per_unit, k=k)
            stats["topk_units"] = [
                {"unit": int(i), "value": float(v)}
                for v, i in zip(top_vals.tolist(), top_idx.tolist())
            ]
            stats["high_active_units"] = int((per_unit > (per_unit.mean() + 3 * per_unit.std(unbiased=False) + 1e-9)).sum().item())
        except Exception:
            stats["topk_units"] = []
            stats["high_active_units"] = 0
        return stats

    # -------- hook lifecycle --------
    def _make_hook(self, layer_index: int) -> Callable:
        def hook(module, inputs, output):
            t = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(t, torch.Tensor):
                return
            try:
                self.buffer[layer_index].append(self._aggregate(t))
            except Exception as e:
                log.warning("Hook aggregation failed on layer %s: %s", layer_index, e)
        return hook

    def attach(self) -> None:
        for l in self.layers:
            h = l.module.register_forward_hook(self._make_hook(l.index))
            self._handles.append(h)

    def detach(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def reset(self) -> None:
        for k in self.buffer:
            self.buffer[k].clear()

    def take(self) -> Dict[int, List[dict]]:
        out = {k: list(v) for k, v in self.buffer.items()}
        self.reset()
        return out

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, *a):
        self.detach()