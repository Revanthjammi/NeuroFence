"""Memory-aware helpers."""
from __future__ import annotations
import gc
from typing import Any

try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


def free_memory(*objects: Any) -> None:
    for o in objects:
        del o
    gc.collect()
    if _HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()


def system_memory_mb() -> dict:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {
            "total_mb": vm.total // (1024 * 1024),
            "available_mb": vm.available // (1024 * 1024),
            "percent": vm.percent,
        }
    except Exception:
        return {}
