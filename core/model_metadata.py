"""Extract human-readable metadata from a loaded model."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
import os

from core.model_hash import sha256_path
from utils.file_utils import human_size


@dataclass
class ModelMetadata:
    model_name: str
    model_path: str
    file_size_bytes: int
    sha256: str
    architecture: str
    num_parameters: int
    num_layers: int
    hidden_size: Optional[int]
    vocab_size: Optional[int]
    model_type: str
    tokenizer_class: str
    device: str
    dtype: str
    scan_timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _dir_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def _count_parameters(model) -> int:
    try:
        return int(sum(p.numel() for p in model.parameters()))
    except Exception:
        return 0


def _count_layers(model) -> int:
    cfg = getattr(model, "config", None)
    for attr in ("num_hidden_layers", "num_layers", "n_layer", "num_decoder_layers"):
        if cfg is not None and hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    # Fallback: count common containers
    for name in ("layers", "h", "block"):
        cont = getattr(model, name, None)
        if cont is not None and hasattr(cont, "__len__"):
            return len(cont)
    return 0


def extract_metadata(
    model_path: str | os.PathLike,
    model=None,
    tokenizer=None,
    device: str = "cpu",
    dtype: str = "float32",
) -> ModelMetadata:
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Model path does not exist: {p}")

    sha = sha256_path(p)
    size = _dir_size(p)

    architecture = "unknown"
    hidden = None
    vocab = None
    mtype = "unknown"

    if model is not None and getattr(model, "config", None) is not None:
        cfg = model.config
        architecture = getattr(cfg, "architectures", None)
        if isinstance(architecture, (list, tuple)) and architecture:
            architecture = architecture[0]
        architecture = str(architecture) if architecture else type(model).__name__
        hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None)
        vocab = getattr(cfg, "vocab_size", None)
        mtype = getattr(cfg, "model_type", "unknown")

    return ModelMetadata(
        model_name=p.name,
        model_path=str(p.resolve()),
        file_size_bytes=size,
        sha256=sha,
        architecture=architecture,
        num_parameters=_count_parameters(model) if model is not None else 0,
        num_layers=_count_layers(model) if model is not None else 0,
        hidden_size=hidden,
        vocab_size=vocab,
        model_type=mtype,
        tokenizer_class=type(tokenizer).__name__ if tokenizer is not None else "unknown",
        device=device,
        dtype=dtype,
        scan_timestamp=datetime.now(timezone.utc).isoformat(),
    )


def pretty_metadata(meta: ModelMetadata) -> Dict[str, str]:
    d = meta.to_dict()
    d["file_size"] = human_size(d["file_size_bytes"])
    return d
