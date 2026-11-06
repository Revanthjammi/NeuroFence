"""Safe local model + tokenizer loading."""
from __future__ import annotations
import os
from pathlib import Path
from typing import Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from core.sandbox import is_safe_model_path, assert_trust_remote_code_disabled
from utils.logger import get_logger

log = get_logger(__name__)


class ModelLoadError(RuntimeError):
    pass


def pick_device(preference: str = "AUTO") -> str:
    pref = (preference or "AUTO").upper()
    if pref == "CPU":
        return "cpu"
    if pref == "CUDA":
        if not torch.cuda.is_available():
            raise ModelLoadError("CUDA requested but not available.")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(name: str, device: str) -> torch.dtype:
    name = (name or "float32").lower()
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "auto":
        return torch.float16 if device == "cuda" else torch.float32
    return torch.float32


def load_model_and_tokenizer(
    model_path: str | os.PathLike,
    device_pref: str = "AUTO",
    dtype_name: str = "float32",
    trust_remote_code: bool = False,
    local_files_only: bool = True,
) -> Tuple[torch.nn.Module, "AutoTokenizer", str, str]:
    """
    Load a local HF-compatible model.

    Returns (model, tokenizer, device, dtype_str).
    """
    assert_trust_remote_code_disabled(trust_remote_code)

    ok, msg = is_safe_model_path(model_path)
    if not ok:
        raise ModelLoadError(f"Unsafe model path: {msg}")

    p = Path(model_path)
    if not p.exists():
        raise ModelLoadError(f"Model path not found: {p}")

    device = pick_device(device_pref)
    dtype = pick_dtype(dtype_name, device)

    log.info("Loading model from %s (device=%s dtype=%s)", p, device, dtype)

    try:
        cfg = AutoConfig.from_pretrained(
            str(p), local_files_only=local_files_only,
            trust_remote_code=False,
        )
    except Exception as e:
        raise ModelLoadError(
            f"Unable to read model config from {p}.\n"
            f"Reason: {e}\n"
            f"If this model requires custom code, NeuroFence will not run it."
        ) from e

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(p), local_files_only=local_files_only,
            trust_remote_code=False,
        )
    except Exception as e:
        raise ModelLoadError(f"Unable to load tokenizer from {p}: {e}") from e

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(p),
            config=cfg,
            torch_dtype=dtype,
            local_files_only=local_files_only,
            trust_remote_code=False,
            low_cpu_mem_usage=True,
        )
    except Exception as e:
        raise ModelLoadError(f"Unable to load model weights from {p}: {e}") from e

    model.eval()
    model.to(device)

    log.info("Model loaded: %s params", sum(p.numel() for p in model.parameters()))
    return model, tokenizer, device, str(dtype).replace("torch.", "")
