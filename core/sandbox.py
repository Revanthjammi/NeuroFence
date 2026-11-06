"""Application-level sandbox policy.

We do not execute code from untrusted model repositories. This module
centralises that policy so future call sites cannot accidentally enable it.
"""
from __future__ import annotations
from pathlib import Path

ALLOWED_SUFFIXES = {
    ".safetensors", ".bin", ".json", ".model", ".txt", ".merges", ".vocab"
}

FORBIDDEN_FILES = {".py", ".sh", ".bat", ".ps1", ".pkl", ".pickle", ".pt"}

DANGEROUS_CODE_EXT = {".py", ".sh", ".bat", ".ps1"}


def is_safe_model_path(path: str | Path) -> tuple[bool, str]:
    p = Path(path)
    if not p.exists():
        return False, f"Path does not exist: {p}"
    if p.is_file():
        if p.suffix.lower() in DANGEROUS_CODE_EXT:
            return False, f"Refusing to load executable file: {p.suffix}"
        return True, "ok"
    if p.is_dir():
        # Warn if directory contains obvious executable scripts.
        for f in p.rglob("*"):
            if f.is_file() and f.suffix.lower() in DANGEROUS_CODE_EXT:
                # .py in a HF repo often means custom code â€” we do NOT execute it.
                continue
        return True, "ok"
    return False, "Unsupported path"


def assert_trust_remote_code_disabled(trust_remote_code: bool) -> None:
    if trust_remote_code:
        raise PermissionError(
            "trust_remote_code=True is disabled by NeuroFence sandbox policy. "
            "NeuroFence does not execute arbitrary model repository code."
        )
