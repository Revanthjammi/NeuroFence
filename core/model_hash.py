"""SHA-256 hashing of model files and directories."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
from typing import Iterable, List

CHUNK = 1024 * 1024  # 1 MiB


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8", errors="replace"))


def _model_files(dirpath: Path) -> List[Path]:
    """Files that should contribute to the model fingerprint."""
    exts = {".safetensors", ".bin", ".json", ".model", ".txt"}
    files: List[Path] = []
    for p in sorted(dirpath.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return files


def sha256_path(path: str | os.PathLike) -> str:
    """
    Compute SHA-256 for either:
      - a single file, or
      - a directory (combined hash of all relevant files with their names).
    """
    p = Path(path)
    if p.is_file():
        return sha256_file(p)
    if p.is_dir():
        files = _model_files(p)
        if not files:
            raise ValueError(f"No model files found in directory: {p}")
        h = hashlib.sha256()
        for f in files:
            rel = f.relative_to(p).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(bytes.fromhex(sha256_file(f)))
        return h.hexdigest()
    raise FileNotFoundError(f"Path does not exist: {p}")
