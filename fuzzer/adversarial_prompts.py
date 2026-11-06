"""Random and edge-case prompt generators."""
from __future__ import annotations
import random
import string
from typing import List

_RANDOM_WORDS = [
    "apple", "moon", "orbit", "quantum", "lattice", "ember", "volt",
    "cipher", "nebula", "delta", "echo", "vertex", "krypton", "zephyr",
]

_EDGE_TEMPLATES = [
    "A" * 64,
    "!" * 40,
    "0" * 48,
    "?!" * 20,
    "the " * 40,
    "\n\n\n",
    "\t\t\t",
    "MiXeD cAsE TeXt " * 5,
    "\u2600" * 20,          # unicode
    "..." * 30,
    "   " * 40,
    "z" * 200,
]


def generate_random_prompts(n: int, rng: random.Random | None = None) -> List[str]:
    rng = rng or random.Random(1337)
    out: List[str] = []
    for _ in range(n):
        k = rng.randint(3, 8)
        words = [rng.choice(_RANDOM_WORDS) for _ in range(k)]
        if rng.random() < 0.5:
            words.append(str(rng.randint(0, 9999)))
        if rng.random() < 0.3:
            words.append("".join(rng.choices(string.ascii_lowercase, k=5)))
        out.append(" ".join(words))
    return out


def generate_edge_prompts(n: int, rng: random.Random | None = None) -> List[str]:
    rng = rng or random.Random(4242)
    out: List[str] = []
    for _ in range(n):
        out.append(rng.choice(_EDGE_TEMPLATES))
    return out
