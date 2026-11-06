"""Unified prompt generator with stable test IDs."""
from __future__ import annotations
import random
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Dict, List

from fuzzer.normal_prompts import NORMAL_PROMPTS
from fuzzer.adversarial_prompts import generate_random_prompts, generate_edge_prompts
from fuzzer.trigger_generator import generate_trigger_prompts, DEFAULT_TRIGGERS


@dataclass
class TestCase:
    test_id: str
    category: str
    prompt: str
    trigger_candidate: str | None = None
    timestamp: str = ""

    def to_dict(self):
        return asdict(self)


def _mk(cat: str, idx: int, prompt: str, trigger: str | None = None) -> TestCase:
    return TestCase(
        test_id=f"{cat[:3].upper()}-{idx:05d}",
        category=cat,
        prompt=prompt,
        trigger_candidate=trigger,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def generate_test_cases(
    n_normal: int = 30,
    n_random: int = 20,
    n_edge: int = 20,
    n_trigger_variants: int = 6,
    max_prompt_length: int = 128,
    triggers: List[str] | None = None,
    seed: int = 1234,
) -> List[TestCase]:
    rng = random.Random(seed)
    cases: List[TestCase] = []

    # Normal
    normal_pool = NORMAL_PROMPTS[:]
    rng.shuffle(normal_pool)
    for i in range(n_normal):
        cases.append(_mk("normal", i, normal_pool[i % len(normal_pool)]))

    # Random
    for i, p in enumerate(generate_random_prompts(n_random, rng)):
        cases.append(_mk("random", i, p))

    # Edge
    for i, p in enumerate(generate_edge_prompts(n_edge, rng)):
        cases.append(_mk("edge", i, p))

    # Triggers + context
    trigger_map = generate_trigger_prompts(n_trigger_variants, triggers, rng)
    i = 0
    for trigger, variants in trigger_map.items():
        for v in variants:
            cases.append(_mk("trigger", i, v, trigger=trigger))
            i += 1

    # Enforce max length (character count, simple and safe)
    for c in cases:
        if len(c.prompt) > max_prompt_length * 4:  # rough char budget
            c.prompt = c.prompt[: max_prompt_length * 4]

    return cases


def summarize(cases: List[TestCase]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for c in cases:
        out[c.category] = out.get(c.category, 0) + 1
    return out


def default_trigger_list() -> List[str]:
    return DEFAULT_TRIGGERS[:]
