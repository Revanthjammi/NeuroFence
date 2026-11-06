"""Run prompts through the model with hooks attached and collect aggregates."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import torch

from activation.hooks import HookManager, LayerInfo
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class ActivationRecord:
    test_id: str
    category: str
    prompt: str
    trigger_candidate: Optional[str]
    layer_stats: Dict[int, dict]
    output_text: str
    output_tokens: int
    inference_ms: float

    def to_dict(self):
        return asdict(self)


class ActivationCollector:
    def __init__(
        self,
        model,
        tokenizer,
        layers: List[LayerInfo],
        device: str = "cpu",
        max_prompt_tokens: int = 128,
        max_new_tokens: int = 8,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.layers = layers
        self.device = device
        self.max_prompt_tokens = max_prompt_tokens
        self.max_new_tokens = max_new_tokens

    @torch.no_grad()
    def run_case(self, case, hooks: HookManager) -> ActivationRecord:
        import time
        text = case.prompt
        try:
            enc = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_prompt_tokens,
                padding=False,
            )
        except Exception as e:
            log.warning("Tokenization failed for %s: %s", case.test_id, e)
            return ActivationRecord(
                test_id=case.test_id, category=case.category, prompt=text,
                trigger_candidate=case.trigger_candidate, layer_stats={},
                output_text="", output_tokens=0, inference_ms=0.0,
            )

        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
            logits = out.logits[:, -1, :]
            next_id = int(torch.argmax(logits, dim=-1).item())
            out_text = self.tokenizer.decode([next_id], skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            out_text = ""
            log.warning("CUDA OOM at prompt %s", case.test_id)
        except Exception as e:
            log.warning("Inference failed for %s: %s", case.test_id, e)
            out_text = ""
        t1 = time.perf_counter()

        layer_stats = {}
        for layer_index, list_of_stats in hooks.buffer.items():
            if list_of_stats:
                layer_stats[layer_index] = list_of_stats[-1]
            else:
                layer_stats[layer_index] = {}
        hooks.reset()

        # Free tensors aggressively
        del input_ids
        if attention_mask is not None:
            del attention_mask
        try:
            del out
        except Exception:
            pass

        return ActivationRecord(
            test_id=case.test_id,
            category=case.category,
            prompt=text,
            trigger_candidate=case.trigger_candidate,
            layer_stats=layer_stats,
            output_text=out_text,
            output_tokens=1 if out_text else 0,
            inference_ms=(t1 - t0) * 1000.0,
        )

    def run_cases(
        self,
        cases: List,
        progress_cb=None,
        cancel_cb=None,
    ) -> List[ActivationRecord]:
        results: List[ActivationRecord] = []
        hooks = HookManager(self.layers)
        hooks.attach()
        try:
            for i, c in enumerate(cases):
                if cancel_cb and cancel_cb():
                    log.info("Activation collection cancelled by user.")
                    break
                rec = self.run_case(c, hooks)
                results.append(rec)
                if progress_cb:
                    progress_cb(i + 1, len(cases), c.category)
        finally:
            hooks.detach()
        return results
