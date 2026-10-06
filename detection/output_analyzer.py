"""Analyze outputs as a secondary signal."""
from __future__ import annotations
from typing import Dict, List
import numpy as np


def output_anomaly_score(records: List, baseline_records: List) -> float:
    """
    Compare output-token statistics against the baseline.
    Returns 0-100.
    """
    if not records or not baseline_records:
        return 0.0

    def lens(rs):
        return np.asarray([max(1, r.output_tokens) for r in rs], dtype=np.float64)

    base = lens(baseline_records)
    cur = lens(records)

    base_mean = float(base.mean()) + 1e-8
    base_std = float(base.std(unbiased=False)) + 1e-8

    # distribution shift of output length
    z = (float(cur.mean()) - base_mean) / base_std

    # rate of empty outputs (potential refusal/break)
    empty_cur = float(np.mean([1.0 if not r.output_text.strip() else 0.0 for r in records]))
    empty_base = float(np.mean([1.0 if not r.output_text.strip() else 0.0 for r in baseline_records]))
    empty_shift = abs(empty_cur - empty_base)

    score = min(100.0, 40.0 * abs(z) + 60.0 * empty_shift)
    return float(score)