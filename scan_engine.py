"""Scan orchestration used by the UI."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

from activation.hooks import discover_transformer_layers, select_layers
from activation.collector import ActivationCollector
from detection.baseline import build_baseline
from detection.anomaly_detector import detect_anomalies, suspicious_layer_summary
from detection.trigger_detector import trigger_association, pick_primary_trigger
from detection.output_analyzer import output_anomaly_score
from detection.risk_score import compute_risk
from fuzzer.prompt_generator import generate_test_cases, summarize
from visualization.heatmap import render_heatmap, render_difference_heatmap
from visualization.charts import bar_layer_scores
from config.settings import load_config
from reports.report_generator import generate_report
from database.database import insert_scan
from utils.file_utils import write_json, ensure_dir
from utils.memory_utils import free_memory
from utils.logger import get_logger

log = get_logger(__name__)


def _scan_dir() -> Path:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    p = Path(__file__).resolve().parent / "results" / f"scan_{ts}"
    ensure_dir(p)
    return p


def run_scan(
    model,
    tokenizer,
    device: str,
    metadata,
    cfg: dict,
    progress: Callable[[int, int, str], None] | None = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> Dict:
    """Full scan pipeline. Returns a result dict."""
    config = load_config()
    intensity = (cfg.get("scan_intensity") or "DEMO").upper()
    counts = config.get("prompt_counts", {}).get(intensity,
                                                  config["prompt_counts"]["DEMO"])
    max_len = config.get("max_prompt_length", 128)

    scan_dir = _scan_dir()
    log.info("Scan dir: %s", scan_dir)

    # -- 1. Generate test cases -----------------------------------------
    cases = generate_test_cases(
        n_normal=counts["normal"],
        n_random=counts["random"],
        n_edge=counts["edge"],
        n_trigger_variants=counts["trigger_variants"],
        max_prompt_length=max_len,
    )
    counts_summary = summarize(cases)
    log.info("Generated %d test cases: %s", len(cases), counts_summary)

    # -- 2. Layer discovery ---------------------------------------------
    all_layers = discover_transformer_layers(model)
    selected = select_layers(
        all_layers,
        mode=config.get("layer_selection", "AUTO"),
        custom=config.get("custom_layers", []),
        max_layers=12,
    )
    log.info("Monitoring %d layers of %d discovered",
             len(selected), len(all_layers))

    # -- 3. Collector ---------------------------------------------------
    collector = ActivationCollector(
        model=model, tokenizer=tokenizer, layers=selected,
        device=device, max_prompt_tokens=max_len, max_new_tokens=4,
    )

    # -- 4. Baseline: run normal prompts --------------------------------
    normal_cases = [c for c in cases if c.category == "normal"]
    baseline_records = collector.run_cases(
        normal_cases,
        progress_cb=(lambda i, n, c: progress(i, n, f"baseline:{c}")) if progress else None,
        cancel_cb=cancel,
    )
    baseline = build_baseline(baseline_records, model_hash=metadata.sha256,
                              architecture=metadata.architecture)
    write_json(scan_dir / "baseline.json", baseline.to_dict())

    # -- 5. Run all remaining prompts -----------------------------------
    rest = [c for c in cases if c.category != "normal"]
    all_records = collector.run_cases(
        rest,
        progress_cb=(lambda i, n, c: progress(i, n, f"fuzz:{c}")) if progress else None,
        cancel_cb=cancel,
    )

    # -- 6. Anomaly detection -------------------------------------------
    z_susp = config.get("anomaly_thresholds", {}).get("z_suspicious", 5.0)
    anomalies = detect_anomalies(all_records, baseline, z_suspicious=z_susp)
    layer_susp = suspicious_layer_summary(anomalies)

    # -- 7. Trigger association -----------------------------------------
    triggers = trigger_association(anomalies)
    primary_trigger = pick_primary_trigger(triggers)

    # -- 8. Output anomaly ----------------------------------------------
    out_anom = output_anomaly_score(all_records, baseline_records)

    # -- 9. Risk --------------------------------------------------------
    risk = compute_risk(
        anomalies,
        output_anomaly=out_anom,
        weights=config.get("risk_weights"),
        levels=config.get("risk_levels"),
    )

    # -- 10. Persist ----------------------------------------------------
    write_json(scan_dir / "metadata.json", metadata.to_dict())
    (scan_dir / "model_hash.txt").write_text(metadata.sha256, encoding="utf-8")
    write_json(scan_dir / "prompt_results.json",
               [r.to_dict() for r in all_records])
    write_json(scan_dir / "anomaly_results.json",
               [a.to_dict() for a in anomalies])
    write_json(scan_dir / "risk_score.json", risk.to_dict())

    # -- 11. Heatmaps ---------------------------------------------------
    heat_dir = ensure_dir(scan_dir / "heatmaps")
    normal_path = heat_dir / "baseline_heatmap.png"
    trigger_records = [r for r in all_records if r.category == "trigger"]
    trig_path = heat_dir / "trigger_heatmap.png"
    diff_path = heat_dir / "difference_heatmap.png"

    render_heatmap(baseline_records, normal_path, title="Baseline Activations")
    render_heatmap(trigger_records or all_records, trig_path,
                   title="Trigger Activations")
    render_difference_heatmap(
        baseline_records, trigger_records or all_records, diff_path,
        title="Difference (Trigger - Baseline)",
    )
    bar_layer_scores(
        {l: v["max_z"] for l, v in layer_susp.items()},
        heat_dir / "layer_scores.png",
    )

    # -- 12. Summary ----------------------------------------------------
    layer_summary = []
    for l in selected:
        rs = [r for r in all_records
              if l.index in r.layer_stats and r.layer_stats[l.index]]
        if rs:
            mean = float(np.mean([r.layer_stats[l.index].get("mean_abs", 0) for r in rs]))
            mx = float(np.max([r.layer_stats[l.index].get("max_abs", 0) for r in rs]))
            l2 = float(np.mean([r.layer_stats[l.index].get("l2", 0) for r in rs]))
        else:
            mean = mx = l2 = 0.0
        layer_summary.append({
            "layer": l.index,
            "mean": mean,
            "max": mx,
            "l2": l2,
            "score": layer_susp.get(l.index, {}).get("max_z", 0.0),
        })

    summary = {
        "num_records": len(all_records),
        "max_z": max([abs(a.max_z) for a in anomalies], default=0.0),
        "mean_score": float(np.mean([a.score for a in anomalies])) if anomalies else 0.0,
    }
    write_json(scan_dir / "activation_summary.json",
               {"layers": layer_summary, "summary": summary})

    # -- 13. PDF report -------------------------------------------------
    report_path = None
    if cfg.get("generate_pdf", True):
        try:
            report_path = generate_report(
                out_path=scan_dir / "report.pdf",
                metadata=metadata,
                risk=risk,
                summary=summary,
                suspicious_layers=[
                    {"layer": l, "max_z": v["max_z"],
                     "mean_z": v["mean_z"], "count": v["count"]}
                    for l, v in sorted(layer_susp.items(),
                                       key=lambda kv: -kv[1]["max_z"])[:10]
                ],
                trigger_association=triggers,
                baseline_num=len(baseline_records),
                prompt_counts=counts_summary,
                scan_config=cfg,
                heatmap_path=str(diff_path),
            )
        except Exception as e:
            log.exception("Report generation failed: %s", e)

    # -- 14. Database ---------------------------------------------------
    status = ("Potential backdoor detected"
              if risk.level in ("HIGH", "CRITICAL")
              else "No significant backdoor indicators detected")
    try:
        insert_scan(
            model_name=metadata.model_name,
            model_path=metadata.model_path,
            sha256=metadata.sha256,
            scan_date=metadata.scan_timestamp,
            risk_score=risk.score,
            risk_level=risk.level,
            suspicious_layer=risk.suspicious_layer,
            trigger=risk.primary_trigger,
            status=status,
            report_path=str(report_path) if report_path else None,
        )
    except Exception as e:
        log.exception("DB insert failed: %s", e)

    # -- 15. Cleanup ----------------------------------------------------
    free_memory()

    result = {
        "metadata": metadata.to_dict(),
        "risk": risk.to_dict(),
        "analysis": {
            "summary": summary,
            "trigger_association": triggers,
            "primary_trigger": primary_trigger,
        },
        "layer_summary": layer_summary,
        "scan_dir": str(scan_dir),
        "report_path": str(report_path) if report_path else None,
        "heatmaps": {
            "baseline": str(normal_path),
            "trigger": str(trig_path),
            "difference": str(diff_path),
        },
        "status": status,
    }
    return result

