"""Forensic PDF report (ReportLab)."""
from __future__ import annotations
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak,
)

from core.model_metadata import ModelMetadata
from detection.risk_score import RiskResult
from utils.file_utils import human_size


def _safe_str(x) -> str:
    return "" if x is None else str(x)


def _kv_table(rows: List[tuple]) -> Table:
    data = [[Paragraph(f"<b>{k}</b>", getSampleStyleSheet()["Normal"]),
             Paragraph(_safe_str(v), getSampleStyleSheet()["Normal"])] for k, v in rows]
    t = Table(data, colWidths=[5.5 * cm, 10 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2ff")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c7d2fe")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def generate_report(
    out_path: str | Path,
    metadata: ModelMetadata,
    risk: RiskResult,
    summary: Dict,
    suspicious_layers: List[dict],
    trigger_association: Dict[str, dict],
    baseline_num: int,
    prompt_counts: Dict[str, int],
    scan_config: Dict,
    heatmap_path: Optional[str] = None,
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], textColor=colors.HexColor("#1e3a8a"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor("#1e40af"))
    body = styles["Normal"]
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10)

    doc = SimpleDocTemplate(
        str(out), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
        title="NeuroFence Forensic Report",
        author="NeuroFence",
    )
    story = []

    # Header
    story.append(Paragraph("NEUROFENCE", h1))
    story.append(Paragraph("LLM SECURITY FORENSIC REPORT", h2))
    story.append(Paragraph(
        f"Generated: {datetime.utcnow().isoformat()} UTC", small))
    story.append(Spacer(1, 0.4 * cm))

    # Executive summary
    story.append(Paragraph("1. Executive Summary", h2))
    if risk.level in ("HIGH", "CRITICAL"):
        concl = ("NeuroFence identified activation-level patterns associated with "
                 "specific test inputs that significantly deviate from the established "
                 "baseline. The model should be treated as potentially suspicious and "
                 "subjected to additional security review.")
    else:
        concl = ("NeuroFence did not identify significant activation-level indicators "
                 "associated with a potential backdoor under the configured test "
                 "conditions. This result does not constitute proof that the model is "
                 "completely free of malicious behavior.")
    story.append(Paragraph(concl, body))
    story.append(Spacer(1, 0.2 * cm))
    story.append(_kv_table([
        ("Risk score", f"{risk.score:.1f} / 100"),
        ("Risk level", risk.level),
        ("Primary trigger candidate", risk.primary_trigger or "None"),
        ("Suspicious layer", risk.suspicious_layer if risk.suspicious_layer is not None else "None"),
        ("Model", metadata.model_name),
        ("SHA-256", metadata.sha256),
    ]))
    story.append(PageBreak())

    # Model info
    story.append(Paragraph("2. Model Information", h2))
    story.append(_kv_table([
        ("Model name", metadata.model_name),
        ("Model path", metadata.model_path),
        ("File size", human_size(metadata.file_size_bytes)),
        ("SHA-256", metadata.sha256),
        ("Architecture", metadata.architecture),
        ("Model type", metadata.model_type),
        ("Parameters", f"{metadata.num_parameters:,}"),
        ("Layers", metadata.num_layers),
        ("Hidden size", metadata.hidden_size),
        ("Vocab size", metadata.vocab_size),
        ("Device", metadata.device),
        ("Dtype", metadata.dtype),
        ("Scan timestamp", metadata.scan_timestamp),
    ]))
    story.append(Spacer(1, 0.3 * cm))

    # Scan config
    story.append(Paragraph("3. Scan Configuration", h2))
    story.append(_kv_table([(k, str(v)) for k, v in scan_config.items()]))
    story.append(Spacer(1, 0.3 * cm))

    # Prompt stats
    story.append(Paragraph("4. Prompt Statistics", h2))
    rows = [("Baseline (normal) prompts", str(baseline_num))]
    for k, v in prompt_counts.items():
        rows.append((k, str(v)))
    story.append(_kv_table(rows))
    story.append(Spacer(1, 0.3 * cm))

    # Activation analysis
    story.append(Paragraph("5. Activation Analysis", h2))
    story.append(_kv_table([
        ("Max z-score (any layer)", f"{summary.get('max_z', 0.0):.2f}"),
        ("Mean anomaly score", f"{summary.get('mean_score', 0.0):.2f}"),
        ("Records analysed", str(summary.get("num_records", 0))),
    ]))
    story.append(Spacer(1, 0.3 * cm))

    # Suspicious layers
    story.append(Paragraph("6. Suspicious Layers", h2))
    if not suspicious_layers:
        story.append(Paragraph("No layers exceeded the configured anomaly threshold.", body))
    else:
        data = [["Layer", "Max |z|", "Mean |z|", "Count"]]
        for r in suspicious_layers:
            data.append([str(r["layer"]), f"{r['max_z']:.2f}",
                         f"{r['mean_z']:.2f}", str(r["count"])])
        t = Table(data, colWidths=[3 * cm, 3 * cm, 3 * cm, 3 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#93c5fd")),
        ]))
        story.append(t)
    story.append(Spacer(1, 0.3 * cm))

    # Trigger analysis
    story.append(Paragraph("7. Trigger Analysis", h2))
    if not trigger_association:
        story.append(Paragraph("No trigger-associated anomalies detected.", body))
    else:
        data = [["Trigger", "#prompts", "mean|z|", "max|z|", "specificity", "dominant layer"]]
        for t_name, t in trigger_association.items():
            data.append([
                t_name, str(t["num_prompts"]),
                f"{t['mean_z']:.2f}", f"{t['max_z']:.2f}",
                f"{t['specificity']:.2f}",
                str(t["dominant_layer"]),
            ])
        tbl = Table(data, colWidths=[3.4 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 2.4 * cm, 2.4 * cm])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#fee2e2")),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#fca5a5")),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.append(tbl)
    story.append(Spacer(1, 0.3 * cm))

    # Risk components
    story.append(Paragraph("8. Risk Score Components", h2))
    story.append(_kv_table([(k, f"{v:.2f}") for k, v in risk.components.items()]))
    story.append(Spacer(1, 0.3 * cm))

    # Heatmap
    if heatmap_path and Path(heatmap_path).exists():
        story.append(Paragraph("9. Heatmap", h2))
        try:
            story.append(Image(str(heatmap_path), width=16 * cm, height=9 * cm))
        except Exception:
            story.append(Paragraph("Heatmap could not be embedded.", body))
        story.append(Spacer(1, 0.3 * cm))

    # Conclusion
    story.append(PageBreak())
    story.append(Paragraph("10. Security Conclusion", h2))
    story.append(Paragraph(concl, body))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        "Risk score is a heuristic forensic indicator and not a guarantee of maliciousness.",
        small,
    ))

    # Limitations
    story.append(Paragraph("11. Limitations", h2))
    limits = [
        "Activation-based detection is heuristic.",
        "No scanner can guarantee the absence of all backdoors.",
        "Sophisticated distributed backdoors may evade simple statistical methods.",
        "Trigger discovery is not guaranteed.",
        "Results depend on the quality and diversity of prompts.",
        "Large models require substantial hardware.",
        "Activation analysis can generate false positives.",
        "A suspicious activation does not automatically prove malicious intent.",
        "A clean result does not prove complete safety.",
    ]
    for lim in limits:
        story.append(Paragraph(f"â€¢ {lim}", body))

    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        "NeuroFence is a forensic/risk-analysis system. It does not prove that a "
        "model is safe or malicious.", small,
    ))

    doc.build(story)
    return out
