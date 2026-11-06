"""Scan results page."""
from __future__ import annotations
import json
from pathlib import Path
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QGroupBox,
    QFormLayout, QFileDialog, QMessageBox,
)


class ResultsPage(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.result = None

        root = QVBoxLayout(self)
        root.addWidget(QLabel("<h2>Scan Results</h2>"))

        box = QGroupBox("Findings")
        form = QFormLayout(box)
        self.labels = {}
        for k in ["MODEL", "SHA-256", "SCAN STATUS", "RISK SCORE",
                  "RISK LEVEL", "POTENTIAL TRIGGER", "SUSPICIOUS LAYER",
                  "ACTIVATION ANOMALY", "REPEATED TRIGGER ASSOCIATION",
                  "OUTPUT ANOMALY"]:
            lbl = QLabel("â€”"); lbl.setWordWrap(True)
            self.labels[k] = lbl
            form.addRow(f"{k}:", lbl)
        root.addWidget(box)

        btns = QHBoxLayout()
        b_heat = QPushButton("VIEW HEATMAP")
        b_heat.clicked.connect(self.open_heatmap)
        b_det = QPushButton("VIEW DETAILS")
        b_det.clicked.connect(self.open_details)
        b_rep = QPushButton("GENERATE REPORT")
        b_rep.clicked.connect(self.regen_report)
        b_json = QPushButton("EXPORT JSON")
        b_json.clicked.connect(self.export_json)
        for b in (b_heat, b_det, b_rep, b_json):
            btns.addWidget(b)
        btns.addStretch(1)
        root.addLayout(btns)
        root.addStretch(1)

    def set_result(self, result: dict):
        self.result = result
        meta = result.get("metadata", {})
        risk = result.get("risk", {})
        analysis = result.get("analysis", {})

        self.labels["MODEL"].setText(meta.get("model_name", "â€”"))
        self.labels["SHA-256"].setText(meta.get("sha256", "â€”"))
        status = "SUSPICIOUS" if risk.get("level") in ("HIGH", "CRITICAL") else "SAFE"
        self.labels["SCAN STATUS"].setText(status)
        self.labels["RISK SCORE"].setText(f"{risk.get('score', 0):.1f} / 100")
        self.labels["RISK LEVEL"].setText(str(risk.get("level", "â€”")))
        self.labels["POTENTIAL TRIGGER"].setText(str(risk.get("primary_trigger") or "None"))
        self.labels["SUSPICIOUS LAYER"].setText(str(risk.get("suspicious_layer") if risk.get("suspicious_layer") is not None else "â€”"))
        self.labels["ACTIVATION ANOMALY"].setText(
            "High" if risk.get("components", {}).get("activation_anomaly", 0) > 20 else "Low"
        )
        self.labels["REPEATED TRIGGER ASSOCIATION"].setText(
            "Yes" if risk.get("components", {}).get("repetition_consistency", 0) > 5 else "No"
        )
        self.labels["OUTPUT ANOMALY"].setText(
            "Moderate" if risk.get("components", {}).get("output_anomaly", 0) > 5 else "Low"
        )

        # Push results into other pages
        self.main.pages_by_name["Activation Analysis"].set_result(result)
        paths = result.get("heatmaps", {})
        if paths:
            self.main.pages_by_name["Heatmap"].set_paths(paths)
        self.main.pages_by_name["Dashboard"].refresh()

    def open_heatmap(self):
        self.main.show_page(self.main.pages_by_name["Heatmap"])

    def open_details(self):
        if not self.result:
            return
        detail = json.dumps(self.result, indent=2, default=str)[:20000]
        QMessageBox.information(self, "Scan details", detail)

    def regen_report(self):
        if not self.result:
            return
        path = self.result.get("report_path")
        if path and Path(path).exists():
            QMessageBox.information(self, "Report", f"Report already at:\n{path}")
        else:
            QMessageBox.warning(self, "Report", "No report available for this scan.")

    def export_json(self):
        if not self.result:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Export JSON", "neurofence_scan.json", "JSON (*.json)")
        if p:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self.result, f, indent=2, default=str)
            QMessageBox.information(self, "Export", f"Saved to {p}")
