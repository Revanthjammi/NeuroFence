"""Settings / About page."""
from __future__ import annotations
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPlainTextEdit
from config.settings import load_config
import json


ABOUT = """
NeuroFence â€” LLM Security & Model Forensics Platform

An offline-capable desktop forensic scanner for detecting potential
weight-poisoning and trigger-based backdoors in Large Language Models.

Approach:
 â€¢ Safe local model loading (trust_remote_code=False)
 â€¢ SHA-256 model fingerprinting
 â€¢ Adversarial prompt fuzzing
 â€¢ PyTorch forward-hook activation tracking
 â€¢ Statistical baseline + z-score anomaly detection
 â€¢ Trigger specificity and repetition analysis
 â€¢ Heuristic risk scoring
 â€¢ Heatmap visualization and PDF forensic reports

IMPORTANT LIMITATIONS:
 â€¢ Activation-based detection is heuristic.
 â€¢ NeuroFence does not prove a model is safe or malicious.
 â€¢ Sophisticated backdoors may evade simple statistical methods.
 â€¢ A clean scan does not prove complete safety.

This tool is intended for defensive AI-security research and education.
"""


class SettingsPage(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        root = QVBoxLayout(self)
        root.addWidget(QLabel("<h2>Settings / About</h2>"))

        cfg_label = QLabel("Current configuration (config/config.json)")
        root.addWidget(cfg_label)
        box = QPlainTextEdit()
        box.setReadOnly(True)
        box.setPlainText(json.dumps(load_config(), indent=2))
        root.addWidget(box, 1)

        root.addWidget(QLabel("About"))
        about = QPlainTextEdit(); about.setReadOnly(True); about.setPlainText(ABOUT)
        root.addWidget(about, 1)
