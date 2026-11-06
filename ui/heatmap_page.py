"""Heatmap viewer page."""
from __future__ import annotations
from pathlib import Path
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QComboBox, QScrollArea, QHBoxLayout,
)
from PyQt6.QtGui import QPixmap
from PyQt6.QtCore import Qt


class HeatmapPage(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        root = QVBoxLayout(self)
        root.addWidget(QLabel("<h2>Heatmap Visualization</h2>"))

        row = QHBoxLayout()
        row.addWidget(QLabel("Heatmap:"))
        self.selector = QComboBox()
        self.selector.addItems(["baseline", "trigger", "difference"])
        self.selector.currentTextChanged.connect(self._update_image)
        row.addWidget(self.selector)
        row.addStretch(1)
        root.addLayout(row)

        self.image_label = QLabel("No heatmap available yet.")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumHeight(420)
        self.image_label.setStyleSheet(
            "background:#0f172a; border:1px solid #1e293b; border-radius:6px;"
        )
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.image_label)
        root.addWidget(scroll, 1)

        self.paths = {}

    def set_paths(self, paths: dict):
        self.paths = paths
        self._update_image(self.selector.currentText())

    def _update_image(self, name):
        p = self.paths.get(name)
        if not p or not Path(p).exists():
            self.image_label.setText(f"No '{name}' heatmap available.")
            self.image_label.setPixmap(QPixmap())
            return
        pix = QPixmap(str(p))
        self.image_label.setPixmap(pix.scaledToWidth(
            min(1000, pix.width()), Qt.TransformationMode.SmoothTransformation
        ))
