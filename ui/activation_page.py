"""Activation analysis page."""
from __future__ import annotations
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem,
)


class ActivationPage(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        root = QVBoxLayout(self)
        root.addWidget(QLabel("<h2>Activation Analysis</h2>"))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Layer", "Mean activation", "Max activation", "L2 norm", "Anomaly score"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table, 1)

    def set_result(self, result: dict):
        rows = result.get("layer_summary", [])
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(str(r.get("layer"))))
            self.table.setItem(i, 1, QTableWidgetItem(f"{r.get('mean', 0):.4f}"))
            self.table.setItem(i, 2, QTableWidgetItem(f"{r.get('max', 0):.4f}"))
            self.table.setItem(i, 3, QTableWidgetItem(f"{r.get('l2', 0):.4f}"))
            self.table.setItem(i, 4, QTableWidgetItem(f"{r.get('score', 0):.2f}"))
