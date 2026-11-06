"""Scan history page."""
from __future__ import annotations
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QPushButton,
)
from database.database import fetch_scans


class HistoryPage(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        root = QVBoxLayout(self)
        root.addWidget(QLabel("<h2>Scan History</h2>"))
        b = QPushButton("REFRESH")
        b.clicked.connect(self.refresh)
        root.addWidget(b)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Model", "SHA-256", "Date", "Risk", "Level", "Layer", "Trigger"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table, 1)
        self.refresh()

    def refresh(self):
        rows = fetch_scans(500)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(str(r["id"])))
            self.table.setItem(i, 1, QTableWidgetItem(str(r.get("model_name") or "")))
            self.table.setItem(i, 2, QTableWidgetItem((r.get("sha256") or "")[:16] + "â€¦"))
            self.table.setItem(i, 3, QTableWidgetItem((r.get("scan_date") or "")[:19]))
            self.table.setItem(i, 4, QTableWidgetItem(f"{r.get('risk_score', 0):.1f}"))
            self.table.setItem(i, 5, QTableWidgetItem(str(r.get("risk_level") or "")))
            self.table.setItem(i, 6, QTableWidgetItem(str(r.get("suspicious_layer") or "")))
            self.table.setItem(i, 7, QTableWidgetItem(str(r.get("trigger") or "")))
