"""Dashboard page."""
from __future__ import annotations
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QFrame, QGridLayout,
)
from PyQt6.QtCore import Qt

from database.database import fetch_scans, stats


class StatCard(QFrame):
    def __init__(self, title: str, value: str):
        super().__init__()
        self.setObjectName("StatCard")
        self.setStyleSheet(
            "#StatCard { background: #0f172a; border: 1px solid #1e293b; "
            "border-radius: 8px; }"
        )
        l = QVBoxLayout(self)
        t = QLabel(title); t.setStyleSheet("color:#94a3b8; font-size:11px;")
        self.v = QLabel(value); self.v.setStyleSheet("color:#f8fafc; font-size:20px; font-weight:700;")
        l.addWidget(t); l.addWidget(self.v)


class DashboardPage(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        root = QVBoxLayout(self)

        hdr = QLabel("NeuroFence â€” LLM Weight Poisoning & Backdoor Scanner")
        hdr.setStyleSheet("font-size:18px; font-weight:700; color:#93c5fd;")
        root.addWidget(hdr)

        # Cards
        self.card_grid = QGridLayout()
        self.cards = {
            "scanned": StatCard("Models Scanned", "0"),
            "threats": StatCard("Threats Detected", "0"),
            "last": StatCard("Last Scan", "â€”"),
            "risk": StatCard("Current Risk", "â€”"),
            "time": StatCard("Avg Scan Time", "â€”"),
        }
        keys = list(self.cards)
        for i, k in enumerate(keys):
            self.card_grid.addWidget(self.cards[k], 0, i)
        root.addLayout(self.card_grid)

        # Buttons
        btns = QHBoxLayout()
        b_new = QPushButton("NEW SCAN")
        b_new.clicked.connect(lambda: self.main.show_page(self.main.pages_by_name["Model Scanner"]))
        b_hist = QPushButton("VIEW HISTORY")
        b_hist.clicked.connect(lambda: self.main.show_page(self.main.pages_by_name["Scan History"]))
        btns.addWidget(b_new); btns.addWidget(b_hist); btns.addStretch(1)
        root.addLayout(btns)

        # Recent scans
        root.addWidget(QLabel("Recent scans"))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Model", "SHA-256", "Date", "Risk", "Status"])
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table, 1)

        self.refresh()

    def refresh(self):
        s = stats()
        self.cards["scanned"].v.setText(str(s["total"]))
        self.cards["threats"].v.setText(str(s["threats"]))
        self.cards["last"].v.setText((s["last_scan"] or "â€”")[:19])

        rows = fetch_scans(20)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(str(r.get("model_name") or "")))
            self.table.setItem(i, 1, QTableWidgetItem((r.get("sha256") or "")[:16] + "â€¦"))
            self.table.setItem(i, 2, QTableWidgetItem((r.get("scan_date") or "")[:19]))
            self.table.setItem(i, 3, QTableWidgetItem(f"{r.get('risk_score', 0):.1f}"))
            self.table.setItem(i, 4, QTableWidgetItem(str(r.get("status") or "")))
        if rows:
            self.cards["risk"].v.setText(f"{rows[0].get('risk_level') or 'â€”'}")
