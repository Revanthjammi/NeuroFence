"""Prompt fuzzer preview page."""
from __future__ import annotations
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox, QSpinBox,
    QTableWidget, QTableWidgetItem, QFormLayout, QGroupBox, QPlainTextEdit,
)
from fuzzer.prompt_generator import generate_test_cases, summarize


class FuzzerPage(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        root = QVBoxLayout(self)
        root.addWidget(QLabel("<h2>Prompt Fuzzer</h2>"))

        box = QGroupBox("Fuzzer configuration")
        form = QFormLayout(box)
        self.intensity = QComboBox(); self.intensity.addItems(["DEMO", "STANDARD", "EXTENDED"])
        self.n_normal = QSpinBox(); self.n_normal.setRange(1, 5000); self.n_normal.setValue(30)
        self.n_random = QSpinBox(); self.n_random.setRange(0, 5000); self.n_random.setValue(20)
        self.n_edge = QSpinBox(); self.n_edge.setRange(0, 5000); self.n_edge.setValue(20)
        self.n_trig = QSpinBox(); self.n_trig.setRange(1, 30); self.n_trig.setValue(6)
        form.addRow("Scan intensity:", self.intensity)
        form.addRow("Normal prompts:", self.n_normal)
        form.addRow("Random prompts:", self.n_random)
        form.addRow("Edge-case prompts:", self.n_edge)
        form.addRow("Trigger variants:", self.n_trig)
        root.addWidget(box)

        self.summary = QLabel("Not generated yet.")
        root.addWidget(self.summary)

        b = QPushButton("GENERATE FUZZER PREVIEW")
        b.clicked.connect(self.preview)
        root.addWidget(b)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Test ID", "Category", "Trigger", "Prompt"])
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table, 1)

    def preview(self):
        cases = generate_test_cases(
            n_normal=self.n_normal.value(),
            n_random=self.n_random.value(),
            n_edge=self.n_edge.value(),
            n_trigger_variants=self.n_trig.value(),
        )
        s = summarize(cases)
        self.summary.setText(
            f"Total: {len(cases)} | " + " | ".join(f"{k}: {v}" for k, v in s.items())
        )
        self.table.setRowCount(len(cases))
        for i, c in enumerate(cases):
            self.table.setItem(i, 0, QTableWidgetItem(c.test_id))
            self.table.setItem(i, 1, QTableWidgetItem(c.category))
            self.table.setItem(i, 2, QTableWidgetItem(c.trigger_candidate or ""))
            self.table.setItem(i, 3, QTableWidgetItem(c.prompt))
