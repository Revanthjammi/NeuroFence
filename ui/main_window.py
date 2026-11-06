"""NeuroFence main window and navigation."""
from __future__ import annotations
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
    QLabel, QStackedWidget, QFrame,
)
from PyQt6.QtGui import QFont

from ui.dashboard import DashboardPage
from ui.model_scanner import ModelScannerPage
from ui.fuzzer_page import FuzzerPage
from ui.activation_page import ActivationPage
from ui.heatmap_page import HeatmapPage
from ui.results_page import ResultsPage
from ui.history_page import HistoryPage
from ui.settings_page import SettingsPage


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NeuroFence â€” LLM Weight Poisoning & Backdoor Scanner")
        self.resize(1280, 800)

        self._apply_theme()

        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ------- Sidebar -------
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(230)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(14, 18, 14, 18)
        sl.setSpacing(6)

        title = QLabel("NEUROFENCE")
        title.setObjectName("AppTitle")
        sub = QLabel("LLM Security & Model Forensics")
        sub.setObjectName("AppSub")
        sl.addWidget(title)
        sl.addWidget(sub)
        sl.addSpacing(18)

        self.stack = QStackedWidget()
        self.pages = [
            ("Dashboard", DashboardPage(self)),
            ("Model Scanner", ModelScannerPage(self)),
            ("Prompt Fuzzer", FuzzerPage(self)),
            ("Activation Analysis", ActivationPage(self)),
            ("Heatmap", HeatmapPage(self)),
            ("Scan Results", ResultsPage(self)),
            ("Scan History", HistoryPage(self)),
            ("Settings / About", SettingsPage(self)),
        ]
        for label, page in self.pages:
            btn = QPushButton(label)
            btn.setObjectName("NavBtn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, p=page: self.stack.setCurrentWidget(p))
            sl.addWidget(btn)
            self.stack.addWidget(page)
        sl.addStretch(1)

        # ------- Content -------
        layout.addWidget(side)
        content = QFrame()
        content.setObjectName("Content")
        cl = QVBoxLayout(content)
        cl.setContentsMargins(20, 20, 20, 20)
        cl.addWidget(self.stack)
        layout.addWidget(content, 1)

        # Expose navigation helpers
        self.show_page = self.stack.setCurrentWidget
        self.pages_by_name = {name: page for name, page in self.pages}

    def _apply_theme(self):
        self.setStyleSheet("""
        QWidget {
            background: #0b1220;
            color: #e5e7eb;
            font-size: 13px;
        }
        #Sidebar {
            background: #0f172a;
            border-right: 1px solid #1e293b;
        }
        #Content {
            background: #0b1220;
        }
        #AppTitle {
            font-size: 18px; font-weight: 800; color: #93c5fd;
            letter-spacing: 2px;
        }
        #AppSub {
            color: #94a3b8; font-size: 11px;
        }
        QPushButton#NavBtn {
            text-align: left;
            padding: 10px 12px;
            border-radius: 6px;
            background: transparent;
            color: #cbd5e1;
        }
        QPushButton#NavBtn:hover {
            background: #1e293b;
            color: #ffffff;
        }
        QPushButton {
            background: #1d4ed8;
            color: white;
            padding: 8px 14px;
            border-radius: 6px;
            border: none;
        }
        QPushButton:hover { background: #2563eb; }
        QPushButton:disabled { background: #334155; color: #94a3b8; }
        QLineEdit, QComboBox, QSpinBox, QPlainTextEdit, QTextEdit {
            background: #0f172a;
            border: 1px solid #1e293b;
            padding: 6px;
            border-radius: 4px;
            color: #e5e7eb;
        }
        QTableWidget {
            background: #0f172a;
            gridline-color: #1e293b;
            border: 1px solid #1e293b;
        }
        QHeaderView::section {
            background: #111827;
            color: #93c5fd;
            border: none;
            padding: 6px;
        }
        QProgressBar {
            background: #0f172a;
            border: 1px solid #1e293b;
            border-radius: 4px;
            text-align: center;
            color: #e5e7eb;
        }
        QProgressBar::chunk { background: #2563eb; border-radius: 4px; }
        QGroupBox {
            border: 1px solid #1e293b;
            border-radius: 6px;
            margin-top: 10px;
            padding: 10px;
        }
        QGroupBox::title { left: 10px; color: #93c5fd; }
        """)
