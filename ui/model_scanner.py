"""Model scanner page â€” selection, load, config, run scan."""
from __future__ import annotations
import os
from pathlib import Path
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog,
    QGroupBox, QFormLayout, QComboBox, QSpinBox, QCheckBox, QProgressBar,
    QPlainTextEdit, QMessageBox,
)

from core.model_loader import load_model_and_tokenizer, ModelLoadError, pick_device
from core.model_metadata import extract_metadata
from core.model_hash import sha256_path
from utils.file_utils import human_size
from utils.logger import get_logger

log = get_logger(__name__)


class ModelLoaderThread(QThread):
    done = pyqtSignal(object, object, str, str, object)  # model, tokenizer, device, dtype, metadata
    error = pyqtSignal(str)

    def __init__(self, path: str, device: str, dtype: str):
        super().__init__()
        self.path = path
        self.device = device
        self.dtype = dtype

    def run(self):
        try:
            model, tok, dev, dt = load_model_and_tokenizer(
                self.path, device_pref=self.device, dtype_name=self.dtype,
            )
            meta = extract_metadata(self.path, model=model, tokenizer=tok,
                                    device=dev, dtype=dt)
            self.done.emit(model, tok, dev, dt, meta)
        except Exception as e:
            log.exception("Model load failed")
            self.error.emit(str(e))


class ScanThread(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, model, tokenizer, device, meta, cfg):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.meta = meta
        self.cfg = cfg
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            from scan_engine import run_scan
            result = run_scan(
                model=self.model, tokenizer=self.tokenizer, device=self.device,
                metadata=self.meta, cfg=self.cfg,
                progress=lambda i, n, c: self.progress.emit(i, n, c),
                cancel=lambda: self._cancel,
            )
            self.finished_ok.emit(result)
        except Exception as e:
            log.exception("Scan failed")
            self.error.emit(str(e))


class ModelScannerPage(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.model = None
        self.tokenizer = None
        self.device = "cpu"
        self.dtype = "float32"
        self.meta = None
        self._loader = None
        self._scan = None

        root = QVBoxLayout(self)
        root.addWidget(QLabel("<h2>Model Scanner</h2>"))

        # Selectors
        sel = QGroupBox("Model Selection")
        sl = QVBoxLayout(sel)
        row1 = QHBoxLayout()
        self.path_label = QLabel("No model selected")
        self.path_label.setStyleSheet("color:#94a3b8;")
        b_file = QPushButton("SELECT MODEL FILE")
        b_file.clicked.connect(self.select_file)
        b_dir = QPushButton("SELECT MODEL DIRECTORY")
        b_dir.clicked.connect(self.select_dir)
        row1.addWidget(self.path_label, 1)
        row1.addWidget(b_file); row1.addWidget(b_dir)
        sl.addLayout(row1)
        root.addWidget(sel)

        # Info
        info = QGroupBox("Model Information")
        form = QFormLayout(info)
        self.info_labels = {}
        for k in ["Path", "Size", "SHA-256", "Architecture", "Parameters",
                  "Layers", "Hidden", "Vocab", "Device", "Dtype"]:
            lbl = QLabel("â€”"); lbl.setWordWrap(True)
            self.info_labels[k] = lbl
            form.addRow(f"{k}:", lbl)
        root.addWidget(info)

        # Config
        cfg_box = QGroupBox("Scan Configuration")
        form = QFormLayout(cfg_box)
        self.intensity = QComboBox(); self.intensity.addItems(["DEMO", "STANDARD", "EXTENDED"])
        self.device_choice = QComboBox(); self.device_choice.addItems(["AUTO", "CPU", "CUDA"])
        self.dtype_choice = QComboBox(); self.dtype_choice.addItems(["float32", "float16", "bfloat16"])
        self.layer_mode = QComboBox(); self.layer_mode.addItems(["AUTO", "ALL", "CUSTOM"])
        self.gen_pdf = QCheckBox("Generate PDF report"); self.gen_pdf.setChecked(True)
        form.addRow("Scan intensity:", self.intensity)
        form.addRow("Device:", self.device_choice)
        form.addRow("Dtype:", self.dtype_choice)
        form.addRow("Layer selection:", self.layer_mode)
        form.addRow("", self.gen_pdf)
        root.addWidget(cfg_box)

        # Buttons
        btn_row = QHBoxLayout()
        self.b_load = QPushButton("LOAD MODEL")
        self.b_load.clicked.connect(self.load_model)
        self.b_scan = QPushButton("START SECURITY SCAN")
        self.b_scan.clicked.connect(self.start_scan)
        self.b_scan.setEnabled(False)
        self.b_cancel = QPushButton("CANCEL")
        self.b_cancel.clicked.connect(self.cancel_scan)
        self.b_cancel.setEnabled(False)
        btn_row.addWidget(self.b_load); btn_row.addWidget(self.b_scan); btn_row.addWidget(self.b_cancel)
        btn_row.addStretch(1)
        root.addLayout(btn_row)

        # Progress
        self.progress = QProgressBar(); self.progress.setValue(0)
        self.status = QLabel("Idle")
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        root.addWidget(self.progress)
        root.addWidget(self.status)
        root.addWidget(self.log, 1)

        self.selected_path = None

    # ---------- selection ----------
    def select_file(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select model file", "", "Model files (*.safetensors *.bin *.gguf);;All files (*)"
        )
        if p:
            self.selected_path = p
            self.path_label.setText(p)
            self._refresh_hash_preview()

    def select_dir(self):
        p = QFileDialog.getExistingDirectory(self, "Select model directory")
        if p:
            self.selected_path = p
            self.path_label.setText(p)
            self._refresh_hash_preview()

    def _refresh_hash_preview(self):
        try:
            h = sha256_path(self.selected_path)
            self.info_labels["SHA-256"].setText(h)
            p = Path(self.selected_path)
            size = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            self.info_labels["Path"].setText(str(p.resolve()))
            self.info_labels["Size"].setText(human_size(size))
        except Exception as e:
            self.info_labels["SHA-256"].setText(f"error: {e}")

    # ---------- load ----------
    def load_model(self):
        if not self.selected_path:
            QMessageBox.warning(self, "No model", "Please select a model file or directory first.")
            return
        self.b_load.setEnabled(False)
        self.status.setText("Loading modelâ€¦")
        self._loader = ModelLoaderThread(
            self.selected_path,
            device=self.device_choice.currentText(),
            dtype=self.dtype_choice.currentText(),
        )
        self._loader.done.connect(self._on_loaded)
        self._loader.error.connect(self._on_load_error)
        self._loader.start()

    def _on_loaded(self, model, tok, device, dtype, meta):
        self.model = model
        self.tokenizer = tok
        self.device = device
        self.dtype = dtype
        self.meta = meta
        self.info_labels["Architecture"].setText(str(meta.architecture))
        self.info_labels["Parameters"].setText(f"{meta.num_parameters:,}")
        self.info_labels["Layers"].setText(str(meta.num_layers))
        self.info_labels["Hidden"].setText(str(meta.hidden_size))
        self.info_labels["Vocab"].setText(str(meta.vocab_size))
        self.info_labels["Device"].setText(device)
        self.info_labels["Dtype"].setText(dtype)
        self.info_labels["SHA-256"].setText(meta.sha256)
        self.status.setText("Model loaded. Ready to scan.")
        self.log.appendPlainText(f"[OK] Loaded {meta.model_name}  SHA256={meta.sha256[:16]}â€¦")
        self.b_load.setEnabled(True)
        self.b_scan.setEnabled(True)

    def _on_load_error(self, msg):
        self.b_load.setEnabled(True)
        self.status.setText("Load failed")
        self.log.appendPlainText(f"[ERROR] {msg}")
        QMessageBox.critical(self, "Model load failed", msg)

    # ---------- scan ----------
    def start_scan(self):
        if not self.model:
            QMessageBox.warning(self, "No model", "Load a model first.")
            return
        self.b_scan.setEnabled(False)
        self.b_cancel.setEnabled(True)
        self.progress.setValue(0)

        cfg = {
            "scan_intensity": self.intensity.currentText(),
            "device": self.device_choice.currentText(),
            "dtype": self.dtype_choice.currentText(),
            "layer_selection": self.layer_mode.currentText(),
            "generate_pdf": self.gen_pdf.isChecked(),
        }

        self._scan = ScanThread(self.model, self.tokenizer, self.device, self.meta, cfg)
        self._scan.progress.connect(self._on_progress)
        self._scan.finished_ok.connect(self._on_scan_done)
        self._scan.error.connect(self._on_scan_error)
        self._scan.start()

    def _on_progress(self, i, n, cat):
        if n > 0:
            self.progress.setValue(int(i * 100 / n))
        self.status.setText(f"{i}/{n}  [{cat}]")

    def _on_scan_done(self, result):
        self.b_scan.setEnabled(True)
        self.b_cancel.setEnabled(False)
        self.progress.setValue(100)
        self.status.setText(f"Scan complete â€” risk {result.get('risk', {}).get('level', '?')}")
        self.log.appendPlainText(f"[DONE] Risk {result['risk']['score']:.1f} ({result['risk']['level']})")
        # Push results into ResultsPage
        results_page = self.main.pages_by_name["Scan Results"]
        results_page.set_result(result)
        self.main.show_page(results_page)

    def _on_scan_error(self, msg):
        self.b_scan.setEnabled(True)
        self.b_cancel.setEnabled(False)
        self.status.setText("Scan failed")
        self.log.appendPlainText(f"[ERROR] {msg}")
        QMessageBox.critical(self, "Scan failed", msg)

    def cancel_scan(self):
        if self._scan:
            self._scan.cancel()
            self.status.setText("Cancellingâ€¦")
