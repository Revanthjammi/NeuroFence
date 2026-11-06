"""NeuroFence entry point."""
from __future__ import annotations
import sys
from PyQt6.QtWidgets import QApplication

from ui.main_window import MainWindow
from utils.logger import get_logger

log = get_logger("neurofence.app")


def main():
    log.info("Starting NeuroFence")
    app = QApplication(sys.argv)
    app.setApplicationName("NeuroFence")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
