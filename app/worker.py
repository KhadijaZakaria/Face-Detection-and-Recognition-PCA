"""Runs detection off the GUI thread so the window never freezes."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QThread, Signal


class DetectionWorker(QObject):
    finished = Signal(object)      # DetectionResult
    failed = Signal(str)

    def __init__(self, detector, image, params, return_raw):
        super().__init__()
        self.detector, self.image, self.params, self.return_raw = detector, image, params, return_raw

    def run(self):
        try:
            self.finished.emit(self.detector.detect(self.image, self.params, return_raw=self.return_raw))
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")


def start_detection(owner, detector, image, params, return_raw, on_done, on_error):
    """Create thread + worker, wire signals, start. Returns the thread (keep a reference)."""
    thread = QThread(owner)
    worker = DetectionWorker(detector, image, params, return_raw)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(on_done)
    worker.failed.connect(on_error)
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)
    thread.finished.connect(worker.deleteLater)
    thread._worker = worker                       # keep alive
    thread.start()
    return thread
