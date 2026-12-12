"""Headless smoke test of the desktop app (skipped if PySide6 or the model is missing)."""
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "detection" / "viola_jones_fei.json"


@pytest.mark.skipif(not MODEL.exists(), reason="no trained model")
def test_app_detects_and_reports_errors(tmp_path):
    from PySide6.QtWidgets import QApplication
    from app.main import MainWindow, export_result
    app = QApplication.instance() or QApplication([])
    win = MainWindow(MODEL)
    win.show()
    # invalid input is reported, not raised
    bad = tmp_path / "not_an_image.jpg"
    bad.write_text("hello")
    win.load_path(str(bad))
    assert win.error.isVisible() and "not an image" in win.error.text()
    # valid image: run synchronously through the same result handler the worker uses
    img = sorted((ROOT / "data" / "raw").glob("*.jpg"))[0]
    win.detector, real = None, win.detector       # stop load_path from starting a thread
    win.load_path(str(img))
    win.detector = real
    res = real.detect(win.image, win.params(), return_raw=True)
    win._on_result(res)
    assert not win.error.isVisible()
    assert win.stat_faces.value.text() == str(len(res.faces))
    if res.faces:
        out = export_result(tmp_path, Path(img), res, win.crops)
        d = np.load(out / "faces.npz")
        assert d["X"].shape == (len(res.faces), 100, 100) and d["X"].dtype == np.float32
    win.close()
    app.processEvents()
