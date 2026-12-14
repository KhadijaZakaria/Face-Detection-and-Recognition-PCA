"""Desktop app for the face detection module.

Run from the repository root:

    python -m face_detection.app [--dataset-dir PATH] [IMAGE]

The FEI dataset is never copied or modified. Its folder comes from ``--dataset-dir``, the
``FEI_DATASET_DIR`` environment variable, or the last folder picked in the app (stored in
the user's own settings, not in the repository).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSettings, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPalette, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea,
                               QSlider, QSplitter, QToolButton, QVBoxLayout, QWidget)

from .detector import (CASCADES, DetectorConfig, FaceDetector, read_image,
                       to_recognition_format, write_image)
from .viewer import ImageViewer, qimage_from_array

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_RECOG_MODEL = REPO_ROOT / "models" / "recognition" / "eigenfaces_model.npz"

try:
    from recognition import VALID_METRICS as RECOG_METRICS
    from recognition import EigenfaceRecognizer
except Exception as _rec_exc:  # keep detector UI functional if recognition is unavailable
    EigenfaceRecognizer = None
    RECOG_METRICS = ("euclidean", "cosine", "mahalanobis")
    _RECOG_IMPORT_ERROR = str(_rec_exc)
else:
    _RECOG_IMPORT_ERROR = ""

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".pgm", ".ppm", ".pbm"}
ROTATION_CHOICES = [("Off", 0), ("± 15°", 15), ("± 30°", 30), ("± 45°", 45)]
PREPROCESS_CHOICES = [("Grayscale only", "grayscale"), ("Histogram equalization", "equalize"), ("CLAHE", "clahe")]

STYLE = """
* { font-family: "Segoe UI", "Inter", "SF Pro Text", "Helvetica Neue", Arial, sans-serif; font-size: 13px; }
QWidget { background: #11141b; color: #e4e8f1; }
QLabel { background: transparent; }
QMainWindow, QSplitter::handle { background: #11141b; }
QFrame#panel { background: #171b25; border: 1px solid #252b3a; border-radius: 12px; }
QFrame#card { background: #1d2230; border: 1px solid #2a3144; border-radius: 10px; }
QFrame#stat { background: #1d2230; border: 1px solid #2a3144; border-radius: 10px; }
QWidget#plain { background: transparent; }
QLabel#h1 { font-size: 15px; font-weight: 600; color: #f3f5fa; }
QLabel#h2 { font-size: 11px; font-weight: 600; color: #8b93a7; letter-spacing: 1px; }
QLabel#param { font-weight: 600; color: #dfe4ef; }
QLabel#hint { color: #7d869b; font-size: 11px; }
QLabel#statValue { font-size: 20px; font-weight: 700; color: #f3f5fa; }
QLabel#statCaption { font-size: 11px; color: #8b93a7; }
QLabel#path { color: #8b93a7; font-size: 11px; }
QPushButton, QToolButton { background: #232a3b; border: 1px solid #2f384e; border-radius: 8px; padding: 7px 12px; color: #e4e8f1; }
QPushButton:hover, QToolButton:hover { background: #2b3550; border-color: #3d4a6b; }
QPushButton:pressed, QToolButton:pressed { background: #1c2232; }
QPushButton:disabled, QToolButton:disabled { color: #5d667a; background: #1a1f2b; border-color: #232a3b; }
QPushButton#primary { background: #3b82f6; border-color: #3b82f6; color: white; font-weight: 600; padding: 10px 14px; }
QPushButton#primary:hover { background: #4f93ff; }
QPushButton#primary:disabled { background: #27406d; border-color: #27406d; color: #9fb4d8; }
QToolButton::menu-indicator { image: none; width: 0; }
QToolButton#seg { border-radius: 0; padding: 6px 14px; border-right-width: 0; }
QToolButton#seg:checked { background: #3b82f6; border-color: #3b82f6; color: white; }
QToolButton#segFirst { border-top-right-radius: 0; border-bottom-right-radius: 0; border-right-width: 0; }
QToolButton#segLast { border-top-left-radius: 0; border-bottom-left-radius: 0; }
QToolButton#segFirst:checked, QToolButton#segLast:checked, QToolButton#seg:checked { background: #3b82f6; border-color: #3b82f6; color: white; }
QLineEdit, QComboBox, QDoubleSpinBox { background: #12161f; border: 1px solid #2f384e; border-radius: 7px; padding: 5px 8px; selection-background-color: #3b82f6; }
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus { border-color: #3b82f6; }
QComboBox QAbstractItemView { background: #1d2230; border: 1px solid #2f384e; selection-background-color: #3b82f6; outline: 0; }
QSlider::groove:horizontal { height: 4px; background: #2a3144; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #3b82f6; border-radius: 2px; }
QSlider::handle:horizontal { background: #f3f5fa; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QSlider::handle:horizontal:disabled { background: #4a5266; }
QSlider::sub-page:horizontal:disabled { background: #3a4257; }
QListWidget { background: transparent; border: none; outline: 0; }
QListWidget::item { padding: 5px 6px; border-radius: 6px; color: #c9cfdd; }
QListWidget::item:hover { background: #1f2536; }
QListWidget::item:selected { background: #2a4a85; color: white; }
QCheckBox { spacing: 8px; background: transparent; }
QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px; border: 1px solid #3d4a6b; background: #12161f; }
QCheckBox::indicator:hover { border-color: #3b82f6; }
QCheckBox::indicator:checked { background: #3b82f6; border-color: #3b82f6; image: url(data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiI+PHBhdGggZD0iTTMuNSA4LjJsMi8zIDIuNkwxMi41IDUiIGZpbGw9Im5vbmUiIHN0cm9rZT0id2hpdGUiIHN0cm9rZS13aWR0aD0iMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIi8+PC9zdmc+); }
QProgressBar { background: #232a3b; border: none; border-radius: 2px; max-height: 4px; }
QProgressBar::chunk { background: #3b82f6; border-radius: 2px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #333c52; border-radius: 4px; min-height: 30px; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal { background: #333c52; border-radius: 4px; min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QMenu { background: #1d2230; border: 1px solid #2f384e; padding: 4px; }
QMenu::item { padding: 7px 18px; border-radius: 5px; }
QMenu::item:selected { background: #3b82f6; }
QToolTip { background: #232a3b; color: #e4e8f1; border: 1px solid #3d4a6b; padding: 5px; }
QStatusBar { background: #0e1117; color: #8b93a7; }
"""


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def find_images(folder: Path) -> list[Path]:
    """All images below ``folder`` (recursive), naturally sorted (1-01, 1-02, ... 10-01)."""
    files = [p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")]
    return sorted(files, key=natural_key)


def draw_faces(image: np.ndarray, faces) -> np.ndarray:
    """Annotated BGR copy of the image (boxes + numbers), thickness scaled to image size."""
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image[:, :, :3].copy()
    t = max(2, round(max(out.shape[:2]) / 400))
    for i, f in enumerate(faces, 1):
        if f.angle:
            cv2.polylines(out, [np.round(np.array(f.quad)).astype(np.int32)], True, (128, 222, 74), t, cv2.LINE_AA)
        else:
            cv2.rectangle(out, (f.x, f.y), (f.x + f.w, f.y + f.h), (128, 222, 74), t, cv2.LINE_AA)
        cv2.putText(out, f"#{i}", (f.x, max(f.y - t * 3, 12 * t)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45 * t, (128, 222, 74), max(t - 1, 1), cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------- widgets
class NumberRow(QWidget):
    """Slider + spin box kept in sync. ``value()`` / ``setValue()`` use real units."""

    changed = Signal()

    def __init__(self, lo, hi, value, step=1.0, decimals=0, special=None, suffix=""):
        super().__init__()
        self._k = 10 ** decimals
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(round(lo * self._k), round(hi * self._k))
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setSuffix(suffix)
        self.spin.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.setObjectName("plain")
        self.spin.setFixedWidth(84)
        self.spin.setAlignment(Qt.AlignCenter)
        self.spin.setKeyboardTracking(False)
        if special:
            self.spin.setSpecialValueText(special)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.slider.valueChanged.connect(lambda v: self.spin.setValue(v / self._k))
        self.spin.valueChanged.connect(self._from_spin)
        self.setValue(value)

    def _from_spin(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(round(v * self._k))
        self.slider.blockSignals(False)
        self.changed.emit()

    def value(self) -> float:
        return self.spin.value()

    def setValue(self, v) -> None:
        self.spin.setValue(v)

    def setBlocked(self, blocked: bool) -> None:
        self.spin.blockSignals(blocked)
        self.slider.blockSignals(blocked)


class Stat(QFrame):
    def __init__(self, caption: str):
        super().__init__()
        self.setObjectName("stat")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(0)
        self.value = QLabel("–")
        self.value.setObjectName("statValue")
        cap = QLabel(caption)
        cap.setObjectName("statCaption")
        lay.addWidget(self.value)
        lay.addWidget(cap)

    def set(self, text: str) -> None:
        self.value.setText(text)


def panel(name="panel") -> QFrame:
    f = QFrame()
    f.setObjectName(name)
    return f


def param(title: str, widget: QWidget, hint: str) -> QWidget:
    box = QWidget()
    box.setObjectName("plain")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    t = QLabel(title)
    t.setObjectName("param")
    h = QLabel(hint)
    h.setObjectName("hint")
    h.setWordWrap(True)
    lay.addWidget(t)
    lay.addWidget(widget)
    lay.addWidget(h)
    box.title_label = t
    box.hint_label = h
    return box


def card(title: str, *rows: QWidget) -> QFrame:
    c = panel("card")
    lay = QVBoxLayout(c)
    lay.setContentsMargins(14, 12, 14, 14)
    lay.setSpacing(12)
    h = QLabel(title.upper())
    h.setObjectName("h2")
    lay.addWidget(h)
    for r in rows:
        lay.addWidget(r)
    return c


# ---------------------------------------------------------------------------- background job
class _Signals(QObject):
    done = Signal(int, object)
    failed = Signal(int, str)


class _DetectJob(QRunnable):
    def __init__(self, detector, image, cfg, token, signals):
        super().__init__()
        self.detector, self.image, self.cfg, self.token, self.signals = detector, image, cfg, token, signals

    def run(self):
        try:
            self.signals.done.emit(self.token, self.detector.detect(self.image, self.cfg))
        except Exception as exc:  # reported to the user in the UI
            self.signals.failed.emit(self.token, str(exc))


# ---------------------------------------------------------------------------- face dialog
class FaceDialog(QDialog):
    def __init__(self, parent, title: str, crop: np.ndarray, save_cb, prediction=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(14)
        if prediction is not None:
            ident = f"Subject {prediction.identity}" if prediction.is_known else "Unknown (impostor)"
            badge = QLabel(
                f"Prediction: {ident}   ·   distance = {prediction.distance:.3f}   ·   "
                f"similarity = {prediction.similarity * 100:.1f}%"
            )
            badge.setObjectName("param")
            lay.addWidget(badge)
        row = QHBoxLayout()
        row.setSpacing(20)
        recog = (to_recognition_format(crop) * 255).round().astype(np.uint8)
        for arr, caption, target in ((crop, f"Original crop · {crop.shape[1]}×{crop.shape[0]} px", 280),
                                     (recog, "Recognition input · 100×100", 280)):
            col = QVBoxLayout()
            img = QLabel()
            scale = target / max(arr.shape[:2])
            pix = QPixmap.fromImage(qimage_from_array(arr)).scaled(
                int(arr.shape[1] * scale), int(arr.shape[0] * scale), Qt.KeepAspectRatio,
                Qt.SmoothTransformation if arr is crop else Qt.FastTransformation)
            img.setPixmap(pix)
            img.setAlignment(Qt.AlignCenter)
            cap = QLabel(caption)
            cap.setObjectName("hint")
            cap.setAlignment(Qt.AlignCenter)
            col.addWidget(img)
            col.addWidget(cap)
            row.addLayout(col)
        lay.addLayout(row)
        btns = QHBoxLayout()
        b1, b2, b3 = QPushButton("Save original crop…"), QPushButton("Save recognition input…"), QPushButton("Close")
        b1.clicked.connect(lambda: save_cb(False))
        b2.clicked.connect(lambda: save_cb(True))
        b3.clicked.connect(self.accept)
        btns.addWidget(b1)
        btns.addWidget(b2)
        btns.addStretch(1)
        btns.addWidget(b3)
        lay.addLayout(btns)


# ---------------------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self, dataset_dir: Path | None = None, image: Path | None = None):
        super().__init__()
        self.setWindowTitle("Face Detection · Viola–Jones")
        self.resize(1480, 880)
        self.setMinimumSize(1100, 700)
        self.setAcceptDrops(True)
        self.settings = QSettings("FaceDetectionPCA", "DetectorApp")

        self.detector = FaceDetector()          # cascades loaded once, reused for every detection
        self.recognizer = None
        self.recog_error = ""
        self._load_recognizer()
        self.pool = QThreadPool.globalInstance()
        self.signals = _Signals()
        self.signals.done.connect(self._on_done)
        self.signals.failed.connect(self._on_failed)
        self._running = False
        self._dirty = False
        self._token = 0
        self.image: np.ndarray | None = None
        self.image_path: Path | None = None
        self.result = None
        self.crops: list[np.ndarray] = []
        self.predictions: list = []
        self.cfg = DetectorConfig()
        self._dataset_files: list[Path] = []
        self._timer = QTimer(self, singleShot=True, interval=250)
        self._timer.timeout.connect(self.detect)

        self._build_ui()
        self._build_menu()
        self.apply_config(DetectorConfig())
        self.statusBar().showMessage("Ready")

        folder = dataset_dir or self._saved_dataset_dir()
        if folder is not None:
            self.open_dataset(folder, select_first=image is None)
        if image is not None:
            self.open_image(image)

    # -- UI construction ---------------------------------------------------------------------
    def _build_ui(self) -> None:
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(10)
        split.addWidget(self._build_files())
        split.addWidget(self._build_center())
        split.addWidget(self._build_settings())
        split.setStretchFactor(1, 1)
        split.setSizes([270, 880, 350])
        split.setChildrenCollapsible(False)
        wrap = QWidget()
        lay = QHBoxLayout(wrap)
        lay.setContentsMargins(12, 12, 12, 8)
        lay.addWidget(split)
        self.setCentralWidget(wrap)

    def _build_files(self) -> QWidget:
        p = panel()
        lay = QVBoxLayout(p)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        title = QLabel("Images")
        title.setObjectName("h1")
        lay.addWidget(title)
        b_img = QPushButton("Open image…")
        b_img.clicked.connect(self.choose_image)
        b_dir = QPushButton("Open dataset folder…")
        b_dir.clicked.connect(self.choose_dataset)
        lay.addWidget(b_img)
        lay.addWidget(b_dir)
        self.dataset_label = QLabel("No dataset folder selected")
        self.dataset_label.setObjectName("path")
        self.dataset_label.setWordWrap(True)
        lay.addWidget(self.dataset_label)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter, e.g. 12-  or  -11")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        lay.addWidget(self.filter)
        self.file_list = QListWidget()
        self.file_list.currentItemChanged.connect(self._on_file_selected)
        lay.addWidget(self.file_list, 1)
        nav = QHBoxLayout()
        prev, nxt = QPushButton("◀  Previous"), QPushButton("Next  ▶")
        prev.clicked.connect(lambda: self._step(-1))
        nxt.clicked.connect(lambda: self._step(1))
        nav.addWidget(prev)
        nav.addWidget(nxt)
        lay.addLayout(nav)
        self.count_label = QLabel("")
        self.count_label.setObjectName("hint")
        lay.addWidget(self.count_label)
        return p

    def _build_center(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        # top bar: view toggle + stats
        top = QHBoxLayout()
        top.setSpacing(0)
        self.view_buttons = []
        for i, (name, tip) in enumerate([("Detections", "Original image with face boxes"),
                                          ("Original", "Original image only"),
                                          ("Detector input", "What the detector actually sees after preprocessing")]):
            b = QToolButton()
            b.setText(name)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setObjectName("segFirst" if i == 0 else "segLast" if i == 2 else "seg")
            b.clicked.connect(self._refresh_view)
            top.addWidget(b)
            self.view_buttons.append(b)
        self.view_buttons[0].setChecked(True)
        top.addSpacing(14)
        fit, actual = QPushButton("Fit"), QPushButton("100%")
        fit.setToolTip("Fit image to window (or double-click)")
        actual.setToolTip("Show actual pixels")
        top.addWidget(fit)
        top.addSpacing(6)
        top.addWidget(actual)
        top.addStretch(1)
        self.stat_faces, self.stat_time, self.stat_size, self.stat_recog = (
            Stat("Faces detected"),
            Stat("Detection time"),
            Stat("Image size"),
            Stat("Recognition"),
        )
        for s in (self.stat_faces, self.stat_time, self.stat_size, self.stat_recog):
            top.addWidget(s)
            top.addSpacing(8)
        lay.addLayout(top)

        # viewer
        self.viewer = ImageViewer()
        self.viewer.face_clicked.connect(self._select_face)
        fit.clicked.connect(self.viewer.fit)
        actual.clicked.connect(self.viewer.actual_size)
        vp = panel()
        vl = QVBoxLayout(vp)
        vl.setContentsMargins(4, 4, 4, 4)
        vl.addWidget(self.viewer)
        lay.addWidget(vp, 1)

        # results
        rp = panel()
        rl = QVBoxLayout(rp)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(8)
        head = QHBoxLayout()
        t = QLabel("Detected faces")
        t.setObjectName("h1")
        head.addWidget(t)
        head.addStretch(1)
        self.save_one = QToolButton()
        self.save_one.setText("Save selected crop  ▾")
        self.save_one.setPopupMode(QToolButton.InstantPopup)
        m1 = QMenu(self.save_one)
        m1.addAction("Original pixels…", lambda: self.save_selected(False))
        m1.addAction("Recognition input (100×100)…", lambda: self.save_selected(True))
        self.save_one.setMenu(m1)
        self.save_all = QToolButton()
        self.save_all.setText("Save all crops  ▾")
        self.save_all.setPopupMode(QToolButton.InstantPopup)
        m2 = QMenu(self.save_all)
        m2.addAction("Original pixels…", lambda: self.save_all_crops(False))
        m2.addAction("Recognition input (100×100)…", lambda: self.save_all_crops(True))
        self.save_all.setMenu(m2)
        self.save_res = QPushButton("Save results…")
        self.save_res.setToolTip("Annotated image, detector input, all crops and a JSON summary")
        self.save_res.clicked.connect(self.save_results)
        for b in (self.save_one, self.save_all, self.save_res):
            head.addWidget(b)
        rl.addLayout(head)
        self.face_list = QListWidget()
        self.face_list.setViewMode(QListWidget.IconMode)
        self.face_list.setFlow(QListWidget.LeftToRight)
        self.face_list.setWrapping(False)
        self.face_list.setResizeMode(QListWidget.Adjust)
        self.face_list.setIconSize(QSize(84, 84))
        self.face_list.setGridSize(QSize(144, 136))
        self.face_list.setSpacing(4)
        self.face_list.setMovement(QListWidget.Static)
        self.face_list.setFixedHeight(154)
        self.face_list.setHorizontalScrollMode(QListWidget.ScrollPerPixel)
        self.face_list.currentRowChanged.connect(self._on_face_row)
        self.face_list.itemDoubleClicked.connect(lambda _: self.show_face_dialog())
        rl.addWidget(self.face_list)
        lay.addWidget(rp)
        self._update_save_buttons()
        return w

    def _build_settings(self) -> QWidget:
        p = panel()
        outer = QVBoxLayout(p)
        outer.setContentsMargins(14, 14, 6, 14)
        outer.setSpacing(10)
        title = QLabel("Detection settings")
        title.setObjectName("h1")
        outer.addWidget(title)

        body = QWidget()
        body.setObjectName("plain")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 8, 0)
        bl.setSpacing(12)

        self.w_cascade = QComboBox()
        for key, (_, desc) in CASCADES.items():
            self.w_cascade.addItem(desc, key)
        self.w_scale = NumberRow(1.01, 1.60, 1.10, 0.01, 2)
        self.w_neighbors = NumberRow(0, 20, 5, 1, 0)
        self.w_min = NumberRow(10, 1000, 60, 5, 0, suffix=" px")
        self.w_max = NumberRow(0, 4000, 0, 10, 0, special="No limit", suffix=" px")
        bl.addWidget(card("Detector",
            param("Cascade model", self.w_cascade, "Pretrained OpenCV Haar cascade (not trained on FEI)."),
            param("Scale factor", self.w_scale, "Image shrink step between scans. Smaller = finer and slower, may find more faces."),
            param("Min neighbors", self.w_neighbors, "Agreeing detections needed to keep a face. Higher = fewer false positives, may miss faces."),
            param("Minimum face size", self.w_min, "Ignore faces smaller than this."),
            param("Maximum face size", self.w_max, "Ignore faces larger than this. 0 = no limit.")))

        self.w_pre = QComboBox()
        for name, key in PREPROCESS_CHOICES:
            self.w_pre.addItem(name, key)
        self.w_clip = NumberRow(1.0, 10.0, 2.0, 0.5, 1)
        self.w_tile = NumberRow(2, 16, 8, 1, 0)
        self.p_clip = param("CLAHE clip limit", self.w_clip, "Contrast limit. Higher = stronger local contrast.")
        self.p_tile = param("CLAHE tile size", self.w_tile, "Grid of local regions (N×N).")
        bl.addWidget(card("Preprocessing", param("Detector input", self.w_pre,
            "Applied to the detector's input only. Saved crops always come from the original pixels."),
            self.p_clip, self.p_tile))

        self.w_profile = QCheckBox("Also search side views (profile)")
        self.w_rot = QComboBox()
        for name, val in ROTATION_CHOICES:
            self.w_rot.addItem(name, val)
        self.w_iou = NumberRow(0.1, 0.9, 0.3, 0.05, 2)
        self.p_iou = param("Overlap merge", self.w_iou, "Extra-pass boxes overlapping a kept face by more than this are dropped.")
        prof = param("Profile faces", self.w_profile, "Adds the profile cascade, also on the mirrored image. Slower; side views suit recognition poorly.")
        bl.addWidget(card("Extra search", prof,
            param("Rotation search", self.w_rot, "Also looks for tilted faces. Tilted crops are rotated upright. Slower."),
            self.p_iou))

        self.w_margin = NumberRow(0, 50, 0, 1, 0, suffix=" %")
        bl.addWidget(card("Crops", param("Crop margin", self.w_margin,
            "Extra context around each face in saved crops. Keep 0 % for the recognition pipeline.")))

        max_k = self.recognizer.pca.max_components if self.recognizer is not None else 500
        init_k = self.recognizer.active_n_components if self.recognizer is not None else 150
        init_metric = self.recognizer.metric if self.recognizer is not None else "euclidean"
        self.lbl_recog_status = QLabel(self._recog_status_text())
        self.lbl_recog_status.setObjectName("hint")
        self.lbl_recog_status.setWordWrap(True)
        self.w_recog_k = NumberRow(1, max_k, init_k, 1, 0)
        self.w_recog_metric = QComboBox()
        for m in RECOG_METRICS:
            self.w_recog_metric.addItem(m.capitalize(), m)
        self.w_recog_metric.setCurrentIndex(max(0, self.w_recog_metric.findData(init_metric)))
        self.w_recog_thr_on = QCheckBox("Reject unknown faces above threshold")
        self.w_recog_thr = NumberRow(0.05, 30.0, 12.38, 0.25, 2)
        self.p_recog_thr = param("Distance threshold", self.w_recog_thr,
            "Faces with nearest-neighbor PCA distance above this are labeled Unknown.")
        self.p_recog_k = param("Principal components (K)", self.w_recog_k, self._recog_k_hint(init_k))
        self.w_recog_k.changed.connect(self._recognition_settings_changed)
        self.w_recog_metric.currentIndexChanged.connect(self._recognition_settings_changed)
        self.w_recog_thr_on.toggled.connect(self._recognition_settings_changed)
        self.w_recog_thr.changed.connect(self._recognition_settings_changed)
        rec_card = card(
            "Recognition (Eigenfaces)",
            self.lbl_recog_status,
            self.p_recog_k,
            param("Distance metric", self.w_recog_metric, "PCA-space distance used by 1-NN matching."),
            self.w_recog_thr_on,
            self.p_recog_thr,
        )
        rec_card.setEnabled(self.recognizer is not None)
        bl.addWidget(rec_card)
        bl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.viewport().setAutoFillBackground(False)
        scroll.setWidget(body)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll, 1)

        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setTextVisible(False)
        self.busy.setVisible(False)
        outer.addWidget(self.busy)
        self.btn_apply = QPushButton("Apply / Re-detect")
        self.btn_apply.setObjectName("primary")
        self.btn_apply.clicked.connect(self.detect)
        self.btn_reset = QPushButton("Reset to defaults")
        self.btn_reset.clicked.connect(self.reset_defaults)
        self.chk_auto = QCheckBox("Auto-apply when settings change")
        outer.addWidget(self.btn_apply)
        outer.addWidget(self.btn_reset)
        outer.addWidget(self.chk_auto)

        for w in (self.w_scale, self.w_neighbors, self.w_min, self.w_max, self.w_clip, self.w_tile, self.w_iou, self.w_margin):
            w.changed.connect(self._settings_changed)
        for c in (self.w_cascade, self.w_pre, self.w_rot):
            c.currentIndexChanged.connect(self._settings_changed)
        self.w_profile.toggled.connect(self._settings_changed)
        p.setMinimumWidth(330)
        return p

    def _build_menu(self) -> None:
        bar = self.menuBar()
        bar.setStyleSheet("QMenuBar { background:#0e1117; } QMenuBar::item { padding:5px 12px; background:transparent; } "
                          "QMenuBar::item:selected { background:#232a3b; }")
        f = bar.addMenu("&File")
        for text, key, fn in (("Open image…", "Ctrl+O", self.choose_image),
                              ("Open dataset folder…", "Ctrl+Shift+O", self.choose_dataset),
                              ("Save results…", "Ctrl+S", self.save_results)):
            a = QAction(text, self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(fn)
            f.addAction(a)
        f.addSeparator()
        q = QAction("Quit", self)
        q.setShortcut(QKeySequence("Ctrl+Q"))
        q.triggered.connect(self.close)
        f.addAction(q)
        d = bar.addMenu("&Detection")
        a = QAction("Apply / Re-detect", self)
        a.setShortcut(QKeySequence("Ctrl+R"))
        a.triggered.connect(self.detect)
        d.addAction(a)
        r = QAction("Reset to defaults", self)
        r.triggered.connect(self.reset_defaults)
        d.addAction(r)

    # -- settings <-> config -----------------------------------------------------------------
    def read_config(self) -> DetectorConfig:
        return DetectorConfig(
            cascade=self.w_cascade.currentData(), scale_factor=round(self.w_scale.value(), 2),
            min_neighbors=int(self.w_neighbors.value()), min_size=int(self.w_min.value()),
            max_size=int(self.w_max.value()), preprocess=self.w_pre.currentData(),
            clahe_clip=self.w_clip.value(), clahe_tile=int(self.w_tile.value()),
            profile=self.w_profile.isChecked(), rotation_max=int(self.w_rot.currentData()),
            merge_iou=self.w_iou.value(), crop_margin=self.w_margin.value() / 100.0)

    def apply_config(self, cfg: DetectorConfig) -> None:
        rows = (self.w_scale, self.w_neighbors, self.w_min, self.w_max, self.w_clip, self.w_tile, self.w_iou, self.w_margin)
        for r in rows:
            r.setBlocked(True)
        for c in (self.w_cascade, self.w_pre, self.w_rot, self.w_profile):
            c.blockSignals(True)
        self.w_cascade.setCurrentIndex(self.w_cascade.findData(cfg.cascade))
        self.w_scale.setValue(cfg.scale_factor)
        self.w_neighbors.setValue(cfg.min_neighbors)
        self.w_min.setValue(cfg.min_size)
        self.w_max.setValue(cfg.max_size)
        self.w_pre.setCurrentIndex(self.w_pre.findData(cfg.preprocess))
        self.w_clip.setValue(cfg.clahe_clip)
        self.w_tile.setValue(cfg.clahe_tile)
        self.w_profile.setChecked(cfg.profile)
        self.w_rot.setCurrentIndex(self.w_rot.findData(cfg.rotation_max))
        self.w_iou.setValue(cfg.merge_iou)
        self.w_margin.setValue(round(cfg.crop_margin * 100))
        for r in rows:
            r.setBlocked(False)
            r.slider.setValue(round(r.spin.value() * r._k))
        for c in (self.w_cascade, self.w_pre, self.w_rot, self.w_profile):
            c.blockSignals(False)
        self._sync_enabled()

    def _sync_enabled(self) -> None:
        clahe = self.w_pre.currentData() == "clahe"
        for p, w in ((self.p_clip, self.w_clip), (self.p_tile, self.w_tile)):
            p.setEnabled(clahe)
            w.setEnabled(clahe)
        multi = self.w_profile.isChecked() or self.w_rot.currentData() > 0
        self.p_iou.setEnabled(multi)
        thr_on = self.w_recog_thr_on.isChecked()
        self.p_recog_thr.setEnabled(self.recognizer is not None and thr_on)

    # -- recognition integration -------------------------------------------------------------
    def _load_recognizer(self) -> None:
        if EigenfaceRecognizer is None:
            self.recog_error = f"Recognition package unavailable: {_RECOG_IMPORT_ERROR}"
            return
        if not DEFAULT_RECOG_MODEL.is_file():
            self.recog_error = "Trained model not found. Run: python -m scripts.train_recognizer"
            return
        try:
            self.recognizer = EigenfaceRecognizer.load(DEFAULT_RECOG_MODEL)
        except Exception as exc:
            self.recognizer = None
            self.recog_error = f"Failed to load PCA model: {exc}"

    def _recog_status_text(self) -> str:
        if self.recognizer is None:
            return self.recog_error or "Recognition unavailable."
        assert self.recognizer.pca is not None
        return (
            f"Loaded Eigenfaces model · {self.recognizer.pca.n_samples_} train faces · "
            f"max K={self.recognizer.pca.max_components}"
        )

    def _recog_k_hint(self, k: int | None = None) -> str:
        if self.recognizer is None or self.recognizer.pca is None:
            return "Number of eigenfaces used for projection."
        val = int(self.w_recog_k.value()) if k is None else int(k)
        cum_var = float(self.recognizer.pca.cumulative_variance_ratio(val)[-1]) * 100.0
        return f"K = {val} captures {cum_var:.2f}% of cumulative training variance."

    def _recognition_settings_changed(self) -> None:
        self._sync_enabled()
        self.p_recog_k.hint_label.setText(self._recog_k_hint())
        if self.crops:
            self._run_recognition()
            self._fill_faces()

    def _run_recognition(self) -> None:
        if self.recognizer is None or not self.crops:
            self.predictions = []
            self.stat_recog.set("–" if self.recognizer is not None else "No model")
            return
        k = int(self.w_recog_k.value())
        metric = self.w_recog_metric.currentData() or "euclidean"
        thr = float(self.w_recog_thr.value()) if self.w_recog_thr_on.isChecked() else None
        preds, _ = self.recognizer.predict_crops(self.crops, n_components=k, metric=metric, threshold=thr)
        self.predictions = preds
        if self.result and self.result.faces:
            best_idx = max(range(len(self.result.faces)), key=lambda idx: self.result.faces[idx].size)
            p = preds[best_idx]
            self.stat_recog.set(f"Subject {p.identity}" if p.is_known else "Unknown")
        else:
            self.stat_recog.set("–")

    def _settings_changed(self) -> None:
        # keep max >= min when a maximum is set
        if self.w_max.value() and self.w_max.value() < self.w_min.value():
            self.w_max.setValue(self.w_min.value())
        self._sync_enabled()
        if self.chk_auto.isChecked() and self.image is not None:
            self._timer.start()

    def reset_defaults(self) -> None:
        self.apply_config(DetectorConfig())
        if self.image is not None:
            self.detect()

    # -- opening images / datasets -----------------------------------------------------------
    def _saved_dataset_dir(self) -> Path | None:
        for cand in (os.environ.get("FEI_DATASET_DIR"), self.settings.value("dataset_dir")):
            if cand and Path(cand).is_dir():
                return Path(cand)
        return None

    def choose_dataset(self) -> None:
        start = self.settings.value("dataset_dir") or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Select dataset folder", start)
        if folder:
            self.open_dataset(Path(folder))

    def open_dataset(self, folder: Path, select_first: bool = False) -> None:
        folder = Path(folder)
        if not folder.is_dir():
            QMessageBox.warning(self, "Dataset folder", f"Folder not found:\n{folder}")
            return
        self.setCursor(Qt.WaitCursor)
        try:
            files = find_images(folder)
        finally:
            self.unsetCursor()
        if not files:
            QMessageBox.warning(self, "Dataset folder", f"No images found in:\n{folder}")
            return
        self.settings.setValue("dataset_dir", str(folder))
        self._dataset_files = files
        self.dataset_label.setText(str(folder))
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for p in files:
            it = QListWidgetItem(p.name)
            it.setData(Qt.UserRole, str(p))
            it.setToolTip(str(p))
            self.file_list.addItem(it)
        self.file_list.blockSignals(False)
        self.filter.clear()
        self._update_count()
        if select_first:
            self.file_list.setCurrentRow(0)

    def _apply_filter(self, text: str) -> None:
        t = text.strip().lower()
        for i in range(self.file_list.count()):
            it = self.file_list.item(i)
            it.setHidden(bool(t) and t not in it.text().lower())
        self._update_count()

    def _update_count(self) -> None:
        shown = sum(not self.file_list.item(i).isHidden() for i in range(self.file_list.count()))
        self.count_label.setText(f"{shown} of {self.file_list.count()} images" if self.file_list.count() else "")

    def _step(self, d: int) -> None:
        row = self.file_list.currentRow()
        n = self.file_list.count()
        i = row + d
        while 0 <= i < n and self.file_list.item(i).isHidden():
            i += d
        if 0 <= i < n:
            self.file_list.setCurrentRow(i)

    def _on_file_selected(self, cur, _prev) -> None:
        if cur is not None:
            self.open_image(Path(cur.data(Qt.UserRole)), from_list=True)

    def choose_image(self) -> None:
        start = self.settings.value("image_dir") or self.settings.value("dataset_dir") or str(Path.home())
        exts = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        path, _ = QFileDialog.getOpenFileName(self, "Open image", start, f"Images ({exts});;All files (*)")
        if path:
            self.open_image(Path(path))

    def open_image(self, path: Path, from_list: bool = False) -> None:
        try:
            img = read_image(path)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot open image", f"{path.name}\n\n{exc}")
            self.statusBar().showMessage(f"Failed to open {path.name}")
            return
        if not from_list:
            self.settings.setValue("image_dir", str(path.parent))
            self.file_list.blockSignals(True)
            self.file_list.setCurrentRow(-1)
            self.file_list.blockSignals(False)
        self._token += 1
        self.image, self.image_path = img, Path(path)
        self.result = None
        self.crops = []
        self.predictions = []
        self.stat_recog.set("–" if self.recognizer is not None else "No model")
        self.viewer.set_image(self._display_image())
        self.viewer.set_faces([])
        self._fill_faces()
        h, w = img.shape[:2]
        self.stat_size.set(f"{w}×{h}")
        self.setWindowTitle(f"Face Detection & Recognition · {Path(path).name}")
        self.detect()

    # -- detection ---------------------------------------------------------------------------
    def detect(self) -> None:
        if self.image is None:
            self.statusBar().showMessage("Open an image first")
            return
        if self._running:
            self._dirty = True
            return
        cfg = self.read_config()
        try:
            cfg.validate()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid settings", str(exc))
            return
        self.cfg = cfg
        self.detector.config = cfg
        self._running = True
        self._job_token = self._token
        self._set_busy(True)
        self.pool.start(_DetectJob(self.detector, self.image, cfg, self._token, self.signals))

    def _set_busy(self, busy: bool) -> None:
        self.busy.setVisible(busy)
        self.btn_apply.setEnabled(not busy)
        self.btn_apply.setText("Detecting…" if busy else "Apply / Re-detect")

    def _on_done(self, token: int, result) -> None:
        self._running = False
        self._set_busy(False)
        if token == self._token:
            self.result = result
            self.crops = [self.detector.crop(self.image, f, self.cfg.crop_margin) for f in result.faces]
            self._run_recognition()
            self.stat_faces.set(str(len(result.faces)))
            self.stat_time.set(f"{result.time_ms:.0f} ms")
            self._fill_faces()
            self._refresh_view()
            if self.predictions:
                p0 = self.predictions[0]
                lbl0 = f"Subject {p0.identity}" if p0.is_known else "Unknown"
                self.statusBar().showMessage(
                    f"{len(result.faces)} face(s) in {result.time_ms:.1f} ms · #1 → {lbl0} (d={p0.distance:.2f})"
                )
            else:
                self.statusBar().showMessage(f"{len(result.faces)} face(s) in {result.time_ms:.1f} ms")
        if self._dirty or token != self._token:
            self._dirty = False
            self.detect()

    def _on_failed(self, token: int, message: str) -> None:
        self._running = False
        self._set_busy(False)
        self._dirty = False
        QMessageBox.critical(self, "Detection failed", message)

    # -- display -----------------------------------------------------------------------------
    def _view_mode(self) -> int:
        return next(i for i, b in enumerate(self.view_buttons) if b.isChecked())

    def _display_image(self) -> np.ndarray | None:
        if self.image is None:
            return None
        if self._view_mode() == 2 and self.result is not None:
            return self.result.detector_input
        return self.image

    def _refresh_view(self) -> None:
        mode = self._view_mode()
        self.viewer.set_image(self._display_image(), keep_view=True)
        faces = self.result.faces if self.result else []
        self.viewer.set_faces(faces, self.face_list.currentRow(), show=mode != 1)

    def _fill_faces(self) -> None:
        self.face_list.blockSignals(True)
        self.face_list.clear()
        faces = self.result.faces if self.result else []
        for i, (f, crop) in enumerate(zip(faces, self.crops), 1):
            pix = QPixmap.fromImage(qimage_from_array(crop)).scaled(84, 84, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            tag = " · profile" if f.view == "profile" else (f" · {f.angle:+d}°" if f.angle else "")
            pred = self.predictions[i - 1] if i - 1 < len(self.predictions) else None
            if pred is not None:
                ident = f"Subject {pred.identity}" if pred.is_known else "Unknown"
                label = f"#{i} {ident}\nd={pred.distance:.2f} · sim={pred.similarity * 100:.0f}%"
                rec_tip = f"\n{ident} · distance {pred.distance:.3f} · similarity {pred.similarity * 100:.1f}%"
            else:
                label = f"#{i}  {crop.shape[1]}×{crop.shape[0]}{tag}"
                rec_tip = ""
            it = QListWidgetItem(QIcon(pix), label)
            it.setToolTip(f"score {f.score:.2f} · box x={f.x} y={f.y} w={f.w} h={f.h}{rec_tip}\nDouble-click to enlarge")
            self.face_list.addItem(it)
        self.face_list.blockSignals(False)
        self._update_save_buttons()

    def _update_save_buttons(self) -> None:
        has = bool(self.crops)
        self.save_all.setEnabled(has)
        self.save_res.setEnabled(self.result is not None)
        self.save_one.setEnabled(has and self.face_list.currentRow() >= 0)

    def _select_face(self, i: int) -> None:
        self.face_list.setCurrentRow(i)

    def _on_face_row(self, row: int) -> None:
        self._update_save_buttons()
        if self.result:
            self.viewer.set_faces(self.result.faces, row, show=self._view_mode() != 1)

    # -- saving ------------------------------------------------------------------------------
    def _stem(self) -> str:
        return self.image_path.stem if self.image_path else "image"

    def _crop_array(self, i: int, recognition: bool) -> np.ndarray:
        crop = self.crops[i]
        return (to_recognition_format(crop) * 255).round().astype(np.uint8) if recognition else crop

    def _last_out_dir(self) -> str:
        return self.settings.value("out_dir") or (str(self.image_path.parent) if self.image_path else str(Path.home()))

    def save_selected(self, recognition: bool) -> None:
        i = self.face_list.currentRow()
        if i < 0 or i >= len(self.crops):
            return
        suffix = "_recog" if recognition else ""
        default = str(Path(self._last_out_dir()) / f"{self._stem()}_face{i + 1:02d}{suffix}.png")
        path, _ = QFileDialog.getSaveFileName(self, "Save face crop", default, "PNG (*.png);;JPEG (*.jpg)")
        if path:
            self._write(path, self._crop_array(i, recognition))

    def save_all_crops(self, recognition: bool) -> None:
        if not self.crops:
            return
        folder = QFileDialog.getExistingDirectory(self, "Save all crops to…", self._last_out_dir())
        if not folder:
            return
        self.settings.setValue("out_dir", folder)
        suffix = "_recog" if recognition else ""
        try:
            for i in range(len(self.crops)):
                write_image(Path(folder) / f"{self._stem()}_face{i + 1:02d}{suffix}.png", self._crop_array(i, recognition))
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        self.statusBar().showMessage(f"Saved {len(self.crops)} crop(s) to {folder}")

    def save_results(self) -> None:
        if self.result is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Save results to…", self._last_out_dir())
        if not folder:
            return
        self.settings.setValue("out_dir", folder)
        out = Path(folder) / f"{self._stem()}_detection"
        try:
            out.mkdir(exist_ok=True)
            write_image(out / f"{self._stem()}_annotated.png", draw_faces(self.image, self.result.faces))
            write_image(out / f"{self._stem()}_detector_input.png", self.result.detector_input)
            for i in range(len(self.crops)):
                write_image(out / f"{self._stem()}_face{i + 1:02d}.png", self.crops[i])
            face_records = []
            for idx, f in enumerate(self.result.faces):
                rec = f.to_dict()
                if idx < len(self.predictions):
                    rec["recognition"] = self.predictions[idx].to_dict()
                face_records.append(rec)
            summary = {"image": self.image_path.name if self.image_path else None,
                       "image_size": list(self.result.image_size), "time_ms": round(self.result.time_ms, 2),
                       "settings": asdict(self.cfg), "faces": face_records}
            (out / f"{self._stem()}_detections.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        self.statusBar().showMessage(f"Results saved to {out}")

    def _write(self, path: str, arr: np.ndarray) -> None:
        try:
            write_image(path, arr)
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return
        self.settings.setValue("out_dir", str(Path(path).parent))
        self.statusBar().showMessage(f"Saved {path}")

    def show_face_dialog(self) -> None:
        i = self.face_list.currentRow()
        if 0 <= i < len(self.crops):
            pred = self.predictions[i] if i < len(self.predictions) else None
            dlg = FaceDialog(self, f"Face #{i + 1}", self.crops[i],
                             lambda recog, i=i: self.save_selected(recog), prediction=pred)
            dlg.exec()

    # -- drag & drop -------------------------------------------------------------------------
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_dir():
                self.open_dataset(p, select_first=True)
                return
            if p.suffix.lower() in IMAGE_EXTS:
                self.open_image(p)
                return


def apply_dark_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, colour in ((QPalette.Window, "#11141b"), (QPalette.Base, "#12161f"), (QPalette.Text, "#e4e8f1"),
                         (QPalette.WindowText, "#e4e8f1"), (QPalette.Button, "#232a3b"), (QPalette.ButtonText, "#e4e8f1"),
                         (QPalette.Highlight, "#3b82f6"), (QPalette.HighlightedText, "#ffffff"),
                         (QPalette.ToolTipBase, "#232a3b"), (QPalette.ToolTipText, "#e4e8f1")):
        pal.setColor(role, QColor(colour))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Face detection desktop app (Viola-Jones).")
    parser.add_argument("image", nargs="?", type=Path, help="optional image to open")
    parser.add_argument("--dataset-dir", type=Path, help="local FEI dataset folder (else $FEI_DATASET_DIR or last used)")
    args, qt_args = parser.parse_known_args(argv)
    app = QApplication([sys.argv[0], *qt_args])
    apply_dark_theme(app)
    win = MainWindow(args.dataset_dir, args.image)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
