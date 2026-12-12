"""FaceScope - desktop demo of Member 2's from-scratch Viola-Jones face detector.

    python -m app                 # from the repository root
    python -m app path/to/img.jpg # open an image straight away

The UI only talks to the public ``face_detection`` API (FaceDetector, DetectionParams,
extract_faces) and to the optional recognition plug-in (app/integration.py).
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QScrollArea, QSpinBox, QSplitter, QTabWidget, QVBoxLayout,
                               QWidget)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from project_paths import PROCESSED, RAW  # noqa: E402

from face_detection import DetectionParams, FaceDetector, extract_faces  # noqa: E402
from face_detection.detector import DEFAULT_MODEL, to_gray  # noqa: E402

from . import theme  # noqa: E402
from .integration import load_recognizer  # noqa: E402
from .widgets import FaceCard, FunnelChart, ImageCanvas, StatCard, feature_overlay, to_qpixmap  # noqa: E402
from .worker import start_detection  # noqa: E402

IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)"
MAX_PIXELS = 40_000_000


def read_image(path: str) -> np.ndarray:
    """Robust reader (unicode paths, clear errors)."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"File not found: {path}")
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError(f"'{p.name}' is not an image OpenCV can read (supported: JPG, PNG, BMP, TIFF, WebP).")
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        raise ValueError(f"'{p.name}' is too large ({img.shape[1]}×{img.shape[0]}).")
    return img


def section(text: str) -> QLabel:
    lab = QLabel(text.upper())
    lab.setObjectName("section")
    return lab


class MainWindow(QMainWindow):
    def __init__(self, model_path=DEFAULT_MODEL):
        super().__init__()
        self.setWindowTitle("FaceScope · Viola–Jones face detection")
        self.resize(1360, 860)
        self.detector = None
        self.model_error = None
        try:
            self.detector = FaceDetector.load(model_path)
        except Exception as exc:
            self.model_error = str(exc)
        self.recognizer = load_recognizer()
        self.image = None
        self.image_path = None
        self.result = None
        self.crops = None
        self.cards = []
        self._thread = None
        self._build()
        self._wire()
        self._refresh_buttons()
        if self.model_error:
            self.show_error(f"Model could not be loaded: {self.model_error}")

    # ================================================================== layout
    def _build(self):
        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 12, 16, 8)
        outer.setSpacing(12)

        # --- header
        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(0)
        t = QLabel("FaceScope")
        t.setObjectName("title")
        st = QLabel("Viola–Jones face detection · implemented from scratch in NumPy")
        st.setObjectName("subtitle")
        titles.addWidget(t)
        titles.addWidget(st)
        head.addLayout(titles)
        head.addStretch(1)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedWidth(120)
        self.busy.hide()
        head.addWidget(self.busy)
        self.btn_open = QPushButton("Open image")
        self.btn_run = QPushButton("Detect faces")
        self.btn_run.setObjectName("primary")
        self.btn_save = QPushButton("Save annotated")
        self.btn_export = QPushButton("Export crops")
        for b in (self.btn_open, self.btn_save, self.btn_export, self.btn_run):
            head.addWidget(b)
        outer.addLayout(head)

        self.error = QLabel()
        self.error.setObjectName("error")
        self.error.setWordWrap(True)
        self.error.hide()
        outer.addWidget(self.error)

        # --- body: canvas | sidebar
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(10)
        left = QFrame()
        left.setObjectName("panel")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 8, 8, 8)
        bar = QHBoxLayout()
        self.chk_boxes = QCheckBox("Detections")
        self.chk_boxes.setChecked(True)
        self.chk_raw = QCheckBox("Raw cascade hits (before NMS)")
        self.chk_orig = QCheckBox("Original only")
        self.file_label = QLabel("No image loaded")
        self.file_label.setObjectName("muted")
        for w in (self.chk_boxes, self.chk_raw, self.chk_orig):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.file_label)
        ll.addLayout(bar)
        self.canvas = ImageCanvas()
        ll.addWidget(self.canvas, 1)
        split.addWidget(left)

        side = QFrame()
        side.setObjectName("panel")
        side.setMinimumWidth(380)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(12, 8, 12, 12)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._results_tab(), "Results")
        self.tabs.addTab(self._params_tab(), "Parameters")
        self.tabs.addTab(self._model_tab(), "Model")
        sl.addWidget(self.tabs)
        split.addWidget(side)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([940, 400])
        outer.addWidget(split, 1)
        self.setCentralWidget(root)
        self.statusBar().showMessage("Ready" if self.detector else "No model loaded")

    def _scroll(self, inner: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(inner)
        return sa

    def _results_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 10, 4, 0)
        lay.setSpacing(10)
        grid = QGridLayout()
        grid.setSpacing(8)
        self.stat_faces = StatCard("faces detected")
        self.stat_time = StatCard("processing time")
        self.stat_windows = StatCard("windows scanned")
        self.stat_levels = StatCard("pyramid levels")
        for i, c in enumerate((self.stat_faces, self.stat_time, self.stat_windows, self.stat_levels)):
            grid.addWidget(c, i // 2, i % 2)
        lay.addLayout(grid)
        lay.addWidget(section("Detected faces"))
        self.faces_box = QVBoxLayout()
        self.faces_box.setSpacing(8)
        self.no_faces = QLabel("Run detection to see faces here.")
        self.no_faces.setObjectName("muted")
        self.faces_box.addWidget(self.no_faces)
        lay.addLayout(self.faces_box)
        lay.addWidget(section("Cascade funnel"))
        expl = QLabel("Windows still alive after each stage (log scale). Most background "
                      "is rejected by the first, tiny stages, which is why Viola–Jones is fast.")
        expl.setObjectName("muted")
        expl.setWordWrap(True)
        lay.addWidget(expl)
        self.funnel = FunnelChart()
        lay.addWidget(self.funnel)
        lay.addStretch(1)
        return self._scroll(w)

    def _params_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 10, 4, 0)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        form.setVerticalSpacing(10)
        p = self.detector.params if self.detector else DetectionParams()
        self.sp_scale = QDoubleSpinBox(decimals=2, minimum=1.05, maximum=2.0, singleStep=0.05, value=p.scale_factor)
        self.sp_step = QSpinBox(minimum=1, maximum=8, value=p.step)
        self.sp_min = QSpinBox(minimum=24, maximum=2000, singleStep=8, value=p.min_size, suffix=" px")
        self.sp_nb = QSpinBox(minimum=0, maximum=40, value=p.min_neighbors)
        self.sp_iou = QDoubleSpinBox(decimals=2, minimum=0.05, maximum=0.9, singleStep=0.05, value=p.iou_threshold)
        self.sp_width = QSpinBox(minimum=0, maximum=4000, singleStep=100, value=p.max_width or 0, suffix=" px")
        self.sp_width.setSpecialValueText("off")
        tips = {
            self.sp_scale: "Ratio between pyramid scales. Smaller = more scales, slower, finer.",
            self.sp_step: "Window stride in pixels of each pyramid level.",
            self.sp_min: "Smallest face side searched (pixels of the input image).",
            self.sp_nb: "Raw detections a face needs besides its best window (voting). Higher = fewer false positives.",
            self.sp_iou: "IoU above which two raw windows count as the same face during NMS.",
            self.sp_width: "Wider images are downscaled to this width before detection (speed).",
        }
        for wid, label in ((self.sp_scale, "Scale factor"), (self.sp_step, "Step"), (self.sp_min, "Min face size"),
                           (self.sp_nb, "Min neighbors"), (self.sp_iou, "NMS IoU"), (self.sp_width, "Max width")):
            wid.setToolTip(tips[wid])
            form.addRow(label, wid)
        lay.addLayout(form)
        row = QHBoxLayout()
        self.btn_rerun = QPushButton("Apply && re-run")
        self.btn_reset = QPushButton("Reset defaults")
        row.addWidget(self.btn_reset)
        row.addWidget(self.btn_rerun)
        lay.addLayout(row)
        note = QLabel("Defaults were selected on held-out validation subjects. Lowering "
                      "'Min neighbors' to 2-3 finds more faces (harder poses, dark photos) at a small "
                      "risk of false positives; 'Step' 2 is about twice as fast.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addStretch(1)
        return self._scroll(w)

    def _model_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 10, 4, 0)
        lay.setSpacing(8)
        if not self.detector:
            lay.addWidget(QLabel("No model loaded."))
            lay.addStretch(1)
            return self._scroll(w)
        c = self.detector.cascade
        info = QLabel(f"<b>{len(c)}</b> stages · <b>{c.n_features}</b> Haar features · window "
                      f"{c.window}×{c.window}<br>features per stage: {', '.join(str(len(s)) for s in c.stages)}"
                      f"<br>trained: {c.meta.get('trained', '?')} ({c.meta.get('training_minutes', '?')} min)")
        info.setWordWrap(True)
        lay.addWidget(info)
        mean = None
        mp = PROCESSED / "train_mean_face.npy"
        if mp.exists():
            m = np.load(mp)
            mean = cv2.resize(m.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA)
        for s in range(min(2, len(c))):
            lay.addWidget(section(f"Stage {s + 1} features on the mean face"))
            lab = QLabel()
            lab.setPixmap(to_qpixmap(feature_overlay(c, mean, s, 112)))
            lay.addWidget(lab)
        expl = QLabel("White rectangles add pixel sums, black ones subtract. The first features "
                      "learned are the classic Viola–Jones ones: the forehead is brighter than the "
                      "eye band, and the eye band is darker than the strips above and below it.")
        expl.setObjectName("muted")
        expl.setWordWrap(True)
        lay.addWidget(expl)
        rec = QLabel(f"Recognition plug-in: {getattr(self.recognizer, 'name', 'connected')}"
                     if self.recognizer else "Recognition plug-in: not connected (Member 3, see app/integration.py)")
        rec.setObjectName("muted")
        rec.setWordWrap(True)
        lay.addWidget(rec)
        lay.addStretch(1)
        return self._scroll(w)

    # ================================================================== wiring
    def _wire(self):
        self.btn_open.clicked.connect(self.open_dialog)
        self.btn_run.clicked.connect(self.run_detection)
        self.btn_rerun.clicked.connect(self.run_detection)
        self.btn_reset.clicked.connect(self.reset_params)
        self.btn_save.clicked.connect(self.save_annotated)
        self.btn_export.clicked.connect(self.export_crops)
        self.canvas.fileDropped.connect(self.load_path)
        for chk in (self.chk_boxes, self.chk_raw, self.chk_orig):
            chk.toggled.connect(self._update_overlays)
        self.chk_raw.toggled.connect(lambda on: on and self.result is not None and not self.result.raw_boxes
                                     and self.run_detection())
        for seq, fn in ((QKeySequence.Open, self.open_dialog), (QKeySequence("Ctrl+R"), self.run_detection),
                        (QKeySequence("F5"), self.run_detection), (QKeySequence.Save, self.save_annotated),
                        (QKeySequence("Ctrl+E"), self.export_crops)):
            act = QAction(self)
            act.setShortcut(seq)
            act.triggered.connect(fn)
            self.addAction(act)

    def _refresh_buttons(self):
        running = self._thread is not None
        ready = self.detector is not None and self.image is not None
        self.btn_run.setEnabled(ready and not running)
        self.btn_rerun.setEnabled(ready and not running)
        has = self.result is not None and bool(self.result.faces)
        self.btn_save.setEnabled(self.result is not None)
        self.btn_export.setEnabled(has)
        self.busy.setVisible(running)

    def show_error(self, msg: str | None):
        self.error.setVisible(bool(msg))
        self.error.setText(msg or "")
        if msg:
            self.statusBar().showMessage("Error")

    def params(self) -> DetectionParams:
        return DetectionParams(scale_factor=self.sp_scale.value(), step=self.sp_step.value(),
                               min_size=self.sp_min.value(), min_neighbors=self.sp_nb.value(),
                               iou_threshold=self.sp_iou.value(), max_width=self.sp_width.value() or None)

    def reset_params(self):
        p = DetectionParams()
        self.sp_scale.setValue(p.scale_factor)
        self.sp_step.setValue(p.step)
        self.sp_min.setValue(p.min_size)
        self.sp_nb.setValue(p.min_neighbors)
        self.sp_iou.setValue(p.iou_threshold)
        self.sp_width.setValue(p.max_width or 0)

    # ================================================================== actions
    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", str(RAW), IMAGE_FILTER)
        if path:
            self.load_path(path)

    def load_path(self, path: str):
        try:
            img = read_image(path)
        except Exception as exc:
            self.show_error(str(exc))
            return
        self.show_error(None)
        self.image, self.image_path, self.result, self.crops = img, Path(path), None, None
        self.canvas.set_image(img)
        self.file_label.setText(f"{Path(path).name}  ·  {img.shape[1]}×{img.shape[0]}")
        self._clear_results()
        self._refresh_buttons()
        if self.detector:
            self.run_detection()

    def run_detection(self):
        if self.detector is None or self.image is None or self._thread is not None:
            return
        self.show_error(None)
        self.statusBar().showMessage("Detecting…")
        self._thread = start_detection(self, self.detector, self.image, self.params(),
                                       self.chk_raw.isChecked(), self._on_result, self._on_error)
        self._refresh_buttons()

    def _done(self):
        if self._thread is not None:
            self._thread.wait(2000)
        self._thread = None
        self._refresh_buttons()

    def _on_error(self, msg: str):
        self._done()
        self.show_error(f"Detection failed: {msg}")

    def _on_result(self, res):
        self._done()
        self.result = res
        gray = to_gray(self.image)
        self.crops = extract_faces(gray, res.faces)
        identities = [None] * len(res.faces)
        if self.recognizer is not None and len(res.faces):
            try:
                identities = [f"{n} ({s:.2f})" for n, s in self.recognizer.predict(self.crops)]
            except Exception as exc:
                self.show_error(f"Recognition plug-in failed: {exc}")
        self.stat_faces.set(str(len(res.faces)))
        self.stat_time.set(f"{res.time_ms:.0f} ms")
        self.stat_windows.set(f"{res.stage_counts[0]:,}")
        self.stat_levels.set(str(res.n_levels))
        self._clear_faces()
        if not res.faces:
            self.no_faces.setText("No faces found. Try a smaller 'Min neighbors' or 'Min face size' "
                                  "under Parameters. This detector is frontal-only.")
            self.no_faces.show()
        for i, f in enumerate(res.faces):
            card = FaceCard(i, f, self.crops[i], identities[i])
            card.clicked.connect(self._select_face)
            self.faces_box.addWidget(card)
            self.cards.append(card)
        self.funnel.set_counts(res.stage_counts, [len(s) for s in self.detector.cascade.stages])
        self._update_overlays()
        self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage(
            f"{len(res.faces)} face(s) · {res.time_ms:.0f} ms · {res.n_raw} raw hits → NMS → {len(res.faces)}")

    def _select_face(self, idx: int):
        for c in self.cards:
            c.set_selected(c.idx == idx)
        self.canvas.select(idx)

    def _update_overlays(self):
        if self.result is None:
            return
        show = self.chk_boxes.isChecked() and not self.chk_orig.isChecked()
        raw = self.result.raw_boxes if self.chk_raw.isChecked() and not self.chk_orig.isChecked() else []
        self.canvas.set_overlays(self.result.faces if show else [], raw, show or bool(raw))

    def _clear_faces(self):
        for c in self.cards:
            c.setParent(None)
            c.deleteLater()
        self.cards = []
        self.no_faces.hide()

    def _clear_results(self):
        self._clear_faces()
        self.no_faces.setText("Run detection to see faces here.")
        self.no_faces.show()
        for c in (self.stat_faces, self.stat_time, self.stat_windows, self.stat_levels):
            c.set("—")
        self.funnel.set_counts([], [])

    def save_annotated(self):
        pm = self.canvas.annotated()
        if pm is None:
            return
        default = str((self.image_path.parent if self.image_path else ROOT) / f"{self.image_path.stem}_faces.png")
        path, _ = QFileDialog.getSaveFileName(self, "Save annotated image", default, "PNG (*.png);;JPEG (*.jpg)")
        if path and not pm.save(path):
            self.show_error(f"Could not write {path}")
        elif path:
            self.statusBar().showMessage(f"Saved {path}")

    def export_crops(self):
        if not self.result or not self.result.faces:
            return
        folder = QFileDialog.getExistingDirectory(self, "Export face crops to folder", str(ROOT))
        if not folder:
            return
        try:
            out = export_result(Path(folder), self.image_path, self.result, self.crops)
            self.statusBar().showMessage(f"Exported {len(self.result.faces)} face(s) to {out}")
        except Exception as exc:
            self.show_error(f"Export failed: {exc}")


def export_result(folder: Path, image_path: Path | None, result, crops) -> Path:
    """Write crops in Member 1's format + metadata (used by the GUI and scriptable)."""
    stem = image_path.stem if image_path else "image"
    out = folder / f"{stem}_faces"
    out.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(crops):
        cv2.imwrite(str(out / f"face_{i + 1:02d}.png"), (c * 255).round().astype(np.uint8))
    np.savez_compressed(out / "faces.npz", X=crops.astype(np.float32),
                        boxes=np.array([f.box for f in result.faces], np.int32),
                        confidence=np.array([f.confidence for f in result.faces], np.float32),
                        source=str(image_path or ""))
    meta = result.to_dict()
    meta.pop("raw_boxes", None)
    meta["source"] = str(image_path or "")
    (out / "detections.json").write_text(json.dumps(meta, indent=1))
    return out


def main(argv=None):
    argv = sys.argv if argv is None else argv
    app = QApplication(argv)
    app.setApplicationName("FaceScope")
    app.setStyle("Fusion")
    app.setStyleSheet(theme.QSS)
    win = MainWindow()
    win.show()
    if len(argv) > 1:
        win.load_path(argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
