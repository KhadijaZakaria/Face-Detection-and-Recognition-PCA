"""Reusable widgets: image canvas, stat card, face card, cascade funnel, feature view."""
from __future__ import annotations

import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QFrame, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QHBoxLayout,
                               QLabel, QProgressBar, QSizePolicy, QVBoxLayout, QWidget)

from . import theme


def to_qpixmap(img: np.ndarray) -> QPixmap:
    """numpy gray / BGR uint8 -> QPixmap (copies data so the array can be freed)."""
    img = np.ascontiguousarray(img)
    if img.ndim == 2:
        qimg = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format_Grayscale8)
    else:
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class ImageCanvas(QGraphicsView):
    """Zoomable image view with detection overlays, drag & drop and an empty state."""
    fileDropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setStyleSheet(f"background: {theme.PANEL}; border: none; border-radius: 12px;")
        self.setAcceptDrops(True)
        self._item: QGraphicsPixmapItem | None = None
        self._image = None
        self._faces, self._raw, self._selected = [], [], -1
        self._show_boxes = True

    # ---------------------------------------------------------------- content
    def set_image(self, img: np.ndarray | None):
        self._image, self._faces, self._raw, self._selected = img, [], [], -1
        self._render(fit=True)

    def set_overlays(self, faces, raw_boxes, show_boxes=True):
        self._faces, self._raw, self._show_boxes = faces, raw_boxes, show_boxes
        self._render()

    def select(self, idx: int):
        self._selected = idx
        self._render()

    def annotated(self) -> QPixmap | None:
        return self._item.pixmap() if self._item else None

    def _render(self, fit=False):
        sc = self.scene()
        sc.clear()
        self._item = None
        if self._image is None:
            self.viewport().update()
            return
        pm = to_qpixmap(self._image)
        if self._show_boxes and (self._faces or self._raw):
            p = QPainter(pm)
            p.setRenderHint(QPainter.Antialiasing)
            lw = max(2.0, pm.width() / 400)
            raw_pen = QPen(QColor(theme.RAW))
            raw_pen.setWidthF(max(1.0, lw / 2))
            c = QColor(theme.RAW)
            c.setAlpha(110)
            raw_pen.setColor(c)
            p.setPen(raw_pen)
            for x, y, w, h in self._raw:
                p.drawRect(QRectF(x, y, w, h))
            font = QFont()
            font.setPixelSize(int(max(12, pm.width() / 45)))
            font.setBold(True)
            p.setFont(font)
            for i, f in enumerate(self._faces):
                col = QColor(theme.FACE if i != self._selected else theme.ACCENT)
                pen = QPen(col)
                pen.setWidthF(lw * (1.6 if i == self._selected else 1.0))
                p.setPen(pen)
                p.drawRect(QRectF(f.x, f.y, f.w, f.h))
                label = f" #{i + 1}  {f.confidence:.2f} "
                fm = p.fontMetrics()
                tw, th = fm.horizontalAdvance(label), fm.height()
                ty = f.y - th - 2 if f.y - th - 2 > 0 else f.y + 2
                p.fillRect(QRectF(f.x, ty, tw, th), col)
                p.setPen(QColor("#0b0e14"))
                p.drawText(QPointF(f.x, ty + fm.ascent()), label)
            p.end()
        self._item = sc.addPixmap(pm)
        sc.setSceneRect(QRectF(pm.rect()))
        if fit:
            self.fit()

    def fit(self):
        if self._item:
            self.fitInView(self._item, Qt.KeepAspectRatio)

    # ---------------------------------------------------------------- interaction
    def wheelEvent(self, e):
        if self._item:
            f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
            self.scale(f, f)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()

    def mouseDoubleClickEvent(self, e):
        self.fit()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.fileDropped.emit(urls[0].toLocalFile())

    def drawForeground(self, painter, rect):
        if self._image is not None:
            return
        painter.save()
        painter.resetTransform()
        r = QRectF(self.viewport().rect()).adjusted(40, 40, -40, -40)
        pen = QPen(QColor(theme.BORDER))
        pen.setWidth(2)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.drawRoundedRect(r, 14, 14)
        painter.setPen(QColor(theme.MUTED))
        f = QFont()
        f.setPixelSize(16)
        painter.setFont(f)
        painter.drawText(r, Qt.AlignCenter,
                         "Drop an image here\nor click  Open image  (Ctrl+O)\n\nJPG · PNG · BMP · TIFF")
        painter.restore()


class StatCard(QFrame):
    def __init__(self, label: str):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(2)
        self.value = QLabel("—")
        self.value.setObjectName("statValue")
        lab = QLabel(label)
        lab.setObjectName("statLabel")
        lay.addWidget(self.value)
        lay.addWidget(lab)

    def set(self, text: str):
        self.value.setText(text)


class FaceCard(QFrame):
    clicked = Signal(int)

    def __init__(self, idx: int, face, crop: np.ndarray, identity: str | None):
        super().__init__()
        self.idx = idx
        self.setObjectName("card")
        self.setCursor(Qt.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(12)
        thumb = QLabel()
        thumb.setPixmap(to_qpixmap((crop * 255).astype(np.uint8)).scaled(
            76, 76, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        thumb.setFixedSize(76, 76)
        thumb.setToolTip("100×100 crop in Member 1's format (equalized, [0,1]) - the input for PCA")
        lay.addWidget(thumb)
        info = QVBoxLayout()
        info.setSpacing(3)
        title = QLabel(f"Face #{idx + 1}")
        title.setStyleSheet("font-weight: 600;")
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(int(round(face.confidence * 100)))
        bar.setTextVisible(False)
        bar.setToolTip("Cascade margin score (how far inside every stage's accept region), not a probability")
        conf = QLabel(f"confidence {face.confidence:.2f}  ·  {face.neighbors} votes")
        conf.setObjectName("muted")
        box = QLabel(f"x {face.x}, y {face.y}  ·  {face.w}×{face.h} px")
        box.setObjectName("muted")
        ident = QLabel(f"identity: {identity}" if identity else "identity: recognition not connected")
        ident.setObjectName("muted")
        for w in (title, bar, conf, box, ident):
            info.addWidget(w)
        lay.addLayout(info, 1)

    def set_selected(self, on: bool):
        self.setProperty("selected", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, e):
        self.clicked.emit(self.idx)


class FunnelChart(QWidget):
    """Windows surviving each cascade stage (log scale): the 'attentional cascade' made visible."""

    def __init__(self):
        super().__init__()
        self.counts: list = []
        self.labels: list = []
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_counts(self, counts, stage_sizes):
        self.counts = list(counts)
        self.labels = ["windows", "variance"] + [f"S{i + 1} · {n}f" for i, n in enumerate(stage_sizes)]
        self.setFixedHeight(18 * len(self.counts) + 8)
        self.update()

    def paintEvent(self, e):
        if not self.counts:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        f = QFont()
        f.setPixelSize(11)
        p.setFont(f)
        W = self.width()
        lab_w, num_w = 74, 64
        bar_w = max(10, W - lab_w - num_w - 8)
        top = math.log10(max(self.counts[0], 10))
        for i, (n, lab) in enumerate(zip(self.counts, self.labels)):
            y = 4 + i * 18
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(0, y, lab_w, 14), Qt.AlignVCenter | Qt.AlignLeft, lab)
            frac = math.log10(n + 1) / top if n > 0 else 0
            col = QColor(theme.ACCENT if i < 2 else theme.FACE)
            col.setAlpha(200)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.BORDER))
            p.drawRoundedRect(QRectF(lab_w, y + 3, bar_w, 8), 4, 4)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(lab_w, y + 3, max(2, bar_w * frac), 8), 4, 4)
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(lab_w + bar_w + 6, y, num_w, 14), Qt.AlignVCenter | Qt.AlignLeft, f"{n:,}")
        p.end()


def feature_overlay(cascade, mean_face: np.ndarray | None, stage: int = 0, size: int = 216) -> np.ndarray:
    """Draw the Haar features of one stage on the mean face (white = +, black = - rectangles)."""
    base = mean_face if mean_face is not None else np.full((24, 24), 0.5, np.float32)
    base = cv2.resize((base * 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_CUBIC)
    st = cascade.stages[stage]
    k = size / cascade.window
    tiles = []
    for i in range(min(len(st), 6)):
        tile = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        layer = tile.copy()
        for x, y, w, h, wt in st.features.rectangles(i):
            colr = (255, 255, 255) if wt > 0 else (20, 20, 20)
            cv2.rectangle(layer, (int(x * k), int(y * k)), (int((x + w) * k) - 1, int((y + h) * k) - 1), colr, -1)
        tile = cv2.addWeighted(layer, 0.55, tile, 0.45, 0)
        tiles.append(tile)
    cols = min(3, len(tiles))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 22))
    rows = [np.hstack([np.pad(t, ((3, 3), (3, 3), (0, 0)), constant_values=22) for t in tiles[r:r + cols]])
            for r in range(0, len(tiles), cols)]
    return np.vstack(rows)
