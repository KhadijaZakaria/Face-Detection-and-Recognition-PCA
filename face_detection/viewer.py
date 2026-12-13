"""Zoomable image canvas with face overlays (used by app.py)."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import (QGraphicsItem, QGraphicsPixmapItem, QGraphicsPolygonItem,
                               QGraphicsRectItem, QGraphicsScene, QGraphicsView)

ACCENT = QColor("#4ade80")
SELECTED = QColor("#fbbf24")


def qimage_from_array(arr: np.ndarray) -> QImage:
    """Copy a uint8 gray / BGR / BGRA array into a QImage."""
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        img = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
    elif arr.shape[2] == 4:
        img = QImage(arr.data, w, h, w * 4, QImage.Format_ARGB32)  # BGRA byte order on LE
    else:
        img = QImage(arr.data, w, h, w * 3, QImage.Format_BGR888)
    return img.copy()  # own the pixels; the numpy buffer may go away


class _Tag(QGraphicsItem):
    """Small constant-size label anchored at a scene point (ignores zoom)."""

    def __init__(self, text: str, colour: QColor):
        super().__init__()
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self._text, self._colour = text, colour
        self._font = QFont()
        self._font.setPointSize(9)
        self._font.setBold(True)
        self._rect = QRectF(0, -20, 8 * len(text) + 14, 20)

    def boundingRect(self) -> QRectF:
        return self._rect

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QBrush(self._colour))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(self._rect, 4, 4)
        painter.setPen(QColor("#10131a"))
        painter.setFont(self._font)
        painter.drawText(self._rect, Qt.AlignCenter, self._text)


class ImageViewer(QGraphicsView):
    face_clicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setBackgroundBrush(QBrush(QColor("#0d1016")))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._overlays: list = []
        self._faces: list = []
        self._selected = -1
        self._auto_fit = True
        self._press_pos = None
        self.placeholder = "Open an image or drop one here"

    # -- image -----------------------------------------------------------------------------
    def set_image(self, arr: np.ndarray | None, keep_view: bool = False) -> None:
        self._clear_overlays()
        if arr is None:
            self._scene.clear()
            self._pixmap_item = None
            self.viewport().update()
            return
        pix = QPixmap.fromImage(qimage_from_array(arr))
        if self._pixmap_item is None:
            self._scene.clear()
            self._pixmap_item = self._scene.addPixmap(pix)
            self._pixmap_item.setTransformationMode(Qt.SmoothTransformation)
            keep_view = False
        else:
            old = self._pixmap_item.pixmap().size()
            self._pixmap_item.setPixmap(pix)
            keep_view = keep_view and old == pix.size()
        self._scene.setSceneRect(QRectF(pix.rect()))
        if not keep_view:
            self.fit()

    def has_image(self) -> bool:
        return self._pixmap_item is not None

    def fit(self) -> None:
        if self._pixmap_item is not None:
            self._auto_fit = True
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)

    def actual_size(self) -> None:
        self._auto_fit = False
        self.resetTransform()

    # -- overlays --------------------------------------------------------------------------
    def set_faces(self, faces: list, selected: int = -1, show: bool = True) -> None:
        self._faces = list(faces)
        self._selected = selected
        self._clear_overlays()
        if not show or self._pixmap_item is None:
            return
        for i, face in enumerate(faces):
            colour = SELECTED if i == selected else ACCENT
            pen = QPen(colour, 3 if i == selected else 2)
            pen.setCosmetic(True)  # constant on-screen width at any zoom
            if face.angle:
                item = QGraphicsPolygonItem(QPolygonF([QPointF(x, y) for x, y in face.quad]))
            else:
                item = QGraphicsRectItem(QRectF(face.x, face.y, face.w, face.h))
            item.setPen(pen)
            item.setBrush(QBrush(Qt.NoBrush))
            item.setZValue(10)
            self._scene.addItem(item)
            tag = _Tag(f"#{i + 1}" + (" profile" if face.view == "profile" else ""), colour)
            tag.setPos(face.x, face.y)
            tag.setZValue(11)
            self._scene.addItem(tag)
            self._overlays += [item, tag]

    def _clear_overlays(self) -> None:
        for item in self._overlays:
            self._scene.removeItem(item)
        self._overlays = []

    # -- interaction -----------------------------------------------------------------------
    def wheelEvent(self, event):
        if self._pixmap_item is None:
            return
        factor = 1.15 ** (event.angleDelta().y() / 120.0)
        scale = self.transform().m11() * factor
        if 0.02 <= scale <= 40:
            self._auto_fit = False
            self.scale(factor, factor)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._auto_fit:
            self.fit()

    def mouseDoubleClickEvent(self, event):
        self.fit()

    def mousePressEvent(self, event):
        self._press_pos = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if (self._press_pos is not None and event.button() == Qt.LeftButton
                and (event.position().toPoint() - self._press_pos).manhattanLength() < 4):
            p = self.mapToScene(event.position().toPoint())
            hits = [i for i, f in enumerate(self._faces)
                    if f.x <= p.x() <= f.x + f.w and f.y <= p.y() <= f.y + f.h]
            if hits:
                self.face_clicked.emit(min(hits, key=lambda i: self._faces[i].w * self._faces[i].h))

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._pixmap_item is None:
            p = QPainter(self.viewport())
            p.setPen(QColor("#6b7488"))
            font = QFont()
            font.setPointSize(13)
            p.setFont(font)
            p.drawText(self.viewport().rect(), Qt.AlignCenter, self.placeholder)
