# -*- coding: utf-8 -*-
"""Image canvas: zoom, pan, box selection / drawing, live-dead colouring.

Coordinates: scene coordinates equal raw image pixels (the pixmap item sits at (0,0)),
so every box's x/y/w/h maps directly onto the Box records.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (QBrush, QColor, QImage, QPainter, QPen, QPixmap, QFont,
                         QTransform)
from PyQt6.QtWidgets import (QGraphicsPixmapItem,
                             QGraphicsRectItem, QGraphicsScene, QGraphicsSimpleTextItem,
                             QGraphicsView)

from .i18n import tr
from .state import Box

COLOR_ALIVE = QColor(70, 200, 90)
COLOR_DEAD = QColor(230, 70, 70)
COLOR_UNKNOWN = QColor(150, 150, 150)
COLOR_SELECTED = QColor(255, 215, 0)
COLOR_BACKDROP = QColor(236, 235, 231)      # light neutral: the letterbox around the frame


class BoxCanvas(QGraphicsView):
    """Interactive canvas with one image and box overlays."""

    boxClicked = pyqtSignal(int)
    boxDoubleClicked = pyqtSignal(int)
    boxMenuRequested = pyqtSignal(int, object)   # index, global position for QMenu
    imageMenuRequested = pyqtSignal(object)      # global position: right-click on the image
    emptyClicked = pyqtSignal()
    boxAddRequested = pyqtSignal(object)        # (x, y, w, h)
    boxDeleteRequested = pyqtSignal(int)

    # overview thumbnail (bottom-left corner of the viewport): the whole frame at a
    # glance plus a red frame around the region currently shown, so the operator
    # always knows which part of the dish the magnified view is looking at
    MINIMAP_MAX_W = 106
    MINIMAP_MAX_H = 88
    MINIMAP_MARGIN = 8
    OPEN_ZOOM = 1.0            # a newly opened dish-day starts at 1 image pixel : 1 screen px

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(self.renderHints())
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QBrush(COLOR_BACKDROP))
        self.setToolTip(tr("Whole frame in miniature; the red box is the region on screen — "
                           "click it to jump there"))

        self._pix_item: Optional[QGraphicsPixmapItem] = None
        self._boxes: List[Box] = []
        self._selected = -1
        self._tool = "select"        # select | add
        self._mode = "edit"          # edit | correct
        self._show_ids = True
        self._overlay_visible = True
        self._img_size = (0, 0)

        self._press_pos: Optional[QPointF] = None
        self._panning = False
        self._pan_last = None
        self._temp_rect: Optional[QGraphicsRectItem] = None
        self._thumb: Optional[QPixmap] = None
        self._minimap_rect = QRectF()
        self._user_view = False      # True once the operator zooms/pans by hand

    # ----------------------------------------------------------------- data
    def set_image(self, bgr: Optional[np.ndarray], max_side: int = 0) -> None:
        """Set the base image (new task or new reference frame)."""
        self._scene.clear()
        self._pix_item = None
        self._img_size = (0, 0)
        if bgr is None:
            self._boxes = []
            self._selected = -1
            self._thumb = None
            self._minimap_rect = QRectF()
            return
        h, w = bgr.shape[:2]
        self._pix_item = self._scene.addPixmap(QPixmap())
        self._pix_item.setZValue(0)
        self._scene.setSceneRect(QRectF(0, 0, w, h))
        self._img_size = (w, h)
        self._apply_pixmap(bgr, max_side)
        self._rebuild_boxes()
        # the window may not be laid out yet when the first dish-day arrives, so the
        # opening zoom is re-applied on every resize until the operator zooms by hand
        self._user_view = False
        self._apply_pending_reset()

    def set_frame(self, bgr: Optional[np.ndarray], max_side: int = 0) -> None:
        """Swap only the base image (used during playback), keeping overlays and view zoom."""
        if bgr is None:
            return
        if self._pix_item is None:
            self.set_image(bgr, max_side)
            return
        self._apply_pixmap(bgr, max_side)

    def _apply_pixmap(self, bgr: np.ndarray, max_side: int) -> None:
        h, w = bgr.shape[:2]
        if max_side and max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            bgr = cv2.resize(bgr,
                             (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                             interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        qimg = QImage(rgb.data, bgr.shape[1], bgr.shape[0], rgb.strides[0],
                      QImage.Format.Format_RGB888).copy()
        self._pix_item.setPixmap(QPixmap.fromImage(qimg))
        # playback frames may be downscaled: scale back by (current width / raw width)
        # so box coordinates (raw pixels) stay strictly aligned with the thumbnail
        orig_w = self._img_size[0] or bgr.shape[1]
        up = orig_w / float(bgr.shape[1])
        self._pix_item.setTransform(QTransform().scale(up, up))
        self._build_thumb()

    def _build_thumb(self) -> None:
        """Small copy of the whole frame for the overview box (paint only, no data)."""
        pm = self._pix_item.pixmap() if self._pix_item is not None else QPixmap()
        sr = self._scene.sceneRect()
        if pm.isNull() or sr.width() <= 0 or sr.height() <= 0:
            self._thumb = None
            return
        k = min(self.MINIMAP_MAX_W / sr.width(), self.MINIMAP_MAX_H / sr.height())
        self._thumb = pm.scaled(max(16, int(round(sr.width() * k))),
                                max(16, int(round(sr.height() * k))),
                                Qt.AspectRatioMode.IgnoreAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)

    def set_boxes(self, boxes: List[Box], selected: int = -1) -> None:
        self._boxes = boxes
        self._selected = selected
        self._rebuild_boxes()

    def set_selected(self, index: int) -> None:
        if index == self._selected:
            return
        self._selected = index
        self._rebuild_boxes()
        if 0 <= index < len(self._boxes):
            self.ensureVisible(QRectF(self._boxes[index].x, self._boxes[index].y,
                                      self._boxes[index].w, self._boxes[index].h),
                              60, 60)

    def set_tool(self, tool: str) -> None:
        self._tool = tool
        self.setCursor(Qt.CursorShape.CrossCursor if tool != "select"
                       else Qt.CursorShape.ArrowCursor)

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self._rebuild_boxes()

    def set_show_ids(self, show: bool) -> None:
        self._show_ids = show
        self._rebuild_boxes()

    def set_overlay_visible(self, visible: bool) -> None:
        """Hide boxes during playback to see the raw frames first."""
        self._overlay_visible = visible
        for item in self._scene.items():
            if item.zValue() >= 1:
                item.setVisible(visible)

    @property
    def image_size(self) -> tuple:
        return self._img_size

    @property
    def selected(self) -> int:
        return self._selected

    # --------------------------------------------------------------- painting
    def _rebuild_boxes(self) -> None:
        # clear only the overlay layer, keep the base image
        for item in self._scene.items():
            z = item.zValue()
            if z >= 1:
                self._scene.removeItem(item)
        for i, b in enumerate(self._boxes):
            alive = b.alive
            if alive is True:
                color = COLOR_ALIVE
            elif alive is False:
                color = COLOR_DEAD
            else:
                color = COLOR_UNKNOWN
            width = 2
            if i == self._selected:
                color = COLOR_SELECTED
                width = 3
            pen = QPen(color)
            pen.setWidth(width)
            pen.setCosmetic(False)
            rect_item = QGraphicsRectItem(b.x, b.y, b.w, b.h)
            rect_item.setPen(pen)
            rect_item.setZValue(1)
            rect_item.setToolTip(
                tr(f"#{i + 1} {b.w:.0f}×{b.h:.0f}px  conf {b.score:.2f}")
                + ("" if alive is None else tr("  live" if alive else "  dead")))
            self._scene.addItem(rect_item)

            if self._show_ids:
                label = str(i + 1)
                if b.manual:
                    label += "*"
                text = QGraphicsSimpleTextItem(label)
                font = QFont("Arial", max(6, int(10)))
                text.setFont(font)
                text.setBrush(QBrush(color))
                text.setPos(b.x + 1, max(0, b.y - 14))
                text.setZValue(2)
                self._scene.addItem(text)

        for item in self._scene.items():
            if item.zValue() >= 1:
                item.setVisible(self._overlay_visible)

    # ------------------------------------------------------------ interaction
    def _hit_test(self, pos: QPointF, tolerance: float = 4.0) -> int:
        for i in range(len(self._boxes) - 1, -1, -1):
            b = self._boxes[i]
            if (b.x - tolerance <= pos.x() <= b.x + b.w + tolerance and
                    b.y - tolerance <= pos.y() <= b.y + b.h + tolerance):
                return i
        return -1

    def _clamped(self, p: QPointF) -> QPointF:
        w, h = self._img_size
        return QPointF(max(0.0, min(p.x(), w)), max(0.0, min(p.y(), h)))

    def mousePressEvent(self, event):
        if self._pix_item is None:
            return super().mousePressEvent(event)
        if (event.button() == Qt.MouseButton.LeftButton
                and self._jump_from_minimap(event.position())):
            event.accept()
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_last = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)

        scene_pos = self._clamped(self.mapToScene(event.position().toPoint()))
        self._press_pos = scene_pos

        if self._tool == "add":
            self._temp_rect = QGraphicsRectItem(scene_pos.x(), scene_pos.y(), 0, 0)
            pen = QPen(QColor(0, 200, 255))
            pen.setWidth(2)
            self._temp_rect.setPen(pen)
            self._temp_rect.setZValue(3)
            self._scene.addItem(self._temp_rect)
            return

        # select tool: clicking a box selects it, clicking empty space prepares a pan
        idx = self._hit_test(scene_pos)
        if idx >= 0:
            self.set_selected(idx)
            self.boxClicked.emit(idx)
        else:
            self._panning = True
            self._pan_last = event.position()

    def mouseMoveEvent(self, event):
        if self._panning and self._pan_last is not None:
            delta = event.position() - self._pan_last
            self._pan_last = event.position()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(delta.x()))
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(delta.y()))
            return

        if self._press_pos is None:
            return super().mouseMoveEvent(event)

        scene_pos = self._clamped(self.mapToScene(event.position().toPoint()))
        if self._temp_rect is not None:
            self._temp_rect.setRect(QRectF(self._press_pos, scene_pos).normalized())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._panning:
            self._panning = False
            self._pan_last = None
            self.setCursor(Qt.CursorShape.CrossCursor if self._tool != "select"
                           else Qt.CursorShape.ArrowCursor)
            return super().mouseReleaseEvent(event)

        if self._press_pos is None:
            return super().mouseReleaseEvent(event)

        scene_pos = self._clamped(self.mapToScene(event.position().toPoint()))
        if self._temp_rect is not None:
            rect = QRectF(self._press_pos, scene_pos).normalized()
            self._scene.removeItem(self._temp_rect)
            self._temp_rect = None
            if rect.width() >= 4 and rect.height() >= 4:
                self.boxAddRequested.emit((rect.x(), rect.y(), rect.width(), rect.height()))
        else:
            # click on empty space
            idx = self._hit_test(scene_pos)
            if idx < 0:
                self.set_selected(-1)
                self.emptyClicked.emit()

        self._press_pos = None
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        """Scroll to zoom. The wheel counts as a manual view change, so a viewport
        resize (scrollbars appearing, dock width) never snaps the zoom back."""
        if self._pix_item is None:
            return
        dy = event.angleDelta().y()
        if not dy:
            event.ignore()
            return
        self.zoom(1.15 if dy > 0 else 1 / 1.15)
        event.accept()

    def scrollContentsBy(self, dx: int, dy: int) -> None:   # noqa: N802 - Qt naming
        super().scrollContentsBy(dx, dy)
        self.viewport().update()      # keep the red frame in the overview box in step

    def mouseDoubleClickEvent(self, event):
        """Double-clicking a box asks the window for a verdict flip; empty space clears selection."""
        if self._pix_item is None or event.button() != Qt.MouseButton.LeftButton:
            return super().mouseDoubleClickEvent(event)
        scene_pos = self.mapToScene(event.position().toPoint())
        idx = self._hit_test(scene_pos)
        if idx >= 0:
            self.set_selected(idx)
            self.boxClicked.emit(idx)
            self.boxDoubleClicked.emit(idx)
            event.accept()
            return
        self.set_selected(-1)
        self.emptyClicked.emit()
        event.accept()

    def contextMenuEvent(self, event):
        """Right-click: one animal gets the editing actions, the bare image gets its own menu.

        The bare-image menu is where the picture leaves the tool — "show this file in
        Explorer" — so a frame that looks wrong can be inspected at full size, copied, or
        checked against its neighbours without hunting for the folder by hand.
        """
        if self._pix_item is None:
            return super().contextMenuEvent(event)
        scene_pos = self.mapToScene(event.pos())
        idx = self._hit_test(scene_pos)
        if idx < 0:
            self.imageMenuRequested.emit(event.globalPos())
            event.accept()
            return
        self.set_selected(idx)
        self.boxClicked.emit(idx)
        self.boxMenuRequested.emit(idx, event.globalPos())
        event.accept()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self._selected >= 0:
            self.boxDeleteRequested.emit(self._selected)
            return
        super().keyPressEvent(event)

    def fit_to_window(self) -> None:
        if self._pix_item is not None:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def fit_manually(self) -> None:
        """The 'Fit' button: the operator asked for the whole frame, keep it that way."""
        self.fit_to_window()
        self._user_view = True
        self.viewport().update()

    def reset_view(self) -> None:
        """View used whenever a dish-day is opened: fitted first, then magnified.

        Reading a worm's shape needs pixel-level detail, so the dish opens at (or near)
        one image pixel per screen pixel instead of shrunk to fit; the overview box in
        the corner shows which part of the dish is on screen.
        """
        if self._pix_item is None:
            return
        self.fit_to_window()
        fitted = self.transform().m11()
        if fitted > 0 and self.OPEN_ZOOM > 0:
            factor = max(1.5, min(4.0, self.OPEN_ZOOM / fitted))
            self.scale(factor, factor)
        self.centerOn(self._scene.sceneRect().center())
        self.viewport().update()

    def _apply_pending_reset(self) -> None:
        """Apply the opening zoom once the viewport has a real size."""
        if self._user_view or self._pix_item is None:
            return
        if self.viewport().width() < 200 or self.viewport().height() < 150:
            return
        self.reset_view()

    def resizeEvent(self, event):             # noqa: N802 - Qt naming
        super().resizeEvent(event)
        self._apply_pending_reset()

    def showEvent(self, event):               # noqa: N802 - Qt naming
        super().showEvent(event)
        self._apply_pending_reset()

    ZOOM_MIN = 0.02       # whole dish far beyond the viewport
    ZOOM_MAX = 16.0       # 16 screen pixels per image pixel

    def zoom(self, factor: float) -> None:
        """Zoom by *factor* around the mouse (or the view centre), within sane limits."""
        if self._pix_item is None:
            return
        current = self.transform().m11()
        target = current * factor
        if current <= 0:
            return
        if target < self.ZOOM_MIN:
            factor = self.ZOOM_MIN / current
        elif target > self.ZOOM_MAX:
            factor = self.ZOOM_MAX / current
        if abs(factor - 1) < 1e-4:
            return
        self.scale(factor, factor)
        self._user_view = True
        self.viewport().update()

    # ------------------------------------------------------------- overview box
    def _visible_scene_rect(self) -> QRectF:
        return self.mapToScene(self.viewport().rect()).boundingRect().intersected(
            self._scene.sceneRect())

    def _minimap_geometry(self) -> QRectF:
        """Where the overview box sits, derived from the thumbnail (no paint needed)."""
        if self._thumb is None or self._thumb.isNull():
            return QRectF()
        return QRectF(self.MINIMAP_MARGIN, self.MINIMAP_MARGIN,
                      self._thumb.width(), self._thumb.height())

    def paintEvent(self, event):              # noqa: N802 - Qt naming
        super().paintEvent(event)
        if self._thumb is None or self._thumb.isNull():
            return
        painter = QPainter(self.viewport())
        box = self._minimap_geometry()
        tw, th = box.width(), box.height()
        x, y = box.left(), box.top()
        painter.fillRect(QRectF(x - 3, y - 3, tw + 6, th + 6), QColor(255, 255, 255, 235))
        painter.drawPixmap(int(x), int(y), self._thumb)
        painter.setPen(QPen(QColor(110, 115, 120), 1.0))
        painter.drawRect(QRectF(x - 2.5, y - 2.5, tw + 5, th + 5))

        sr = self._scene.sceneRect()
        vis = self._visible_scene_rect()
        if not vis.isEmpty() and sr.width() > 0 and sr.height() > 0:
            kx, ky = tw / sr.width(), th / sr.height()
            rect = QRectF(x + (vis.left() - sr.left()) * kx, y + (vis.top() - sr.top()) * ky,
                          vis.width() * kx, vis.height() * ky)
            painter.setPen(QPen(QColor(219, 68, 55), 1.6))
            painter.drawRect(rect)
        painter.end()
        self._minimap_rect = box

    def _jump_from_minimap(self, pos: QPointF) -> bool:
        """Click inside the overview box: centre the magnified view on that spot."""
        if self._pix_item is None:
            return False
        box = self._minimap_geometry()
        if box.isNull() or not box.contains(pos):
            return False
        sr = self._scene.sceneRect()
        kx = box.width() / sr.width() if sr.width() else 0
        ky = box.height() / sr.height() if sr.height() else 0
        if not kx or not ky:
            return False
        self.centerOn(sr.left() + (pos.x() - box.left()) / kx,
                      sr.top() + (pos.y() - box.top()) / ky)
        self._user_view = True
        self.viewport().update()
        return True
