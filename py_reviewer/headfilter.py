# -*- coding: utf-8 -*-
"""Column filters that live in the table header, the way a spreadsheet does it.

Every filterable column carries a small triangle at its right edge. Clicking the triangle
opens a popup with one check box per value (with the number of dish-days behind it), so the
operator picks values instead of typing anything; clicking the rest of the header still
sorts, exactly as before.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

from PyQt6.QtCore import QPoint, QRect, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFontMetrics, QPainter, QPolygon
from PyQt6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                             QVBoxLayout, QWidget)

from .i18n import tr

ARROW_ZONE = 18          # px at the right edge of a section that opens the filter
FILTER_ON_COLOR = QColor(206, 84, 60)
FILTER_OFF_COLOR = QColor(150, 150, 150)


class FilterHeader(QHeaderView):
    """Header that keeps sorting on the label and puts a filter arrow in the corner."""

    filterRequested = pyqtSignal(int, object)      # section, global position

    def __init__(self, parent: QWidget = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._filterable: set[int] = set()
        self._active: set[int] = set()
        self.setMouseTracking(True)

    # ---- configuration -------------------------------------------------
    def set_filterable(self, sections: Iterable[int]) -> None:
        self._filterable = set(sections)
        self.viewport().update()

    def set_active(self, sections: Iterable[int]) -> None:
        self._active = set(sections)
        self.viewport().update()

    def arrow_rect(self, section: int) -> QRect:
        left = self.sectionViewportPosition(section)
        width = self.sectionSize(section)
        return QRect(left + width - ARROW_ZONE, 0, ARROW_ZONE, self.height())

    # ---- interaction ---------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            section = self.logicalIndexAt(pos)
            if section in self._filterable and self.arrow_rect(section).contains(pos):
                self.filterRequested.emit(section, self.viewport().mapToGlobal(pos))
                return
        super().mousePressEvent(event)

    # ---- drawing -------------------------------------------------------
    def paintSection(self, painter: QPainter, rect: QRect, index: int) -> None:
        super().paintSection(painter, rect, index)
        if index not in self._filterable:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        active = index in self._active
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(FILTER_ON_COLOR if active else FILTER_OFF_COLOR)
        cx, cy = rect.right() - ARROW_ZONE // 2 - 2, rect.center().y() + 1
        painter.drawPolygon(QPolygon([QPoint(cx - 4, cy - 3), QPoint(cx + 4, cy - 3),
                                      QPoint(cx, cy + 3)]))
        painter.restore()


class FilterPopup(QFrame):
    """Check-box list for one column; stays open while several values are toggled."""

    changed = pyqtSignal(object)                   # list of the ticked values

    def __init__(self, title: str, options: Sequence[Tuple[str, int]],
                 selected: Sequence[str], parent: QWidget = None,
                 labels: dict = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet("QFrame{background:#fbfbfb;border:1px solid #c8c8c8;}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 7, 9, 7)
        lay.setSpacing(3)

        head = QLabel(f"<b>{title}</b>")
        lay.addWidget(head)
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color:#dcdcdc;")
        lay.addWidget(line)

        self._boxes: List[Tuple[str, QCheckBox]] = []
        labels = labels or {}
        for value, count in options:
            box = QCheckBox(f"{labels.get(value, value)}    {count}")
            box.setChecked(value in selected)
            box.toggled.connect(self._emit)
            lay.addWidget(box)
            self._boxes.append((value, box))

        row = QHBoxLayout()
        row.setSpacing(4)
        all_btn = QPushButton(tr("Select all"))
        none_btn = QPushButton(tr("Clear"))
        for button in (all_btn, none_btn):
            button.setAutoDefault(False)
            button.setFixedHeight(22)
        all_btn.clicked.connect(lambda: self._set_all(True))
        none_btn.clicked.connect(lambda: self._set_all(False))
        row.addWidget(all_btn)
        row.addWidget(none_btn)
        lay.addLayout(row)
        self.adjustSize()

    # ---- helpers -------------------------------------------------------
    def values(self) -> List[str]:
        return [value for value, box in self._boxes if box.isChecked()]

    def _set_all(self, on: bool) -> None:
        for _value, box in self._boxes:
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)
        self._emit()

    def _emit(self) -> None:
        self.changed.emit(self.values())
