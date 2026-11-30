# -*- coding: utf-8 -*-
"""A date selector shaped like a small rectangle that opens a month calendar.

The three survival references (plateau end / Gompertz date / late plateau start) used to be
drop-down lists, which reads as a scroll of 20 days. A month grid says the same thing in one
glance: the days the dataset actually has are live, the other days are greyed out and cannot
be picked, and "未设置" is one click away.
"""
from __future__ import annotations

from typing import Iterable, List

from PyQt6.QtCore import QDate, QLocale, QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QTextCharFormat
from PyQt6.QtWidgets import (QCalendarWidget, QFrame, QHBoxLayout, QPushButton, QSizePolicy,
                             QToolButton, QVBoxLayout, QWidget)

from .i18n import lang, tr

GREY = QColor(160, 160, 160)
INK = QColor(32, 32, 32)
PICKED = QColor(18, 92, 178)


class DateField(QWidget):
    """Button that shows one day and opens a calendar of the days the dataset has."""

    changed = pyqtSignal(str)          # the picked ``YYYY-MM-DD``; "" means not set

    def __init__(self, tooltip: str = "", parent: QWidget | None = None,
                 empty_text: str = "Not set"):
        super().__init__(parent)
        self._value = ""
        self._allowed: List[str] = []
        self._updating = False
        self._tip_src = tooltip
        self._empty_src = empty_text

        self.button = QToolButton(self)
        self.button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.button.setMinimumWidth(104)
        self.button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.button.clicked.connect(self.open_calendar)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.button)

        self._popup: QFrame | None = None
        self._cal: QCalendarWidget | None = None
        self._paint_button()

    # ------------------------------------------------------------------ value
    def value(self) -> str:
        return self._value

    def allowed(self) -> List[str]:
        return list(self._allowed)

    def set_allowed(self, dates: Iterable[str]) -> None:
        self._allowed = sorted(str(d) for d in dates)

    def set_value(self, date: str, allowed: Iterable[str] | None = None) -> None:
        if allowed is not None:
            self.set_allowed(allowed)
        self._value = date if date in self._allowed else ""
        self._paint_button()

    def clear(self) -> None:
        self._value = ""
        self._paint_button()

    def pick(self, date: str) -> bool:
        """Behave like a click on *date*; returns False when the day is not in the dataset."""
        if date not in self._allowed:
            return False
        if date == self._value:
            return True
        self._value = date
        self._paint_button()
        self.changed.emit(date)
        return True

    # ------------------------------------------------------------------ look
    def _paint_button(self) -> None:
        self.button.setText(self._value or tr(self._empty_src))
        self.button.setStyleSheet(
            "QToolButton { border: 1px solid #b8b8b8; border-radius: 3px; padding: 2px 8px;"
            + ("" if self._value else " color: #8a8a8a;") + " }"
            "QToolButton:hover { border-color: #6f9ad0; }")
        # rebuilt from the source text every time, so switching language (or the value) never
        # accumulates stale lines in the tooltip
        tip = tr(self._tip_src) if self._tip_src else ""
        if tip and self._value:
            tip = tip + "\n" + self._value
        self.button.setToolTip(tip)

    def retranslate(self) -> None:
        """Follow a language switch: button, clear link, and the calendar's own month/day names."""
        self._paint_button()
        if self._popup is not None:
            self._clear_btn.setText(tr(self._empty_src))
            self._clear_btn.setToolTip(tr("Clear this date"))
        if self._cal is not None:
            self._cal.setLocale(QLocale("zh_CN" if lang() == "zh" else "en_US"))
            self._cal.setFirstDayOfWeek(Qt.DayOfWeek.Monday)
            self._refresh_calendar()

    # ---------------------------------------------------------------- popup
    def open_calendar(self) -> None:
        if self._popup is None:
            self._build_popup()
        assert self._cal is not None and self._popup is not None
        self._refresh_calendar()
        pos = self.button.mapToGlobal(QPoint(0, self.button.height()))
        self._popup.move(pos)
        self._popup.show()
        self._cal.setFocus()

    def _build_popup(self) -> None:
        self._popup = QFrame(self, Qt.WindowType.Popup)
        self._popup.setFrameShape(QFrame.Shape.StyledPanel)
        self._popup.setStyleSheet("QFrame { background: #ffffff; border: 1px solid #9a9a9a; }")
        lay = QVBoxLayout(self._popup)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        cal = QCalendarWidget(self._popup)
        cal.setGridVisible(True)                     # the rectangular month grid
        cal.setVerticalHeaderFormat(QCalendarWidget.VerticalHeaderFormat.NoVerticalHeader)
        cal.setHorizontalHeaderFormat(QCalendarWidget.HorizontalHeaderFormat.ShortDayNames)
        cal.setLocale(QLocale("zh_CN" if lang() == "zh" else "en_US"))
        cal.setFirstDayOfWeek(Qt.DayOfWeek.Monday)
        cal.setNavigationBarVisible(True)
        cal.setMinimumSize(268, 196)
        cal.clicked.connect(self._on_day_clicked)
        lay.addWidget(cal)
        self._cal = cal

        foot = QHBoxLayout()
        foot.setSpacing(4)
        self._clear_btn = QPushButton(tr(self._empty_src), self._popup)
        self._clear_btn.setFlat(True)
        self._clear_btn.setToolTip(tr("Clear this date"))
        self._clear_btn.clicked.connect(self._on_clear)
        foot.addStretch(1)
        foot.addWidget(self._clear_btn)
        lay.addLayout(foot)

    def _refresh_calendar(self) -> None:
        cal = self._cal
        if cal is None:
            return
        first = QDate.fromString(self._allowed[0], "yyyy-MM-dd") if self._allowed else QDate.currentDate()
        last = QDate.fromString(self._allowed[-1], "yyyy-MM-dd") if self._allowed else QDate.currentDate()
        cal.setDateRange(first, last)
        current = QDate.fromString(self._value, "yyyy-MM-dd") if self._value else first
        cal.setSelectedDate(current)
        cal.setCurrentPage(current.year(), current.month())

        # every day of the dataset is ink, everything else is a grey, unpickable day
        cal.setDateTextFormat(QDate(), QTextCharFormat())      # reset
        fmt_off = QTextCharFormat()
        fmt_off.setForeground(GREY)
        fmt_off.setFontItalic(True)
        fmt_on = QTextCharFormat()
        fmt_on.setForeground(INK)
        fmt_on.setFontWeight(600)
        day = QDate(first)
        allowed = set(self._allowed)
        while day <= last:
            key = day.toString("yyyy-MM-dd")
            cal.setDateTextFormat(day, fmt_on if key in allowed else fmt_off)
            day = day.addDays(1)
        fmt_sel = QTextCharFormat()
        fmt_sel.setForeground(PICKED)
        fmt_sel.setFontWeight(700)
        for date in allowed:
            qd = QDate.fromString(date, "yyyy-MM-dd")
            if qd.isValid():
                cal.setDateTextFormat(qd, fmt_sel if date == self._value else fmt_on)

    def _on_day_clicked(self, date: QDate) -> None:
        text = date.toString("yyyy-MM-dd")
        if text not in self._allowed:
            return                      # a greyed day: the click does nothing
        if self._popup is not None:
            self._popup.hide()
        self.pick(text)

    def _on_clear(self) -> None:
        if self._popup is not None:
            self._popup.hide()
        if self._value:
            self._value = ""
            self._paint_button()
            self.changed.emit("")

    def closeEvent(self, event) -> None:      # noqa: N802 - Qt naming
        if self._popup is not None:
            self._popup.hide()
        super().closeEvent(event)
