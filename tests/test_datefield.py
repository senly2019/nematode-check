# -*- coding: utf-8 -*-
"""矩形日历控件：按钮显示日期、只在数据集的日期里可选、未设置可达。"""
from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _field(app, dates=("2026-01-10", "2026-01-11", "2026-01-14", "2026-01-15")):
    from py_reviewer.datefield import DateField
    field = DateField("Reference day")
    field.set_value("", dates)
    return field


def test_button_reads_not_set_until_a_day_is_chosen(app):
    from py_reviewer.i18n import tr, set_lang
    set_lang("zh", persist=False)
    field = _field(app)
    assert field.value() == ""
    assert field.button.text() == tr("未设置")
    assert field.pick("2026-01-11") is True
    assert field.value() == "2026-01-11"
    assert field.button.text() == "2026-01-11"


def test_a_day_outside_the_dataset_cannot_be_picked(app):
    field = _field(app)
    assert field.pick("2026-01-12") is False       # a hole between two recorded days
    assert field.value() == ""
    assert field.allowed() == ["2026-01-10", "2026-01-11", "2026-01-14", "2026-01-15"]


def test_the_calendar_opens_on_a_grid_and_marks_the_days(app):
    from PyQt6.QtCore import QDate
    field = _field(app)
    field.set_value("2026-01-14")
    field.open_calendar()
    cal = field._cal
    assert cal is not None and cal.isGridVisible()
    # every day of the month is on the grid, the recorded ones carry bold/black text,
    # the missing ones are grey italics
    assert cal.dateTextFormat(QDate(2026, 1, 14)).fontWeight() >= 600
    assert cal.dateTextFormat(QDate(2026, 1, 12)).fontItalic() is True
    assert cal.selectedDate() == QDate(2026, 1, 14)
    field._popup.hide()


def test_clearing_goes_back_to_not_set(app):
    field = _field(app)
    field.set_value("2026-01-10")
    seen = []
    field.changed.connect(seen.append)
    field._build_popup() if field._popup is None else None
    field._on_clear()
    assert field.value() == ""
    assert seen == [""]


def test_changed_fires_once_per_new_day(app):
    field = _field(app)
    seen = []
    field.changed.connect(seen.append)
    field.pick("2026-01-11")
    field.pick("2026-01-11")        # same day again: no second signal
    field.pick("2026-01-14")
    assert seen == ["2026-01-11", "2026-01-14"]


def _ascii_only(text):
    return all(ord(ch) < 128 for ch in text)


def test_english_mode_shows_no_chinese_anywhere(app):
    from py_reviewer.i18n import set_lang
    from py_reviewer.datefield import DateField
    set_lang("en", persist=False)
    try:
        field = DateField("Last day of the low-mortality plateau", )
        field.set_value("", ["2026-01-10", "2026-01-14"])
        assert field.button.text() == "Not set"
        assert _ascii_only(field.button.toolTip())
        field.open_calendar()
        assert field._cal.locale().name() == "en_US"
        assert field._cal.monthShown() == 1
        assert field._clear_btn.text() == "Not set"
        assert _ascii_only(field._clear_btn.toolTip())
        field.set_value("2026-01-14")
        assert _ascii_only(field.button.toolTip())
        field._popup.hide()
    finally:
        set_lang("zh", persist=False)


def test_switching_language_relabels_a_live_field(app):
    from py_reviewer.i18n import set_lang
    set_lang("zh", persist=False)
    field = _field(app)
    field.open_calendar()
    assert field._cal.locale().name() == "zh_CN"
    set_lang("en", persist=False)
    field.retranslate()
    assert field.button.text() == "Not set"
    assert field._cal.locale().name() == "en_US"
    assert field._clear_btn.text() == "Not set"
    field._popup.hide()
    set_lang("zh", persist=False)
