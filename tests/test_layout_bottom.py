# -*- coding: utf-8 -*-
"""The console line and the button strip are pinned to the bottom edge."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture()
def win(app, tmp_path, monkeypatch):
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    from py_reviewer.main_window import MainWindow

    window = MainWindow(str(tmp_path))
    window.resize(1600, 950)
    window.show()
    QTest.qWait(80)
    app.processEvents()
    yield window, app
    window.close()


def test_button_strip_is_flush_with_the_bottom(win):
    window, app = win
    page = window.centralWidget()
    strip = window._bottom_scroll
    app.processEvents()
    # the strip lives inside the bottom bar, so measure through the page coordinates
    foot = window._foot
    bottom = strip.mapTo(page, strip.rect().bottomLeft()).y()
    gap = page.height() - bottom
    assert gap <= 8, gap
    assert foot.y() + foot.height() == page.height()


def test_no_status_bar_under_the_buttons(win):
    """The status text moved into the bottom bar; nothing sits below the buttons."""
    window, app = win
    from PyQt6.QtWidgets import QStatusBar

    assert window.findChild(QStatusBar) is None
    assert window.lbl_status.isVisible()
    page = window.centralWidget()
    assert window._foot.y() + window._foot.height() == page.height()


def test_button_strip_is_one_row_of_buttons(win):
    """No reserved scrollbar band: the height is the buttons' own height."""
    window, app = win
    app.processEvents()
    row_hint = window._bottom_row.sizeHint().height()
    bar_h = window._bottom_bar.height() if window._bottom_bar.isVisible() else 0
    assert window._bottom_scroll.height() <= row_hint + bar_h + 2
    assert window._bottom_scroll.height() >= row_hint


def test_chart_keeps_the_vertical_space(win):
    window, app = win
    app.processEvents()
    split = window._v_split
    assert split.height() > window._bottom_scroll.height() * 5
