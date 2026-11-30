# -*- coding: utf-8 -*-
"""The left panel must follow the mouse: it used to be pinned to one width."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QScrollArea

from py_reviewer.i18n import lang, set_lang
from py_reviewer.main_window import DOCK_MIN_WIDTH, DOCK_WIDTH, MainWindow


@pytest.fixture(scope="module", autouse=True)
def chinese_ui():
    """The operator's UI is Chinese; the English strings are longer and need a wider
    window, so the drag range is measured where it is actually used."""
    previous = lang()
    set_lang("zh", persist=False)
    yield
    set_lang(previous, persist=False)


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture()
def win(app, tmp_path):
    window = MainWindow(str(tmp_path))
    # the real program opens maximised; these tests need a fixed 1920x1000 screen
    window.setWindowState(Qt.WindowState.WindowNoState)
    window.resize(1920, 1000)
    window.show()
    # the panel's opening width is applied on the first event-loop turn: let it land
    # before a test starts dragging, otherwise the deferred call undoes the drag
    QTest.qWait(60)
    app.processEvents()
    yield window
    window.close()


def test_dock_has_a_small_floor_and_no_ceiling(win):
    dock = win._dock
    assert dock.minimumWidth() == DOCK_MIN_WIDTH
    assert dock.maximumWidth() > 10000


def test_panel_sits_in_a_scroll_area(win):
    """The panel keeps its own layout minimum, so it scrolls instead of blocking the drag."""
    inner = win._dock.widget()
    assert isinstance(inner, QScrollArea)
    assert inner.widget() is not None


def test_dock_width_follows_the_drag(win, app):
    dock = win._dock
    win.resizeDocks([dock], [DOCK_MIN_WIDTH], Qt.Orientation.Horizontal)
    app.processEvents()
    narrow = dock.width()
    win.resizeDocks([dock], [700], Qt.Orientation.Horizontal)
    app.processEvents()
    wide = dock.width()
    assert narrow <= DOCK_MIN_WIDTH + 40, narrow
    assert wide >= 600, wide
    assert wide > narrow + 300


def test_default_width_is_400(win):
    assert DOCK_WIDTH == 400
    assert abs(win._dock.width() - DOCK_WIDTH) <= 40, win._dock.width()


def test_left_and_right_columns_share_one_width(win):
    """The task list and the verdict/statistics column frame the image equally wide."""
    assert win._top_split.widget(1).width() == DOCK_WIDTH
    assert win._bottom_split.widget(1).width() == DOCK_WIDTH
    assert abs(win._dock.width() - win._top_split.widget(1).width()) <= 1


def test_window_can_grow_the_panel_on_a_1920_screen(win):
    """The default width has to be reachable: a 1230 px central column leaves room."""
    assert DOCK_WIDTH >= 300
    assert win.minimumWidth() + 200 < 1920
    assert win._dock.width() >= DOCK_WIDTH - 40
