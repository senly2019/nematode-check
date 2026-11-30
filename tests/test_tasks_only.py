# -*- coding: utf-8 -*-
"""Left panel: double-clicking the task group title widens the task list, again restores it."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def _window(tmp_path):
    from py_reviewer.main_window import MainWindow
    return MainWindow(str(tmp_path))


def test_toggle_hides_the_two_groups_above_the_task_list(app, tmp_path):
    window = _window(tmp_path)
    try:
        assert window._tasks_only is False
        assert window._box_data.isVisibleTo(window) is True
        assert window._box_param.isVisibleTo(window) is True
        assert "▾" in window._box_task.title()

        window.toggle_tasks_only()
        assert window._box_data.isVisibleTo(window) is False
        assert window._box_param.isVisibleTo(window) is False
        assert window._box_task.isVisibleTo(window) is True
        assert "▴" in window._box_task.title()

        window.toggle_tasks_only()
        assert window._box_data.isVisibleTo(window) is True
        assert window._box_param.isVisibleTo(window) is True
        assert "▾" in window._box_task.title()
    finally:
        window.close()


def test_double_click_on_the_title_toggles(app, tmp_path):
    window = _window(tmp_path)
    try:
        event = QMouseEvent(QEvent.Type.MouseButtonDblClick, QPointF(10, 10), QPointF(10, 10),
                            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                            Qt.KeyboardModifier.NoModifier)
        assert window.eventFilter(window._box_task, event) is True
        assert window._tasks_only is True
        assert window.eventFilter(window._box_task, event) is True
        assert window._tasks_only is False
    finally:
        window.close()


def test_the_old_button_is_gone(app, tmp_path):
    window = _window(tmp_path)
    try:
        assert not hasattr(window, "btn_tasks_only")
        lay = window._box_data.parentWidget().layout()
        assert lay.indexOf(window._box_data) == 0
    finally:
        window.close()
