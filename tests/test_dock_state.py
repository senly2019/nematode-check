# -*- coding: utf-8 -*-
"""The left console panel must survive a minimise / restore cycle.

Reported symptom: after minimising and maximising the window, the left column (scope
filters and the task list) disappeared although the user never hid it.
"""
from __future__ import annotations

import os

import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import QApplication

from py_reviewer.main_window import MainWindow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _window(app):
    win = MainWindow(ROOT)
    win.show()
    app.processEvents()
    return win


def test_dock_stays_open_after_minimise_and_restore(app):
    win = _window(app)
    assert win._dock.isVisible() and win.act_console.isChecked()

    win.showMinimized()
    app.processEvents()
    win.showMaximized()
    app.processEvents()
    app.processEvents()

    assert win.act_console.isChecked(), "the action was unchecked by the minimise"
    assert win._dock.isVisible(), "the left panel stayed hidden after restoring"
    win.close()


def test_user_can_still_hide_the_panel(app):
    win = _window(app)
    win._dock.setVisible(False)
    app.processEvents()
    assert win.act_console.isChecked() is False, "the toolbar action must follow a manual hide"
    win.showMinimized()
    app.processEvents()
    win.showMaximized()
    app.processEvents()
    app.processEvents()
    assert win._dock.isVisible() is False, "a panel the user closed must stay closed"
    win.close()


def test_window_state_change_is_handled(app):
    win = _window(app)
    win.changeEvent(QEvent(QEvent.Type.WindowStateChange))
    app.processEvents()
    assert win._dock.isVisible()
    win.close()
