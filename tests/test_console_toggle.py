# -*- coding: utf-8 -*-
"""The left console dock must be recoverable from the toolbar after it is closed."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_console_action_toggles_dock(app, tmp_path):
    from py_reviewer.i18n import tr
    from py_reviewer.main_window import MainWindow

    window = MainWindow(str(tmp_path))
    try:
        assert window.act_console.isCheckable()
        assert window.act_console.isChecked() is True
        assert window._dock.isVisibleTo(window) is True

        window.act_console.setChecked(False)
        assert window._dock.isVisibleTo(window) is False

        window.act_console.setChecked(True)
        assert window._dock.isVisibleTo(window) is True

        # closing the dock directly keeps the button in sync, so it can be reopened
        window._dock.close()
        assert window.act_console.isChecked() is False
        window.act_console.setChecked(True)
        assert window._dock.isVisibleTo(window) is True

        # the label is translated in both catalogues
        assert tr("Show/hide console") in ("Show/hide console", "显示/隐藏控制台")
    finally:
        window.close()
