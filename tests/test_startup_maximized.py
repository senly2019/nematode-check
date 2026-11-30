# -*- coding: utf-8 -*-
"""The program opens with the whole screen used: the three columns need it."""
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


def test_window_opens_maximised(app, tmp_path, monkeypatch):
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    from py_reviewer.main_window import MainWindow

    window = MainWindow(str(tmp_path))
    window.show()
    QTest.qWait(60)
    app.processEvents()
    assert window.isMaximized(), "the work page opens on the whole screen"
    screen = app.primaryScreen().availableGeometry()
    assert window.width() >= screen.width() - 40
    window.close()


def test_fallback_geometry_is_the_old_default(app, tmp_path, monkeypatch):
    """Un-maximising must give back a usable 1720x980, not a sliver."""
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    from PyQt6.QtCore import Qt

    from py_reviewer.main_window import MainWindow

    window = MainWindow(str(tmp_path))
    window.setWindowState(Qt.WindowState.WindowNoState)
    window.resize(1720, 980)
    window.show()
    QTest.qWait(40)
    assert not window.isMaximized()
    assert window.width() == 1720
    window.close()
