# -*- coding: utf-8 -*-
from __future__ import annotations

import os

import pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_extra_window_a(app, tmp_path, monkeypatch):
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    from py_reviewer.main_window import MainWindow
    MainWindow(str(tmp_path)).close()


def test_extra_window_b(app, tmp_path, monkeypatch):
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    from py_reviewer.main_window import MainWindow
    MainWindow(str(tmp_path)).close()
