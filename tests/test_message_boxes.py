# -*- coding: utf-8 -*-
"""A confirmation box must come to the front, not hide behind another program."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_question_box_is_always_on_top_and_application_modal(app, tmp_path, monkeypatch):
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    import py_reviewer.main_window as mw

    window = mw.MainWindow(str(tmp_path))
    window.show()
    QTest.qWait(40)

    seen = {}

    def inspect():
        box = QApplication.activeModalWidget()
        seen["type"] = type(box).__name__
        if isinstance(box, QMessageBox):
            seen["flags"] = box.windowFlags()
            seen["modality"] = box.windowModality()
            seen["text"] = box.text()
            box.done(int(QMessageBox.StandardButton.Yes))

    QTimer.singleShot(60, inspect)
    ret = mw.msg_question(window, "Auto-analyse all", "Start now?")
    assert ret == int(QMessageBox.StandardButton.Yes)
    assert seen["type"] == "QMessageBox"
    assert seen["flags"] & Qt.WindowType.WindowStaysOnTopHint
    assert seen["modality"] == Qt.WindowModality.ApplicationModal
    # the box speaks the UI language
    assert "Start now" in seen["text"] or "现在开始" in seen["text"]
    window.close()


def test_notice_box_does_not_steal_deaf_ears(app, tmp_path, monkeypatch):
    """The information box still returns a value and closes; it must not void the run."""
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    import py_reviewer.main_window as mw

    window = mw.MainWindow(str(tmp_path))
    window.show()
    QTest.qWait(40)

    def dismiss():
        box = QApplication.activeModalWidget()
        if isinstance(box, QMessageBox):
            box.done(int(QMessageBox.StandardButton.Ok))

    QTimer.singleShot(60, dismiss)
    mw.msg_information(window, "Notice", "Nothing to do")
    assert QApplication.activeModalWidget() is None
    window.close()
