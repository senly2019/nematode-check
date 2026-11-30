# -*- coding: utf-8 -*-
"""The one-line ticker keeps the run log; a double-click must open all of it."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import QApplication, QPlainTextEdit, QPushButton


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def _window(tmp_path):
    from py_reviewer.main_window import MainWindow
    return MainWindow(str(tmp_path))


def test_ticker_keeps_the_run_log(app, tmp_path):
    window = _window(tmp_path)
    try:
        for i in range(5):
            window.log(f"line {i}")
        assert len(window._log_lines) == 5
        assert window.log_view.text().endswith("line 4")
    finally:
        window.close()


def test_run_log_is_mirrored_to_a_file(app, tmp_path):
    window = _window(tmp_path)
    try:
        for i in range(300):
            window.log(f"line {i}")
        path = window.log_file_path()
        assert os.path.exists(path)
        with open(path, encoding="utf-8") as handle:
            body = handle.read()
        # the file keeps what the in-memory window would eventually drop
        assert "line 0" in body and "line 299" in body
    finally:
        window.close()


def test_double_click_opens_the_full_log(app, tmp_path, monkeypatch):
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QLabel

    window = _window(tmp_path)
    try:
        window.log("first message")
        window.log("second message")
        calls = []
        monkeypatch.setattr(window, "show_full_log", lambda: calls.append(1))

        event = QMouseEvent(QEvent.Type.MouseButtonDblClick, QPointF(4, 4), QPointF(4, 4),
                            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                            Qt.KeyboardModifier.NoModifier)
        child = QLabel("x", window)

        assert window.eventFilter(window.log_view, event) is True
        assert calls == [1]

        # outside the ticker the filter must not swallow the event
        assert window.eventFilter(child, event) is False
    finally:
        window.close()


def test_full_log_dialog_shows_every_line(app, tmp_path):
    window = _window(tmp_path)
    try:
        window.log("alpha")
        window.log("beta")
        dialog = window.build_log_dialog()
        try:
            view = dialog.findChild(QPlainTextEdit)
            assert view is not None and view.isReadOnly()
            text = view.toPlainText()
            assert "alpha" in text and "beta" in text
            buttons = [b.text() for b in dialog.findChildren(QPushButton)]
            assert len(buttons) == 3
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        finally:
            dialog.deleteLater()
    finally:
        window.close()


def test_open_dialog_keeps_receiving_lines(app, tmp_path):
    window = _window(tmp_path)
    try:
        window.log("before")
        dialog = window.build_log_dialog()
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        try:
            window.log("after")
            view = dialog.findChild(QPlainTextEdit)
            text = view.toPlainText()
            assert "before" in text and "after" in text
        finally:
            try:
                window.log_appended.disconnect()
            except TypeError:
                pass
            dialog.deleteLater()
    finally:
        window.close()


def test_empty_log_says_empty(app, tmp_path):
    window = _window(tmp_path)
    try:
        dialog = window.build_log_dialog()
        try:
            view = dialog.findChild(QPlainTextEdit)
            assert view.toPlainText().strip() != ""
        finally:
            dialog.deleteLater()
    finally:
        window.close()
