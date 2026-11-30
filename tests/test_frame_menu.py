# -*- coding: utf-8 -*-
"""Right-click on the image offers "show this image in Explorer"."""
from __future__ import annotations

import os

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QContextMenuEvent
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
    monkeypatch.setenv("NEMATODE_NO_OPEN_FOLDER", "1")
    from py_reviewer.main_window import MainWindow
    from py_reviewer.state import Box, TaskState

    frame = tmp_path / "260116_A1_0000_20260116_165100.jpg"
    frame.write_bytes(b"\xff\xd8\xff\xd9")

    window = MainWindow(str(tmp_path))
    window.resize(1200, 800)
    window.show()
    QTest.qWait(50)
    task = TaskState(bn="260116", pn="A1", date="2026-01-16", frames=[str(frame)],
                     boxes=[Box(x=40, y=40, w=30, h=30, score=0.9)], status="analyzed")
    window.project.tasks = [task]
    window.load_task(task.key, force=True)
    window.canvas.set_frame(np.full((120, 160, 3), 200, np.uint8))
    app.processEvents()
    yield window, app, task, str(frame)
    window.close()


def test_the_canvas_reports_the_frame_on_disk(win):
    window, _app, _task, frame = win
    assert window.current_frame_path() == frame


def test_the_image_menu_offers_the_explorer_action(win):
    window, _app, _task, _frame = win
    menu = window._build_image_menu()
    actions = [a for a in menu.actions() if not a.isSeparator()]
    from py_reviewer.i18n import tr
    assert [a.text() for a in actions] == [tr("Show this image in Explorer")]
    assert actions[0].isEnabled()


def test_right_clicking_the_bare_image_opens_the_image_menu(win):
    window, app, _task, _frame = win
    seen = []
    # the real slot pops a modal menu; record the request instead of blocking the test
    window.canvas.imageMenuRequested.disconnect()
    window.canvas.imageMenuRequested.connect(lambda pos: seen.append(pos))

    # a right-click the platform would deliver as a context-menu event; QTest.mouseClick
    # does not synthesise one, so hand the event to the handler the way Qt does
    point = QPoint(5, 5)                      # far from the only box
    window.canvas.contextMenuEvent(
        QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point,
                          window.canvas.viewport().mapToGlobal(point)))
    app.processEvents()
    assert seen, "right-click on the image must ask for the image menu"


def test_reveal_survives_a_missing_file(win):
    window, _app, _task, frame = win
    os.remove(frame)
    window.on_reveal_frame()          # logs, never raises, never opens a window
    assert any("无法定位图片" in line for line in window._log_lines)


def test_reveal_is_skipped_when_the_feature_is_off(win):
    window, _app, _task, _frame = win
    window.on_reveal_frame()          # NEMATODE_NO_OPEN_FOLDER is set: no subprocess
