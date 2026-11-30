# -*- coding: utf-8 -*-
"""Editing a box must not run the classifier unless the operator ticks the box for it.

Default off: a burst of corrections (delete a false positive, draw a missed animal, flip a
verdict) used to queue a classifier run per change — slow, and it judged half-edited dishes.

The timer itself is stubbed out: a real debounce would fire a classifier worker after the
test window is gone, and that is a crash, not a test.
"""
from __future__ import annotations

import os

import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from py_reviewer.i18n import tr


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture()
def win(app, tmp_path, monkeypatch):
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    from py_reviewer.main_window import MainWindow
    from py_reviewer.state import Box, TaskState

    window = MainWindow(str(tmp_path))
    window.resize(1400, 900)
    window.show()
    QTest.qWait(50)
    task = TaskState(bn="260101", pn="A1", date="2026-07-09", frames=[], boxes=[],
                     status="analyzed")
    task.boxes = [Box(x=10, y=10, w=20, h=20, score=0.8)]
    task.base_index = 0
    task.frames = ["frame.jpg"]          # base_frame derives from frames[base_index]
    window.project.tasks = [task]
    window.load_task(task.key, force=True)
    app.processEvents()

    starts = []
    window._auto_timer.stop()
    window._auto_timer.start = lambda *a, **k: starts.append(1)
    window._auto_starts = starts
    yield window, app, task
    window._auto_timer.stop()
    window.close()


def test_the_checkbox_exists_and_is_off_by_default(win):
    window, _app, _task = win
    assert window.chk_edit_auto.text() == tr("Judge immediately after an edit")
    assert window.chk_edit_auto.isChecked() is False


def test_an_edit_does_not_start_the_classifier_by_default(win):
    window, app, _task = win
    window._after_box_edit()
    app.processEvents()
    assert window._auto_starts == []


def test_ticking_the_box_makes_edits_classify_again(win):
    window, app, _task = win
    window.chk_edit_auto.setChecked(True)
    app.processEvents()
    assert window.collect_params()["edit_auto"] is True
    window._after_box_edit()
    assert window._auto_starts == [1]
    window.chk_edit_auto.setChecked(False)
    assert window.collect_params()["edit_auto"] is False
