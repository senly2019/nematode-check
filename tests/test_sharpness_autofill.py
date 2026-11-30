# -*- coding: utf-8 -*-
"""Sharpness is filled in without being asked: on the way into analysis, and after a scan."""
from __future__ import annotations

import os

import cv2
import numpy as np
import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def _frames(tmp_path, name: str, count: int = 4):
    paths = []
    rng = np.random.default_rng(3)
    for i in range(count):
        img = np.full((320, 320), 200, np.uint8)
        for _ in range(8):
            x, y = rng.integers(20, 300, 2)
            cv2.line(img, (int(x), int(y)), (int(x) + 40, int(y) + 10), 40, 2)
        path = tmp_path / f"{name}_{i}.png"
        cv2.imwrite(str(path), img)
        paths.append(str(path))
    return paths


def _window(tmp_path, monkeypatch):
    from py_reviewer.main_window import MainWindow
    from py_reviewer.state import Project, TaskState

    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    window = MainWindow(str(tmp_path))
    window.save_project = lambda *a, **k: ""
    window.project = Project(root=str(tmp_path), output_dir=str(tmp_path), tasks=[
        TaskState(bn="261106", pn=pn, date="2026-11-06", frames=_frames(tmp_path, pn),
                  status="analyzed")
        for pn in ("A1", "A2")])
    window._rebuild_tree()
    return window


def test_autofill_measures_every_dish_day(app, tmp_path, monkeypatch):
    window = _window(tmp_path, monkeypatch)
    assert all(t.sharpness is None for t in window.project.tasks)

    window._autofill_sharpness()
    for _ in range(200):
        QTest.qWait(50)
        if window._sharp_worker is None:
            break
    app.processEvents()

    assert all(t.sharpness is not None for t in window.project.tasks)
    assert all(t.sharpness_frames == 4 for t in window.project.tasks)
    texts = [window.tree.topLevelItem(i).text(5) for i in range(window.tree.topLevelItemCount())]
    assert all(t != "-" for t in texts), texts
    window.close()


def test_autofill_keeps_measured_values(app, tmp_path, monkeypatch):
    window = _window(tmp_path, monkeypatch)
    window.project.tasks[0].sharpness = 111.0
    window.project.tasks[0].sharpness_frames = 5

    window._autofill_sharpness()
    for _ in range(200):
        QTest.qWait(50)
        if window._sharp_worker is None:
            break
    app.processEvents()

    assert window.project.tasks[0].sharpness == 111.0
    assert window.project.tasks[1].sharpness is not None
    window.close()


def test_autofill_does_nothing_when_everything_is_measured(app, tmp_path, monkeypatch):
    window = _window(tmp_path, monkeypatch)
    for t in window.project.tasks:
        t.sharpness = 200.0
    window._autofill_sharpness()
    assert window._sharp_worker is None
    window.close()
