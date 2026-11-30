# -*- coding: utf-8 -*-
"""Batch analysis runs several dish-days at once, each with its own worker."""
from __future__ import annotations

import os
import time

import pytest
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import QApplication

# the window needs a real install (weights are validated before a batch starts)
import py_reviewer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(py_reviewer.__file__)))


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    yield


STATE = {"now": 0, "peak": 0, "engines": []}


class FakeWorker(QThread):
    """Same signals as AnalysisWorker, without ONNX: detects one box, classifies it alive."""

    progress = pyqtSignal(int, int, str)
    detected = pyqtSignal(str, object)
    classified = pyqtSignal(str, object)
    sharpness = pyqtSignal(str, object)
    cancelled = pyqtSignal(str)
    failed = pyqtSignal(str, str)

    def __init__(self, engine, task, params, kind, parent=None):
        super().__init__(parent)
        self._engine = engine
        self._task = task
        self._kind = kind
        STATE["engines"].append(engine)

    def cancel(self) -> None:
        pass

    def run(self) -> None:
        key = self._task.key
        STATE["now"] += 1
        STATE["peak"] = max(STATE["peak"], STATE["now"])
        try:
            time.sleep(0.15)
            if self._kind == "detect":
                self.detected.emit(key, {"base_index": 0, "counts": [2],
                                         "boxes": [[10, 10, 20, 10, 0.9], [40, 12, 20, 10, 0.8]]})
            else:
                self.classified.emit(key, [{"alive": True, "stage": "moving", "min_score": 0.4},
                                           {"alive": False, "stage": "inactive", "min_score": 0.1}])
        finally:
            STATE["now"] -= 1


def _dataset(path, dishes=("B1", "C2", "D3"), dates=("2026-01-16",), n=3):
    for dish in dishes:
        for date in dates:
            folder = os.path.join(path, date)
            os.makedirs(folder, exist_ok=True)
            for i in range(n):
                with open(os.path.join(folder, f"260116_{dish}_{i:04d}_20260116_1651{i:02d}.jpg"), "wb") as fh:
                    fh.write(b"\xff\xd8\xff\xd9")
    return path


def _run_batch(window, parallel: int, timeout_s: float = 20.0):
    STATE.update({"now": 0, "peak": 0, "engines": []})
    window.spin_parallel.setValue(parallel)
    window._batch_queue = [t.key for t in window.project.tasks]
    window._batch_total = len(window.project.tasks)
    window._batch_done = 0
    window._batch_active = True
    window._batch_pump()
    start = time.monotonic()
    while (window._batch_active or window._batch_workers) and time.monotonic() - start < timeout_s:
        QApplication.processEvents()
        time.sleep(0.01)
    return STATE["peak"]


def test_a_batch_uses_several_workers(app, tmp_path, monkeypatch):
    from py_reviewer import main_window as mw

    root = _dataset(str(tmp_path / "batch"))
    window = mw.MainWindow(PROJECT_ROOT)
    try:
        window.edit_root.setText(root)
        window.on_scan(auto=True)
        assert window.wait_for_scan(20000)
        monkeypatch.setattr(mw, "AnalysisWorker", FakeWorker)

        peak = _run_batch(window, 3)
        assert peak >= 2, peak                       # dish-days really run together
        assert all(t.status == "analyzed" for t in window.project.tasks)
        assert len(STATE["engines"]) >= 3            # one engine (session) per worker
        assert window._batch_done == len(window.project.tasks)
    finally:
        window.close()


def test_parallel_one_is_the_old_behaviour(app, tmp_path, monkeypatch):
    from py_reviewer import main_window as mw

    root = _dataset(str(tmp_path / "batch"), dishes=("B1", "C2"))
    window = mw.MainWindow(PROJECT_ROOT)
    try:
        window.edit_root.setText(root)
        window.on_scan(auto=True)
        assert window.wait_for_scan(20000)
        monkeypatch.setattr(mw, "AnalysisWorker", FakeWorker)

        peak = _run_batch(window, 1)
        assert peak == 1
        assert all(t.status == "analyzed" for t in window.project.tasks)
    finally:
        window.close()


def test_cancel_stops_every_running_dish_day(app, tmp_path, monkeypatch):
    from py_reviewer import main_window as mw

    root = _dataset(str(tmp_path / "batch"))
    window = mw.MainWindow(PROJECT_ROOT)
    try:
        window.edit_root.setText(root)
        window.on_scan(auto=True)
        assert window.wait_for_scan(20000)
        monkeypatch.setattr(mw, "AnalysisWorker", FakeWorker)
        window.spin_parallel.setValue(3)
        window._batch_queue = [t.key for t in window.project.tasks]
        window._batch_total = len(window.project.tasks)
        window._batch_done = 0
        window._batch_active = True
        window._batch_pump()
        window.on_cancel_worker()
        assert window._batch_active is False
        start = time.monotonic()
        while window._batch_workers and time.monotonic() - start < 10:
            QApplication.processEvents()
            time.sleep(0.01)
        assert not window._batch_workers
    finally:
        window.close()
