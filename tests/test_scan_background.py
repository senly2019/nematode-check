# -*- coding: utf-8 -*-
"""The scan runs in the background and reports progress in the window."""
from __future__ import annotations

import os
import time

import pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    yield


# A closed window whose worker still has a queued call must outlive the test that closed it:
# dropping the last Python reference deletes the C++ object, and the next test's event loop
# then delivers that call to a dead receiver — an access violation, not a test failure.
_KEEP_ALIVE: list = []


def _dataset(path, dates=("2026-01-16", "2026-01-17"), dish="B1", n=3):
    for date in dates:
        folder = os.path.join(path, date)
        os.makedirs(folder, exist_ok=True)
        for i in range(n):
            with open(os.path.join(folder, f"260116_{dish}_{i:04d}_20260116_1651{i:02d}.jpg"), "wb") as fh:
                fh.write(b"\xff\xd8\xff\xd9")
    return path


def test_scan_folder_reports_one_step_per_date_folder(tmp_path):
    from py_reviewer.engine import scan_folder

    root = _dataset(str(tmp_path / "batch"), dates=("2026-01-16", "2026-01-17", "2026-01-19"))
    seen = []
    tasks = scan_folder(root, 50, 2, progress=lambda d, t, s: seen.append((d, t, s)))
    assert [(d, t) for d, t, _ in seen] == [(1, 3), (2, 3), (3, 3)]
    assert len(tasks) == 3
    assert all(s.startswith("batch ") for _, _, s in seen)


def test_scan_returns_immediately_and_shows_progress(app, tmp_path, monkeypatch):
    from py_reviewer import engine
    from py_reviewer.engine import scan_folder as real_scan
    from py_reviewer.main_window import MainWindow

    root = _dataset(str(tmp_path / "batch"))

    def slow_scan(*args, **kwargs):
        time.sleep(0.4)
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(engine, "scan_folder", slow_scan)
    window = MainWindow(str(tmp_path))
    try:
        window.edit_root.setText(root)
        started = time.monotonic()
        window.on_scan(auto=True)
        assert time.monotonic() - started < 0.4      # not blocked by the slow scan
        assert window._scan_running() is True
        assert window.prog.isHidden() is False        # progress is on the window
        assert window.wait_for_scan(20000)
        assert window.prog.isHidden() is True        # hidden again when the scan ends
        assert len(window.project.tasks) == 2
    finally:
        window.close()
        _KEEP_ALIVE.append(window)


def test_a_second_scan_request_while_running_is_ignored(app, tmp_path, monkeypatch):
    from py_reviewer.engine import scan_folder as real_scan
    from py_reviewer import engine
    from py_reviewer.main_window import MainWindow

    root = _dataset(str(tmp_path / "batch"))

    def slow_scan(*args, **kwargs):
        time.sleep(0.25)
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(engine, "scan_folder", slow_scan)
    window = MainWindow(str(tmp_path))
    try:
        window.edit_root.setText(root)
        window.on_scan(auto=True)
        window.on_scan(auto=True)                    # second click while the first runs
        assert window.wait_for_scan(20000)
        assert len(window.project.tasks) == 2
    finally:
        window.close()
        _KEEP_ALIVE.append(window)
