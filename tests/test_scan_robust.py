# -*- coding: utf-8 -*-
"""A scan must survive unreadable folders and must never abort the window."""
from __future__ import annotations

import os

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


def _dataset(path, dish="B1", n=3, date="2026-01-16"):
    folder = os.path.join(path, date)
    os.makedirs(folder, exist_ok=True)
    for i in range(n):
        with open(os.path.join(folder, f"260116_{dish}_{i:04d}_20260116_1651{i:02d}.jpg"), "wb") as fh:
            fh.write(b"\xff\xd8\xff\xd9")
    return path


def test_scan_skips_a_folder_it_cannot_read(tmp_path, monkeypatch):
    from py_reviewer.engine import scan_folder

    root = _dataset(str(tmp_path / "batch"))
    os.makedirs(os.path.join(root, "My Music", "Deep"), exist_ok=True)

    real = os.listdir

    def fake(folder):
        if os.path.basename(folder) == "My Music":
            raise PermissionError(13, "Access is denied")
        return real(folder)

    monkeypatch.setattr(os, "listdir", fake)
    tasks = scan_folder(root, max_frames=50, min_frames=2)
    assert [(t.bn, t.pn, t.date) for t in tasks] == [("batch", "B1", "2026-01-16")]


def test_looks_like_dataset_only_for_date_folders(tmp_path):
    from py_reviewer.engine import looks_like_dataset

    batch = _dataset(str(tmp_path / "batch"))
    assert looks_like_dataset(batch) is True

    nested = str(tmp_path / "260116")
    _dataset(os.path.join(nested, "batch"), dish="C2")
    assert looks_like_dataset(nested) is True

    plain = tmp_path / "Documents"
    os.makedirs(plain / "My Music" / "Deep", exist_ok=True)
    assert looks_like_dataset(str(plain)) is False


def test_a_failing_scan_reports_instead_of_crashing(app, tmp_path, monkeypatch):
    from py_reviewer import engine
    from py_reviewer import main_window as mw

    root = _dataset(str(tmp_path / "batch"))

    def boom(*_args, **_kwargs):
        raise PermissionError(5, "Access is denied")

    # the scan runs in its own thread and calls the engine module directly
    monkeypatch.setattr(engine, "scan_folder", boom)
    warned = []
    monkeypatch.setattr(mw, "msg_warning", lambda *a, **k: warned.append(a))

    window = mw.MainWindow(str(tmp_path))
    try:
        window.edit_root.setText(root)
        window.on_scan(auto=False)
        assert window.wait_for_scan(20000)
        # the label speaks the UI language, so accept either wording
        assert "扫描失败" in window.lbl_status.text() or "Scan failed" in window.lbl_status.text()
        assert warned
    finally:
        window.close()


def test_startup_scan_is_skipped_for_a_non_dataset_folder(tmp_path):
    """Documents is remembered as root but holds no date folders: no scan, no exception."""
    from py_reviewer.engine import looks_like_dataset

    plain = tmp_path / "Documents"
    os.makedirs(plain / "notes", exist_ok=True)
    assert not looks_like_dataset(str(plain))
