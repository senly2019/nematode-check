# -*- coding: utf-8 -*-
"""Changing the dataset root must move the derived output folder with it."""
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
    """Keep the module away from the operator's real QSettings store."""
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    yield


def _dataset(path, dish="B1", n=3):
    folder = os.path.join(path, "2026-01-16")
    os.makedirs(folder, exist_ok=True)
    for i in range(n):
        with open(os.path.join(folder, f"260116_{dish}_{i:04d}_20260116_1651{i:02d}.jpg"), "wb") as fh:
            fh.write(b"\xff\xd8\xff\xd9")
    return path


def test_output_follows_the_new_dataset(app, tmp_path):
    from py_reviewer.main_window import MainWindow

    first = _dataset(str(tmp_path / "batchA"))
    second = _dataset(str(tmp_path / "batchB"), dish="C2")

    window = MainWindow(str(tmp_path))
    try:
        window.edit_root.setText(first)
        window.on_scan(auto=True)
        assert window.wait_for_scan(20000)
        assert window.edit_output.text() == os.path.join(first, "ReviewOutput")

        # the operator opens another dataset: the output field must follow it
        window.edit_root.setText(second)
        window.on_scan(auto=True)
        assert window.wait_for_scan(20000)
        assert window.edit_output.text() == os.path.join(second, "ReviewOutput")
        assert window.project.output_dir == os.path.join(second, "ReviewOutput")
        assert window.project.root == second
    finally:
        window.close()


def test_stale_reviewoutput_path_from_another_drive_is_rederived(app, tmp_path):
    """The screenshot case: dataset on F:, output still the old E: batch's ReviewOutput."""
    from py_reviewer.i18n import settings
    from py_reviewer.main_window import MainWindow

    old_root = _dataset(str(tmp_path / "260116"))
    old_out = os.path.join(old_root, "ReviewOutput")
    os.makedirs(old_out, exist_ok=True)

    new_root = _dataset(str(tmp_path / "261106"), dish="B1")
    store = settings()
    store.setValue("paths/root", new_root)
    store.setValue("paths/output", old_out)     # written by the pre-fix build
    store.sync()

    window = MainWindow(str(tmp_path))
    try:
        window.edit_root.setText(new_root)
        window.on_scan(auto=True)
        assert window.wait_for_scan(20000)
        assert window.edit_output.text() == os.path.join(new_root, "ReviewOutput")
        assert window.project.output_dir == os.path.join(new_root, "ReviewOutput")
    finally:
        window.close()


def test_custom_output_is_kept(app, tmp_path):
    from py_reviewer.main_window import MainWindow

    first = _dataset(str(tmp_path / "b1"))
    second = _dataset(str(tmp_path / "b2"), dish="D3")
    custom = os.path.join(str(tmp_path), "shared_output")

    window = MainWindow(str(tmp_path))
    try:
        window.edit_root.setText(first)
        window.edit_output.setText(custom)
        window.on_scan(auto=True)
        assert window.wait_for_scan(20000)
        assert window.project.output_dir == custom

        window.edit_root.setText(second)
        window.on_scan(auto=True)
        assert window.wait_for_scan(20000)
        assert window.edit_output.text() == custom
        assert window.project.output_dir == custom
    finally:
        window.close()


def test_derived_default_is_not_restored_for_a_new_dataset(app, tmp_path):
    from py_reviewer.i18n import settings
    from py_reviewer.main_window import MainWindow

    first = _dataset(str(tmp_path / "old"))
    store = settings()
    store.setValue("paths/root", first)
    store.setValue("paths/output", os.path.join(first, "ReviewOutput"))
    store.sync()

    second = _dataset(str(tmp_path / "new"), dish="E1")
    window = MainWindow(str(tmp_path))
    try:
        # a derived default is remembered as a default, not as an explicit choice
        assert window.edit_output.text() == ""
        window.edit_root.setText(second)
        window.on_scan(auto=True)
        assert window.wait_for_scan(20000)
        assert window.edit_output.text() == os.path.join(second, "ReviewOutput")
    finally:
        window.close()
