# -*- coding: utf-8 -*-
"""Dataset / output folders are remembered between launches (isolated INI store)."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtWidgets import QApplication

from py_reviewer.i18n import settings
from py_reviewer.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    yield QApplication.instance() or QApplication([])


def test_dataset_and_output_folders_come_back(app, tmp_path):
    root = tmp_path / "dataset"
    output = tmp_path / "out"
    root.mkdir()
    output.mkdir()
    store = settings()
    store.remove("paths")
    store.setValue("paths/root", str(root))
    store.setValue("paths/output", str(output))
    store.sync()

    win = MainWindow(str(root))
    try:
        assert win.edit_root.text() == str(root)
        assert win.edit_output.text() == str(output)
    finally:
        win.close()


def test_missing_folder_is_ignored(app, tmp_path):
    store = settings()
    store.setValue("paths/root", str(tmp_path / "gone"))
    store.setValue("paths/output", "")
    store.sync()
    win = MainWindow(str(tmp_path))
    try:
        assert win.edit_root.text() == ""
    finally:
        win.close()
