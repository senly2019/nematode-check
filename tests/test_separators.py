# -*- coding: utf-8 -*-
"""One separator convention: backslashes on screen, forward slashes in the files."""
from __future__ import annotations

import json
import os

import pytest

from py_reviewer.paths import display_path, store_path


def test_display_path_uses_backslashes():
    assert display_path("F:/新建文件夹") == "F:\\新建文件夹"
    assert display_path("F:\\新建文件夹") == "F:\\新建文件夹"
    assert display_path("F:/a//b/") == "F:\\a\\b"
    assert display_path("F:/a\\b/c") == "F:\\a\\b\\c"


def test_display_path_keeps_unc_prefix():
    assert display_path("//nas/share/dish") == "\\\\nas\\share\\dish"


def test_store_path_uses_forward_slashes():
    assert store_path("F:\\新建文件夹") == "F:/新建文件夹"
    assert store_path("F:/新建文件夹/") == "F:/新建文件夹"
    assert store_path("") == ""


def test_round_trip_is_stable():
    for raw in ("F:\\data\\261106", "F:/data/261106/", "\\\\nas\\share\\x"):
        assert store_path(display_path(raw)) == store_path(raw)
        assert display_path(store_path(raw)) == display_path(raw)


def test_project_file_keeps_forward_slashes(tmp_path):
    from py_reviewer.state import Project

    pr = Project(root="F:\\data\\261106", output_dir="F:\\data\\261106\\ReviewOutput")
    path = pr.save(str(tmp_path / "review_project.json"))
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload["root"] == "F:/data/261106"
    assert payload["output_dir"] == "F:/data/261106/ReviewOutput"
    # the in-memory value is left as the operator picked it
    assert pr.root == "F:\\data\\261106"


def test_window_shows_backslashes_for_a_forward_slash_root(tmp_path):
    """A project written with forward slashes must not put 'F:/x' in the folder field."""
    from PyQt6.QtWidgets import QApplication

    from py_reviewer.i18n import settings
    from py_reviewer.main_window import MainWindow

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    root = tmp_path / "dataset"
    output = root / "ReviewOutput"
    output.mkdir(parents=True)
    store = settings()
    store.setValue("paths/root", str(root).replace("\\", "/"))
    store.setValue("paths/output", str(output).replace("\\", "/"))
    store.sync()
    win = MainWindow(str(root))
    try:
        assert "/" not in win.edit_root.text()
        assert "/" not in win.edit_output.text()
        assert win.edit_root.text() == str(root)
    finally:
        win.close()
    assert app is not None
