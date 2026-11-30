# -*- coding: utf-8 -*-
"""Every export writes one SQLite file per batch: Elegans-<batch>.db."""
import os
import sqlite3

import pytest

from py_reviewer.state import Project, TaskState, db_filename


def p(tmp_path, name="a.jpg"):
    path = tmp_path / name
    path.write_bytes(b"\xff\xd8\xff\xd9")
    return str(path)


def test_db_filename_uses_the_batch_name():
    assert db_filename("260116") == "Elegans-260116.db"
    assert db_filename("batch 1") == "Elegans-batch 1.db"
    assert db_filename("a/b") == "Elegans-a-b.db"     # separators cannot break the path
    assert db_filename("") == "Elegans-batch.db"


def _window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    from PyQt6.QtWidgets import QApplication
    import py_reviewer  # noqa: F401
    app = QApplication.instance() or QApplication([])
    from py_reviewer.main_window import MainWindow
    root = os.path.dirname(os.path.dirname(os.path.abspath(py_reviewer.__file__)))
    return MainWindow(root), app


def _project(tmp_path):
    from py_reviewer.state import Box
    out = tmp_path / "ReviewOutput"
    out.mkdir()
    project = Project(root=str(tmp_path), output_dir=str(out))
    for bn in ("260116", "260201"):
        task = TaskState(bn=bn, pn="A1", date="2026-01-16", frames=[p(tmp_path, f"{bn}_A1.jpg")])
        task.boxes = [Box(x=10, y=10, w=20, h=10, alive=True)]
        task.base_index = 0
        task.status = "analyzed"
        project.tasks.append(task)
    return project


def test_one_database_per_batch(tmp_path, monkeypatch):
    window, _app = _window(tmp_path, monkeypatch)
    project = _project(tmp_path)
    paths = window._export_databases(project.output_dir, project.tasks)
    names = sorted(os.path.basename(x) for x in paths)
    assert names == ["Elegans-260116.db", "Elegans-260201.db"], names

    for path in paths:
        bn = os.path.basename(path).split("-", 1)[1][:-3]
        rows = sqlite3.connect(path).execute(
            "SELECT BN, COUNT(*) FROM ElegansMainTable GROUP BY BN").fetchall()
        assert rows == [(bn, 1)], rows
    window.close()


def test_an_empty_shot_loses_its_old_row(tmp_path, monkeypatch):
    """A dish-day that turns into a blank recording must not keep the old verdict."""
    window, _app = _window(tmp_path, monkeypatch)
    project = _project(tmp_path)
    window.project = project
    path = window._export_databases(project.output_dir, project.tasks)[0]

    blank = next(t for t in project.tasks if t.bn == "260116")
    blank.status = "blank"
    blank.boxes = []
    window._export_databases(project.output_dir, project.tasks)

    # the batch file that held the empty shot is emptied; its neighbours keep their rows
    assert sqlite3.connect(path).execute("SELECT BN FROM ElegansMainTable").fetchall() == []
    other = os.path.join(project.output_dir, db_filename("260201"))
    assert sqlite3.connect(other).execute("SELECT BN FROM ElegansMainTable").fetchall() \
        == [("260201",)]
    window.close()
