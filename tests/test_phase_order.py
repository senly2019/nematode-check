# -*- coding: utf-8 -*-
"""The three reference dates must stay ordered: plateau end < Gompertz < late plateau."""
from __future__ import annotations

import os

import pytest


def _window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("NEMATODE_SETTINGS_DIR", str(tmp_path / "cfg"))
    from PyQt6.QtWidgets import QApplication
    import py_reviewer  # noqa: F401
    app = QApplication.instance() or QApplication([])
    from py_reviewer.main_window import MainWindow
    root = os.path.dirname(os.path.dirname(os.path.abspath(py_reviewer.__file__)))
    return MainWindow(root), app


def _project(tmp_path, dates=("2026-01-10", "2026-01-11", "2026-01-12",
                             "2026-01-13", "2026-01-14", "2026-01-15")):
    from py_reviewer.state import Project, TaskState
    out = tmp_path / "ReviewOutput"
    out.mkdir(parents=True, exist_ok=True)
    project = Project(root=str(tmp_path), output_dir=str(out))
    project.phases_auto = False
    for date in dates:
        task = TaskState(bn="260116", pn="A1", date=date, frames=[], status="analyzed")
        project.tasks.append(task)
    return project


def _pick(window, key, date):
    field = window._phase_combos[key]
    assert field.pick(date), (key, date, field.allowed())


def _offered(window, key):
    return window._phase_combos[key].allowed()


def test_every_selector_offers_every_day_of_the_dataset(tmp_path, monkeypatch):
    """The calendar is not squeezed by the neighbours: 'Plateau ends' must show all six days."""
    window, _app = _window(tmp_path, monkeypatch)
    try:
        window.project = _project(tmp_path)
        window._refresh_phase_choices()
        _pick(window, "robust_end", "2026-01-11")
        _pick(window, "middle", "2026-01-13")
        for key in ("robust_end", "middle", "late_start"):
            offered = _offered(window, key)
            assert offered == sorted(window.project.dates()), (key, offered)

        # a pick that breaks the order is still allowed: it clears the neighbour instead
        _pick(window, "late_start", "2026-01-15")
        _pick(window, "robust_end", "2026-01-14")
        assert window.project.phases["robust_end"] == "2026-01-14"
        assert window.project.phases["middle"] == ""      # it contradicted the new pick
        assert window.project.phases["late_start"] == "2026-01-15"
    finally:
        window.close()


def test_the_just_set_date_wins_and_neighbours_are_cleared(tmp_path, monkeypatch):
    window, _app = _window(tmp_path, monkeypatch)
    try:
        window.project = _project(tmp_path)
        window._refresh_phase_choices()
        # a pick that overrides an earlier record: the operator's newest choice is kept
        cleaned = window._clean_phase_values(
            {"robust_end": "2026-01-14", "middle": "", "late_start": "2026-01-12"},
            keep="late_start")
        assert cleaned["late_start"] == "2026-01-12"
        assert cleaned["robust_end"] == "", cleaned
        window._fill_phase_combos(cleaned)
        assert window.project.phases["late_start"] == "2026-01-12"
        assert window._phase_combos["robust_end"].value() == ""

        # once the operator took over, a later data change must not overwrite the pick
        picked = dict(window.project.phases)
        window.project.tasks = window.project.tasks[:4]
        window._update_overview()
        assert window.project.phases == picked, (picked, window.project.phases)
    finally:
        window.close()


def test_conflicting_stored_phases_are_normalised(tmp_path, monkeypatch):
    window, _app = _window(tmp_path, monkeypatch)
    try:
        project = _project(tmp_path)
        project.phases = {"robust_end": "2026-01-14", "middle": "2026-01-11",
                          "late_start": "2026-01-12"}
        window.project = project
        window._refresh_phase_choices()
        assert project.phases["robust_end"] == ""
        assert project.phases["middle"] == "2026-01-11"
        assert project.phases["late_start"] == "2026-01-12"

        # a day the overview only learns about later (a longer recording was scanned in)
        # reaches the selectors without a rescan
        from py_reviewer.state import TaskState
        assert "2026-01-20" not in _offered(window, "late_start")
        project.tasks.append(
            TaskState(bn="260116", pn="A1", date="2026-01-20", frames=[], status="analyzed"))
        window._update_overview()
        assert "2026-01-20" in _offered(window, "late_start"), _offered(window, "late_start")

        # in auto mode the suggestion follows the analysed data instead of being frozen
        project.phases_auto = True
        project.phases = {"robust_end": "", "middle": "", "late_start": ""}
        window._refresh_phase_choices()
        assert any(project.phases[k] for k in ("robust_end", "middle", "late_start")), \
            project.phases
    finally:
        window.close()


def test_stored_dates_are_never_replaced_by_the_suggestion(tmp_path, monkeypatch):
    """A project that already carries reference dates keeps them, even if it says auto."""
    window, _app = _window(tmp_path, monkeypatch)
    try:
        project = _project(tmp_path)
        stored = {"robust_end": "2026-01-10", "middle": "2026-01-12",
                  "late_start": "2026-01-15"}
        project.phases = dict(stored)
        project.phases_auto = True          # a file written by an older build
        window.project = project
        window._refresh_phase_choices()
        assert project.phases == stored, project.phases
        assert project.phases_auto is False
        for key, value in stored.items():
            assert window._phase_combos[key].value() == value

        # and a later refresh (new data, another scan) still leaves them alone
        from py_reviewer.state import TaskState
        project.tasks.append(
            TaskState(bn="260116", pn="A1", date="2026-01-18", frames=[], status="analyzed"))
        window._update_overview()
        assert project.phases == stored, project.phases
    finally:
        window.close()
