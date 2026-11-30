# -*- coding: utf-8 -*-
"""The task list follows the dish / date range and the header filters."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def _project(tmp_path):
    from py_reviewer.state import Project, TaskState

    tasks = []
    for date in ("2026-02-08", "2026-02-09"):
        for pn in ("B1", "C1", "D1"):
            tasks.append(TaskState(bn="260116", pn=pn, date=date,
                                   frames=[], boxes=[], status="analyzed"))
    return Project(root=str(tmp_path), output_dir=str(tmp_path), tasks=tasks)


def _mixed_project(tmp_path):
    from py_reviewer.state import Project, TaskState

    rows = (("B1", "2026-02-08", "analyzed"), ("C1", "2026-02-08", "pending"),
            ("D1", "2026-02-09", "corrected"), ("E1", "2026-02-09", "pending"))
    tasks = [TaskState(bn="260116", pn=pn, date=date, frames=[], boxes=[], status=status)
             for pn, date, status in rows]
    return Project(root=str(tmp_path), output_dir=str(tmp_path), tasks=tasks)


def _keys(window):
    return [window.tree.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole)
            for i in range(window.tree.topLevelItemCount())]


def _window(tmp_path):
    from py_reviewer.main_window import MainWindow

    window = MainWindow(str(tmp_path))
    window.project = _project(tmp_path)
    window._refresh_scope_choices()
    window._rebuild_tree()
    window.on_scope_changed()      # fills the summary table and the chart for "all"
    return window


def test_dish_selection_filters_the_list_and_clear_restores_it(app, tmp_path):
    window = _window(tmp_path)
    try:
        assert window.tree.topLevelItemCount() == 6
        assert window._row_task_filter.isVisibleTo(window) is False

        # two plates only
        window._scope_dishes = ["B1", "D1"]
        window.on_scope_changed()
        assert window.tree.topLevelItemCount() == 4
        assert {k.split("|")[2] for k in _keys(window)} == {"B1", "D1"}
        assert window._row_task_filter.isVisibleTo(window) is True
        assert "4 / 6" in window.lbl_task_filter.text()
        assert window.btn_clear_filter.isVisibleTo(window) is True

        # narrowing further keeps working on the already narrowed list
        window._scope_dishes = ["D1"]
        window.on_scope_changed()
        assert window.tree.topLevelItemCount() == 2

        # widening back to every plate restores the full queue
        window.on_reset_scope()
        assert window.tree.topLevelItemCount() == 6
        assert window._row_task_filter.isVisibleTo(window) is False
    finally:
        window.close()


def test_date_range_filters_the_list(app, tmp_path):
    window = _window(tmp_path)
    try:
        assert window.cmb_dock_from.pick("2026-02-09") is True
        assert window.tree.topLevelItemCount() == 3
        assert {k.split("|")[1] for k in _keys(window)} == {"2026-02-09"}
        assert "3 / 6" in window.lbl_task_filter.text()
    finally:
        window.close()


def test_date_range_also_updates_the_statistics_and_the_chart(app, tmp_path):
    window = _window(tmp_path)
    try:
        assert window.table_summary.rowCount() == 6
        assert window.chart._dish_days == 6

        assert window.cmb_dock_from.pick("2026-02-09") is True
        # summary table, chart series and the scope counter all follow the range
        assert window.table_summary.rowCount() == 3
        assert window.chart._dish_days == 3
        assert window.lbl_scope.text().startswith("3/6")

        window.cmb_dock_from.clear(); window.on_scope_changed()
        assert window.table_summary.rowCount() == 6
        assert window.chart._dish_days == 6
    finally:
        window.close()


def test_the_current_selection_survives_a_filter(app, tmp_path):
    window = _window(tmp_path)
    try:
        target = window._tree_item_for("260116|2026-02-09|D1")
        assert target is not None
        window.tree.setCurrentItem(target)

        window._scope_dishes = ["D1"]
        window.on_scope_changed()
        current = window.tree.currentItem()
        assert current is not None
        assert current.data(0, Qt.ItemDataRole.UserRole) == "260116|2026-02-09|D1"
    finally:
        window.close()


def test_the_range_bounds_are_calendars_that_start_on_all_dates(app, tmp_path):
    from py_reviewer.datefield import DateField

    window = _window(tmp_path)
    try:
        for name in ("cmb_dock_from", "cmb_dock_to", "cmb_scope_from", "cmb_scope_to"):
            field = getattr(window, name)
            assert isinstance(field, DateField)
            assert field.value() == ""
            assert field.button.text() in ("全部日期", "All dates")
            assert field.allowed() == ["2026-02-08", "2026-02-09"]

        # picking a day in the calendar narrows the range, emptying it widens it again
        assert window.cmb_dock_to.pick("2026-02-08") is True
        assert window.tree.topLevelItemCount() == 3
        window.cmb_dock_to.clear()
        window.on_scope_changed()
        assert window.tree.topLevelItemCount() == 6
        assert window.cmb_dock_to.button.text() in ("全部日期", "All dates")
    finally:
        window.close()


def _status_window(tmp_path):
    from py_reviewer.main_window import MainWindow

    window = MainWindow(str(tmp_path))
    window.project = _mixed_project(tmp_path)
    window._refresh_scope_choices()
    window._rebuild_tree()
    return window


def test_the_status_column_header_narrows_the_queue(app, tmp_path):
    window = _status_window(tmp_path)
    try:
        assert window.tree.topLevelItemCount() == 4

        # the header offers every value of the status column with its count
        scoped = window.project.ordered(window._scope_from_controls())
        options = window._column_options(3, scoped)
        assert sum(count for _v, count in options) == 4

        # ticking one value is what the header popup does
        picked = [v for v, count in options if count == 2][0]
        window.set_column_filter(3, [picked], [v for v, _c in options])
        assert window.tree.topLevelItemCount() == 2
        assert window._col_filters == {3: [picked]}
        assert window.tree.header()._active == {3}          # the arrow turns red

        # everything ticked means no filter at all
        window.set_column_filter(3, [v for v, _c in options], [v for v, _c in options])
        assert window.tree.topLevelItemCount() == 4
        assert window._col_filters == {}
        assert window.tree.header()._active == set()
    finally:
        window.close()


def test_the_header_filter_popup_lists_values_and_filters_live(app, tmp_path):
    window = _status_window(tmp_path)
    try:
        scoped = window.project.ordered(window._scope_from_controls())
        options = window._column_options(1, scoped)          # the dish column
        assert [v for v, _c in options] == ["B1", "C1", "D1", "E1"]

        window.open_column_filter(1, window.mapToGlobal(window.rect().center()))
        popup = window._filter_popup
        assert popup is not None
        assert len(popup._boxes) == 4

        # untick everything but B1: the list follows immediately
        for value, box in popup._boxes:
            box.setChecked(value == "B1")
        assert window.tree.topLevelItemCount() == 1
        assert {k.split("|")[2] for k in _keys(window)} == {"B1"}
        popup.close()
    finally:
        window.close()


def test_the_header_filters_and_the_range_apply_together(app, tmp_path):
    window = _status_window(tmp_path)
    try:
        scoped = window.project.ordered(window._scope_from_controls())
        options = window._column_options(3, scoped)
        pending_label = [v for v, count in options if count == 2][0]
        window.set_column_filter(3, [pending_label], [v for v, _c in options])
        assert window.tree.topLevelItemCount() == 2

        # narrow the range to 02-09: only the pending dish-day of that day survives
        window.cmb_dock_from.blockSignals(True)
        window.cmb_dock_from.set_value("2026-02-09")
        window.cmb_dock_from.blockSignals(False)
        window.on_scope_changed()
        assert window.tree.topLevelItemCount() == 1
        assert window.btn_clear_filter.isVisibleTo(window) is True
        assert "2026-02-09" in window.lbl_task_filter.text()

        # 'Clear filter' drops the header filters and the range in one go
        window.on_clear_filters()
        assert window._col_filters == {}
        assert window.tree.topLevelItemCount() == 4
    finally:
        window.close()


def test_the_header_filter_survives_a_language_switch(app, tmp_path):
    window = _status_window(tmp_path)
    try:
        scoped = window.project.ordered(window._scope_from_controls())
        options = window._column_options(3, scoped)
        pending = [v for v, count in options if count == 2][0]
        window.set_column_filter(3, [pending], [v for v, _c in options])
        rows = window.tree.topLevelItemCount()

        window.combo_lang.setCurrentIndex(window.combo_lang.findData("en"))
        assert window.tree.topLevelItemCount() == rows          # the filter holds
        assert window._col_filters == {3: [pending]}            # stored language-free
        assert "Pending" in window.lbl_task_filter.text()
        assert "状态" not in window.lbl_task_filter.text()

        window.combo_lang.setCurrentIndex(window.combo_lang.findData("zh"))
        assert window.tree.topLevelItemCount() == rows
        assert "待" in window.lbl_task_filter.text()
    finally:
        window.close()


def test_the_summary_table_and_the_chart_follow_the_header_filter(app, tmp_path):
    from py_reviewer.main_window import MainWindow

    window = MainWindow(str(tmp_path))
    try:
        window.project = _mixed_project(tmp_path)
        window._refresh_scope_choices()
        window._rebuild_tree()
        window.on_scope_changed()
        assert window.table_summary.rowCount() == 4
        assert window.chart._dish_days == 2        # the two analysed dish-days
        assert window.lbl_scope.text().startswith("4/4")

        scoped = window.project.ordered(window._scope_from_controls())
        options = window._column_options(3, scoped)
        analyzed = [v for v, count in options if count == 1][0]
        window.set_column_filter(3, [analyzed], [v for v, _c in options])
        assert window.table_summary.rowCount() == 1
        assert window.chart._dish_days == 1        # the chart is redrawn from one dish-day
        assert window.lbl_scope.text().startswith("1/4")

        pending = [v for v, count in options if count == 2][0]
        window.set_column_filter(3, [pending], [v for v, _c in options])
        assert window.table_summary.rowCount() == 2
        assert window.lbl_scope.text().startswith("2/4")

        window.on_clear_filters()
        assert window.table_summary.rowCount() == 4
        assert window.chart._dish_days == 2
    finally:
        window.close()
