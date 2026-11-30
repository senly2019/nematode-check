# -*- coding: utf-8 -*-
"""Chart aggregation: one pooled curve by default, one curve per dish column on request."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from py_reviewer.chart import SurvivalChart
from py_reviewer.state import SurvivalPoint, TaskState


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    yield QApplication.instance() or QApplication([])


TASKS = [
    TaskState(bn="260116", pn="A1", date="2026-01-16", frames=["x.jpg"], status="analyzed"),
    TaskState(bn="260116", pn="A1", date="2026-01-19", frames=["x.jpg"], status="analyzed"),
    TaskState(bn="260116", pn="B1", date="2026-01-16", frames=["x.jpg"], status="analyzed"),
    TaskState(bn="260116", pn="B1", date="2026-01-19", frames=["x.jpg"], status="analyzed"),
    TaskState(bn="260116", pn="A2", date="2026-01-16", frames=["x.jpg"], status="analyzed"),
    TaskState(bn="260116", pn="A2", date="2026-01-19", frames=["x.jpg"], status="analyzed"),
]
POINTS = {}
for t, alive in ((TASKS[0], 20), (TASKS[1], 18), (TASKS[2], 10), (TASKS[3], 8), (TASKS[4], 30), (TASKS[5], 27)):
    POINTS[t.key] = SurvivalPoint(key=t.key, bn=t.bn, dish=t.pn, date=t.date,
                                  alive_raw=alive, alive=alive, dead=2)
INITIAL = {"260116|A1": 20, "260116|B1": 10, "260116|A2": 30}


def _chart(app):
    chart = SurvivalChart()
    chart.resize(520, 320)
    return chart


def test_default_is_one_pooled_curve(app):
    chart = _chart(app)
    chart.set_data(TASKS, POINTS, INITIAL)
    assert chart.grouping == "all"
    assert len(chart._series) == 1
    series = chart._series[0]
    # column 1 (A1 + B1) and column 2 (A2) are summed into one total
    assert series["alive"] == {"2026-01-16": 60, "2026-01-19": 53}
    # the pooled base is the day that showed the most live animals (60 on the first day):
    # one common denominator for every day of the pooled view, so the plateau peaks at 100 %
    assert series["base"] == {"2026-01-16": 60, "2026-01-19": 60}


def test_column_grouping_splits_by_dish_number(app):
    chart = _chart(app)
    chart.set_grouping("column")
    chart.set_data(TASKS, POINTS, INITIAL)
    assert len(chart._series) == 2
    first, second = chart._series
    assert first["label"] == "Column 1"
    assert second["label"] == "Column 2"
    assert first["names"] == "A1, B1"
    assert first["alive"] == {"2026-01-16": 30, "2026-01-19": 26}
    assert second["alive"] == {"2026-01-16": 30, "2026-01-19": 27}
    assert first["base"]["2026-01-16"] == 30
    # a rate of 30 live out of 30 seeded is 100 % on the first day of column 1
    assert chart._value_of(first, "2026-01-16") == pytest.approx(100.0)
    assert chart._value_of(second, "2026-01-19") == pytest.approx(90.0)


def test_switching_back_to_pooled_replaces_the_series(app):
    chart = _chart(app)
    chart.set_grouping("column")
    chart.set_data(TASKS, POINTS, INITIAL)
    assert len(chart._series) == 2
    chart.set_grouping("all")
    chart.set_data(TASKS, POINTS, INITIAL)
    assert len(chart._series) == 1
    chart.clear()
    assert chart._series == [] and chart._dates == []


def test_legend_names_the_measured_overlay_when_it_is_on(app):
    from py_reviewer.i18n import set_lang

    set_lang("zh", persist=False)
    chart = _chart(app)
    chart.set_data(TASKS, POINTS, INITIAL)
    chart.set_show_fit(True)
    chart.set_show_raw(False)
    assert [lbl for lbl, _ in chart._legend_items()] == ["平滑修正值", "寿命规律修正值"]

    chart.set_show_raw(True)
    labels = [lbl for lbl, _ in chart._legend_items()]
    assert labels == ["实测值", "平滑修正值", "寿命规律修正值"]
    # the overlay swatch is a thick green bead line, never a solid colour line
    assert chart._legend_items()[0][1].style() in (Qt.PenStyle.DotLine,
                                                   Qt.PenStyle.CustomDashLine)

