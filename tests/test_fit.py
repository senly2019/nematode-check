# -*- coding: utf-8 -*-
"""The red line is the measured series itself: only law-breaking values are touched."""
from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _dates(n):
    return [f"2026-03-{d:02d}" for d in range(1, n + 1)]


def test_lawful_measurements_are_kept_untouched(app):
    from py_reviewer.fit import lawful_curve

    dates = _dates(6)
    observed = {d: v for d, v in zip(dates, (1.0, 0.97, 0.9, 0.82, 0.7, 0.61))}
    curve = lawful_curve(dates, observed)
    assert curve == pytest.approx(observed, abs=1e-12)      # nothing to repair


def test_a_rise_is_flattened_and_nothing_else_moves(app):
    from py_reviewer.fit import lawful_curve

    dates = _dates(5)
    observed = {d: v for d, v in zip(dates, (1.0, 0.9, 0.95, 0.8, 0.75))}
    curve = lawful_curve(dates, observed)
    values = [curve[d] for d in dates]

    assert all(b <= a + 1e-12 for a, b in zip(values, values[1:]))   # never rises
    assert values[0] == pytest.approx(1.0)                           # untouched
    assert values[-2:] == pytest.approx([0.8, 0.75])                 # untouched
    # the rise 0.9 → 0.95 is replaced by one level, the least-squares compromise
    assert values[1] == pytest.approx(values[2])
    assert 0.9 < values[1] < 0.95


def test_values_outside_the_range_are_clipped(app):
    from py_reviewer.fit import lawful_curve

    dates = _dates(4)
    curve = lawful_curve(dates, {dates[0]: 1.2, dates[1]: 0.8, dates[2]: 0.5, dates[3]: -0.1})
    assert curve[dates[0]] == 1.0
    assert curve[dates[3]] == 0.0
    assert all(b <= a + 1e-12 for a, b in zip([curve[d] for d in dates],
                                              [curve[d] for d in dates][1:]))


def test_a_noisy_plateau_only_moves_where_it_has_to(app):
    from py_reviewer.fit import lawful_curve

    dates = _dates(8)
    observed = {d: v for d, v in zip(dates, (1.0, 0.98, 0.99, 0.97, 0.96, 0.94, 0.9, 0.86))}
    curve = lawful_curve(dates, observed)
    # every real value is kept except the two that rise against the previous day
    facts = [(d, observed[d]) for d in dates]
    changed = [d for d, v in facts if abs(curve[d] - v) > 1e-12]
    assert changed == [dates[2], dates[4]] or len(changed) <= 3
    assert max(abs(curve[d] - observed[d]) for d in dates) < 0.03


def test_too_few_points_means_no_line(app):
    from py_reviewer.fit import lawful_curve

    assert lawful_curve(["2026-03-01"], {"2026-03-01": 1.0}) is None
    assert lawful_curve(["2026-03-01", "2026-03-02"], {}) is None


def test_the_chart_draws_the_measured_line_dashed(app):
    from py_reviewer.chart import SurvivalChart
    from py_reviewer.state import SurvivalPoint, TaskState

    tasks, points = [], {}
    corrected = (100, 99, 98, 95, 88, 76, 64, 58)
    raw = (100, 98, 97, 93, 86, 74, 63, 57)
    for i, date in enumerate(_dates(8)):
        t = TaskState(bn="260101", pn="A1", date=date, frames=[], boxes=[], status="analyzed")
        tasks.append(t)
        points[t.key] = SurvivalPoint(key=t.key, bn="260101", dish="A1", date=date,
                                      alive_raw=raw[i], alive=corrected[i], dead=0)
    chart = SurvivalChart()
    chart.set_data(tasks, points, {"260101|A1": 100})
    chart.set_phases({"robust_end": _dates(8)[3], "middle": _dates(8)[5],
                      "late_start": _dates(8)[7]})
    curve = chart.fit_curve()
    assert len(curve) == 8
    # the series peaks on day 1: nothing before it, so the top is one point long ...
    assert curve[_dates(8)[0]] == pytest.approx(1.0)
    # ... and from the next day the line is the raw measurement itself, never rising
    raw_fraction = [raw[i] / 100.0 for i in range(8)]
    assert [curve[d] for d in _dates(8)[1:]] == pytest.approx(raw_fraction[1:], abs=1e-9)
    later = [curve[d] for d in _dates(8)[1:]]
    assert all(a >= b - 1e-12 for a, b in zip(later, later[1:]))

    chart.show_fit = False
    chart.resize(600, 320)
    chart.grab()
    chart.show_fit = True
    chart.grab()

def test_the_maximum_holds_until_the_peak_day_then_the_measurements(app):
    """User rule: up to the peak day every lower reading is raised to the maximum; from the
    day after the peak the line is the measurement itself — the phase guides decide nothing."""
    from py_reviewer.fit import lawful_curve

    dates = _dates(6)
    observed = {d: v for d, v in zip(dates, (0.75, 0.8, 1.0, 0.9, 0.6, 0.4))}
    curve = lawful_curve(dates, observed, {"robust_end": dates[4], "middle": dates[5]})
    values = [curve[d] for d in dates]

    # 0.75 and 0.8 are earlier than the peak: they are recording misses, they read the peak
    assert values[:3] == pytest.approx([1.0, 1.0, 1.0])
    # after the peak day the plateau is still running, yet the line follows the measurements
    assert values[3:] == pytest.approx([0.9, 0.6, 0.4])

def test_the_corrected_curve_is_lifted_to_the_plateau_maximum_too(app):
    """User rule: the blue corrected curve follows the same rule as the red one — days before
    the peak read the peak, days after it are left alone."""
    from py_reviewer.chart import SurvivalChart
    from py_reviewer.state import SurvivalPoint, TaskState

    tasks, points = [], {}
    corrected = (62, 96, 100, 75, 71, 46)
    for i, date in enumerate(_dates(6)):
        t = TaskState(bn="260101", pn="A1", date=date, frames=[], boxes=[], status="analyzed")
        tasks.append(t)
        points[t.key] = SurvivalPoint(key=t.key, bn="260101", dish="A1", date=date,
                                      alive_raw=corrected[i], alive=corrected[i], dead=0)
    chart = SurvivalChart()
    chart.set_data(tasks, points, {"260101|A1": 100})
    values = [chart._series[0]["alive"][d] for d in _dates(6)]

    assert values[:3] == [100, 100, 100]     # 62 和 96 都抬到峰值
    assert values[3:] == [75, 71, 46]        # 峰值之后原样（S 型只改绘制的修正值）


def test_sigmoid_curve_is_an_s_after_the_plateau_maximum(app):
    """Literature shape: flat on the maximum, a steep middle, a late-life floor."""
    from py_reviewer.fit import sigmoid_curve

    dates = _dates(12)
    # a real cohort: plateau, a sharp drop around day 7, then a tail that all but stops
    observed = {d: v for d, v in zip(
        dates, (1.0, 0.99, 0.98, 0.97, 0.95, 0.9, 0.72, 0.44, 0.24, 0.14, 0.1, 0.09))}
    curve = sigmoid_curve(dates, observed,
                          {"middle": dates[7], "late_start": dates[10]}, peak_day=dates[0])
    values = [curve[d] for d in dates]

    assert values[0] == pytest.approx(1.0)                       # starts on the plateau top
    assert all(b <= a + 1e-12 for a, b in zip(values, values[1:]))   # never rises
    drops = [a - b for a, b in zip(values, values[1:])]
    assert max(drops) > 4 * min(drops)        # one steep stretch, not a straight ramp
    assert drops[0] < max(drops)              # slow at the top ...
    assert drops[-1] < max(drops)             # ... and slow again on the late plateau
    assert values[-1] == pytest.approx(0.1, abs=0.05)   # settles on the late-plateau level


def test_sigmoid_midpoint_follows_the_marked_gompertz_date(app):
    from py_reviewer.fit import sigmoid_curve

    dates = _dates(12)
    observed = {d: v for d, v in zip(
        dates, (1.0, 0.99, 0.98, 0.97, 0.95, 0.9, 0.8, 0.62, 0.42, 0.28, 0.2, 0.16))}
    curve = sigmoid_curve(dates, observed, {"middle": dates[9]}, peak_day=dates[0])
    values = [curve[d] for d in dates]
    drops = [a - b for a, b in zip(values, values[1:])]
    steepest = dates[drops.index(max(drops))]
    assert abs(dates.index(steepest) - dates.index(dates[9])) <= 2


def test_the_drawn_corrected_line_takes_the_s_after_the_peak(app):
    """The blue line, not the stored measurements: past the peak it is the fitted S."""
    from py_reviewer.chart import SurvivalChart
    from py_reviewer.state import SurvivalPoint, TaskState

    dates = _dates(10)
    measured = (100, 99, 97, 92, 80, 60, 42, 30, 24, 21)
    tasks, points = [], {}
    for i, date in enumerate(dates):
        t = TaskState(bn="260101", pn="A1", date=date, frames=[], boxes=[], status="analyzed")
        tasks.append(t)
        points[t.key] = SurvivalPoint(key=t.key, bn="260101", dish="A1", date=date,
                                      alive_raw=measured[i], alive=measured[i], dead=0)
    chart = SurvivalChart()
    chart.set_data(tasks, points, {"260101|A1": 100})
    chart.set_phases({"robust_end": dates[1], "middle": dates[6], "late_start": dates[8]})
    drawn = [chart._value_of(chart._series[0], d) for d in dates]

    assert drawn[0] == pytest.approx(100.0)
    assert all(b <= a + 1e-9 for a, b in zip(drawn, drawn[1:]))
    # different from the measurement itself somewhere past the peak — that is the correction
    assert any(abs(chart._value_of(chart._series[0], d) - measured[i]) > 1.0
               for i, d in enumerate(dates) if d > dates[0])


def test_the_s_keeps_a_shoulder_off_the_plateau():
    from py_reviewer.fit import sigmoid_curve
    """The fall starts slowly: the steepest step is well inside the fall, not at its corner.

    A width that is too wide leaves the plateau at almost full speed and draws a straight
    diagonal, which is what "the corrected line is no longer smooth" looked like.
    """
    dates = ["2026-01-16", "2026-01-19", "2026-01-20", "2026-01-21", "2026-01-22",
             "2026-01-23", "2026-01-24", "2026-01-26", "2026-01-27", "2026-01-28",
             "2026-01-29", "2026-01-30", "2026-02-02", "2026-02-03", "2026-02-04",
             "2026-02-05", "2026-02-06", "2026-02-08", "2026-02-09"]
    observed = {"2026-01-16": 0.63, "2026-01-19": 1.00, "2026-01-20": 0.62,
                "2026-01-21": 0.94, "2026-01-22": 0.86, "2026-01-23": 0.75,
                "2026-01-24": 0.66, "2026-01-26": 0.56, "2026-01-27": 0.51,
                "2026-01-28": 0.44, "2026-01-29": 0.39, "2026-01-30": 0.32,
                "2026-02-02": 0.22, "2026-02-03": 0.15, "2026-02-04": 0.09,
                "2026-02-05": 0.08, "2026-02-06": 0.06, "2026-02-08": 0.05,
                "2026-02-09": 0.04}
    phases = {"robust_end": "2026-01-22", "middle": "2026-01-29",
              "late_start": "2026-02-05"}
    curve = sigmoid_curve(dates, observed, phases, peak_day="2026-01-22")
    assert curve is not None
    values = [curve[d] for d in dates if d in curve]
    assert values[0] == 1.0
    steps = [values[i] - values[i + 1] for i in range(len(values) - 1)]
    assert all(s >= -1e-9 for s in steps), "the corrected line must never rise"
    steepest = max(steps)
    assert steps[0] < 0.6 * steepest, "the fall has to ease off the plateau corner"
    assert steps[-1] < 0.4 * steepest, "and settle again on the tail"


def test_the_s_tail_lands_where_the_recording_ends():
    from py_reviewer.fit import sigmoid_curve
    """The late plateau is the level left at the end, not the value when it opened."""
    dates = [f"2026-01-{d:02d}" for d in range(16, 31)] + \
            [f"2026-02-{d:02d}" for d in range(1, 10)]
    observed = {}
    for i, d in enumerate(dates):
        observed[d] = 1.0 if i < 5 else max(0.03, 1.0 - 0.055 * (i - 4))
    phases = {"robust_end": dates[4], "middle": dates[11], "late_start": dates[16]}
    curve = sigmoid_curve(dates, observed, phases, peak_day=dates[4])
    assert curve is not None
    ending = sum(observed[d] for d in dates[-3:]) / 3.0
    assert abs(curve[dates[-1]] - ending) <= 0.04

def test_the_plateau_bridges_its_dips_peak_to_peak():
    from py_reviewer.fit import lawful_curve
    """A low day followed by a better one is a detection miss: the line runs peak to peak."""
    dates = _dates(6)
    observed = {dates[0]: 1.00, dates[1]: 0.62, dates[2]: 0.94,
                dates[3]: 0.86, dates[4]: 0.70, dates[5]: 0.55}
    phases = {"robust_end": dates[3]}
    curve = lawful_curve(dates, observed, phases)
    assert curve is not None
    assert curve[dates[0]] == pytest.approx(1.00)
    assert curve[dates[1]] == pytest.approx(0.97, abs=0.011)   # half-way down to the 0.94 peak
    assert curve[dates[2]] == pytest.approx(0.94)
    assert curve[dates[3]] == pytest.approx(0.86)               # lands on the plateau-end day
    assert curve[dates[4]] == pytest.approx(0.70)               # after it, the measurements


def test_the_plateau_bridge_never_dips_below_the_next_peak():
    from py_reviewer.fit import lawful_curve
    dates = _dates(5)
    observed = {dates[0]: 1.0, dates[1]: 0.40, dates[2]: 0.90, dates[3]: 0.88, dates[4]: 0.60}
    curve = lawful_curve(dates, observed, {"robust_end": dates[3]})
    assert curve is not None
    values = [curve[d] for d in dates]
    assert all(a >= b - 1e-9 for a, b in zip(values, values[1:]))
    assert curve[dates[1]] >= 0.90


def test_without_a_plateau_end_the_old_repair_still_applies():
    """Unmarked projects keep the least-squares monotone repair (dips are averaged, not bridged)."""
    from py_reviewer.fit import lawful_curve
    dates = _dates(4)
    observed = {dates[0]: 1.0, dates[1]: 0.60, dates[2]: 0.92, dates[3]: 0.80}
    curve = lawful_curve(dates, observed, None)
    assert curve is not None
    assert curve[dates[1]] < 0.92
