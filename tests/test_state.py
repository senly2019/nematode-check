# -*- coding: utf-8 -*-
"""State objects, project persistence and the four export formats."""
from __future__ import annotations

import csv
import json
import os
import sqlite3

import pytest

from py_reviewer.state import (AnalysisScope, Box, Project, TaskState, DEFAULT_PARAMS,
                               EDIT_FIELDS, EditLog, STATUS_LABELS,
                               credit_review_seconds, export_labels,
                               export_per_worm_csv, export_sqlite, export_summary_csv,
                               survival_series)


def _project() -> Project:
    t = TaskState(bn="BN1", pn="A1", date="2026-07-09",
                  frames=["/x/BN1_A1_0001_20260709_090000.jpg"],
                  boxes=[Box(x=10, y=20, w=30, h=40, score=0.9, source="auto",
                             alive=True, stage="template", min_score=0.8),
                         Box(x=100, y=200, w=30, h=40, score=0.6, source="manual",
                             alive=False, stage="dead_default", manual=True)],
                  status="corrected")
    p = Project(root="/x", output_dir="/tmp", tasks=[t])
    return p


def test_defaults_are_documented_values():
    assert DEFAULT_PARAMS["conf"] == 0.5
    assert DEFAULT_PARAMS["iou"] == 0.20
    assert DEFAULT_PARAMS["max_frames"] == 50
    assert DEFAULT_PARAMS["heat_threshold"] == 12
    assert set(STATUS_LABELS) == {"pending", "reviewing", "analyzed", "corrected", "blank"}


def test_counts_and_flags():
    t = _project().tasks[0]
    assert (t.alive_count, t.dead_count, t.manual_count) == (1, 1, 1)
    assert t.is_analyzed
    t.boxes.append(Box(x=0, y=0, w=1, h=1))
    assert t.unresolved_count == 1


def test_box_roundtrip():
    b = Box(x=12.5, y=20.0, w=30.0, h=40.0, score=0.875, source="review",
            alive=False, stage="template", min_score=0.7, manual=True)
    again = Box.from_dict(b.to_dict())
    assert again.alive is False and again.manual is True
    assert again.box_string() == "12 20 30 40"


def test_project_save_load(tmp_path):
    p = _project()
    path = p.save(str(tmp_path / "review_project.json"))
    loaded = Project.load(path)
    assert loaded.tasks[0].key == "BN1|2026-07-09|A1"
    assert loaded.tasks[0].boxes[0].alive is True
    assert loaded.params["heat_threshold"] == 12
    assert loaded.get("BN1|2026-07-09|A1") is not None


def test_summary_and_per_worm_csv(tmp_path):
    p = _project()
    summary = export_summary_csv(p, str(tmp_path / "summary.csv"))
    with open(summary, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["BN"] == "BN1" and rows[0]["Alive"] == "1" and rows[0]["Dead"] == "1"
    per = export_per_worm_csv(p, str(tmp_path / "per_worm.csv"))
    with open(per, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["BaseFrame"].endswith(".jpg")
    assert rows[1]["Manual"] == "1"


def test_sqlite_schema_and_values(tmp_path):
    p = _project()
    db = export_sqlite(p, str(tmp_path / "out.db"))
    conn = sqlite3.connect(db)
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(ElegansMainTable)")]
        assert cols == ["BN", "PN", "Date", "Count", "PickUp", "Dead", "Alive0", "Alive",
                        "PicPath", "VideoPath", "DeadBoxes", "AliveBoxes", "PromotedBoxes",
                        "LastUpdated"]
        row = conn.execute("SELECT BN,PN,Date,Count,Dead,Alive0,Alive FROM ElegansMainTable").fetchone()
        assert row[:2] == ("BN1", "A1")
        assert row[2] == "2026-07-09 00:00:00"
        assert row[3] == 2 and row[4] == 1 and row[5] == 1 and row[6] == 1
    finally:
        conn.close()


def test_label_export(tmp_path):
    p = _project()
    written = export_labels(p, str(tmp_path / "labels"))
    assert written == 1
    txt = os.path.join(str(tmp_path / "labels"), "BN1", "2026-07-09",
                       "BN1_A1_0001_20260709_090000.txt")
    assert os.path.exists(txt)
    with open(txt, encoding="utf-8") as fh:
        assert len(fh.read().strip().splitlines()) == 2


def test_ordered_is_stable():
    p = _project()
    p.tasks.append(TaskState(bn="BN1", pn="A2", date="2026-07-09"))
    p.tasks.append(TaskState(bn="BN2", pn="A1", date="2026-07-08"))
    keys = [t.key for t in p.ordered()]
    assert keys == ["BN1|2026-07-09|A1", "BN1|2026-07-09|A2", "BN2|2026-07-08|A1"]


def test_edit_log_writes_header_and_rows(tmp_path):
    log_path = tmp_path / "nested" / "review_edits.csv"
    log = EditLog(str(log_path))
    t = _project().tasks[0]
    log.append(t, "delete", seconds=12.5, box=t.boxes[0], box_id="1",
               alive_before=1, count_before=35, count_after=34)
    log.append(t, "flip", seconds=3.0, box=t.boxes[1], box_id="2",
               alive_before=0, alive_after=1)
    with open(log_path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == EDIT_FIELDS
    assert rows[0]["Action"] == "delete" and rows[0]["Seconds"] == "12.5"
    assert rows[0]["BoxId"] == "1" and rows[0]["CountBefore"] == "35"
    assert rows[1]["AliveBefore"] == "0" and rows[1]["AliveAfter"] == "1"
    # a second logger appends instead of resetting the file
    EditLog(str(log_path)).append(t, "add", box=t.boxes[0])
    assert len(open(log_path, encoding="utf-8-sig").read().strip().splitlines()) == 4


def test_review_seconds_caps_idle_gaps():
    t = TaskState(bn="B", pn="P", date="d")
    assert credit_review_seconds(t, 4.0) == 4.0
    assert credit_review_seconds(t, 900.0) == EditLog.MAX_GAP_SECONDS
    assert t.review_seconds == 4.0 + EditLog.MAX_GAP_SECONDS
    assert credit_review_seconds(t, -5.0) == 0.0
    again = TaskState.from_dict(t.to_dict())
    assert abs(again.review_seconds - t.review_seconds) < 0.15   # rounded to 0.1 s


def test_promoted_boxes_filled_from_manual_source(tmp_path):
    p = _project()
    db = export_sqlite(p, str(tmp_path / "promoted.db"))
    conn = sqlite3.connect(db)
    try:
        promoted, count = conn.execute(
            "SELECT PromotedBoxes, Count FROM ElegansMainTable").fetchone()
        assert promoted == "100 200 30 40"
        assert count == 2
    finally:
        conn.close()


def test_summary_reports_review_seconds(tmp_path):
    p = _project()
    p.tasks[0].review_seconds = 61.25
    summary = export_summary_csv(p, str(tmp_path / "summary2.csv"))
    with open(summary, encoding="utf-8-sig", newline="") as fh:
        row = next(csv.DictReader(fh))
    assert row["ReviewSeconds"] == "61.2"
    assert row["ManualChanged"] == "1"


def _scope_project() -> Project:
    p = _project()                                   # BN1 / A1 / 2026-07-09 / curated
    p.tasks.append(TaskState(bn="BN1", pn="A2", date="2026-07-10", frames=["/x/a.jpg"],
                             boxes=[Box(x=0, y=0, w=5, h=5, alive=True)], status="analyzed"))
    p.tasks.append(TaskState(bn="BN1", pn="A1", date="2026-07-11", frames=["/x/b.jpg"],
                             boxes=[Box(x=0, y=0, w=5, h=5, alive=False)],
                             status="analyzed"))
    return p


def test_analysis_scope_matches_dates_and_dish():
    p = _scope_project()
    assert AnalysisScope().is_all
    assert len(AnalysisScope().apply(p.tasks)) == 3
    dates = [t.date for t in p.ordered(AnalysisScope(date_from="2026-07-10"))]
    assert dates == ["2026-07-10", "2026-07-11"]
    both = [t.date for t in p.ordered(AnalysisScope(date_from="2026-07-09",
                                                    date_to="2026-07-10"))]
    assert both == ["2026-07-09", "2026-07-10"]
    dish = [t.pn for t in p.ordered(AnalysisScope(dish="A2"))]
    assert dish == ["A2"]
    # several dishes at once; an empty list still means every dish
    multi = [t.pn for t in p.ordered(AnalysisScope(dishes=["A1", "A2"]))]
    assert multi == ["A1", "A2", "A1"]
    assert [t.pn for t in p.ordered(AnalysisScope(dishes=["B1"]))] == []
    assert [t.pn for t in p.ordered(AnalysisScope(dishes=[]))] == ["A1", "A2", "A1"]
    # a legacy single-dish scope and the list form select the same rows
    legacy = AnalysisScope.from_dict({"dish": "A1"})
    assert legacy.dish_list() == ["A1"]
    assert [t.pn for t in p.ordered(legacy)] == ["A1", "A1"]
    mix = [t.key for t in p.ordered(AnalysisScope(date_from="2026-07-10", dish="A1"))]
    assert mix == ["BN1|2026-07-11|A1"]
    assert p.ordered(AnalysisScope(date_from="2030-01-01")) == []
    assert p.dates() == ["2026-07-09", "2026-07-10", "2026-07-11"]
    assert p.dishes() == ["A1", "A2"]


def test_scoped_exports_only_cover_selected_tasks(tmp_path):
    p = _scope_project()
    scope = AnalysisScope(date_from="2026-07-10")
    tasks = scope.apply(p.tasks)
    summary = export_summary_csv(p, str(tmp_path / "scoped.csv"), tasks=tasks)
    with open(summary, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {(r["Date"], r["PN"]) for r in rows} == {("2026-07-10", "A2"), ("2026-07-11", "A1")}
    per = export_per_worm_csv(p, str(tmp_path / "scoped_per.csv"), tasks=tasks)
    with open(per, encoding="utf-8-sig", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 2
    db = export_sqlite(p, str(tmp_path / "scoped.db"), tasks=tasks)
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM ElegansMainTable").fetchone()[0] == 2
    finally:
        conn.close()
    assert export_labels(p, str(tmp_path / "labels"), tasks=tasks) == 2
    # an explicit empty selection writes nothing instead of everything
    assert export_summary_csv(p, str(tmp_path / "empty.csv"), tasks=[]) == str(tmp_path / "empty.csv")


def test_scope_persists_with_project(tmp_path):
    p = _project()
    p.scope = {"date_from": "2026-07-09", "date_to": "2026-07-11", "dish": "A1"}
    path = p.save(str(tmp_path / "scoped_project.json"))
    loaded = Project.load(path)
    assert loaded.scope == p.scope
    assert AnalysisScope.from_dict(loaded.scope).dish == "A1"
    # the multi-dish form round-trips through the project file
    p.scope = {"date_from": "", "date_to": "", "dishes": ["A1", "A2"]}
    loaded = Project.load(p.save(str(tmp_path / "multi_project.json")))
    assert AnalysisScope.from_dict(loaded.scope).dish_list() == ["A1", "A2"]
    # projects written before the scope existed still load, with an empty scope
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    payload.pop("scope")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    assert Project.load(path).scope == {}


def _series_project(counts=(25, 24, 26, 23), dead=(0, 0, 0, 0), dish="B1") -> Project:
    """One dish, four days, live/dead counts given."""
    tasks = []
    for day, n, d in zip(("2026-02-02", "2026-02-05", "2026-02-08", "2026-02-11"), counts, dead):
        boxes = [Box(x=i, y=i, w=9, h=9, alive=True) for i in range(n)]
        boxes += [Box(x=i, y=i, w=9, h=9, alive=False) for i in range(d)]
        tasks.append(TaskState(bn="260116", pn=dish, date=day, frames=["x.jpg"],
                               boxes=boxes, status="analyzed"))
    return Project(root="", output_dir="", tasks=tasks)


def test_initial_count_defaults_to_the_largest_daily_total():
    p = _series_project(dead=(4, 4, 5, 6))
    ordered = p.ordered()
    # daily totals are 29, 28, 31, 29: the largest one is the plate's best estimate,
    # so a live count can never read above 100 %
    assert [p.initial_for(t) for t in ordered] == [31, 31, 31, 31]
    assert p.default_initial(ordered[3]) == 31
    assert p.initial_map() == {"260116|B1": 31}
    assert p.initial_coverage() == (0, 1)        # nothing edited by hand yet


def test_initial_count_is_per_dish_and_persists(tmp_path):
    p = _series_project()
    p.set_initial(p.tasks[0], 30)
    assert p.initial_for(p.tasks[3]) == 30        # all four dates share one plate
    assert p.initial_for(p.tasks[0]) == 30
    assert p.initial_coverage() == (1, 1)
    path = os.path.join(str(tmp_path), "init.json")
    p.save(path)
    loaded = Project.load(path)
    assert loaded.initial_for(loaded.tasks[2]) == 30
    loaded.set_initial(loaded.tasks[0], 0)        # clearing falls back to the daily maximum
    assert loaded.initial_for(loaded.tasks[0]) == 26


def test_curve_is_scaled_by_the_initial_count():
    p = _series_project((20, 19, 18, 17), dead=(4, 4, 5, 6))
    ordered = p.ordered()
    # the first day's live count (20) is the default N0, so the calibration is a no-op
    points = survival_series(p.tasks, initial=p.initial_map())
    assert [points[t.key].alive for t in ordered] == [20, 19, 18, 17]
    assert all(points[t.key].delta == 0 for t in ordered)
    # editing the count to 48 scales the series by 2.0 (48 / the largest daily total 24)
    p.set_initial(p.tasks[0], 48)
    points = survival_series(p.tasks, initial=p.initial_map())
    assert [points[t.key].alive for t in ordered] == [40, 38, 36, 34]
    assert all(points[t.key].reason == "scale" for t in ordered)


def test_measured_days_are_kept_and_only_a_rise_is_held():
    p = _series_project((25, 20, 24, 18))
    ordered = p.ordered()
    points = survival_series(p.tasks, initial=p.initial_map())
    # 25 and 20 decline normally and keep their measured values; only the rise to
    # 24 is held at 20, so nothing is averaged down and nothing is lifted
    assert [points[t.key].alive for t in ordered] == [25, 20, 20, 18]
    assert [points[t.key].alive_raw for t in ordered] == [25, 20, 24, 18]
    assert [points[t.key].reason for t in ordered] == ["", "", "clip", ""]


def test_corrected_alive_never_exceeds_the_initial_count():
    p = _series_project((40, 40, 40))
    p.set_initial(p.tasks[0], 20)                 # the operator says only 20 animals were seeded
    points = survival_series(p.tasks, initial=p.initial_map())
    ordered = p.ordered()
    assert [points[t.key].alive for t in ordered] == [20, 20, 20]
    assert [points[t.key].reason for t in ordered] == ["scale", "scale", "scale"]
    # a plate whose detection found more than N0 scales down to N0 and never rises
    q = _series_project((20, 31, 26))
    q.set_initial(q.tasks[0], 20)
    points = survival_series(q.tasks, initial=q.initial_map())
    ordered = q.ordered()
    # 20/31 shrinks every day, then the law holds the later peaks at the first value
    assert [points[t.key].alive for t in ordered] == [13, 13, 13]
    assert points[ordered[1].key].reason == "scale+clip"
    assert max(points[t.key].alive for t in ordered) <= 20


def test_survival_correction_runs_per_dish():
    p = _series_project((25, 20, 24, 18))
    other = _series_project((18, 19), dish="C2")
    p.tasks.extend(other.tasks)
    points = survival_series(p.tasks, initial=p.initial_map())
    b1 = [points[t.key].alive for t in p.ordered() if t.pn == "B1"]
    c2 = [points[t.key].alive for t in p.ordered() if t.pn == "C2"]
    assert b1 == [25, 20, 20, 18]
    assert c2 == [18, 18]                       # its 19 is held at the first day


def test_robust_phase_fills_a_dip_only_when_a_later_day_reads_higher():
    p = _series_project((20, 15, 9, 7))
    ordered = p.ordered()
    points = survival_series(p.tasks, initial=p.initial_map(),
                             phases={"robust_end": "2026-02-05"})
    # the robust window itself only falls (20 -> 15), so there is nothing to fill and
    # every day keeps its measured value
    assert [points[t.key].alive for t in ordered] == [20, 15, 9, 7]
    assert [points[t.key].reason for t in ordered] == ["", "", "", ""]

    # without a robust-phase end every day keeps its measured value; a rise is held
    q = _series_project((20, 9, 15, 7))
    ordered_q = q.ordered()
    points = survival_series(q.tasks, initial=q.initial_map(),
                             phases={"middle": "2026-02-05"})
    assert [points[t.key].alive for t in ordered_q] == [20, 9, 9, 7]
    assert points[ordered_q[2].key].reason == "clip"


def test_a_trough_in_the_middle_phase_is_filled_with_a_two_point_line():
    tasks = []
    for day, n in zip(("2026-02-02", "2026-02-05", "2026-02-08", "2026-02-09",
                       "2026-02-10", "2026-02-11"), (30, 30, 22, 18, 26, 10)):
        boxes = [Box(x=i, y=i, w=9, h=9, alive=True) for i in range(n)]
        tasks.append(TaskState(bn="260116", pn="B1", date=day, frames=["x.jpg"],
                               boxes=boxes, status="analyzed"))
    p = Project(root="", output_dir="", tasks=tasks)
    ordered = p.ordered()
    phases = {"robust_end": "2026-02-05", "middle": "2026-02-08",
              "late_start": "2026-02-11"}
    points = survival_series(p.tasks, initial=p.initial_map(), phases=phases)
    # days 3-4 dip from 22 to 18 and day 5 reads 26 again; the trough is filled by
    # the straight line from 22 (day 3) and the rise is held at 22 so it cannot rise
    assert [points[t.key].alive for t in ordered] == [30, 30, 22, 22, 22, 10]
    assert [points[t.key].reason for t in ordered] == ["", "", "", "valley", "valley", ""]


def test_before_the_robust_end_a_later_larger_value_fills_the_earlier_day():
    tasks = []
    for day, n in zip(("2026-02-02", "2026-02-05", "2026-02-08", "2026-02-09"),
                      (25, 18, 22, 10)):
        boxes = [Box(x=i, y=i, w=9, h=9, alive=True) for i in range(n)]
        tasks.append(TaskState(bn="260116", pn="B1", date=day, frames=["x.jpg"],
                               boxes=boxes, status="analyzed"))
    p = Project(root="", output_dir="", tasks=tasks)
    ordered = p.ordered()
    points = survival_series(p.tasks, initial=p.initial_map(),
                             phases={"robust_end": "2026-02-08"})
    # day 2 reads 18 while the day after it reads 22, so day 2 is filled with 22; the
    # first day (25) is already the largest value of the window
    assert [points[t.key].alive for t in ordered][:3] == [25, 22, 22]
    assert [points[t.key].reason for t in ordered][:3] == ["", "robust", ""]


def test_the_robust_phase_is_the_least_monotone_majorant_capped_at_the_seeded_count():
    from py_reviewer.state import _least_monotone_majorant
    values = [24, 30, 20, 32, 30, 19]
    major = _least_monotone_majorant(values, cap=24)
    assert major == [24, 24, 24, 24, 24, 19]
    assert all(m >= min(v, 24) for m, v in zip(major, values))   # one-sided error
    assert all(m <= 24 for m in major)                          # a plate cannot gain animals
    assert all(a >= b for a, b in zip(major, major[1:]))        # survival is non-increasing


def test_the_late_phase_is_the_least_monotone_minorant():
    from py_reviewer.state import _least_monotone_minorant
    measured = [7, 1, 1, 0, 1, 0, 1, 0]
    minor = _least_monotone_minorant(measured, start_value=7)
    # the three single-frame "1" readings after a 0 are clipped, nothing else changes
    assert minor == [7, 1, 1, 0, 0, 0, 0, 0]
    assert all(m <= v for m, v in zip(minor, measured))
    assert all(a >= b for a, b in zip(minor, minor[1:]))


def test_the_middle_phase_bridge_keeps_the_anchors_and_never_rises():
    from py_reviewer.state import _bridge_rising_troughs
    measured = [20, 18, 12, 8, 11, 6]
    bridged = _bridge_rising_troughs(measured, 0, len(measured) - 1, start_value=20)
    # the trough is the whole descent from the local peak 20 to the day of the rise
    # (11), so it is replaced by the monotone straight line 20 -> 11 through 4 days
    assert bridged[:5] == pytest.approx([20, 17.75, 15.5, 13.25, 11.0])
    assert bridged[5] == 6
    assert all(a >= b for a, b in zip(bridged, bridged[1:]))


def test_reference_dates_persist_with_the_project(tmp_path):
    p = _series_project()
    p.phases = {"robust_end": "2026-02-05", "middle": "", "late_start": "2026-02-11"}
    path = os.path.join(str(tmp_path), "phases.json")
    p.save(path)
    loaded = Project.load(path)
    assert loaded.phases["robust_end"] == "2026-02-05"
    assert loaded.phases["middle"] == ""
    assert loaded.phases["late_start"] == "2026-02-11"


def test_survival_correction_skips_unanalysed_tasks():
    p = _series_project()
    p.tasks.append(TaskState(bn="260116", pn="B1", date="2026-02-14", frames=["x.jpg"],
                             status="pending"))
    points = survival_series(p.tasks, initial=p.initial_map())
    assert "260116|2026-02-14|B1" not in points
    assert points["260116|2026-02-11|B1"].alive == 23


def test_corrected_row_keeps_alive_below_total(tmp_path):
    p = _series_project((25, 24, 26, 23), dead=(2, 2, 3, 3))
    rows = list(csv.DictReader(open(export_summary_csv(p, str(tmp_path / "tot.csv")),
                                    encoding="utf-8-sig", newline="")))
    for row in rows:
        assert int(row["AliveCorrected"]) <= int(row["TotalCorrected"])
        assert int(row["TotalCorrected"]) == int(row["AliveCorrected"]) + int(row["Dead"])
        assert int(row["AliveCorrected"]) <= int(row["Initial"])


def test_summary_export_reports_the_correction_method(tmp_path):
    p = _series_project((25, 20, 24, 18))
    path = export_summary_csv(p, str(tmp_path / "method.csv"))
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["AliveCorrected"] for r in rows] == ["25", "20", "20", "18"]
    assert [r["Correction"] for r in rows] == ["0", "0", "-4", "0"]
    assert rows[2]["CorrectionMethod"] == "clip"


def test_summary_export_reports_initial_and_rate(tmp_path):
    p = _series_project((20, 19, 18, 17), dead=(4, 4, 5, 6))
    path = export_summary_csv(p, str(tmp_path / "rate.csv"))
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["Initial"] for r in rows] == ["24"] * 4        # largest daily total (20+4)
    assert [r["AliveRate"] for r in rows] == ["83.33", "79.17", "75.0", "70.83"]
    assert [r["AliveRateRaw"] for r in rows] == ["83.33", "79.17", "75.0", "70.83"]
    # a dish with no analysed day leaves the rate columns empty
    q = Project(root="", output_dir="", tasks=[
        TaskState(bn="260116", pn="D4", date="2026-02-02", frames=["x.jpg"], status="pending")])
    rows2 = list(csv.DictReader(open(export_summary_csv(q, str(tmp_path / "no.csv")),
                                     encoding="utf-8-sig", newline="")))
    assert rows2 == [] or all(r["Initial"] == "" for r in rows2)


def test_phase_keys_of_older_projects_are_ignored():
    scope = AnalysisScope.from_dict({"date_from": "2026-02-02", "dish": "B1",
                                     "robust_until": "2026-02-05",
                                     "late_from": "2026-02-11", "interpolate": True})
    assert scope.date_from == "2026-02-02" and scope.dish == "B1"
    assert scope.to_dict() == {"date_from": "2026-02-02", "date_to": "", "dish": "B1",
                               "dishes": []}



def test_per_worm_export_keeps_the_automatic_verdict(tmp_path):
    p = _project()
    box = p.tasks[0].boxes[0]
    box.auto_alive = True
    box.alive = False            # the operator flipped it to dead
    box.manual = True
    path = export_per_worm_csv(p, str(tmp_path / "per_worm.csv"))
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert "AutoAlive" in rows[0]
    assert (rows[0]["Alive"], rows[0]["AutoAlive"]) == ("0", "1")


def test_box_round_trip_keeps_auto_alive():
    b = Box(x=1, y=2, w=3, h=4, alive=False, auto_alive=True, manual=True)
    back = Box.from_dict(b.to_dict())
    assert back.auto_alive is True and back.alive is False
