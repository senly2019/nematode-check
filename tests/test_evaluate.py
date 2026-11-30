# -*- coding: utf-8 -*-
"""Metric helpers used by tools/evaluate.py."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import evaluate as ev   # noqa: E402


def test_iou_cases():
    assert ev.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert ev.iou((0, 0, 10, 10), (10, 0, 10, 10)) == 0.0
    assert abs(ev.iou((0, 0, 10, 10), (5, 0, 10, 10)) - 50 / 150) < 1e-9


def test_greedy_match_one_to_one():
    preds = [(0, 0, 10, 10), (0, 0, 10, 10), (100, 100, 10, 10)]
    gts = [(0, 0, 10, 10), (100, 100, 10, 10)]
    tp, fp, fn, pairs = ev.greedy_match(preds, gts, 0.5)
    assert (tp, fp, fn) == (2, 1, 0)
    assert len(pairs) == 2


def test_greedy_match_misses():
    preds = [(0, 0, 10, 10)]
    gts = [(50, 50, 10, 10), (0, 0, 10, 10)]
    assert ev.greedy_match(preds, gts, 0.5)[:3] == (1, 0, 1)


def test_prf():
    assert ev.prf(10, 0, 0) == (1.0, 1.0, 1.0)
    p, r, f = ev.prf(8, 2, 2)
    assert abs(p - 0.8) < 1e-9 and abs(r - 0.8) < 1e-9 and abs(f - 0.8) < 1e-9
    assert ev.prf(0, 0, 0) == (0.0, 0.0, 0.0)


def test_kappa_ranges():
    assert abs(ev.cohen_kappa(10, 0, 0, 10) - 1.0) < 1e-9
    assert abs(ev.cohen_kappa(0, 10, 10, 0) + 1.0) < 1e-9
    assert abs(ev.cohen_kappa(5, 5, 5, 5)) < 1e-9


def test_wilson_ci():
    lo, hi = ev.wilson_ci(9, 10)
    assert 0 < lo < 0.9 < hi <= 1.0
    assert ev.wilson_ci(0, 0) == (0.0, 0.0)


def test_read_boxes(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("10 20 30 40 0.9\n\nbad line\n5 6 7 8\n", encoding="utf-8")
    boxes = ev.read_boxes(str(path))
    assert boxes == [(10.0, 20.0, 30.0, 40.0), (5.0, 6.0, 7.0, 8.0)]


def test_read_gt_viability(tmp_path):
    path = tmp_path / "gt.csv"
    path.write_text("image,cx,cy,alive\nframe1.jpg,100,200,true\nframe2.jpg,50,60,0\n",
                    encoding="utf-8")
    table = ev.read_gt_viability(str(path))
    assert table["frame1.jpg"] == [(100.0, 200.0, 1)]
    assert table["frame2.jpg"] == [(50.0, 60.0, 0)]


def test_subset_keeps_base_and_count():
    frames = [f"f{i}.jpg" for i in range(20)]
    chosen, base = ev._subset(frames, "f7.jpg", 4)
    assert len(chosen) == 4
    assert chosen[base] == "f7.jpg"
    assert chosen == sorted(chosen, key=frames.index)


def test_subset_truncates_when_small():
    frames = ["a.jpg", "b.jpg"]
    chosen, base = ev._subset(frames, "a.jpg", 50)
    assert chosen == frames and base == 0


def test_edits_summary(tmp_path):
    log = tmp_path / "review_edits.csv"
    log.write_text(
        "BN,PN,Date,Time,Action,BoxId,X,Y,W,H,AliveBefore,AliveAfter,"
        "CountBefore,CountAfter,Seconds\n"
        "BN1,A1,2026-07-09,2026-07-09T10:00:00,delete,3,10,20,30,40,1,,35,34,2.0\n"
        "BN1,A1,2026-07-09,2026-07-09T10:00:09,add,,10,20,30,40,,,34,35,9.0\n"
        "BN1,A1,2026-07-09,2026-07-09T10:01:00,flip,2,10,20,30,40,1,0,35,35,51.0\n"
        "BN1,A2,2026-07-09,2026-07-09T11:00:00,classify,,,,,,,,,28,28,0.0\n",
        encoding="utf-8")
    out = tmp_path / "edits.csv"
    assert ev.main(["edits", "--log", str(log), "--out", str(out)]) == 0
    import csv as _csv
    with open(out, encoding="utf-8-sig", newline="") as fh:
        rows = {r["PN"]: r for r in _csv.DictReader(fh)}
    assert rows["A1"]["DeletedFalse"] == "1"
    assert rows["A1"]["AddedMissed"] == "1"
    assert rows["A1"]["VerdictFlips"] == "1"
    assert rows["A1"]["ReviewSeconds"] == "62.0"
    assert rows["A1"]["Animals"] == "35"
    assert rows["A2"]["Animals"] == "28"
