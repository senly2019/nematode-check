# -*- coding: utf-8 -*-
"""Three-arm agreement: auto / interactive scored against the fully manual gold standard."""
from __future__ import annotations

import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.evaluate import load_arm, review_arms, score_arm

HEADER = ["BN", "PN", "Date", "Frame", "X", "Y", "W", "H", "Alive"]
FRAME = "260116_B1_0000_20260202_143317.jpg"


def _write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        for row in rows:
            writer.writerow(row)


def _animal(x, alive):
    return ["260116", "B1", "2026-02-02", FRAME, x, 100, 20, 10, alive]


def test_manual_arm_is_the_gold_standard(tmp_path):
    manual = tmp_path / "manual.csv"
    auto = tmp_path / "auto.csv"
    interactive = tmp_path / "interactive.csv"

    _write(manual, [_animal(100, 1), _animal(200, 0), _animal(300, 1)])
    # auto: miss the third animal and call the dead one alive
    _write(auto, [_animal(100, 1), _animal(200, 1)])
    # interactive: everything corrected, including the animal auto never found
    _write(interactive, [_animal(100, 1), _animal(200, 0), _animal(301, 1)])

    gold = load_arm(str(manual))
    assert len(gold) == 3

    auto_score = score_arm(load_arm(str(auto)), gold, radius=25)
    # verdicts are scored on matched animals only; the missed one is coverage,
    # reported as OnlyInManual so detection and verdict errors stay separable
    assert (auto_score["tp"], auto_score["fp"], auto_score["fn"], auto_score["tn"]) == (1, 1, 0, 0)
    assert auto_score["matched"] == 2
    assert auto_score["unmatched_manual"] == 1        # the animal auto never detected
    assert auto_score["unmatched_pred"] == 0
    assert math.isclose(auto_score["accuracy"], 0.5)
    assert math.isclose(auto_score["kappa"], 0.0, abs_tol=1e-9)

    inter_score = score_arm(load_arm(str(interactive)), gold, radius=25)
    assert (inter_score["tp"], inter_score["fp"], inter_score["fn"], inter_score["tn"]) == (2, 0, 0, 1)
    assert inter_score["matched"] == 3                # 1 px offset is inside the radius
    assert math.isclose(inter_score["kappa"], 1.0)
    assert inter_score["unmatched_manual"] == 0


def test_blank_verdicts_are_ignored_and_boxes_follow_the_centre(tmp_path):
    manual = tmp_path / "manual.csv"
    _write(manual, [_animal(100, 1), _animal(400, 0), _animal(600, 1)])
    rows = load_arm(str(manual))
    assert [r["Alive"] for r in rows] == [1, 0, 1]

    # a box that sits far away must not be matched to a manual animal
    auto = tmp_path / "auto.csv"
    _write(auto, [_animal(100, 1), _animal(400 + 60, 0)])
    score = score_arm(load_arm(str(auto)), rows, radius=25)
    assert score["matched"] == 1
    assert score["unmatched_pred"] == 1
    assert score["unmatched_manual"] == 2


PER_WORM_HEADER = ["BN", "PN", "Date", "BoxId", "X", "Y", "W", "H", "Score",
                   "Source", "Alive", "AutoAlive", "Stage", "MinScore", "Manual", "BaseFrame"]


def _per_worm(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(PER_WORM_HEADER)
        writer.writerows(rows)


def test_one_export_yields_both_arms(tmp_path):
    """AutoAlive keeps the rule's call, Alive the operator's, so one export scores twice."""
    path = tmp_path / "review_per_worm.csv"
    _per_worm(path, [
        ["260116", "B1", "2026-02-02", 1, 100, 100, 20, 10, 0.8, "auto", 1, 0, "template", 0.7, 1, FRAME],
        ["260116", "B1", "2026-02-02", 2, 200, 100, 20, 10, 0.8, "auto", 0, 0, "template", 0.7, 0, FRAME],
        ["260116", "B1", "2026-02-02", 3, 300, 100, 20, 10, 0.8, "manual", 1, "", "manual", "", 0, FRAME],
    ])
    auto_rows, inter_rows = review_arms(str(path))
    assert [r["Alive"] for r in auto_rows] == [0, 0]        # added animal has no rule verdict
    assert [r["Alive"] for r in inter_rows] == [1, 0, 1]
    assert inter_rows[0]["Frame"] == FRAME


def test_legacy_export_without_autoalive_excludes_flips(tmp_path):
    path = tmp_path / "review_per_worm.csv"
    header = [h for h in PER_WORM_HEADER if h != "AutoAlive"]
    rows = [["260116", "B1", "2026-02-02", 1, 100, 100, 20, 10, 0.8, "auto", 1, "template", 0.7, 1, FRAME],
            ["260116", "B1", "2026-02-02", 2, 200, 100, 20, 10, 0.8, "auto", 0, "template", 0.7, 0, FRAME]]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    auto_rows, inter_rows = review_arms(str(path))
    assert len(auto_rows) == 1                              # the flipped animal is left out
    assert len(inter_rows) == 2
