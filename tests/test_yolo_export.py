# -*- coding: utf-8 -*-
"""YOLO dataset export: two datasets, reference frames plus normalised labels."""
from __future__ import annotations

import os

import numpy as np

from py_reviewer.state import Box, Project, TaskState
from py_reviewer.yolo_export import (DETECT_DIR, IMAGE_DIR, LABEL_DIR,
                                     VIABILITY_DIR, export_yolo_dataset)


def _frame(_path):
    return np.zeros((480, 640, 3), dtype=np.uint8)


def _project() -> Project:
    t = TaskState(bn="BN1", pn="A1", date="2026-07-09",
                  frames=["/x/BN1_A1_0001.jpg", "/x/BN1_A1_0002.jpg"],
                  boxes=[Box(x=100, y=50, w=40, h=20, score=0.9, alive=True),
                         Box(x=300, y=200, w=60, h=40, score=0.8, alive=False),
                         Box(x=500, y=100, w=20, h=20, score=0.5)],
                  status="analyzed")
    t.base_index = 1
    return Project(root="/x", output_dir="/tmp", tasks=[t])


def test_two_datasets_are_written(tmp_path):
    out = tmp_path / "yolo"
    stats = export_yolo_dataset(_project(), str(out), _frame)

    assert stats["images"] == 1
    assert stats["elegans_boxes"] == 3               # detection keeps the unverdicted box
    assert stats["viability_boxes"] == 2             # classification skips it
    assert stats["unresolved"] == 1

    for name in (DETECT_DIR, VIABILITY_DIR):
        assert (out / name / IMAGE_DIR / "BN1_A1_2026-07-09.jpg").exists()
        assert (out / name / LABEL_DIR / "BN1_A1_2026-07-09.txt").exists()
        assert (out / name / "data.yaml").exists()


def test_detection_labels_are_single_class(tmp_path):
    greenfield = tmp_path / "yolo"
    export_yolo_dataset(_project(), str(greenfield), _frame)
    rows = (greenfield / DETECT_DIR / LABEL_DIR / "BN1_A1_2026-07-09.txt").read_text(
        encoding="utf-8").strip().splitlines()
    assert len(rows) == 3
    assert {r.split()[0] for r in rows} == {"0"}
    yaml_text = (greenfield / DETECT_DIR / "data.yaml").read_text(encoding="utf-8")
    assert "nc: 1" in yaml_text and "'elegans'" in yaml_text


def test_viability_labels_are_normalised(tmp_path):
    out = tmp_path / "yolo"
    export_yolo_dataset(_project(), str(out), _frame)
    rows = (out / VIABILITY_DIR / LABEL_DIR / "BN1_A1_2026-07-09.txt").read_text(
        encoding="utf-8").split()
    assert len(rows) == 10                            # two rows of five fields
    cx, cy, bw, bh = (float(v) for v in rows[1:5])
    assert abs(cx - 120 / 640) < 1e-5
    assert abs(cy - 60 / 480) < 1e-5
    assert abs(bw - 40 / 640) < 1e-5
    assert abs(bh - 20 / 480) < 1e-5
    assert rows[5] == "1"                             # dead -> class 1
    yaml_text = (out / VIABILITY_DIR / "data.yaml").read_text(encoding="utf-8")
    assert "nc: 2" in yaml_text and "'live', 'dead'" in yaml_text


def test_unanalysed_tasks_are_not_exported(tmp_path):
    p = _project()
    p.tasks[0].status = "reviewing"
    stats = export_yolo_dataset(p, str(tmp_path / "empty"), _frame)
    assert stats["images"] == 0
    for name in (DETECT_DIR, VIABILITY_DIR):
        assert os.path.isdir(tmp_path / "empty" / name / IMAGE_DIR)
        assert (tmp_path / "empty" / name / "data.yaml").exists()


def test_unreadable_frame_is_reported(tmp_path):
    stats = export_yolo_dataset(_project(), str(tmp_path / "bad"), lambda _p: None)
    assert stats["images"] == 0 and stats["missing"] == 1
