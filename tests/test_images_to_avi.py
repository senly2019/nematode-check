# -*- coding: utf-8 -*-
"""Static images -> one AVI per dish-day, named so the reviewer's scan can ingest it."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.images_to_avi import collect, convert      # noqa: E402


def _make_frames(folder, bn, pn, date, time, count, offset=0, size=(64, 48)):
    from py_ablation.vision import imwrite

    os.makedirs(folder, exist_ok=True)
    for i in range(count):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        img[10:20, 5 + i:15 + i] = 255
        name = f"{bn}_{pn}_{i + offset:04d}_{date}_{time}.jpg"
        assert imwrite(os.path.join(folder, name), img)


def test_groups_by_dish_and_date_and_writes_avi(tmp_path):
    root = tmp_path / "客户数据"
    _make_frames(str(root / "2026-01-16"), "260116", "B1", "20260116", "165138", 5)
    _make_frames(str(root / "2026-01-16"), "260116", "C3", "20260116", "165200", 4)
    _make_frames(str(root / "2026-01-17"), "260116", "B1", "20260117", "101500", 6)
    # the camera's repair copy must not become an extra frame
    import shutil
    shutil.copy2(str(root / "2026-01-16" / "260116_B1_0000_20260116_165138.jpg"),
                 str(root / "2026-01-16" / "260116_B1_0000_20260116_165138-repaired.jpg"))

    groups, skipped = collect(str(root))
    assert len(groups) == 3
    assert len(groups[("260116", "B1", "2026-01-16")]) == 5
    assert not skipped

    out = tmp_path / "avi"
    summary = convert(str(root), str(out), fps=2.0, log=lambda *_a: None)
    assert summary["videos"] == 3
    assert summary["frames"] == 15
    names = sorted(p for p in os.listdir(out) if p.endswith(".avi"))
    assert names == ["260116_B1_0000_20260116_165138.avi",
                     "260116_B1_0000_20260117_101500.avi",
                     "260116_C3_0000_20260116_165200.avi"]

    import cv2
    cap = cv2.VideoCapture(os.path.join(str(out), "260116_B1_0000_20260116_165138.avi"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
    assert int(cap.get(cv2.CAP_PROP_FPS)) == 2
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape[:2] == (48, 64)

    index = os.path.join(str(out), "avi_list.csv")
    assert os.path.exists(index)
    lines = open(index, encoding="utf-8-sig").read().strip().splitlines()
    assert lines[0].startswith("File,BN,PN,Date,Frames,FPS,MB")
    assert len(lines) == 4


def test_avi_name_is_accepted_by_the_scanner(tmp_path):
    """The produced file name has to parse the same way a camera video does."""
    from py_ablation.ingest import parse_video_name

    meta = parse_video_name(r"D:\x\260116_B1_0000_20260116_165138.avi")
    assert (meta["bn"], meta["pn"], meta["date"], meta["time"]) == \
        ("260116", "B1", "2026-01-16", "165138")


def test_unnumbered_images_are_reported_not_crashed(tmp_path):
    root = tmp_path / "figs"
    os.makedirs(root)
    from py_ablation.vision import imwrite
    imwrite(str(root / "note.jpg"), np.zeros((32, 32, 3), np.uint8))
    groups, skipped = collect(str(root))
    assert not groups
    assert skipped == ["note.jpg"]
    with pytest.raises(SystemExit):
        convert(str(root), str(tmp_path / "out"), log=lambda *_a: None)
