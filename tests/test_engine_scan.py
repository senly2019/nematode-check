# -*- coding: utf-8 -*-
"""Dataset discovery: naming rules, derived-file filtering, subsampling and layouts."""
from __future__ import annotations

from py_reviewer.engine import scan_folder, _parse_frame_name, _subsample


def test_parse_frame_name():
    parsed = _parse_frame_name("/data/20260709_A1_0007_20260709_171857.jpg")
    assert parsed is not None
    bn, pn, idx, date, tm = parsed
    assert (bn, pn, idx, date, tm) == ("20260709", "A1", 7, "20260709", "171857")


def test_parse_falls_back_for_non_conforming_names():
    bn, pn, idx, date, tm = _parse_frame_name("/data/20260709_A1_0007_171857.jpg")
    assert (pn, date) == ("A1", "")
    assert _parse_frame_name("/data/single.jpg") is None


def test_scan_skips_derived_and_non_images(flat_dataset):
    tasks = scan_folder(flat_dataset, max_frames=50)
    assert len(tasks) == 1
    task = tasks[0]
    assert task.bn == "batch"
    assert task.pn == "A1"
    assert task.date == "2026-07-09"
    assert all("-repaired" not in f for f in task.frames)
    assert all("-temp" not in f for f in task.frames)
    assert all("saveasforpaper" not in f for f in task.frames)
    assert len(task.frames) == 4


def test_subsample_keeps_ends_and_count():
    frames = [f"f{i:03d}.jpg" for i in range(40)]
    picked = _subsample(frames, 12)
    assert len(picked) == 12
    assert picked[0] == frames[0]
    assert picked[-1] == frames[-1]
    assert picked == sorted(picked)


def test_scan_requires_min_frames(tmp_path):
    import os
    date_dir = tmp_path / "d" / "2026-07-09"
    os.makedirs(date_dir)
    (date_dir / "20260709_A1_0001_20260709_090000.jpg").write_bytes(b"x")
    assert scan_folder(str(tmp_path / "d"), max_frames=50, min_frames=2) == []


def test_scan_date_root_layout():
    """A root that holds date folders directly is treated as a single batch."""
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        date_dir = os.path.join(tmp, "2026-07-09")
        os.makedirs(date_dir)
        for idx in (1, 5):
            with open(os.path.join(date_dir, f"20260709_A1_{idx:04d}_20260709_090000.jpg"), "wb") as fh:
                fh.write(b"x")
        tasks = scan_folder(tmp, max_frames=50)
        assert len(tasks) == 1
        assert tasks[0].date == "2026-07-09"
        assert tasks[0].pn == "A1"
