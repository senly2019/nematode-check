# -*- coding: utf-8 -*-
"""A folder that holds only .avi recordings must become a normal dish-day task list."""
from __future__ import annotations

import os

import cv2
import numpy as np
import pytest


def _write_avi(path: str, seconds: int = 4, native_fps: int = 10, size=(160, 120)) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), native_fps, size)
    for i in range(seconds * native_fps):
        frame = np.full((size[1], size[0], 3), 40, np.uint8)
        cv2.circle(frame, (20 + i * 3 % 100, 60), 8, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_two_frames_per_second_into_date_folder(tmp_path, monkeypatch):
    from py_ablation.ingest import ingest_videos

    root = tmp_path / "batch2601"
    video = root / "2026-11-04" / "2601_B1_0000_20261104_101530.avi"
    _write_avi(str(video))

    written, touched = ingest_videos(str(root), fps=2.0)
    assert written == 8, written                     # 4 s recorded at 2 fps
    assert len(touched) == 1

    out = root / "2026-11-04"                        # already a date folder: frames land here
    frames = sorted(p.name for p in out.glob("*.jpg"))
    assert len(frames) == 8
    assert all(n.startswith("2601_B1_") for n in frames), frames[:2]
    assert frames[0].split("_")[3] == "20261104"


def test_scan_then_finds_the_task(tmp_path):
    from py_ablation.ingest import ingest_videos
    from py_reviewer.engine import scan_folder

    root = tmp_path / "2026-11-04"
    _write_avi(str(root / "2601_B2_0000_20261104_090000.avi"))

    ingest_videos(str(tmp_path), fps=2.0)
    tasks = scan_folder(str(tmp_path), max_frames=50, min_frames=2)
    assert len(tasks) == 1
    t = tasks[0]
    assert t.date == "2026-11-04"
    assert t.pn == "B2"
    assert len(t.frames) == 8


def test_rescan_does_not_duplicate_frames(tmp_path):
    from py_ablation.ingest import ingest_videos

    root = tmp_path / "batch"
    _write_avi(str(root / "2026-11-04" / "2601_C1_0000_20261104_101530.avi"))
    first, _ = ingest_videos(str(root), fps=2.0)
    second, touched = ingest_videos(str(root), fps=2.0)
    assert first == 8
    assert second == 0
    assert touched == []


def test_video_folder_with_images_is_left_alone(tmp_path):
    from py_ablation.ingest import ingest_videos

    folder = tmp_path / "2026-11-04"
    _write_avi(str(folder / "2601_D1_0000_20261104_101530.avi"))
    (folder / "2601_D1_0001_20261104_101531.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    written, touched = ingest_videos(str(tmp_path), fps=2.0)
    assert written == 0
    assert touched == []


def test_hand_named_videos_are_pooled_into_one_plate(tmp_path):
    """No dish and no date in the name: every frame goes into one folder, one plate."""
    from py_ablation.ingest import ingest_videos
    from py_reviewer.engine import scan_folder

    batch = tmp_path / "batch2"
    _write_avi(str(batch / "plate A run1.avi"))
    _write_avi(str(batch / "plate A run2.avi"))

    written, touched = ingest_videos(str(tmp_path), fps=2.0)
    assert written == 16
    out = batch / "undated"
    frames = sorted(p.name for p in out.glob("*.jpg"))
    assert len(frames) == 16
    assert all(n.startswith("batch2_P1_") for n in frames), frames[:2]
    indices = [int(n.split("_")[2]) for n in frames]
    assert indices == list(range(16))            # numbering continues across recordings

    tasks = scan_folder(str(tmp_path), max_frames=50, min_frames=2)
    assert [(t.bn, t.pn, t.date) for t in tasks] == [("batch2", "P1", "undated")]
    assert len(tasks[0].frames) == 16


def test_undated_videos_in_a_date_folder_keep_that_day(tmp_path):
    """A dated folder decides the day; the hand-named files still form one plate there."""
    from py_ablation.ingest import ingest_videos
    from py_reviewer.engine import scan_folder

    folder = tmp_path / "2601" / "2026-11-04"
    _write_avi(str(folder / "plate B run1.avi"))
    _write_avi(str(folder / "plate B run2.avi"))
    _write_avi(str(folder / "2601_B1_0000_20261104_101530.avi"))

    ingest_videos(str(tmp_path), fps=2.0)
    tasks = scan_folder(str(tmp_path), max_frames=50, min_frames=2)
    found = {(t.pn, t.date): len(t.frames) for t in tasks}
    assert found[("B1", "2026-11-04")] == 8       # own name: own dish
    assert found[("P1", "2026-11-04")] == 16   # two undisclosed files: one plate


def test_rescan_does_not_duplicate_undated_frames(tmp_path):
    from py_ablation.ingest import ingest_videos

    batch = tmp_path / "batch3"
    _write_avi(str(batch / "recording one.avi"))
    first, _ = ingest_videos(str(tmp_path), fps=2.0)
    second, touched = ingest_videos(str(tmp_path), fps=2.0)
    assert second == 0
    assert touched == []


def test_recordings_are_decoded_two_at_a_time(tmp_path):
    """Four recordings in four folders, two decoders: same frames, just sooner."""
    import time

    from py_ablation.ingest import ingest_videos

    root = tmp_path / "batch4"
    for i in range(4):
        _write_avi(str(root / f"2026-11-0{i + 1}" / f"2601_E{i}_0000_2026110{i + 1}_100000.avi"))

    seen = []
    written, touched = ingest_videos(str(root), fps=2.0, workers=2,
                                     progress=lambda d, t, s: seen.append((d, t, s)))
    assert written == 32, written                    # 4 recordings x 8 frames
    assert len(touched) == 4
    for i in range(4):
        assert len(list((root / f"2026-11-0{i + 1}").glob("*.jpg"))) == 8
    assert seen[-1][0] == 4 and seen[-1][1] == 4     # progress counts recordings
    assert any("frames" in s for _d, _t, s in seen)


def test_parallel_keeps_the_frame_numbering_of_one_plate(tmp_path):
    """Two hand-named recordings in one folder must never collide on frame indices."""
    from py_ablation.ingest import ingest_videos
    from py_reviewer.engine import scan_folder

    batch = tmp_path / "batch5"
    _write_avi(str(batch / "plate C run1.avi"))
    _write_avi(str(batch / "plate C run2.avi"))
    _write_avi(str(batch / "plate C run3.avi"))

    written, _touched = ingest_videos(str(tmp_path), fps=2.0, workers=4)
    assert written == 24
    names = sorted(p.name for p in (batch / "undated").glob("*.jpg"))
    indices = [int(n.split("_")[2]) for n in names]
    assert indices == list(range(24)), indices[:6]

    tasks = scan_folder(str(tmp_path), max_frames=50, min_frames=2)
    assert len(tasks) == 1 and len(tasks[0].frames) == 24


def test_cancel_stops_the_extraction(tmp_path):
    from py_ablation.ingest import ingest_videos

    root = tmp_path / "batch6"
    for i in range(3):
        _write_avi(str(root / f"2026-11-0{i + 1}" / f"2601_F{i}_0000_2026110{i + 1}_100000.avi"))

    stop = {"now": True}
    written, touched = ingest_videos(str(root), fps=2.0, workers=2,
                                     cancel=lambda: stop["now"])
    assert written == 0 and touched == []
