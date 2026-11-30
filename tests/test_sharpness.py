# -*- coding: utf-8 -*-
"""Per dish-day sharpness: one comparable number, written into the task list."""
from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

from py_reviewer.engine import SHARPNESS_SAMPLES, frame_sharpness, task_sharpness
from py_reviewer.state import Project, TaskState


def _write_frame(path: str, seed: int, blur: float = 0.0, side: int = 640) -> str:
    """A fake worm image: dark wavy strokes on a light background, optionally softened."""
    rng = np.random.default_rng(seed)
    img = np.full((side, side), 200, np.uint8)
    for _ in range(12):
        x0, y0 = rng.integers(40, side - 40, 2)
        pts = np.array([[x0, y0]])
        for _ in range(4):
            pts = np.vstack([pts, pts[-1] + rng.integers(-30, 30, 2)])
        cv2.polylines(img, [pts.astype(np.int32)], False, 40, 2, cv2.LINE_AA)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    cv2.imwrite(path, img)
    return path


def test_blur_lowers_the_score(tmp_path):
    sharp = frame_sharpness(_write_frame(str(tmp_path / "sharp.png"), 1))
    soft = frame_sharpness(_write_frame(str(tmp_path / "soft.png"), 1, blur=2.0))
    assert sharp is not None and soft is not None
    assert sharp > soft * 2.0


def test_score_is_measured_on_a_fixed_size_copy(tmp_path):
    """A big frame is scaled to the fixed side first, so the number does not grow with
    the camera resolution alone."""
    big = _write_frame(str(tmp_path / "big.png"), 2, side=2048)
    expected = str(tmp_path / "expected.png")
    cv2.imwrite(expected, cv2.resize(cv2.imread(big, cv2.IMREAD_GRAYSCALE), (1024, 1024),
                                    interpolation=cv2.INTER_AREA))
    a = frame_sharpness(big)
    b = frame_sharpness(expected)
    assert abs(a - b) / max(a, b) < 0.02


def test_missing_file_returns_none(tmp_path):
    assert frame_sharpness(str(tmp_path / "nope.png")) is None


def test_task_uses_a_fixed_number_of_frames(tmp_path):
    paths = [_write_frame(str(tmp_path / f"f{i}.png"), i) for i in range(9)]
    task = TaskState(bn="B", pn="A1", date="2026-11-06", frames=paths)
    value, used = task_sharpness(task)
    assert used == SHARPNESS_SAMPLES
    assert value is not None and value > 0


def test_task_takes_the_median_so_one_soft_frame_cannot_decide(tmp_path):
    paths = [_write_frame(str(tmp_path / f"f{i}.png"), i) for i in range(9)]
    # soften a single frame in the middle: evenly spaced picks are 0,2,4,6,8 for 5 samples,
    # so index 4 is the soft one and the median must not follow it
    cv2.imwrite(paths[4], cv2.GaussianBlur(cv2.imread(paths[4]), (0, 0), 3.0))
    task = TaskState(bn="B", pn="A1", date="2026-11-06", frames=paths)
    value, used = task_sharpness(task)
    clean = [frame_sharpness(p) for i, p in enumerate(paths) if i != 4]
    assert used == SHARPNESS_SAMPLES
    assert value >= float(np.median(clean)) * 0.5


def test_task_without_frames_reports_nothing():
    assert task_sharpness(TaskState(bn="B", pn="A1", date="2026-11-06")) == (None, 0)


def test_sharpness_survives_a_project_round_trip(tmp_path):
    project = Project(root=str(tmp_path))
    task = TaskState(bn="B", pn="A1", date="2026-11-06",
                     frames=[str(tmp_path / "a.png")], sharpness=123.456, sharpness_frames=5)
    project.tasks.append(task)
    path = str(tmp_path / "review_project.json")
    project.save(path)
    again = Project.load(path)
    restored = again.get(task.key)
    assert restored is not None
    assert restored.sharpness == pytest.approx(123.5)
    assert restored.sharpness_frames == 5


def test_untouched_task_has_no_sharpness():
    project = Project()
    project.tasks.append(TaskState(bn="B", pn="A1", date="2026-11-06"))
    assert project.tasks[0].sharpness is None
    assert project.tasks[0].to_dict().get("sharpness") is None


class _StubEngine:
    """Enough of Engine for the worker: the analysis itself returns nothing."""

    def __init__(self):
        self.calls = 0

    def classify_task(self, task, params, progress, should_stop):
        self.calls += 1
        return []


def test_analysis_measures_sharpness_first(tmp_path):
    """Every dish-day is measured on its way into analysis, not only in a separate pass."""
    from py_reviewer.worker import AnalysisWorker

    paths = [_write_frame(str(tmp_path / f"f{i}.png"), i) for i in range(4)]
    task = TaskState(bn="B", pn="A1", date="2026-11-06", frames=paths)
    engine = _StubEngine()
    worker = AnalysisWorker(engine, task, {}, "classify")
    seen = []
    worker.sharpness.connect(lambda key, payload: seen.append((key, payload)))
    worker.run()

    assert engine.calls == 1, "the analysis must still run"
    assert task.sharpness is not None and task.sharpness > 0
    assert task.sharpness_frames == 4
    assert seen and seen[0][0] == task.key


def test_analysis_keeps_an_existing_value(tmp_path):
    from py_reviewer.worker import AnalysisWorker

    paths = [_write_frame(str(tmp_path / f"f{i}.png"), i) for i in range(4)]
    task = TaskState(bn="B", pn="A1", date="2026-11-06", frames=paths,
                     sharpness=123.0, sharpness_frames=5)
    worker = AnalysisWorker(_StubEngine(), task, {}, "detect")
    seen = []
    worker.sharpness.connect(lambda key, payload: seen.append(payload))
    worker.run()
    assert task.sharpness == 123.0
    assert not seen, "a measured dish-day must not be measured again"

