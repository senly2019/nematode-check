# -*- coding: utf-8 -*-
"""Field-jitter handling: measure the shift, sample the same region, drop the minority."""
import numpy as np
import pytest

from py_reviewer.engine import (_center_roi, estimate_shift, integer_shift,
                                plan_jitter)


def _texture(h=700, w=700, seed=7):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 60, (h, w), dtype=np.uint8)
    # a few bright blobs so phase correlation has low-frequency structure to lock onto
    for cy, cx in ((200, 220), (420, 380), (350, 180), (250, 520)):
        yy, xx = np.ogrid[:h, :w]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 < 30 ** 2
        img[mask] = 220
    return img


def test_center_roi_is_square_and_float():
    roi = _center_roi(_texture())
    assert roi is not None
    assert roi.shape[0] == roi.shape[1]
    assert roi.dtype == np.float32


def test_center_roi_tiny_frame_is_none():
    assert _center_roi(np.zeros((10, 10), np.uint8)) is None


def test_estimate_shift_recovers_translation():
    base = _texture()
    moved = np.roll(np.roll(base, 3, axis=1), -2, axis=0)   # +3 px right, -2 px up
    dx, dy = estimate_shift(_center_roi(base), moved)
    assert abs(dx - 3) < 0.6
    assert abs(dy + 2) < 0.6


def test_estimate_shift_of_unreadable_frame_is_none():
    assert estimate_shift(_center_roi(_texture()), None) is None


def test_integer_shift_rounds_and_ignores_subpixel():
    assert integer_shift(None) == (0, 0)
    assert integer_shift((0.3, -0.4)) == (0, 0)
    assert integer_shift((2.6, -1.7)) == (3, -2)


def test_plan_jitter_keeps_everything_when_all_close():
    shifts = [(0.2 * i, -0.1 * i) for i in range(10)]
    plan = plan_jitter(shifts)
    assert plan["dropped"] == []
    assert plan["align"] == list(range(10))


def test_plan_jitter_drops_minority_that_jumped():
    shifts = [(1.0, 0.5)] * 8 + [(60.0, -40.0)] * 2
    plan = plan_jitter(shifts, min_keep=2)
    assert plan["dropped"] == [8, 9]
    assert plan["align"] == list(range(8))


def test_plan_jitter_keeps_a_real_stage_move():
    """Half the burst moved with the stage: that is a real move, nothing is dropped."""
    shifts = [(0.0, 0.0)] * 5 + [(40.0, 25.0)] * 5
    plan = plan_jitter(shifts)
    assert plan["dropped"] == []


def test_plan_jitter_respects_min_keep():
    shifts = [(0.0, 0.0)] * 2 + [(90.0, 0.0)] * 8
    plan = plan_jitter(shifts, min_keep=2)
    # 8 of 10 are far: not a minority, so the burst is treated as a real move
    assert plan["dropped"] == []


def test_plan_jitter_unreadable_frame_counts_as_aligned():
    shifts = [(0.0, 0.0), None, (1.0, 1.0)]
    plan = plan_jitter(shifts)
    assert plan["dropped"] == []
    assert plan["shifts"][1] is None
