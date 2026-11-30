# -*- coding: utf-8 -*-
"""Whole-dish registration: the dish may move between exposures, the animals did not."""
from __future__ import annotations

import cv2
import numpy as np

from py_reviewer.engine import register_frame


def _field(seed: int = 7, size: int = 320) -> np.ndarray:
    """A textured plate: blobs scattered over a noisy background."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 30, dtype=np.uint8)
    img = cv2.add(img, (rng.random((size, size)) * 12).astype(np.uint8))
    for _ in range(24):
        cx, cy = rng.integers(40, size - 40, 2)
        cv2.circle(img, (int(cx), int(cy)), int(rng.integers(4, 9)), 200, -1)
    return img


def _moved(img: np.ndarray, dx: float, dy: float, angle: float = 0.0) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    m[0, 2] += dx
    m[1, 2] += dy
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def test_pure_translation_is_removed():
    base = _field()
    cur = _moved(base, 3.0, -2.0)
    assert _mean_abs_diff(base, cur) > 4.0
    aligned = register_frame(base, cur)
    assert _mean_abs_diff(base, aligned) < 1.5


def test_rotation_is_removed():
    base = _field()
    cur = _moved(base, 2.5, 1.5, angle=0.6)
    assert _mean_abs_diff(base, cur) > 4.0
    aligned = register_frame(base, cur)
    assert _mean_abs_diff(base, aligned) < 2.5


def test_an_animal_that_moved_stays_moved():
    """Registration removes the dish motion only; the worm's own displacement survives."""
    base = _field()
    cur = _moved(base, 3.0, -2.0)
    cv2.circle(cur, (160, 160), 7, 200, -1)      # one blob appeared: the animal moved
    aligned = register_frame(base, cur)
    roi_a = base[145:175, 145:175].astype(np.int16)
    roi_b = aligned[145:175, 145:175].astype(np.int16)
    assert float(np.abs(roi_a - roi_b).mean()) > 3.0


def test_identical_frames_are_left_alone():
    base = _field()
    out = register_frame(base, base.copy())
    assert np.array_equal(out, base)


def test_shape_mismatch_is_passed_through():
    base = _field()
    small = base[:100, :100]
    assert register_frame(base, small) is small
