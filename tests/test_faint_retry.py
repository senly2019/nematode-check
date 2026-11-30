# -*- coding: utf-8 -*-
"""Faint-animal retry: a thin, low-contrast worm must not be called dead on a technicality."""
from __future__ import annotations

import cv2
import numpy as np

from py_ablation import activity as A


def _frames(n: int, size: int = 48, worm_at=lambda i: (12, 20)) -> list:
    """A dark background with one faint worm that crawls along ``worm_at``."""
    rng = np.random.default_rng(3)
    out = []
    for i in range(n):
        img = np.full((size, size), 120, dtype=np.uint8)
        img = cv2.add(img, (rng.random((size, size)) * 4).astype(np.uint8))
        x, y = worm_at(i)
        cv2.line(img, (x, y), (x + 10, y + 4), 108, 2, cv2.LINE_AA)   # 12 grey levels
        out.append(img)
    return out


def _contrast(img: np.ndarray) -> float:
    return float(np.percentile(img, 95) - np.percentile(img, 5))


def test_retry_is_offered_for_a_faint_box():
    frames = _frames(12)
    assert _contrast(frames[0]) < A.LOW_CONTRAST
    retry = A._retry_faint(frames, 0, 0.98, A.HEAT_THRESHOLD, 0.8)
    assert retry is not None


def test_retry_skips_a_certainly_identical_crop():
    frames = _frames(12)
    assert A._retry_faint(frames, 0, 0.999, A.HEAT_THRESHOLD, 0.8) is None


def test_retry_skips_a_high_contrast_crop():
    """A bright, well-contrasted worm is caught by the normal cuts; no retry is spent on it."""
    rng = np.random.default_rng(5)
    frames = []
    for i in range(12):
        img = np.full((48, 48), 180, dtype=np.uint8)
        img = cv2.add(img, (rng.random((48, 48)) * 4).astype(np.uint8))
        cv2.ellipse(img, (24 + i, 24), (12, 6), 0, 0, 360, 60, -1)       # 120 levels darker
        frames.append(img)
    assert _contrast(frames[0]) > A.LOW_CONTRAST
    assert A._retry_faint(frames, 0, 0.98, A.HEAT_THRESHOLD, 0.8) is None


def test_retry_keeps_a_still_faint_worm_dead():
    """The retry lowers the cuts, it does not invent motion."""
    frames = _frames(12, worm_at=lambda i: (12, 20))
    retry = A._retry_faint(frames, 0, 0.98, A.HEAT_THRESHOLD, 0.8)
    assert retry is not None and retry["alive"] is False


def test_classify_full_reports_the_adaptive_stage():
    frames = _frames(12, worm_at=lambda i: (12 + i, 20 + i // 3))
    res = A.classify_full(frames, 0, A.HEAT_THRESHOLD, 0.8)
    assert res["alive"] is True
    assert res["stage"].startswith(("adaptive", "heatmap", "template", "differential"))


def test_flat_background_stays_dead():
    flat = [np.full((40, 40), 118, dtype=np.uint8) for _ in range(10)]
    res = A.classify_full(flat, 0, A.HEAT_THRESHOLD, 0.8)
    assert res["alive"] is False
