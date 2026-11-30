# -*- coding: utf-8 -*-
"""The slender-blob test that keeps an elongated smear from reading as animal motion."""
from __future__ import annotations

import cv2
import numpy as np

from py_ablation import activity


def _outer_contour(mask: np.ndarray) -> np.ndarray:
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    return max(found, key=cv2.contourArea)


def test_long_thin_streak_is_slender():
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[38:41, 8:74] = 255            # 66 x 3 streak
    assert activity.is_slender_contour(_outer_contour(mask)) is True


def test_compact_blob_is_not_slender():
    mask = np.zeros((80, 80), dtype=np.uint8)
    cv2.circle(mask, (40, 40), 14, 255, -1)
    assert activity.is_slender_contour(_outer_contour(mask)) is False


def test_ring_keeps_its_outer_boundary():
    """A thin ring is *not* slender: only its outer boundary is tested, as in the original."""
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[20:60, 20:60] = 255
    mask[21:59, 21:59] = 0
    assert activity.is_slender_contour(_outer_contour(mask)) is False


def test_tiny_contour_is_never_slender():
    contour = np.array([[[0, 0]], [[1, 0]], [[1, 1]]], dtype=np.int32)
    assert activity.is_slender_contour(contour) is False


def test_heatmap_drops_a_slender_blob():
    base = np.zeros((80, 80), dtype=np.uint8)
    streak = np.zeros((80, 80), dtype=np.uint8)
    streak[38:41, 8:74] = 255
    active, area = activity._heatmap_active([base, streak], [0], [1], min_area_mult=1,
                                            heat_threshold=0, sensitivity=1.0)
    assert area > 100
    assert active is False


def test_heatmap_keeps_a_compact_blob():
    base = np.zeros((80, 80), dtype=np.uint8)
    blob = np.zeros((80, 80), dtype=np.uint8)
    blob[30:50, 30:50] = 255
    active, area = activity._heatmap_active([base, blob], [0], [1], min_area_mult=1,
                                            heat_threshold=0, sensitivity=1.0)
    assert area > 100
    assert active is True
