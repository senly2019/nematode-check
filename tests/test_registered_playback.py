# -*- coding: utf-8 -*-
"""Registered playback: the frames the classifier saw, not the drifting capture."""
from __future__ import annotations

import cv2
import numpy as np

from py_reviewer.player import MAX_SIDE, RegisteredFrameCache


def _plate(seed: int = 11, size: int = 300) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 40, dtype=np.uint8)
    img = cv2.add(img, (rng.random((size, size, 3)) * 14).astype(np.uint8))
    for _ in range(20):
        cx, cy = rng.integers(50, size - 50, 2)
        cv2.circle(img, (int(cx), int(cy)), int(rng.integers(5, 10)), (190, 190, 190), -1)
    return img


def _moved(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _write(path, img):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    buf.tofile(str(path))
    return str(path)


def _diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def test_dish_drift_is_removed_from_playback(tmp_path):
    plate = _plate()
    base = _write(tmp_path / "d_0000.png", plate)
    drift = _write(tmp_path / "d_0001.png", _moved(plate, 4.0, 3.0))
    cache = RegisteredFrameCache(base)
    a = cache.get(base)
    b = cache.get(drift)
    assert a is not None and b is not None
    assert a.shape == b.shape
    assert _diff(a, b) < 2.0                  # the dish motion is gone
    raw = cache.get(base)                     # cache still answers, same object
    assert raw is a


def test_reference_frame_is_returned_untouched(tmp_path):
    plate = _plate()
    base = _write(tmp_path / "e_0000.png", plate)
    cache = RegisteredFrameCache(base)
    out = cache.get(base)
    assert out is not None
    h, w = plate.shape[:2]
    assert out.shape[:2] == (min(h, MAX_SIDE), w if max(h, w) <= MAX_SIDE
                             else out.shape[1])


def test_missing_frame_returns_none(tmp_path):
    base = _write(tmp_path / "f_0000.png", _plate())
    cache = RegisteredFrameCache(base)
    assert cache.get(str(tmp_path / "nope.png")) is None


def test_clear_drops_cached_frames(tmp_path):
    plate = _plate()
    base = _write(tmp_path / "g_0000.png", plate)
    cache = RegisteredFrameCache(base)
    first = cache.get(base)
    cache.clear()
    again = cache.get(base)
    assert first is not None and again is not None
    assert again is not first
