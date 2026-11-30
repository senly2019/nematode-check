# -*- coding: utf-8 -*-
"""Frame loading and caching for playback.

The "videos" in this dataset are time-lapse stills of one dish, so the raw frames are played in order:
* decoding goes through ``py_ablation.vision.imread`` (Unicode-safe paths);
* frames larger than ``max_side`` are downscaled, keeping switching smooth and the cache at a few tens of MB;
* an LRU cache makes the second loop practically disk-free.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import List, Optional

import cv2
import numpy as np

from py_ablation.vision import imread

MAX_SIDE = 1280          # longest side of a playback frame; a 2448x2048 original becomes 1280x1071
CACHE_FRAMES = 24        # about 24 x 3.9 MB ~ 94 MB


def load_frame(path: str, max_side: int = MAX_SIDE) -> Optional[np.ndarray]:
    """Read one frame, downscale it proportionally and return BGR; None on failure."""
    img = imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (max(1, int(round(w * scale))),
                               max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    return img


class FrameCache:
    """Minimal LRU frame cache keyed by path."""

    def __init__(self, max_side: int = MAX_SIDE, capacity: int = CACHE_FRAMES):
        self.max_side = int(max_side)
        self.capacity = max(2, int(capacity))
        self._data: "OrderedDict[str, np.ndarray]" = OrderedDict()

    def get(self, path: str) -> Optional[np.ndarray]:
        if path in self._data:
            self._data.move_to_end(path)
            return self._data[path]
        frame = load_frame(path, self.max_side)
        if frame is not None:
            self._data[path] = frame
            if len(self._data) > self.capacity:
                self._data.popitem(last=False)
        return frame

    def clear(self) -> None:
        self._data.clear()


class RegisteredFrameCache:
    """Playback frames warped into the reference frame, i.e. what the classifier actually saw.

    A dish that slides a few tenths of a pixel per frame adds up to more than ten pixels
    over half a minute, so in raw playback the whole field drifts, texture and all, and every
    animal *looks* like it is crawling. Registration removes that one common motion per
    frame. The boxes are drawn in reference-frame coordinates, so they stay valid here --
    which is the point: playback and verdict then describe the same image.
    """

    def __init__(self, base_path: str, max_side: int = MAX_SIDE, capacity: int = CACHE_FRAMES):
        from .engine import register_image          # local import: engine pulls in py_ablation

        self._register_image = register_image
        self.base_path = base_path
        self.max_side = int(max_side)
        self.capacity = max(2, int(capacity))
        self._base_gray: Optional[np.ndarray] = None
        self._data: "OrderedDict[str, np.ndarray]" = OrderedDict()

    def _read_gray(self, path: str) -> Optional[np.ndarray]:
        return imread(path, cv2.IMREAD_GRAYSCALE)

    def get(self, path: str) -> Optional[np.ndarray]:
        if path in self._data:
            self._data.move_to_end(path)
            return self._data[path]
        if self._base_gray is None:
            self._base_gray = self._read_gray(self.base_path) if self.base_path else None
        img = imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        if self._base_gray is not None and path != self.base_path:
            gray = self._read_gray(path)
            warped = self._register_image(self._base_gray, gray, img)
            if warped is not None:
                img = warped
        h, w = img.shape[:2]
        if self.max_side and max(h, w) > self.max_side:
            scale = self.max_side / float(max(h, w))
            img = cv2.resize(img, (max(1, int(round(w * scale))),
                                   max(1, int(round(h * scale)))),
                             interpolation=cv2.INTER_AREA)
        self._data[path] = img
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)
        return img

    def clear(self) -> None:
        self._data.clear()
        self._base_gray = None


def sort_key(path: str):
    """Sort by time then index; fall back to lexicographic order for non-conforming names."""
    import os
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    if len(parts) >= 5 and len(parts[3]) == 8 and parts[3].isdigit():
        return (parts[3], parts[4], int(parts[2]) if parts[2].isdigit() else 0, path)
    return ("", "", 0, path)


def build_frame_list(folder: str, bn: str, pn: str,
                     skip_markers: tuple = ("-repaired", "-temp", "saveasforpaper")) -> List[str]:
    """List every raw frame of one dish-day in capture order."""
    import os
    prefix = f"{bn}_{pn}_"
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    paths = []
    for name in names:
        lower = name.lower()
        if not lower.endswith(exts) or not name.startswith(prefix):
            continue
        if any(m in lower for m in skip_markers):
            continue
        paths.append(os.path.join(folder, name))
    paths.sort(key=sort_key)
    return paths
