# -*- coding: utf-8 -*-
"""Unicode-safe image IO plus the geometry helpers shared by the pipeline.

Windows OpenCV builds decode paths with the ANSI code page, so ``cv2.imread``
returns ``None`` for any path containing CJK characters (the project lives under
``<DATA_ROOT>\\...``).  Every read/write therefore goes through
``numpy.fromfile`` + ``cv2.imdecode``.
"""
from __future__ import annotations

import os

import cv2
import numpy as np


def imread(path: str, flags: int = cv2.IMREAD_COLOR):
    """Read an image from a possibly non-ASCII path. Returns None on failure."""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite(path: str, img: np.ndarray) -> bool:
    """Write an image to a possibly non-ASCII path."""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    buf.tofile(path)
    return True


def letterbox(img: np.ndarray, new_size: int = 640, pad_value: int = 0):
    """Fit the frame into a square canvas keeping the aspect ratio, then pad the rest.

    Mirrors the reference C# ``Yolov5Net`` scorer, ``YoloScorer.ResizeImage``: the
    ratio is ``min(xRatio, yRatio)``, the scaled image is centred, the canvas is
    cleared to what C# passes as ``Color.FromArgb(0, 0, 0, 0)`` (RGB 0, i.e. black)
    and the scaling uses bilinear interpolation.

    Returns ``(canvas, gain, pad_x, pad_y)``; a model box maps back to the original
    frame as ``(cx - pad_x) / gain``, ``(cy - pad_y) / gain`` with a size of
    ``w / gain``, ``h / gain``.
    """
    h, w = img.shape[:2]
    gain = min(new_size / float(w), new_size / float(h))
    new_w, new_h = int(w * gain), int(h * gain)
    canvas = np.full((new_size, new_size, 3), pad_value, np.uint8)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (new_size - new_w) // 2
    pad_y = (new_size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, gain, pad_x, pad_y


def clamp_rect(width: int, height: int, x: int, y: int, w: int, h: int):
    """Clamp a rectangle to the image, mirroring the reference ``GetSafeRectangle``."""
    x = max(0, min(int(x), width - 1))
    y = max(0, min(int(y), height - 1))
    w = max(1, min(int(w), width - x))
    h = max(1, min(int(h), height - y))
    return x, y, w, h


def crop_with_pad(gray: np.ndarray, box, pad_w: int, pad_h: int):
    """Crop ``box`` = (x, y, w, h) expanded by pad, clamped to the image.

    Returns (crop, (x0, y0, cw, ch)).
    """
    x, y, w, h = box
    height, width = gray.shape[:2]
    x0, y0, cw, ch = clamp_rect(width, height, x - pad_w, y - pad_h,
                                w + 2 * pad_w, h + 2 * pad_h)
    return gray[y0:y0 + ch, x0:x0 + cw], (x0, y0, cw, ch)
