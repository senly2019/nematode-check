# -*- coding: utf-8 -*-
"""Dataset scanning: ``<BN>/<yyyy-MM-dd>/<BN>_<PN>_<idx>_<yyyymmdd>_<HHMMSS>.jpg``.

Frames are grouped per (batch, date, column/PN) because the reference
application also analyses one PN at a time (the file filter is
``{BN}_{PN}_*_{yyyyMMdd}_*.jpg``).  Derived images (``-repaired``, ``-temp``,
``SaveAsForPaper``) are excluded, matching the reference filter.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List

import numpy as np

FRAME_RE = re.compile(
    r"^(?P<bn>[^_]+)_(?P<pn>[^_]+)_(?P<idx>\d+)_(?P<date>\d{8})_(?P<time>\d{6})",
    re.IGNORECASE,
)
DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
SKIP_MARKERS = ("-repaired", "-temp")


@dataclass
class Frame:
    path: str
    index: int
    timestamp: str  # HHMMSS


@dataclass
class DayTask:
    bn: str
    pn: str
    date: str
    frames: List[Frame] = field(default_factory=list)


def _list_images(folder: str) -> list:
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    out = []
    for name in names:
        lower = name.lower()
        if not lower.endswith(IMAGE_EXTS):
            continue
        if any(marker in lower for marker in SKIP_MARKERS):
            continue
        out.append(os.path.join(folder, name))
    return out


def subsample(frames: List[Frame], max_frames: int) -> List[Frame]:
    """Deterministic even sampling that always keeps the first and last frame."""
    if max_frames <= 0 or len(frames) <= max_frames:
        return frames
    positions = np.linspace(0, len(frames) - 1, num=max_frames)
    keep = sorted({int(round(p)) for p in positions})
    return [frames[i] for i in keep]


def scan_dataset(root: str, batches=None, pns=None, dates=None,
                 max_frames: int = 50, min_frames: int = 2) -> List[DayTask]:
    """Walk ``root`` and return one :class:`DayTask` per (batch, date, PN)."""
    root = os.path.abspath(root)
    tasks: List[DayTask] = []
    if not os.path.isdir(root):
        return tasks

    batch_names = sorted(
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
        and (batches is None or d in batches)
    )

    for bn in batch_names:
        bn_dir = os.path.join(root, bn)
        date_dirs = sorted(
            d for d in os.listdir(bn_dir)
            if os.path.isdir(os.path.join(bn_dir, d))
            and DATE_DIR_RE.match(d)
            and (dates is None or d in dates)
        )
        for date_str in date_dirs:
            grouped = {}
            for path in _list_images(os.path.join(bn_dir, date_str)):
                m = FRAME_RE.match(os.path.basename(path))
                if not m:
                    continue
                pn = m.group("pn")
                if pns is not None and pn not in pns:
                    continue
                grouped.setdefault(pn, []).append(
                    Frame(path=path, index=int(m.group("idx")), timestamp=m.group("time")))

            for pn, frames in sorted(grouped.items()):
                frames.sort(key=lambda f: (f.timestamp, f.index, f.path))
                frames = subsample(frames, max_frames)
                if len(frames) < min_frames:
                    continue
                tasks.append(DayTask(bn=bn, pn=pn, date=date_str, frames=frames))

    return tasks
