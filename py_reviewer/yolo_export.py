# -*- coding: utf-8 -*-
"""Export the reviewed reference frames as two YOLO detection datasets.

Every analysed dish-day contributes one image (its frozen reference frame, the frame
the boxes and verdicts were drawn on) and label files in the Ultralytics layout:
``class cx cy w h`` with normalised centre coordinates. The same frames feed two
datasets, written side by side so each one trains a different model:

``elegans/``    one class, 0 = elegans, every curated box — the animal detector
``viability/``  two classes, 0 = live, 1 = dead — the viability classifier

Boxes without a verdict stay in ``elegans/`` (they are real animals the detector must
find) and are skipped in ``viability/``, because a guessed class would teach the
wrong label. The images are hard-linked when the volume allows it and copied
otherwise, so the frames are stored once.
"""
from __future__ import annotations

import os
import shutil
from typing import Callable, Dict, List, Optional

from py_ablation.vision import imwrite

from .state import Project, TaskState

YOLO_DIR = "yolo_dataset"
IMAGE_DIR = "images"
LABEL_DIR = "labels"
DETECT_DIR = "elegans"
VIABILITY_DIR = "viability"
ELEGANS_CLASSES = ("elegans",)
VIABILITY_CLASSES = ("live", "dead")

DATA_YAML = """# YOLO dataset exported by NematodeCheck Review
# labels are class cx cy w h with normalised centre coordinates
path: .
train: images
val: images
nc: {nc}
names: [{names}]
"""


def _safe(name: str) -> str:
    """Keep file names portable: no spaces, no separators."""
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in name.strip())
    return cleaned or "dish"


def _stem(task: TaskState) -> str:
    return _safe(f"{task.bn}_{task.pn}_{task.date}")


def _rows(task: TaskState, width: int, height: int,
          classes: str) -> tuple[list[str], int]:
    """Label rows for one dataset; ``classes`` is 'elegans' or 'viability'.

    Returns the rows and the number of boxes left out because they carry no verdict.
    """
    rows: list[str] = []
    skipped = 0
    for b in task.boxes:
        if classes == "viability" and b.alive is None:
            skipped += 1
            continue
        cls = 0 if classes == "elegans" else (0 if b.alive else 1)
        cx = (b.x + b.w / 2.0) / max(1.0, float(width))
        cy = (b.y + b.h / 2.0) / max(1.0, float(height))
        nw = b.w / max(1.0, float(width))
        nh = b.h / max(1.0, float(height))
        cx = min(1.0, max(0.0, cx))
        cy = min(1.0, max(0.0, cy))
        nw = min(1.0, max(0.0, nw))
        nh = min(1.0, max(0.0, nh))
        if nw <= 0.0 or nh <= 0.0:
            skipped += 1
            continue
        rows.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return rows, skipped


def _place_image(src: str, dst: str) -> bool:
    """Hard-link the frame (no second copy on disk), copy only if that fails."""
    try:
        os.link(src, dst)
        return True
    except OSError:
        try:
            shutil.copy2(src, dst)
            return True
        except OSError:
            return False


def _write_yaml(directory: str, classes: tuple[str, ...]) -> None:
    names = ", ".join(repr(c) for c in classes)
    with open(os.path.join(directory, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write(DATA_YAML.format(nc=len(classes), names=names))
    with open(os.path.join(directory, "classes.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(classes) + "\n")


def export_yolo_dataset(project: Project, directory: str,
                        read_image: Callable[[str], object],
                        tasks: Optional[List[TaskState]] = None) -> Dict[str, object]:
    """Write ``elegans/`` and ``viability/`` datasets under ``directory``.

    ``read_image`` is injected so the export does not depend on the GUI: the window
    passes its engine, the tests pass a stub that returns a synthetic frame.
    """
    src = tasks if tasks is not None else project.tasks
    bases = {DETECT_DIR: os.path.join(directory, DETECT_DIR),
             VIABILITY_DIR: os.path.join(directory, VIABILITY_DIR)}
    for base in bases.values():
        os.makedirs(os.path.join(base, IMAGE_DIR), exist_ok=True)
        os.makedirs(os.path.join(base, LABEL_DIR), exist_ok=True)
    tmp_dir = os.path.join(directory, "_frames")
    os.makedirs(tmp_dir, exist_ok=True)

    written = 0
    det_boxes = 0
    via_boxes = 0
    unresolved = 0
    no_image = 0
    stems: List[str] = []
    for t in src:
        if not t.is_analyzed or not t.base_frame:
            continue
        img = read_image(t.base_frame)
        if img is None:
            no_image += 1
            continue
        height, width = img.shape[0], img.shape[1]
        stem = _stem(t)
        while stem in stems:                      # two dish-days with the same stem
            stem += "_x"
        stems.append(stem)

        frame_path = os.path.join(tmp_dir, stem + ".jpg")
        if not imwrite(frame_path, img):
            no_image += 1
            continue
        placed = all(_place_image(frame_path, os.path.join(base, IMAGE_DIR, stem + ".jpg"))
                     for base in bases.values())
        os.remove(frame_path)
        if not placed:
            no_image += 1
            continue

        det_rows, _ = _rows(t, width, height, "elegans")
        via_rows, skipped = _rows(t, width, height, "viability")
        unresolved += skipped
        for base, rows in ((bases[DETECT_DIR], det_rows), (bases[VIABILITY_DIR], via_rows)):
            with open(os.path.join(base, LABEL_DIR, stem + ".txt"), "w",
                      encoding="utf-8") as fh:
                fh.write("\n".join(rows) + ("\n" if rows else ""))
        written += 1
        det_boxes += len(det_rows)
        via_boxes += len(via_rows)

    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    _write_yaml(bases[DETECT_DIR], ELEGANS_CLASSES)
    _write_yaml(bases[VIABILITY_DIR], VIABILITY_CLASSES)
    with open(os.path.join(directory, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write("Two YOLO datasets exported by NematodeCheck Review\n\n")
        fh.write("elegans/    images/ + labels/  class 0 = elegans, every curated box\n")
        fh.write("viability/  images/ + labels/  class 0 = live, class 1 = dead\n")
        fh.write(f"\n{written} reference frame(s), original resolution\n")
        fh.write(f"elegans boxes: {det_boxes}\n")
        fh.write(f"viability boxes: {via_boxes}\n")
        if unresolved:
            fh.write(f"skipped in viability/: {unresolved} box(es) without a verdict\n")
        if no_image:
            fh.write(f"missing: {no_image} reference frame(s) could not be read\n")
        fh.write("\ntrain with: yolo detect train data=<folder>/elegans/data.yaml\n")
        fh.write("            yolo classify train data=<folder>/viability/data.yaml\n")

    return {"directory": directory, "images": written, "elegans_boxes": det_boxes,
            "viability_boxes": via_boxes, "unresolved": unresolved, "missing": no_image}
