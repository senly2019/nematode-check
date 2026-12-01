# -*- coding: utf-8 -*-
"""Headless runner for the NematodeCheck capsule.

The application itself is a Qt desktop tool. A container has no display, so this script
drives the same engine the window uses -- scan, detect, classify -- without a user
interface, and writes the per-plate-day summary CSV that the paper reports.

Usage
-----
    python run_capsule.py                        # demo_data/D6_subset, 101 frames/day
    python run_capsule.py --root <dataset> --max-frames 101 --out capsule_output

The dataset layout is the one the software documents:
    <root>/<YYYY-MM-DD>/<plate>_<index>_<date>_<time>.jpg   (+ one recording per day)

Everything printed here mirrors a line the window writes to its console.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # no display in a capsule

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from PyQt6.QtWidgets import QApplication                     # noqa: E402

from py_reviewer.engine import Engine, scan_folder, task_sharpness   # noqa: E402
from py_reviewer.state import (Box, DEFAULT_PARAMS, Project,        # noqa: E402
                              export_summary_csv)


def frame_size(task):
    """Pixel size of the first frame of the dish-day."""
    import cv2
    for path in task.frames:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img.shape[1], img.shape[0]
    return 0, 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Run NematodeCheck headless on a dataset folder.")
    ap.add_argument("--root", default=os.path.join(ROOT, "demo_data", "D6_subset"))
    ap.add_argument("--out", default=os.path.join(ROOT, "capsule_output"))
    ap.add_argument("--max-frames", type=int, default=101)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.25)
    ap.add_argument("--model", default="")
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        print(f"dataset root not found: {args.root}")
        return 2

    app = QApplication([])                                    # noqa: F841 - required by Qt
    params = dict(DEFAULT_PARAMS)
    params.update({"max_frames": args.max_frames, "conf": args.conf,
                   "iou": args.iou, "model": args.model})

    engine = Engine(ROOT)
    print(f"model: {params['model'] or engine.default_model()}")

    tasks = scan_folder(args.root, max_frames=args.max_frames,
                       min_frames=1, progress=None)
    if not tasks:
        print("no plate-day found under", args.root)
        return 3
    print(f"scanned {len(tasks)} plate-day(s)")

    started = time.time()
    for i, task in enumerate(tasks, 1):
        # sharpness decides the motion threshold of this dish-day, exactly as in the window
        if task.sharpness is None:
            value, used = task_sharpness(task)
            if value is not None:
                task.sharpness = value
                task.sharpness_frames = used

        payload = engine.detect_task(task, params)
        if payload.get("blank"):
            print(f"[{i}/{len(tasks)}] {task.pn} {task.date}: blank recording, skipped")
            continue
        if not payload.get("boxes"):
            print(f"[{i}/{len(tasks)}] {task.pn} {task.date}: nothing detected, skipped")
            continue

        task.base_index = int(payload.get("base_index", 0))
        task.counts = list(payload.get("counts", []))
        w_img, h_img = frame_size(task)
        task.boxes = []
        for x, y, w, h, s in payload["boxes"]:
            box = Box(x=float(x), y=float(y), w=float(w), h=float(h), score=float(s))
            if w_img and h_img:
                box.clamp(w_img, h_img)
            task.boxes.append(box)

        results = engine.classify_task(task, params)
        for box, res in zip(task.boxes, results):
            box.alive = res.get("alive")
            box.auto_alive = box.alive
            box.stage = res.get("stage", "")
            box.min_score = res.get("min_score")
            box.manual = False
        task.status = "analyzed"
        print(f"[{i}/{len(tasks)}] {task.pn} {task.date}: "
              f"{len(task.boxes)} boxes, live {task.alive_count}, dead {task.dead_count}, "
              f"frames {len(task.frames)}")

    engine.close()

    os.makedirs(args.out, exist_ok=True)
    project = Project(root=os.path.abspath(args.root), tasks=tasks, params=params)
    csv_path = export_summary_csv(project, os.path.join(args.out, "per_plate_day.csv"))
    print(f"\nsummary written: {csv_path}")
    print(f"elapsed {time.time() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
