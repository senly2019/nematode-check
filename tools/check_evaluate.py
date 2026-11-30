# -*- coding: utf-8 -*-
"""Self-check for tools/evaluate.py: builds two project snapshots and a synthetic reference table.

Only a smoke test of the evaluation commands -- the numbers it produces are fabricated and must
never be reported. Usage: ``python tools/check_evaluate.py``, then run the commands it prints
(see docs/evaluation_guide.md).
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from py_reviewer.engine import Engine, scan_folder
from py_reviewer.state import Box, Project, export_per_worm_csv, export_summary_csv

OUT = os.path.join(ROOT, "eval_results", "_selftest")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    engine = Engine(ROOT)
    project = Project(root=os.path.join(ROOT, "demo_data"), output_dir=OUT)
    params = dict(project.params)
    params["model"] = engine.default_model()
    for task in scan_folder(project.root, max_frames=params["max_frames"]):
        det = engine.detect_task(task, params)
        task.base_index = det["base_index"]
        task.counts = det["counts"]
        task.boxes = [Box(x=b[0], y=b[1], w=b[2], h=b[3], score=b[4], source="auto")
                      for b in det["boxes"]]
        for box, res in zip(task.boxes, engine.classify_task(task, params)):
            box.alive, box.stage, box.min_score = res["alive"], res["stage"], res["min_score"]
        task.status = "analyzed"
        project.tasks.append(task)

    auto_json = project.save(os.path.join(OUT, "auto.json"))
    export_per_worm_csv(project, os.path.join(OUT, "auto_per_worm.csv"))

    # Simulated manual review: drop two boxes, add one, flip one verdict.
    for task in project.tasks:
        if task.boxes:
            task.boxes.pop(0)
            task.boxes.pop(0)
            task.boxes.append(Box(x=40, y=40, w=30, h=30, score=1.0, source="manual",
                                  alive=False, stage="manual_review", manual=True))
            task.boxes[0].alive = not bool(task.boxes[0].alive)
            task.boxes[0].manual = True
        task.status = "corrected"
    reviewed_json = project.save(os.path.join(OUT, "reviewed.json"))
    export_per_worm_csv(project, os.path.join(OUT, "reviewed_per_worm.csv"))
    export_summary_csv(project, os.path.join(OUT, "summary.csv"))
    print("auto:", auto_json)
    print("reviewed:", reviewed_json)

    # Fake reference verdict table: copy reviewed verdicts and flip 12 animals.
    import csv as _csv
    with open(os.path.join(OUT, "reviewed_per_worm.csv"), encoding="utf-8-sig", newline="") as fh:
        rows = list(_csv.DictReader(fh))
    flip = 0
    with open(os.path.join(OUT, "gt_viability.csv"), "w", encoding="utf-8", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["image", "cx", "cy", "alive"])
        for i, r in enumerate(rows):
            alive = int(r["Alive"] or 0)
            if i % 15 == 0:
                alive = 1 - alive
                flip += 1
            w.writerow([r["BaseFrame"], float(r["X"]) + float(r["W"]) / 2,
                        float(r["Y"]) + float(r["H"]) / 2, alive])
    print("gt rows:", len(rows), "flipped:", flip)
    return 0


if __name__ == "__main__":
    sys.exit(main())

