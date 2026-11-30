# -*- coding: utf-8 -*-
"""Recompute tests/expected/demo_expected.json from the bundled demo dataset.

Run after changing the demo data or when a deliberate algorithm change moves the
baseline (a small drift can also be caused by a different onnxruntime build).

    python tools/make_expected.py
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from py_reviewer.engine import Engine, scan_folder   # noqa: E402
from py_reviewer.state import Box                    # noqa: E402

OUT = os.path.join(ROOT, "tests", "expected", "demo_expected.json")


def main() -> int:
    engine = Engine(ROOT)
    model = engine.default_model()
    if not model:
        raise SystemExit("No ONNX weights found in Assets/Weights")
    params = {"model": model, "conf": 0.5, "iou": 0.20, "expand": 8, "pad": 4,
              "heat_threshold": 12}
    tasks = scan_folder(os.path.join(ROOT, "demo_data"), max_frames=10)
    payload = {"max_frames": 10, "tolerance": 2, "time_budget_seconds": 120,
               "generated_by": "tools/make_expected.py",
               "model": os.path.basename(model), "tasks": {}}
    t0 = time.time()
    for task in tasks:
        det = engine.detect_task(task, params)
        task.base_index = det["base_index"]
        task.boxes = [Box(x=b[0], y=b[1], w=b[2], h=b[3], score=b[4], source="auto")
                      for b in det["boxes"]]
        res = engine.classify_task(task, params)
        alive = sum(1 for r in res if r["alive"] is True)
        dead = sum(1 for r in res if r["alive"] is False)
        key = f"{task.bn}|{task.date}|{task.pn}"
        payload["tasks"][key] = {"frames": len(task.frames), "total": len(task.boxes),
                                 "alive": alive, "dead": dead,
                                 "base_frame": os.path.basename(task.base_frame)}
        print(f"{key}: {len(task.boxes)} boxes, {alive} alive, {dead} dead")
    payload["runtime_seconds"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    print(f"written: {OUT} ({payload['runtime_seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

