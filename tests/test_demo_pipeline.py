# -*- coding: utf-8 -*-
"""End-to-end run on the bundled demo dataset.

This is the regression test referenced by the README: it scans ``demo_data``,
detects on every sampled frame of both dish-days, classifies every animal and
compares the result with ``tests/expected/demo_expected.json``.

Run it alone with::

    pytest tests/test_demo_pipeline.py -q

Update the expectation file with::

    python tools/make_expected.py
"""
from __future__ import annotations

import json
import os
import time

import pytest

from py_reviewer.engine import Engine, scan_folder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED = os.path.join(ROOT, "tests", "expected", "demo_expected.json")


@pytest.mark.slow
def test_demo_pipeline(demo_root):
    if not os.path.isdir(demo_root):
        pytest.skip("demo_data is not present")
    with open(EXPECTED, encoding="utf-8") as fh:
        expected = json.load(fh)

    engine = Engine(ROOT)
    model = engine.default_model()
    if not model:
        pytest.skip("no ONNX weights in Assets/Weights")
    params = {"model": model, "conf": 0.5, "iou": 0.20, "expand": 8, "pad": 4,
              "heat_threshold": 12}

    tasks = scan_folder(demo_root, max_frames=expected["max_frames"])
    assert tasks, "demo_data produced no tasks"
    checked = 0
    t0 = time.time()
    for task in tasks:
        det = engine.detect_task(task, params)
        task.base_index = det["base_index"]
        from py_reviewer.state import Box
        task.boxes = [Box(x=b[0], y=b[1], w=b[2], h=b[3], score=b[4], source="auto")
                      for b in det["boxes"]]
        results = engine.classify_task(task, params)
        alive = sum(1 for r in results if r["alive"] is True)
        dead = sum(1 for r in results if r["alive"] is False)
        key = f"{task.bn}|{task.date}|{task.pn}"
        want = expected["tasks"].get(key)
        if want is None:
            # demo_data also holds the D6 three-day subset; the expectation file was
            # recorded on the 2026-07-09 batch only, so those plate-days are not checked
            continue
        checked += 1
        assert abs(len(task.boxes) - want["total"]) <= expected["tolerance"], \
            f"{key}: detected {len(task.boxes)} boxes, expected {want['total']}"
        assert abs(alive - want["alive"]) <= expected["tolerance"], \
            f"{key}: {alive} alive, expected {want['alive']}"
        assert abs(dead - want["dead"]) <= expected["tolerance"], \
            f"{key}: {dead} dead, expected {want['dead']}"
        assert alive + dead >= len(task.boxes) - expected["tolerance"], \
            f"{key}: too many animals without a verdict"
    assert checked == len(expected["tasks"]), "the expectation file describes plate-days the scan did not return"
    assert time.time() - t0 < expected["time_budget_seconds"]

