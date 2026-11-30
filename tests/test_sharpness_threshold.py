# -*- coding: utf-8 -*-
"""The noise cut follows the dish-day's sharpness, so soft recordings keep their motion."""
from __future__ import annotations

import numpy as np
import pytest

from py_ablation.activity import HEAT_THRESHOLD, NOISE_T_MIN, noise_threshold


def test_crisp_dish_keeps_the_reference_cut():
    assert noise_threshold(None) == HEAT_THRESHOLD
    assert noise_threshold(220) == HEAT_THRESHOLD
    assert noise_threshold(265) == HEAT_THRESHOLD
    assert noise_threshold(400) == HEAT_THRESHOLD


def test_soft_dish_gets_a_lower_cut():
    # 164 of 220 is the A1 11-06 recording, the one whose crawl was being missed
    assert noise_threshold(164) == 9
    assert noise_threshold(160) == 9
    assert noise_threshold(180) == 10


def test_cut_never_falls_below_the_floor():
    assert noise_threshold(120) == NOISE_T_MIN
    assert noise_threshold(10) == NOISE_T_MIN
    assert noise_threshold(0.0) == HEAT_THRESHOLD


def test_bad_values_fall_back_to_the_reference():
    assert noise_threshold("not a number") == HEAT_THRESHOLD


def _engine_with(monkeypatch):
    import py_reviewer.engine as E

    seen = {}

    def fake_classify(frames, base, heat_threshold=12, sensitivity=0.6):
        seen["t"] = heat_threshold
        return {"alive": True, "stage": "test"}

    img = np.full((60, 60), 180, np.uint8)
    monkeypatch.setattr(E, "classify_full", fake_classify)
    monkeypatch.setattr(E, "imread", lambda path, flag=0: img.copy())
    monkeypatch.setattr(E, "register_frame", lambda base, gray: gray)
    monkeypatch.setattr(E, "estimate_shift", lambda roi, gray: (0.0, 0.0))
    engine = E.Engine.__new__(E.Engine)
    engine.last_jitter = {}
    return engine, seen


def _task(sharpness):
    from py_reviewer.state import Box, TaskState

    task = TaskState(bn="261106", pn="A1", date="2026-11-06",
                     frames=["a.png", "b.png", "c.png"], sharpness=sharpness)
    task.boxes = [Box(x=5, y=5, w=20, h=20)]
    return task


def test_engine_uses_the_measured_sharpness(monkeypatch):
    engine, seen = _engine_with(monkeypatch)
    engine.classify_task(_task(160), {"pad": 4, "sensitivity": 6})
    assert seen["t"] == 9

    engine.classify_task(_task(None), {"pad": 4, "sensitivity": 6})
    assert seen["t"] == HEAT_THRESHOLD


def test_an_explicit_threshold_still_wins(monkeypatch):
    engine, seen = _engine_with(monkeypatch)
    engine.classify_task(_task(120), {"pad": 4, "sensitivity": 6, "heat_threshold": 14})
    assert seen["t"] == 14
