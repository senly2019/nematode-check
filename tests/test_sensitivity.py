# -*- coding: utf-8 -*-
"""The heat-map sensitivity level must move the binary cut, not just be accepted."""
from __future__ import annotations

import numpy as np
import pytest

from py_ablation import activity

SENS_DEFAULT = 0.4


def _ramp_crops():
    """Base frame black; the comparison frame holds a left-to-right grey ramp."""
    base = np.zeros((60, 60), dtype=np.uint8)
    ramp = np.tile(np.arange(60, dtype=np.uint8) * 4, (60, 1))
    return [base, ramp]


def test_sensitivity_moves_the_cut():
    crops = _ramp_crops()
    areas = {}
    for level in (1, 6, 10):
        _active, area = activity._heatmap_active(
            crops, [0], [1], min_area_mult=1, heat_threshold=12,
            sensitivity=level * 0.1)
        areas[level] = area
    # a higher level lowers the cut 255 * (1 - level/10), so more of the ramp counts
    assert areas[1] < areas[6] < areas[10]


def test_classify_full_forwards_sensitivity(monkeypatch):
    seen = []

    def spy(crops, base_indices, cmp_indices, min_area_mult=1,
            heat_threshold=12, sensitivity=0.6):
        seen.append(sensitivity)
        return False, 0.0

    monkeypatch.setattr(activity, "_heatmap_active", spy)
    # any template score at or above TEMPLATE_ALIVE reaches the heat-map stages, so pin
    # the score inside the "almost identical" band and check the level is forwarded to all
    # three variants; this crop is also faint, so the faint-animal retry repeats them once
    monkeypatch.setattr(activity, "template_scores", lambda tmpl, crops: [0.97])
    same = [np.zeros((40, 40), dtype=np.uint8), np.zeros((40, 40), dtype=np.uint8)]
    activity.classify_full(same, 0, heat_threshold=12, sensitivity=0.9)
    assert seen == [0.9, 0.9, 0.9, 0.9, 0.9, 0.9]


def test_certainly_identical_crop_skips_the_retry(monkeypatch):
    seen = []

    def spy(crops, base_indices, cmp_indices, min_area_mult=1,
            heat_threshold=12, sensitivity=0.6):
        seen.append(sensitivity)
        return False, 0.0

    monkeypatch.setattr(activity, "_heatmap_active", spy)
    monkeypatch.setattr(activity, "template_scores", lambda tmpl, crops: [0.999])
    same = [np.zeros((40, 40), dtype=np.uint8), np.zeros((40, 40), dtype=np.uint8)]
    res = activity.classify_full(same, 0, heat_threshold=12, sensitivity=0.9)
    assert seen == [0.9, 0.9, 0.9]
    assert res["alive"] is False



def test_ui_level_zero_to_one_raises_the_threshold():
    """The visible dial is 0..1 and bigger means stricter; the internal cut is 255 * level."""
    from py_reviewer.engine import parse_sensitivity

    assert parse_sensitivity(0.0) == 0.0
    assert parse_sensitivity(0.75) == pytest.approx(0.75)
    assert parse_sensitivity(1.0) == 1.0          # float 1.0 is the new scale
    assert parse_sensitivity(1) == pytest.approx(0.9)   # int 1 is the legacy dial
    assert parse_sensitivity(None) == pytest.approx(SENS_DEFAULT)
    # legacy 1-10 dial is migrated: level L was cut 255*(1-L/10)
    for old, new in ((1, 0.9), (4, 0.6), (6, 0.4), (10, 0.0), (4.0, 0.6), (6.0, 0.4)):
        assert parse_sensitivity(old) == pytest.approx(new)
    # and the mapping keeps the direction: a bigger dial value is a bigger cut
    crops = _ramp_crops()
    areas = {}
    for level in (0.0, 0.4, 0.9):
        _active, area = activity._heatmap_active(
            crops, [0], [1], min_area_mult=1, heat_threshold=12,
            sensitivity=1.0 - level)
        areas[level] = area
    assert areas[0.0] > areas[0.4] > areas[0.9]



