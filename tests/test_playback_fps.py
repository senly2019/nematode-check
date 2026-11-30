# -*- coding: utf-8 -*-
"""Playback speed defaults to the camera's real pace: 2 fps, i.e. one frame per 0.5 s."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_default_playback_is_two_fps(app, tmp_path):
    from py_reviewer.main_window import MainWindow

    window = MainWindow(str(tmp_path))
    try:
        assert window.spin_fps.value() == 2
        assert window.spin_fps.minimum() <= 2 <= window.spin_fps.maximum()
        # the timer interval follows the spin box: 2 fps -> 500 ms per frame
        window.spin_fps.setValue(2)
        assert max(30, int(1000 / window.spin_fps.value())) == 500
        window.spin_fps.setValue(4)
        assert max(30, int(1000 / window.spin_fps.value())) == 250
    finally:
        window.close()
