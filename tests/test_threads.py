# -*- coding: utf-8 -*-
"""Batch workers must not each fan out over every core."""
from __future__ import annotations

import os

import cv2
import pytest

from py_reviewer.engine import limit_opencv_threads

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_limit_opencv_threads_round_trip():
    try:
        assert limit_opencv_threads(2) == 2
        assert cv2.getNumThreads() == 2
    finally:
        assert limit_opencv_threads(0) == (os.cpu_count() or 4)


def test_batch_sets_a_per_worker_thread_budget_and_releases_it():
    pytest.importorskip("PyQt6.QtWidgets")
    from PyQt6.QtWidgets import QApplication
    from py_reviewer.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        window._limit_worker_threads(2)
        assert window._cv_threads == max(1, (os.cpu_count() or 4) // 2)
        assert cv2.getNumThreads() == window._cv_threads
        window._release_worker_threads()
        assert window._cv_threads == 0
        assert cv2.getNumThreads() == (os.cpu_count() or 4)   # back to every core
    finally:
        window.close()
