# -*- coding: utf-8 -*-
"""The automatic verdict must survive the operator's flip, so one export holds two arms."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from PyQt6.QtWidgets import QApplication                    # noqa: E402

from py_reviewer.main_window import MainWindow               # noqa: E402
from py_reviewer.state import Box, TaskState                 # noqa: E402

_app = QApplication.instance() or QApplication([])


def test_classification_sets_auto_alive_and_flip_keeps_it(tmp_path):
    window = MainWindow(PROJECT_ROOT)    # real root: a temp root pops the missing-weights modal
    try:
        window.project.root = str(tmp_path)
        window.project.output_dir = str(tmp_path)
        task = TaskState(bn="260116", pn="B1", date="2026-02-02",
                         frames=["260116_B1_0000_20260202_143317.jpg"])
        task.boxes = [Box(x=10, y=10, w=20, h=10), Box(x=50, y=10, w=20, h=10)]
        window.project.tasks.append(task)
        window.current_key = task.key
        window._apply_classification(task, [{"alive": True, "stage": "template"},
                                            {"alive": False, "stage": "template"}])
        assert [b.auto_alive for b in task.boxes] == [True, False]

        window.on_set_alive(0, False)          # operator overrides the first verdict
        assert task.boxes[0].alive is False
        assert task.boxes[0].auto_alive is True
        assert task.boxes[0].manual is True
        assert task.boxes[1].auto_alive is False
    finally:
        window.close()
