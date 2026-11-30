# -*- coding: utf-8 -*-
"""Canvas interaction signals: double-click verdict request, right-click menu, hit testing."""
from __future__ import annotations

import os

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QContextMenuEvent
from PyQt6.QtWidgets import QApplication

from py_reviewer.canvas import BoxCanvas
from py_reviewer.state import Box


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def _canvas(app):
    canvas = BoxCanvas()
    canvas.resize(400, 400)
    canvas.set_image(np.zeros((100, 100, 3), dtype=np.uint8))
    canvas.set_boxes([Box(x=10, y=10, w=20, h=20, alive=True),
                      Box(x=60, y=60, w=20, h=20, alive=False)], -1)
    canvas.show()
    app.processEvents()
    return canvas


def _dbl_click(canvas, app, scene_xy):
    from PyQt6.QtTest import QTest
    view_pos = canvas.mapFromScene(QPointF(*scene_xy))
    QTest.mouseDClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=view_pos)
    app.processEvents()


def test_double_click_emits_box_signal(app):
    canvas = _canvas(app)
    hits = []
    canvas.boxDoubleClicked.connect(hits.append)
    _dbl_click(canvas, app, (20, 20))
    assert hits == [0]
    assert canvas.selected == 0


def test_double_click_empty_clears_selection(app):
    canvas = _canvas(app)
    cleared = []
    canvas.emptyClicked.connect(lambda: cleared.append(True))
    canvas.set_selected(1)
    _dbl_click(canvas, app, (95, 5))
    assert cleared == [True]
    assert canvas.selected == -1


def test_context_menu_requests_actions_for_box(app):
    canvas = _canvas(app)
    requests = []
    canvas.boxMenuRequested.connect(lambda i, p: requests.append(i))
    scene_pos = canvas.mapFromScene(QPointF(70, 70))
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, scene_pos,
                              canvas.mapToGlobal(scene_pos))
    canvas.contextMenuEvent(event)
    app.processEvents()
    assert requests == [1]
    assert canvas.selected == 1


def test_context_menu_outside_boxes_is_ignored(app):
    canvas = _canvas(app)
    requests = []
    canvas.boxMenuRequested.connect(lambda i, p: requests.append(i))
    scene_pos = canvas.mapFromScene(QPointF(95, 5))
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, scene_pos,
                              canvas.mapToGlobal(scene_pos))
    canvas.contextMenuEvent(event)
    app.processEvents()
    assert requests == []


def test_hit_test_prefers_topmost_box(app):
    canvas = _canvas(app)
    canvas.set_boxes([Box(x=0, y=0, w=50, h=50, alive=True),
                      Box(x=0, y=0, w=50, h=50, alive=False)], -1)
    assert canvas._hit_test(QPointF(25, 25)) == 1


def _wheel(canvas, app, dy, times=1):
    from PyQt6.QtCore import QPoint
    from PyQt6.QtGui import QWheelEvent
    for _ in range(times):
        pos = QPointF(canvas.viewport().rect().center())
        event = QWheelEvent(pos, QPointF(canvas.viewport().mapToGlobal(pos.toPoint())),
                            QPoint(0, 0), QPoint(0, dy), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(canvas.viewport(), event)
        app.processEvents()


def test_wheel_zooms_without_the_fit_button(app):
    """The wheel alone must reach both extremes; a viewport resize must not undo it."""
    canvas = _canvas(app)
    canvas.fit_manually()
    fitted = canvas.transform().m11()
    _wheel(canvas, app, -120, 12)          # zoom out
    zoomed_out = canvas.transform().m11()
    assert zoomed_out < fitted * 0.5       # well beyond the fitted view
    canvas.resize(460, 400)                # scrollbars / dock change: viewport resize
    app.processEvents()
    assert canvas.transform().m11() == pytest.approx(zoomed_out, rel=0.02)
    _wheel(canvas, app, 120, 40)           # zoom in, far past 1:1
    assert canvas.transform().m11() > 1.0
    assert canvas._user_view is True
