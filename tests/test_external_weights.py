# -*- coding: utf-8 -*-
"""Weights may live outside the release folder; the choice must survive a restart."""
from __future__ import annotations

import os

import pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_external_weights_are_offered_after_restart(app, tmp_path):
    from py_reviewer.main_window import MainWindow

    external = tmp_path / "elsewhere" / "custom_best.onnx"
    external.parent.mkdir(parents=True, exist_ok=True)
    external.write_bytes(b"onnx")

    first = MainWindow(str(tmp_path))
    try:
        first._remember_model(str(external))
    finally:
        first.close()

    second = MainWindow(str(tmp_path))
    try:
        data = [second.combo_model.itemData(i) for i in range(second.combo_model.count())]
        assert str(external) in [os.path.normpath(str(d)) for d in data if d]
    finally:
        second.close()


def test_missing_external_weights_do_not_break_the_picker(app, tmp_path):
    from py_reviewer.main_window import MainWindow

    gone = tmp_path / "gone.onnx"
    gone.write_bytes(b"onnx")

    window = MainWindow(str(tmp_path))
    try:
        window._remember_model(str(gone))
        gone.unlink()
        window._sync_models()
        data = [str(d) for d in (window.combo_model.itemData(i)
                                 for i in range(window.combo_model.count())) if d]
        assert str(gone) not in data
        assert window.combo_model.count() >= 1
    finally:
        window.close()


def test_recent_list_is_capped_and_deduplicated(app, tmp_path):
    from py_reviewer.main_window import MainWindow

    window = MainWindow(str(tmp_path))
    try:
        p = tmp_path / "one.onnx"
        p.write_bytes(b"onnx")
        window._remember_model(str(p))
        window._remember_model(str(p))
        recent = window._recent_models()
        assert recent.count(str(p)) == 1
        for i in range(10):
            extra = tmp_path / f"m{i}.onnx"
            extra.write_bytes(b"onnx")
            window._remember_model(str(extra))
        assert len(window._recent_models()) == 8
    finally:
        window.close()
