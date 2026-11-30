# -*- coding: utf-8 -*-
"""Memory housekeeping: an idle window must not keep the batch's ONNX arenas resident."""
from __future__ import annotations

import os

import pytest

from py_reviewer.engine import Engine, release_memory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_engine_close_drops_the_session():
    engine = Engine(ROOT)
    engine._detector = object()          # stand-in: close must drop whatever is cached
    engine._det_key = ("m", 0.5, 0.2)
    engine.close()
    assert engine._detector is None
    assert engine._det_key is None
    engine.close()                        # idempotent: a second close is harmless


def test_release_memory_reports_a_non_negative_drop():
    freed = release_memory()
    assert isinstance(freed, int)
    assert freed >= 0


@pytest.mark.skipif(os.name != "nt", reason="EmptyWorkingSet is Windows-only")
def test_release_memory_runs_on_windows():
    assert release_memory() >= 0
