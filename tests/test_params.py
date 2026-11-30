# -*- coding: utf-8 -*-
"""Parameter presets: type coercion and file round-trips (no GUI window is built)."""
from __future__ import annotations

import json

import pytest

from py_reviewer.state import DEFAULT_PARAMS
from py_reviewer.main_window import PARAM_TYPES, coerce_param, params_from_payload


def test_param_types_cover_defaults():
    assert set(DEFAULT_PARAMS) == set(PARAM_TYPES)


def test_coerce_param_converts_strings_from_registry():
    assert coerce_param("conf", "0.35") == pytest.approx(0.35)
    assert coerce_param("pad", "6") == 6
    assert coerce_param("heat_threshold", 20.0) == 20
    assert coerce_param("auto_next", "false") is False
    assert coerce_param("auto_next", "1") is True
    assert coerce_param("model", None) == ""


def test_params_from_payload_wrapped_and_bare():
    wrapped = {"app": "NematodeCheck Review", "params": {"conf": 0.4, "pad": 2}}
    got = params_from_payload(wrapped)
    assert got["pad"] == 2
    assert got["conf"] == pytest.approx(0.4)
    assert params_from_payload({"conf": "0.6", "auto_next": "no"}) == {
        "conf": 0.6, "auto_next": False}


def test_params_from_payload_ignores_unknown_and_bad_values():
    payload = {"params": {"conf": "abc", "unknown": 1, "min_frames": "3"}}
    assert params_from_payload(payload) == {"min_frames": 3}
    assert params_from_payload(None) == {}
    assert params_from_payload({"params": "oops"}) == {}


def test_preset_file_round_trip(tmp_path):
    preset = {"app": "NematodeCheck Review",
              "params": dict(DEFAULT_PARAMS, model="best.onnx", conf=0.65, pad=8)}
    path = tmp_path / "nematode_params.json"
    path.write_text(json.dumps(preset, ensure_ascii=False, indent=2), encoding="utf-8")
    loaded = params_from_payload(json.loads(path.read_text(encoding="utf-8")))
    assert loaded["model"] == "best.onnx"
    assert loaded["conf"] == pytest.approx(0.65)
    assert loaded["pad"] == 8
    assert set(loaded) == set(PARAM_TYPES)


def test_parallel_default_is_two_on_a_multicore_box():
    from py_reviewer.main_window import default_parallel
    from py_reviewer.state import DEFAULT_PARAMS
    cores = __import__("os").cpu_count() or 2
    expected = 1 if cores <= 2 else 2
    assert default_parallel() == expected
    assert DEFAULT_PARAMS["parallel"] == expected


def test_default_model_is_best_onnx():
    """The shipped default is Assets/Weights/best.onnx; a stored path is kept when it exists."""
    import os

    from py_reviewer.engine import Engine
    from py_reviewer.main_window import MainWindow

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    weights = os.path.join(root, "Assets", "Weights")
    if not os.path.exists(os.path.join(weights, "best.onnx")):
        pytest.skip("best.onnx is not in the tree")

    class _Stub:
        project_root = root
        engine = Engine(root)

    stub = _Stub()
    assert stub.engine.default_model().endswith("best.onnx")
    assert os.path.basename(stub.engine.list_models()[0]) == "best.onnx"
    assert MainWindow._preferred_model(stub, "").endswith("best.onnx")
    # an older project that names the previous weights keeps working while the file is there
    previous = os.path.join(weights, "best11.onnx")
    if os.path.exists(previous):
        assert MainWindow._preferred_model(stub, previous) == previous
    # an explicit choice of another model is respected, even when this copy cannot see it
    assert MainWindow._preferred_model(stub, "D:/models/my_weights.onnx").endswith(
        "my_weights.onnx")
    # one of our own weights that is missing here falls back to the shipped default
    assert MainWindow._preferred_model(
        stub, "D:/gone/best11.onnx").endswith("best.onnx")

def test_noise_threshold_accepts_auto_zero():
    """T = 0 in the project file means "follow the sharpness", not "off"."""
    from py_reviewer.engine import Engine
    import inspect

    src = inspect.getsource(Engine.classify_task)
    assert "heat_t" in src and "if not heat_t" in src
    from py_ablation.activity import noise_threshold
    assert noise_threshold(164.0) == 9
    assert noise_threshold(220.0) == 12
    assert noise_threshold(None) == 12
    assert noise_threshold(0.0) == 12      # unmeasured dish-day keeps the default

