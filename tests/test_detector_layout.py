# -*- coding: utf-8 -*-
"""Detector head compatibility: a one-class export must decode like a four-class one.

The shipped weight files are not interchangeable: ``best.onnx`` is a YOLOv5-style
four-class head ``[1, 25200, 9]``, ``y11n-e10.onnx`` a YOLO11 one-class head
``[1, 5, 8400]``. Reading the second with the first's assumptions produced zero
detections on every frame, which then emptied the operator's boxes.
"""
import numpy as np
import pytest

from py_ablation.detector import YoloOnnxDetector


class _Meta:
    def __init__(self, names=None):
        self.custom_metadata_map = {} if names is None else {"names": repr(names)}


class _Sess:
    def __init__(self, shape, names=None):
        self._shape = shape
        self._meta = _Meta(names)

    def get_outputs(self):
        class _O:
            def __init__(self, shape):
                self.shape = shape

        return [_O(self._shape)]

    def get_modelmeta(self):
        return self._meta


def _detector(shape, names=None, fallback=4):
    """A detector without any ONNX session: only the head geometry matters here."""
    det = YoloOnnxDetector.__new__(YoloOnnxDetector)
    det.session = _Sess(shape, names)
    det.num_classes = det._class_count(list(shape), fallback)
    det.conf = 0.5
    det.iou = 0.25
    det.input_size = 640
    det.channels_last = det._infer_layout(list(shape), det.num_classes)
    return det


@pytest.mark.parametrize("names,expected", [
    ({0: "elegans"}, 1),
    ({0: "ELegans", 1: "Bubble", 2: "Rings", 3: "Mildew"}, 4),
])
def test_class_count_comes_from_the_file(names, expected):
    det = _detector([1, 4 + expected, 8400], names)
    assert det.num_classes == expected


def test_class_count_falls_back_to_shape_without_metadata():
    # a one-class YOLO11 export written without a ``names`` field
    assert _detector([1, 5, 8400], None).num_classes == 1


def test_one_class_head_is_read_channels_first():
    det = _detector([1, 5, 8400], {0: "elegans"})
    pred = np.zeros((5, 8400), dtype=np.float32)
    out = det._normalise_pred(pred)
    assert out.shape == (8400, 5)


def test_four_class_v5_head_stays_channels_last():
    det = _detector([1, 25200, 9], {0: "ELegans", 1: "Bubble", 2: "Rings", 3: "Mildew"})
    pred = np.zeros((25200, 9), dtype=np.float32)
    assert det._normalise_pred(pred).shape == (25200, 9)
