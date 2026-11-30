# -*- coding: utf-8 -*-
"""YOLO ONNX detector shared by every ablation variant.

Supports the two export layouts used by the project:

* ``best.onnx``    YOLOv5 layout  -> ``[1, 25200, 5 + nc]``  (xywh, obj, cls)
* ``best11.onnx``  YOLOv8/11 layout -> ``[1, 4 + nc, 8400]`` (xywh, cls)

Both outputs are already sigmoid-activated and expressed in pixels of the
letterboxed 640x640 input, which is the coordinate space both detector runtimes
expect (the reference C# ``Yolov5Net`` scorer letterboxes onto a black canvas
instead of stretching).
"""
from __future__ import annotations

import cv2
import numpy as np

try:                 # type hints for the compiled build; ignored by plain CPython
    import cython
except ImportError:  # pragma: no cover
    class _CyShim:
        int = object
        double = object

        @staticmethod
        def locals(**kwargs):
            return lambda func: func

    cython = _CyShim()

from .vision import letterbox


CLASS_NAMES = ("Elegans", "Mildew", "Bubble", "Rings")

# a crop this flat is empty agar, not an animal: both limits must be met
FLAT_RANGE = 8.0     # p95 - p5 of the crop, grey levels
FLAT_STD = 3.0       # grey-level standard deviation


class YoloOnnxDetector:
    def __init__(self, model_path: str, conf: float = 0.5, iou: float = 0.20,
                 input_size: int = 640, num_classes: int = 4,
                 providers=None, intra_threads: int = 0):
        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_threads and intra_threads > 0:
            sess_options.intra_op_num_threads = intra_threads
            sess_options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        shape = self.session.get_outputs()[0].shape
        self.num_classes = self._class_count(shape, num_classes)
        self.conf = conf
        self.iou = iou
        self.input_size = input_size
        # ``[1, N, 5+nc]`` -> channels last (YOLOv5); ``[1, 4+nc, N]`` -> channels first.
        self.channels_last = self._infer_layout(shape, self.num_classes)

    def _class_count(self, shape, fallback: int) -> int:
        """How many classes the export really carries — read from the file, not assumed.

        The weights shipped differ: the four-class dish model (ELegans/Bubble/Rings/Mildew)
        and the one-class animal model (elegans, 2448x2048 set). Assuming four classes for a
        one-class export made the score/class channels line up on nothing, and every animal
        was quietly dropped — an empty detection that then wiped the operator's boxes. So the
        class count comes from the model's own ``names`` metadata, and the output shape is
        only used when that metadata is missing.
        """
        try:
            names = self.session.get_modelmeta().custom_metadata_map.get("names")
            if names:
                import ast
                parsed = ast.literal_eval(names)
                if isinstance(parsed, dict) and parsed:
                    return len(parsed)
                if isinstance(parsed, (list, tuple)) and parsed:
                    return len(parsed)
        except Exception:      # noqa: BLE001 - metadata is a nicety, not a requirement
            pass
        dims = [d for d in shape if isinstance(d, int)]
        if len(dims) >= 3:
            small = min(dims[1], dims[2])      # the channel axis, never the anchor axis
            if small in (4 + fallback, 5 + fallback):
                return fallback
            if 5 <= small <= 32:
                return small - 4               # a v8/v11 head: 4 box channels, no objectness
        return fallback

    @staticmethod
    def _infer_layout(shape, num_classes: int) -> bool:
        """True when the output is ``[1, N, 5+nc]`` (YOLOv5), False for ``[1, 4+nc, N]``."""
        dims = [d for d in shape if isinstance(d, int)]
        if len(dims) >= 3:
            if dims[1] in (5 + num_classes, 4 + num_classes):
                return False          # channels first: [1, C, N]
            if dims[2] in (5 + num_classes, 4 + num_classes):
                return True           # channels last:  [1, N, C]
        return True

    def _normalise_pred(self, pred: np.ndarray) -> np.ndarray:
        """Return the raw head as ``(N, C)`` whatever the export layout was.

        The channel axis is the short one: 5 rows for a one-class export, 8 or 9 for the
        four-class dish model, thousands for the anchor axis. Deciding by size instead of by
        a fixed assumption is what lets a one-class weight file work at all.
        """
        c5, c4 = 5 + self.num_classes, 4 + self.num_classes
        short = min(c5, c4)
        if pred.shape[0] != short and pred.shape[1] != short:
            if pred.shape[0] < pred.shape[1]:
                pred = pred.T
        elif pred.shape[0] in (c5, c4) and pred.shape[1] not in (c5, c4):
            pred = pred.T
        elif not self.channels_last and pred.shape[1] not in (c5, c4):
            pred = pred.T
        return pred

    @cython.locals(k=cython.int, n=cython.int)
    def detect(self, bgr: np.ndarray) -> np.ndarray:
        """Return an (N, 6) array of ``x1, y1, x2, y2, score, class_id``."""
        canvas, gain, pad_x, pad_y = letterbox(bgr, self.input_size)
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]

        raw = self.session.run([self.output_name], {self.input_name: blob})[0]
        pred = self._normalise_pred(raw[0] if raw.ndim == 3 else raw)
        if pred.shape[1] == (4 + self.num_classes):
            # YOLOv8/11: no objectness term — only when the channel count says so exactly,
            # otherwise a v5 head with an unexpected class count would lose its objectness
            boxes_cxcywh = pred[:, :4]
            scores_all = pred[:, 4:]
            class_ids = scores_all.argmax(axis=1)
            scores = scores_all[np.arange(len(class_ids)), class_ids]
            is_v5 = False
        else:
            boxes_cxcywh = pred[:, :4]
            obj = pred[:, 4]
            scores_all = pred[:, 5:5 + self.num_classes]
            class_ids = scores_all.argmax(axis=1)
            scores = obj * scores_all[np.arange(len(class_ids)), class_ids]
            is_v5 = True

        keep = scores >= self.conf
        if not np.any(keep):
            return np.zeros((0, 6), dtype=np.float32)

        boxes_cxcywh = boxes_cxcywh[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]

        # undo the letterbox: 640 canvas pixels -> original image pixels
        # (single gain for both axes, then remove the centring pad)
        cx, cy, bw, bh = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
        x1 = (cx - bw / 2.0 - pad_x) / gain
        y1 = (cy - bh / 2.0 - pad_y) / gain
        boxes_xywh = np.stack([x1, y1, bw / gain, bh / gain], axis=1)

        h, w = bgr.shape[:2]
        idxs = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), scores.tolist(), self.conf, self.iou)
        if len(idxs) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        idxs = np.asarray(idxs).ravel()

        out = np.zeros((len(idxs), 6), dtype=np.float32)
        for k, i in enumerate(idxs):
            bx, by, bw_, bh_ = boxes_xywh[i]
            x1_ = float(np.clip(bx, 0, w - 1))
            y1_ = float(np.clip(by, 0, h - 1))
            x2_ = float(np.clip(bx + bw_, x1_ + 1, w))
            y2_ = float(np.clip(by + bh_, y1_ + 1, h))
            out[k] = (x1_, y1_, x2_, y2_, float(scores[i]), float(class_ids[i]))
        return out

    # ------------------------------------------------------------------ filters
    @staticmethod
    def _is_bubble(gray: np.ndarray, box, conf: float) -> bool:
        """Port of the reference ``IsBubbleCandidate`` filter.

        Real nematodes are elongated (aspect >= 1.4 at high confidence);
        Petri bubbles are near-square and bright in the centre.
        """
        x, y, w, h = [int(round(v)) for v in box]
        if w < 1 or h < 1:
            return True
        ratio = max(w, h) / min(w, h)
        if ratio >= (1.4 if conf >= 0.7 else 1.7):
            return False
        if conf < 0.7:
            return True

        height, width = gray.shape[:2]
        rx, ry = max(0, x), max(0, y)
        rw, rh = min(w, width - rx), min(h, height - ry)
        if rw < 8 or rh < 8:
            return True
        roi = gray[ry:ry + rh, rx:rx + rw]
        cx, cy = rw // 4, rh // 4
        cw, ch = rw - cx * 2, rh - cy * 2
        if cw < 2 or ch < 2:
            return True
        center = roi[cy:cy + ch, cx:cx + cw]
        if center.size <= 1:
            return True
        center_mean = float(center.mean())
        all_mean = float(roi.mean())
        total_pix = float(rw * rh)
        center_pix = float(center.size)
        ring_pix = total_pix - center_pix
        if ring_pix <= 1:
            return True
        ring_mean = (all_mean * total_pix - center_mean * center_pix) / ring_pix
        if ring_mean <= 1e-6:
            return True
        return (center_mean / ring_mean) >= 1.0

    @staticmethod
    def _is_flat(gray: np.ndarray, box) -> bool:
        """Reject a box that sits on a featureless patch of the plate.

        On an empty dish the network occasionally fires on bare, evenly lit agar: the
        crop then has almost no tonal range at all. Real animals, even faint and
        out-of-focus ones, always carry a much wider range, so only near-uniform
        crops are dropped, and only when *both* the range and the spread are tiny.
        """
        x, y, w, h = [int(round(v)) for v in box]
        if w < 4 or h < 4:
            return True
        height, width = gray.shape[:2]
        inset = max(1, min(2, min(w, h) // 8))
        x0, y0 = max(0, x + inset), max(0, y + inset)
        x1, y1 = min(width, x + w - inset), min(height, y + h - inset)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return True
        crop = gray[y0:y1, x0:x1]
        p5, p95 = np.percentile(crop, (5, 95))
        std = float(crop.std())
        return (float(p95) - float(p5)) < FLAT_RANGE and std < FLAT_STD

    def detect_elegans(self, bgr: np.ndarray, bubble_filter: bool = True,
                       size_filter: bool = True, expand: float = 0.0) -> np.ndarray:
        """Detect, keep class ``Elegans``, then apply the bubble / size filters.

        ``expand`` grows every surviving box outward around its own centre by that
        fraction of its size (0.08 = 8 %), which keeps the head and tail of a faint
        animal inside the frame; the growth is outward only and clamped to the image.

        Returns an (N, 5) array of ``x, y, w, h, score`` in original pixels.
        """
        dets = self.detect(bgr)
        if len(dets) == 0:
            return np.zeros((0, 5), dtype=np.float32)

        dets = dets[(dets[:, 5] == 0) & (dets[:, 4] > 0.5)]
        if len(dets) == 0:
            return np.zeros((0, 5), dtype=np.float32)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        boxes = np.stack([
            dets[:, 0],
            dets[:, 1],
            dets[:, 2] - dets[:, 0],
            dets[:, 3] - dets[:, 1],
        ], axis=1)

        if bubble_filter:
            keep = [i for i in range(len(boxes))
                    if not self._is_bubble(gray, boxes[i], float(dets[i, 4]))]
        else:
            keep = list(range(len(boxes)))
        if not keep:
            return np.zeros((0, 5), dtype=np.float32)
        boxes, scores = boxes[keep], dets[keep, 4]

        # an empty dish must stay empty: drop boxes that sit on bare agar
        keep = [i for i in range(len(boxes)) if not self._is_flat(gray, boxes[i])]
        boxes, scores = boxes[keep], scores[keep]
        if len(boxes) == 0:
            return np.zeros((0, 5), dtype=np.float32)

        if size_filter and len(boxes) >= 3:
            avg_w = float(np.mean(boxes[:, 2]))
            avg_h = float(np.mean(boxes[:, 3]))
            keep = [i for i in range(len(boxes))
                    if boxes[i, 2] < avg_w * 2 and boxes[i, 3] < avg_h * 2]
            boxes, scores = boxes[keep], scores[keep]

        if len(boxes) == 0:
            return np.zeros((0, 5), dtype=np.float32)

        if expand and expand > 0:
            h, w = bgr.shape[:2]
            cx = boxes[:, 0] + boxes[:, 2] / 2.0
            cy = boxes[:, 1] + boxes[:, 3] / 2.0
            boxes[:, 2] *= (1.0 + expand)
            boxes[:, 3] *= (1.0 + expand)
            x1 = np.clip(cx - boxes[:, 2] / 2.0, 0, w - 1)
            y1 = np.clip(cy - boxes[:, 3] / 2.0, 0, h - 1)
            x2 = np.clip(cx + boxes[:, 2] / 2.0, 1, w)
            y2 = np.clip(cy + boxes[:, 3] / 2.0, 1, h)
            boxes[:, 0], boxes[:, 1] = x1, y1
            boxes[:, 2], boxes[:, 3] = x2 - x1, y2 - y1
        return np.concatenate([boxes, scores[:, None]], axis=1).astype(np.float32)
