# -*- coding: utf-8 -*-
"""Python reference implementation of the NematodeCheck survival-count pipeline.

Three ablation variants share one YOLO detection stage and differ only in how an
individual nematode is classified as alive / dead:

(A) ``simple_diff``   simple consecutive-frame differencing inside each box
(B) ``template``      template matching only (CCoeffNormed against reference crop)
(C) ``full_max``      template + heat-map + 2x2 differential, reference = max-count frame
"""

__version__ = "1.1.0"

METHODS = {
    "A": "simple_diff",
    "B": "template",
    "C": "full_max",
}
