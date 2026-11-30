# -*- coding: utf-8 -*-
"""Post-hoc correction of the daily survival series.

Biological constraint: a nematode that died cannot come back, so the daily
survival **count** must be monotonically non-increasing over time
("\u540e\u671f\u53ea\u80fd\u8d8a\u6765\u8d8a\u5c11").

Three correction modes are provided:

``isotonic`` (alias ``monotone``, default)
    Least-squares isotonic regression under a non-increasing constraint,
    solved with the pool-adjacent-violators algorithm (PAVA).  This is the
    canonical projection of a noisy series onto the set of non-increasing
    sequences: it removes the *statistically inconsistent* rises while
    keeping every observation as close as possible to its measurement.
    Preferred for the paper because it is a standard, citable estimator and
    it does not over-react to a single low measurement.

``peak``
    Direct port of the curve-repair stage of the reference ``ReadDB`` routine:
    every rise is bridged by linear interpolation down to the first later day
    that is lower (if none exists the tail is clamped), followed by a
    running-minimum pass.  This is what the reference application does.  It is very
    aggressive: one early under-count drags the whole remaining curve down.

``readdb``
    ``peak`` plus the Base/Mid date semantics of the reference date pickers:

    * trough removal on ``[Base, Mid]`` (no dips inside that window),
    * flattening of ``[0, Base]`` to the value observed on ``Base``.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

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


# --------------------------------------------------------------------------- #
# isotonic regression (non-increasing)
# --------------------------------------------------------------------------- #
@cython.locals(i=cython.int, k=cython.int)
def _pava_non_increasing(values: Sequence[float]) -> List[float]:
    """Pool-adjacent-violators for a non-increasing fit (least squares)."""
    blocks: List[List[float]] = []   # [value, weight, start, end]
    ys = [float(x) for x in values]
    for i, y in enumerate(ys):
        blocks.append([y, 1.0, i, i])
        # a violation is "previous block smaller than current block"
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, w2, s2, e2 = blocks.pop()
            v1, w1, s1, e1 = blocks.pop()
            w = w1 + w2
            blocks.append([(v1 * w1 + v2 * w2) / w, w, s1, e2])

    out = [0.0] * len(ys)
    for v, _w, s, e in blocks:
        for k in range(int(s), int(e) + 1):
            out[k] = v
    return out


def isotonic(values: Sequence[int], digits: int = 1) -> List[float]:
    """Non-increasing least-squares fit, rounded to ``digits`` decimals."""
    return [round(v, digits) for v in _pava_non_increasing(values)]


# --------------------------------------------------------------------------- #
# ReadDB-style peak / trough repair
# --------------------------------------------------------------------------- #
@cython.locals(i=cython.int, n=cython.int)
def _running_min(values: List[int]) -> List[int]:
    for i in range(1, len(values)):
        if values[i] > values[i - 1]:
            values[i] = values[i - 1]
    return values


@cython.locals(i=cython.int, k=cython.int, n=cython.int, span=cython.int)
def remove_peaks(values: Sequence[int]) -> List[int]:
    """Bridge every rise by linear interpolation; enforce non-increasing."""
    v = [int(x) for x in values]
    n = len(v)
    if n < 2:
        return v

    i = 0
    while i < n - 1:
        if v[i + 1] <= v[i]:
            i += 1
            continue

        target = None
        for k in range(i + 1, n):
            if v[k] < v[i]:
                target = k
                break

        if target is None:
            for k in range(i + 1, n):
                v[k] = v[i]
            break

        span = target - i
        if span <= 1:
            i += 1
            continue

        drop = v[i] - v[target]
        for off in range(1, span):
            v[i + off] = int(math.floor(v[i] - drop * off / span))
        i += 1

    return _running_min(v)


@cython.locals(i=cython.int, k=cython.int, n=cython.int, span=cython.int)
def remove_troughs(values: Sequence[int]) -> List[int]:
    """Lift dips by interpolating upwards (mirror of :func:`remove_peaks`)."""
    v = [int(x) for x in values]
    n = len(v)
    if n < 2:
        return v

    i = n - 1
    while i > 0:
        if v[i - 1] >= v[i]:
            i -= 1
            continue

        target = None
        for k in range(i - 1, -1, -1):
            if v[k] > v[i]:
                target = k
                break

        if target is None:
            for k in range(0, i):
                v[k] = v[i]
            break

        span = i - target
        if span <= 1:
            i -= 1
            continue

        rise = v[target] - v[i]
        for off in range(1, span):
            v[i - off] = int(math.ceil(v[i] + rise * off / span))
        i -= 1

    return _running_min(v)


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
def correct_series(values: Sequence[int], mode: str = "isotonic",
                   base_index: Optional[int] = None,
                   mid_index: Optional[int] = None) -> List[float]:
    """Return the corrected, non-increasing survival counts.

    ``mode``: ``isotonic`` / ``monotone`` (PAVA, default), ``peak`` (reference
    port) or ``readdb`` (reference port + Base/Mid semantics).  ``None``
    disables it.
    """
    if mode in (None, "", "none", "off"):
        return [float(x) for x in values]

    mode = str(mode).lower()
    if mode in ("isotonic", "monotone", "iso", "pava"):
        return isotonic(values)

    v = remove_peaks(values)
    if mode != "readdb" or base_index is None or mid_index is None:
        return [float(x) for x in v]

    lo, hi = sorted((max(0, base_index), min(len(v) - 1, mid_index)))
    if hi > lo:
        v[lo:hi + 1] = remove_troughs(v[lo:hi + 1])

    if 0 < base_index < len(v):
        base_value = v[base_index]
        for k in range(0, base_index):
            v[k] = base_value

    return [float(x) for x in remove_peaks(v)]
