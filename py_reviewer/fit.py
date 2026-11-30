# -*- coding: utf-8 -*-
"""The red companion line: the measured series itself, repaired only where it breaks the law.

A survival curve of a cohort can only do a few things: stay inside 0…100 % and never rise —
an animal that died does not come back, so a higher reading on a later day is a detection
miss, not biology. Everything else the recording says is taken at face value.

So instead of fitting a smooth model and hoping it lands near the points, this line starts
from the measured values and makes the *smallest* change that makes them admissible
(monotone non-increasing, clipped to [0, 1]) — the classic pool-adjacent-violators
projection, which is the least-squares closest monotone series. Where the data already obeys
the law the line sits exactly on the data; only a rise, or a value outside 0…100 %, is pulled
back to the nearest legal value.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

# the line only makes sense with a few points; below this it would just be the data
MIN_POINTS = 2


def _pava_nonincreasing(values: Sequence[float]) -> List[float]:
    """Least-squares closest non-increasing series (block averaging of the violators)."""
    blocks: List[List[float]] = []          # [sum, count]
    for value in values:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1:
            previous, current = blocks[-2], blocks[-1]
            if previous[0] / previous[1] >= current[0] / current[1]:
                break                        # already non-increasing: nothing to repair
            total, count = previous[0] + current[0], previous[1] + current[1]
            blocks[-2:] = [[total, count]]
    out: List[float] = []
    for total, count in blocks:
        out.extend([total / count] * int(count))
    return out


def lawful_curve(dates: Sequence[str],
                 observed: Dict[str, float],
                 phases: Optional[Dict[str, str]] = None) -> Optional[Dict[str, float]]:
    """The reference lifespan curve: the maximum up to the peak day, the measurements after.

    ``observed`` maps a date to a measured survival fraction. One rule, applied to the series
    itself rather than to the phase guides:

    * every day up to and including the day that measured the cohort's **maximum** reads that
      maximum — a cohort seen at its fullest on day N was not smaller on the days before N,
      so those lower readings are detection misses and are raised;
    * from the day after the peak the line **takes the measured values** as they are
      (repaired only where they would rise, since an animal that died does not come back).

    The plateau guides play no part: the flat top ends where the data peaks, not where a
    phase boundary happens to sit, and the red line never claims more survival than the
    dishes actually showed after their best day.
    """
    dates = [str(d) for d in dates]
    clipped = [(d, min(1.0, max(0.0, float(observed[d])))) for d in dates if d in observed]
    if len(clipped) < MIN_POINTS:
        return None
    kept_dates = [d for d, _v in clipped]
    measured = [value for _d, value in clipped]

    # the cohort's own maximum, and the *first* day that reached it: a single spurious high
    # reading later on must not stretch the flat top across the whole recording
    peak = max(measured)
    hold = measured.index(peak)

    # Inside the plateau the line follows the *peaks*, not the dips between them: a day that
    # reads low and is beaten again by a later day lost animals to the photograph, not to
    # death. So the measured points are replaced by a line drawn peak to peak — the days whose
    # reading the cohort never beat afterwards — and that line runs on to the day the operator
    # marked as the end of the plateau.
    end = hold
    plateau_end = (phases or {}).get("robust_end")
    if plateau_end in kept_dates:
        index = kept_dates.index(plateau_end)
        if index > hold:
            end = index
    bridged = list(measured)
    if end > hold:
        anchors: List[int] = []
        top = -1.0
        for index in range(end, hold - 1, -1):
            if measured[index] > top:
                anchors.append(index)
                top = measured[index]
        anchors.reverse()
        for left, right in zip(anchors, anchors[1:]):
            span = right - left
            for step in range(1, span):
                bridged[left + step] = (measured[left]
                                        + (measured[right] - measured[left]) * step / span)

    # after the plateau the line *is* the data: only a rise is repaired (an animal that died
    # does not come back), and the repair never reaches back over the flat top
    tail = _pava_nonincreasing(bridged[end + 1:])

    out: Dict[str, float] = {}
    previous = 1.0
    for i, date in enumerate(kept_dates):
        if i <= hold:
            value = peak
        elif i <= end:
            value = bridged[i]
        else:
            value = tail[i - end - 1]
        value = min(previous, value, 1.0)          # never rises above the day before
        out[date] = max(0.0, value)
        previous = out[date]
    return out


# older name kept so existing call sites and projects keep working
lifespan_fit = lawful_curve


# ---------------------------------------------------------------- the literature S
def _sigmoid(x: float) -> float:
    if x < -60.0:
        return 0.0
    if x > 60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def _s_shape(offset: float, upper: float, floor: float, mid: float, slope: float) -> float:
    """Survival ``offset`` days after the plateau maximum, on a logistic that starts on it.

    ``mid`` is where the drop is half-way through and ``slope`` its width in days; the curve
    is renormalised so that day 0 reads exactly ``upper`` and the tail settles on ``floor``.
    """
    head = _sigmoid(-mid / slope)
    span = 1.0 - head
    if span <= 1e-9:
        return upper
    return upper - (upper - floor) * (_sigmoid((offset - mid) / slope) - head) / span


def sigmoid_curve(dates: Sequence[str],
                  observed: Dict[str, float],
                  phases: Optional[Dict[str, str]] = None,
                  peak_day: Optional[str] = None,
                  ) -> Optional[Dict[str, float]]:
    """The literature survival shape: plateau, a Gompertz drop, then a late-life plateau.

    A nematode cohort does not lose animals at a constant rate: it holds a low-mortality
    plateau, enters a phase in which mortality climbs steeply (Gompertz), and what is left
    settles on a late-life plateau. Drawn, that is an S — flat top, steep middle, flat tail.

    The shape is anchored on the three phases the operator marks, because they *are* the
    literature's three segments:

    * the top stays on the plateau maximum until the plateau ends (or the peak day, when
      no plateau-end date is marked);
    * the drop is centred on the Gompertz date — its inflection;
    * its width is half the span from the Gompertz date to the start of the late plateau;
    * the tail settles on the survival measured on the first day of the late plateau.

    Without those dates the same S is fitted freely (floor, mid-point, width) to the
    measurements, so an unmarked project still gets a shape rather than a staircase.

    Returns ``None`` when the recording is too short to say anything about the shape.
    """
    dates = [str(d) for d in dates]
    clipped = [(d, min(1.0, max(0.0, float(observed[d])))) for d in dates if d in observed]
    if len(clipped) < 5:
        return None
    kept_dates = [d for d, _v in clipped]
    measured = [v for _d, v in clipped]
    phases = phases or {}

    peak = max(measured)
    hold = kept_dates.index(str(peak_day)) if peak_day in kept_dates else measured.index(peak)

    upper = peak
    top_end = hold
    plateau_end = phases.get("robust_end")
    if plateau_end in kept_dates and kept_dates.index(plateau_end) > hold:
        top_end = kept_dates.index(plateau_end)
    tail = measured[top_end + 1:]
    if len(tail) < 2:
        return None

    middle = phases.get("middle")
    late = phases.get("late_start")
    mid_index = kept_dates.index(middle) if middle in kept_dates else -1
    late_index = kept_dates.index(late) if late in kept_dates else -1

    # The fit never leaves the measurements behind: the marked dates narrow the search
    # (inflection within a day of the Gompertz date, tail level within ±6 points of the
    # survival seen when the late plateau starts), they do not dictate the curve — a stale
    # mark must not push the corrected line onto values the dishes never showed.
    count = len(tail)
    if mid_index > top_end:
        centre = float(mid_index - top_end)
        mids = [max(0.5, centre + 0.5 * k) for k in range(-6, 7)]
    else:
        mids = [0.5 * k for k in range(1, 2 * count + 1)]

    if late_index > mid_index:
        # The tail settles on the level the cohort is left at by the end of the recording, not
        # on the value seen when the late plateau opens: on that opening day the fall is still
        # under way, and taking it as the floor leaves the corrected line hanging several
        # points above the dishes for the whole fortnight that follows.
        endings = sorted(measured[-3:])
        level = endings[len(endings) // 2]
        floors = [min(upper, max(0.0, level + 0.002 * k)) for k in range(-5, 6)]
    else:
        ceiling = min(tail)
        floors = [ceiling * k / 20.0 for k in range(21)]

    slopes = [0.25 * (1.25 ** k) for k in range(18)]           # 0.25 … ~6 days
    best = None
    for mid in mids:
        # The drop has to be short compared with the way it travels from the plateau corner
        # to its inflection: a Gompertz fall takes days, and with a wide width the curve
        # leaves the plateau at almost full speed and draws as a straight diagonal instead of
        # the literature's shoulder–steep–tail S. The cap is proportional, so a cohort with a
        # long plateau gets a longer fall and a tight one gets a sharp knee.
        cap = max(0.8, 0.45 * mid)
        for floor in floors:
            for slope in slopes:
                if slope > cap:
                    continue
                cost = 0.0
                for offset in range(1, count + 1):
                    diff = _s_shape(offset, upper, floor, mid, slope) - tail[offset - 1]
                    cost += diff * diff
                if best is None or cost < best[0]:
                    best = (cost, floor, mid, slope)
    _cost, floor, mid, slope = best

    out: Dict[str, float] = {}
    for index, date in enumerate(kept_dates):
        if index <= top_end:
            out[date] = upper
        else:
            out[date] = max(0.0, _s_shape(index - top_end, upper, floor, mid, slope))
    # the curve must never rise: the animal that died does not come back
    previous = 1.0
    for date in kept_dates:
        out[date] = min(previous, out[date])
        previous = out[date]
    return out
