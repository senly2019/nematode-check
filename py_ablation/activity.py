# -*- coding: utf-8 -*-
"""Alive / dead classification for the four ablation variants.

Thresholds follow the reference desktop implementation:

======================  ==================================================
constant                value
======================  ==================================================
``TEMPLATE_DEAD``       0.975  (>= -> identical, treated as dead)
``TEMPLATE_ALIVE``      0.9    (<  -> definitely moved, treated as alive)
``DIFF_PIXEL``          12     abs grey difference counted as a change
``DIFF_PIXEL_RATIO``    0.05   share of changed pixels for an "active" frame
``DIFF_FRAME_RATIO``    0.10   share of active frames for an "alive" track
``HEAT_THRESHOLD``      12     nudNoiseThreshold (paper: T)
``HEAT_SENSITIVITY``    0.6    nudSen(6) * 0.1 (default of the ``sensitivity`` parameter)
``HEAT_MIN_AREA``       5      nudMinArea default
======================  ==================================================
"""
from __future__ import annotations

import cv2
import numpy as np

try:                     # the compiled build reads these hints; plain CPython ignores them
    import cython
except ImportError:      # pragma: no cover - only reached without Cython installed
    class _CyShim:
        int = object
        double = object

        @staticmethod
        def locals(**kwargs):
            return lambda func: func

    cython = _CyShim()

TEMPLATE_DEAD = 0.975
TEMPLATE_ALIVE = 0.9

DIFF_PIXEL = 12
DIFF_PIXEL_RATIO = 0.05
DIFF_FRAME_RATIO = 0.10

HEAT_THRESHOLD = 12
HEAT_SENSITIVITY = 0.6
HEAT_MIN_AREA = 5
HEAT_INSET = 2

# --- slender-contour test (port of NematodeDetector.AnalyzeIfSlenderContour) -------
# a whole-dish shift of a couple of pixels leaves a thin ring of "double edge" around
# every animal: the largest difference blob then has a large area but almost no body,
# so a moving dish would be read as a moving worm in every box. Two of the three shape
# tests below identify that ring, which is why the reference implementation drops it.
SLENDER_CIRCULARITY = 0.5      # 4*pi*area/perimeter^2; a circle is 1
SLENDER_ASPECT = 0.3           # min(w/h, h/w); a line is near 0
SLENDER_ECCENTRICITY = 0.8     # fitted ellipse; a line is near 1
SLENDER_VOTES = 2              # of the three above
SLENDER_MIN_AREA = 4.0

# --- faint-animal retry -------------------------------------------------------------
# a thin, low-contrast worm produces grey differences of only a few levels, so the
# absolute cut (T = 12, DIFF_PIXEL = 12) can miss its very real crawl while the crop
# still correlates round 0.98 with the reference frame -- the background dominates the
# correlation, not the animal. When a box is both faint and only "almost identical",
# the heat-map and quadrant stages are repeated with cuts scaled to the contrast the
# box actually has. The retry only ever runs on boxes the plain chain has already
# called dead, so it can raise sensitivity but never lower it.
LOW_CONTRAST = 55.0            # grey levels (p95 - p5) under which a box counts as faint
TEMPLATE_CERTAIN = 0.995       # >= this means the crop really is identical; no retry
TEMPLATE_ADAPTIVE_MIN = 0.960  # below this the crop moved enough to be caught as it is
ADAPTIVE_SCALE = 0.8           # heat cut multiplier for a faint box (T 12 -> 10)
ADAPTIVE_SCALE_FAINT = 0.6     # ... and for a very faint one (T 12 -> 7)
FAINT_CONTRAST = 40.0          # below this the stronger multiplier is used

# --- sharpness -> noise cut ----------------------------------------------------------
# A soft recording loses the high frequencies a crawling worm shows, so a fixed grey cut
# of 12 levels can erase its motion while a crisp recording keeps plenty of noise at the
# same level. The dish-day's sharpness (median Laplacian variance of its frames) is
# therefore used to lower T on soft days and only on soft days: raising T on crisp days
# was measured to turn a real live animal into a dead one, lowering it never did.
SHARP_REF = 220.0              # sharpness of a typical dish-day: above this T stays 12
NOISE_T_MIN = 8                # never trust differences below 8 grey levels


def noise_threshold(sharpness, base: int = HEAT_THRESHOLD) -> int:
    """Noise cut T for a dish-day of the given sharpness (``None`` = keep the default).

    Linear in sharpness, floored at ``NOISE_T_MIN`` and capped at ``base``: a dish-day at
    164 of 220 is measured at T = 9, and a crisp one at 265 still uses 12.
    """
    if sharpness is None or base <= 0:
        return int(base)
    try:
        value = float(sharpness)
    except (TypeError, ValueError):
        return int(base)
    if value <= 0:
        return int(base)
    scaled = base * min(1.0, value / SHARP_REF)
    return int(max(NOISE_T_MIN, min(base, round(scaled))))


def _as_list(seq):
    return [c for c in seq if c is not None and c.size > 0]


@cython.locals(i=cython.int, n=cython.int)
def template_scores(tmpl: np.ndarray, crops) -> list:
    """CCoeffNormed score of the reference crop against each frame crop.

    Template and search window have the same size, so ``matchTemplate`` returns a
    1x1 map and the score is simply its single element.
    """
    scores = []
    tmpl = tmpl.astype(np.float32)
    tmpl_flat = tmpl.std() < 1e-6
    for crop in _as_list(crops):
        if crop.shape != tmpl.shape:
            crop = cv2.resize(crop, (tmpl.shape[1], tmpl.shape[0]))
        crop = crop.astype(np.float32)
        if tmpl_flat or crop.std() < 1e-6:
            scores.append(1.0 if np.array_equal(crop, tmpl) else 0.0)
            continue
        res = cv2.matchTemplate(crop, tmpl, cv2.TM_CCOEFF_NORMED)
        scores.append(float(res[0, 0]))
    return scores


# --------------------------------------------------------------------------- A
def classify_simple_diff(crops, ref_index: int = 0,
                         diff_pixel: int = DIFF_PIXEL) -> dict:
    """(A) Simple frame differencing against a single reference frame.

    Consecutive frames are only ~10 ms apart in these acquisitions (each day and
    column is one high-speed burst inside a single second), so ``|I_t - I_{t-1}|``
    stays far below any usable threshold and every individual would be called
    dead.  The classical background-subtraction form ``|I_t - I_ref|`` over the
    whole burst is used instead: no template, no heat-map, no quadrant voting.

    An individual counts as active when at least ``DIFF_FRAME_RATIO`` of the
    frames change more than ``DIFF_PIXEL_RATIO`` of their pixels.
    """
    frames = [c for c in crops if c is not None and c.size > 0]
    if len(frames) < 2 or not (0 <= ref_index < len(frames)):
        return {"alive": False, "active_frames": 0, "total_pairs": 0, "active_ratio": 0.0}

    ref = frames[ref_index]
    active, total, peak = 0, 0, 0.0
    for idx, cur in enumerate(frames):
        if idx == ref_index or cur.shape != ref.shape:
            continue
        diff = cv2.absdiff(ref, cur)
        ratio = float((diff > diff_pixel).mean())
        peak = max(peak, ratio)
        if ratio >= DIFF_PIXEL_RATIO:
            active += 1
        total += 1
    ratio = active / total if total else 0.0
    return {"alive": bool(total > 0 and ratio >= DIFF_FRAME_RATIO),
            "active_frames": active, "total_pairs": total,
            "active_ratio": ratio, "peak_pixel_ratio": peak}


# --------------------------------------------------------------------------- B
def classify_template_only(scores) -> dict:
    """(B) Template matching only.

    Mirrors the reference early-exit loop: as soon as one frame drops below 0.9 the
    individual is alive; otherwise it stays dead (default in step 17).
    """
    if not scores:
        return {"alive": False, "min_score": None, "n_scores": 0}
    alive = any(s < TEMPLATE_ALIVE for s in scores)
    return {"alive": bool(alive), "min_score": float(min(scores)),
            "n_scores": len(scores)}


# --------------------------------------------------------------------------- C/D
def is_slender_contour(contour) -> bool:
    """Port of ``NematodeDetector.AnalyzeIfSlenderContour``.

    Two of the three shape votes must say "line" for the blob to be treated as camera
    jitter instead of an animal: circularity < 0.5, normalised aspect ratio < 0.3,
    fitted-ellipse eccentricity > 0.8.
    """
    if contour is None or len(contour) < 3:
        return False
    area = float(cv2.contourArea(contour))
    if area < SLENDER_MIN_AREA:
        return False
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter <= 0:
        return False
    circularity = (4.0 * np.pi * area) / (perimeter * perimeter)

    _x, _y, width, height = cv2.boundingRect(contour)
    if width > 0 and height > 0:
        raw = width / height
        aspect = min(raw, 1.0 / raw)
    else:
        aspect = 0.0

    try:
        (_c, sz, _a) = cv2.fitEllipse(contour)
        major, minor = max(sz), min(sz)
        eccentricity = 1.0 if major <= 0 else float(
            np.sqrt(max(0.0, 1.0 - (minor / major) ** 2)))
    except cv2.error:
        eccentricity = 1.0

    votes = int(circularity < SLENDER_CIRCULARITY) + int(aspect < SLENDER_ASPECT) \
        + int(eccentricity > SLENDER_ECCENTRICITY)
    return votes >= SLENDER_VOTES


@cython.locals(b=cython.int, i=cython.int, valid=cython.int, height=cython.int, width=cython.int)
def _heatmap_active(crops, base_indices, cmp_indices, min_area_mult: int = 1,
                    heat_threshold: int = HEAT_THRESHOLD,
                    sensitivity: float = HEAT_SENSITIVITY):
    """Accumulated grey-difference heat-map check (port of DetectNematodeActivity*).

    ``heat_threshold`` is the noise threshold T: the per-pixel grey difference is
    zeroed before accumulation (``cv2.threshold(diff, t, 255,
    cv2.THRESH_TOZERO)``).

    ``sensitivity`` (0.1-1.0, the desktop ``nudSen`` 1-10 divided by ten) sets the
    binary cut on the accumulated map: ``cut = 255 * (1 - sensitivity)``, so a
    higher value lowers the cut and makes faint motion count as activity.
    """
    frames = _as_list(crops)
    if len(frames) < 2:
        return False, 0.0
    height, width = frames[0].shape[:2]
    acc = np.zeros((height, width), dtype=np.float32)
    valid = 0

    for b in base_indices:
        if not (0 <= b < len(frames)):
            continue
        base = frames[b]
        for i in cmp_indices:
            if not (0 <= i < len(frames)):
                continue
            cur = frames[i]
            if cur.shape != base.shape:
                continue
            diff = cv2.absdiff(base, cur).astype(np.float32)
            diff[diff <= heat_threshold] = 0.0
            acc += diff
            valid += 1
    if valid == 0:
        return False, 0.0

    peak = float(acc.max())
    norm = (acc * (255.0 / peak)).astype(np.uint8) if peak > 0 else acc.astype(np.uint8)
    change_threshold = int(255 * (1.0 - sensitivity))
    mask = (norm > change_threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, 0.0
    biggest = max(contours, key=cv2.contourArea)
    max_area = float(cv2.contourArea(biggest))
    if max_area < HEAT_MIN_AREA * min_area_mult:
        return False, max_area
    # a slender blob is the double edge left by a dish-wide shift, not a moving animal
    return (not is_slender_contour(biggest)), max_area


@cython.locals(idx=cython.int, qy=cython.int, qx=cython.int, frame_count=cython.int,
               y0=cython.int, x0=cython.int, half_h=cython.int, half_w=cython.int,
               inner_w=cython.int, inner_h=cython.int)
def _differential_quadrant(crops, base_index: int,
                           diff_pixel: int = DIFF_PIXEL) -> dict:
    """Port of ``NematodeActivityDifferential.Determine`` (2x2 quadrant voting).

    Returns ``{"dead": bool, ...}``; ``dead=True`` means no quadrant ever showed
    significant change.
    """
    frames = _as_list(crops)
    if len(frames) < 2 or not (0 <= base_index < len(frames)):
        return {"dead": True, "reason": "insufficient_frames"}

    base = frames[base_index]
    height, width = base.shape[:2]
    inner_w, inner_h = width - HEAT_INSET * 2, height - HEAT_INSET * 2
    if inner_w < 8 or inner_h < 8:
        return {"dead": True, "reason": "crop_too_small"}
    half_w, half_h = inner_w // 2, inner_h // 2
    if half_w < 4 or half_h < 4:
        return {"dead": True, "reason": "quadrant_too_small"}

    active = np.zeros((2, 2), dtype=np.float64)
    frame_count = 0
    for idx, cur in enumerate(frames):
        if idx == base_index or cur.shape != base.shape:
            continue
        diff = cv2.absdiff(base, cur)
        for qy in range(2):
            for qx in range(2):
                y0 = HEAT_INSET + qy * half_h
                x0 = HEAT_INSET + qx * half_w
                roi = diff[y0:y0 + half_h, x0:x0 + half_w]
                if roi.size == 0:
                    continue
                if float((roi > diff_pixel).mean()) >= DIFF_PIXEL_RATIO:
                    active[qy, qx] += 1
        frame_count += 1

    if frame_count == 0:
        return {"dead": True, "reason": "no_comparison_frames"}
    ratios = active / frame_count
    dead = bool((ratios < DIFF_FRAME_RATIO).all())
    return {"dead": dead, "active_frame_ratio": float(ratios.max()),
            "frame_count": frame_count}


def classify_full(crops, base_index: int,
                  heat_threshold: int = HEAT_THRESHOLD,
                  sensitivity: float = HEAT_SENSITIVITY) -> dict:
    """(C) Full chain: template -> three heat-maps -> quadrant differential.

    The noise threshold ``heat_threshold`` (paper: T) governs the heat-map
    accumulation stages; ``sensitivity`` (paper: S, the desktop ``nudSen``) sets
    the binary cut applied to the accumulated map, so the two act at different
    points of the same stage. The quadrant differential rescue stage keeps its own
    constant ``DIFF_PIXEL`` (``DIFF_PIXEL_THRESHOLD`` in the reference
    implementation), which is independent of both.
    """
    frames = _as_list(crops)
    if len(frames) < 2 or not (0 <= base_index < len(frames)):
        return {"alive": False, "stage": "insufficient_frames"}

    scores = template_scores(frames[base_index], frames)
    min_score = min(scores) if scores else None

    # stage 1: template matching, early exit on a definite move
    if scores and min_score < TEMPLATE_ALIVE:
        return {"alive": True, "stage": "template", "min_score": float(min_score)}

    # stage 2: three heat-map variants (half / bigger / smaller)
    n = len(frames)
    half_active, half_area = _heatmap_active(
        frames, range(0, n // 2), range(n // 2, n - 1), min_area_mult=3,
        heat_threshold=heat_threshold, sensitivity=sensitivity)
    if half_active:
        return {"alive": True, "stage": "heatmap_half", "min_score": float(min_score),
                "heat_area": half_area}

    bigger_active, bigger_area = _heatmap_active(
        frames, [0], range(1, n), heat_threshold=heat_threshold,
        sensitivity=sensitivity)
    if bigger_active:
        return {"alive": True, "stage": "heatmap_bigger", "min_score": float(min_score),
                "heat_area": bigger_area}

    smaller_active, smaller_area = _heatmap_active(
        frames, [n - 1], range(n - 2, -1, -1), heat_threshold=heat_threshold,
        sensitivity=sensitivity)
    if smaller_active:
        return {"alive": True, "stage": "heatmap_smaller", "min_score": float(min_score),
                "heat_area": smaller_area}

    # stage 3: 2x2 quadrant differential rescue (DIFF_PIXEL, independent of T)
    quad = _differential_quadrant(frames, base_index)
    if not quad["dead"]:
        return {"alive": True, "stage": "differential", "min_score": float(min_score),
                **quad}

    # stage 4: faint-animal retry, only for a box the chain has already called dead
    retry = _retry_faint(frames, base_index, min_score, heat_threshold, sensitivity)
    if retry is not None:
        if retry["alive"]:
            return {"alive": True, "stage": "adaptive_low_contrast",
                    "min_score": float(min_score), **retry}
        quad = retry

    return {"alive": False, "stage": "dead_default", "min_score": float(min_score), **quad}


def _retry_faint(frames, base_index: int, min_score,
                 heat_threshold: int, sensitivity: float):
    """Repeat stages 2-3 with cuts scaled to the box contrast; None when it does not apply.

    ``frames`` are the registered crops of one animal, ``min_score`` its weakest
    template correlation. A crop whose correlation is already at ``TEMPLATE_CERTAIN``
    really is identical, so the retry would only add noise there.
    """
    if min_score is None or min_score >= TEMPLATE_CERTAIN:
        return None
    # "Almost identical" is where a faint head shows up; a crop that correlates clearly
    # better than that with the reference really is still (0.93 and below), and lowering
    # the cut for those only harvests noise.
    if min_score < TEMPLATE_ADAPTIVE_MIN:
        return None
    base = frames[base_index]
    contrast = float(np.percentile(base, 95) - np.percentile(base, 5))
    if contrast >= LOW_CONTRAST:
        return None
    # Only the heat-map cut is lowered. The quadrant cut stays at DIFF_PIXEL: measured on
    # the benchmark dishes, D=10 costs a false alive in E6 and buys nothing, D=8 turns E6
    # (33 animals, none of them moving) into 26 alive. T is what separates a faint head
    # that really moves from a plate that only changes brightness.
    scale = ADAPTIVE_SCALE if contrast >= FAINT_CONTRAST else ADAPTIVE_SCALE_FAINT
    heat_t2 = max(5, int(round(heat_threshold * scale)))
    diff_p2 = DIFF_PIXEL
    # A faint animal is exactly what this retry exists for, so it gets at least the
    # reference cut: a stricter sensitivity setting would otherwise cancel the gain
    # from the lowered T (measured on A1 2026-11-06 #15: at S=4 the retry stays dead,
    # at S=6 the same frame set shows the move).
    sens2 = max(float(sensitivity), HEAT_SENSITIVITY)
    n = len(frames)
    checks = (
        ("adaptive_half", range(0, n // 2), range(n // 2, n - 1), 3),
        ("adaptive_bigger", [0], range(1, n), 1),
        ("adaptive_smaller", [n - 1], range(n - 2, -1, -1), 1),
    )
    for label, base_idx, cmp_idx, mult in checks:
        active, area = _heatmap_active(frames, base_idx, cmp_idx, mult,
                                       heat_t2, sens2)
        if active:
            return {"alive": True, "stage": label, "contrast": contrast,
                    "heat_area": area, "heat_threshold": heat_t2}
    quad = _differential_quadrant(frames, base_index, diff_p2)
    if not quad["dead"]:
        return {"alive": True, "stage": "adaptive_quadrant", "contrast": contrast,
                **quad, "diff_pixel": diff_p2}
    return {"alive": False, **quad, "contrast": contrast}
