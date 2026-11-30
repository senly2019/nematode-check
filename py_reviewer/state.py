# -*- coding: utf-8 -*-
"""Project state and result persistence.

A *task* = all images of one Petri dish on one day (BN + date + position).
Each task stores: sampled frames, reference-frame index, final boxes, per-box verdict, status.

State machine:
    pending   -> not analysed yet
    reviewing -> detected, waiting for manual annotation review
    analyzed  -> annotations confirmed, automatic viability finished
    corrected -> viability manually curated
"""
from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
import datetime
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from .paths import store_path

STATUS_LABELS = {
    "pending": "Pending",
    "reviewing": "Review needed",
    "analyzed": "Analysed",
    "corrected": "Curated",
    # the recording never showed a plate (a near-white frame): detection and the verdict
    # are skipped, and the dish-day takes no part in the statistics
    "blank": "Blank (skipped)",
}

# project file / export file names
PROJECT_FILE = "review_project.json"
SUMMARY_CSV = "review_summary.csv"
PER_WORM_CSV = "review_per_worm.csv"
DB_FILE = "review_elegans.db"        # legacy name, kept for old folders
ANNOTATED_DIR = "annotated"
LABEL_DIR = "labels"
EDIT_LOG_CSV = "review_edits.csv"


def db_filename(bn: str) -> str:
    """``Elegans-<batch>.db``: one SQLite file per batch, since a batch is the unit
    that is actually compared; mixing batches in one file helps nobody."""
    safe = re.sub(r'[\\/:*?"<>|]+', "-", (bn or "").strip()).strip("- ")
    return f"Elegans-{safe or 'batch'}.db"

EDIT_FIELDS = ["BN", "PN", "Date", "Time", "Action", "BoxId", "X", "Y", "W", "H",
               "AliveBefore", "AliveAfter", "CountBefore", "CountAfter", "Seconds"]


def _f(value: float, nd: int = 1) -> float:
    try:
        return round(float(value), nd)
    except (TypeError, ValueError):
        return 0.0


@dataclass
class Box:
    """One nematode box (image pixel coordinates: top-left corner + size)."""

    x: float
    y: float
    w: float
    h: float
    score: float = 1.0
    source: str = "auto"          # auto = model detection, manual = user-drawn
    alive: Optional[bool] = None  # None = not yet classified
    stage: str = ""               # stage that produced the verdict (template / heatmap_half ...)
    min_score: Optional[float] = None
    manual: bool = False          # whether the verdict was overridden manually
    auto_alive: Optional[bool] = None  # verdict the rule gave before any manual flip

    # ---------------------------------------------------------------- geometry
    @property
    def rect(self) -> tuple:
        return (self.x, self.y, self.w, self.h)

    def set_rect(self, x: float, y: float, w: float, h: float) -> None:
        self.x, self.y, self.w, self.h = _f(x), _f(y), _f(w), _f(h)

    def clamp(self, img_w: int, img_h: int) -> None:
        x = max(0.0, min(float(self.x), img_w - 1))
        y = max(0.0, min(float(self.y), img_h - 1))
        w = max(1.0, min(float(self.w), img_w - x))
        h = max(1.0, min(float(self.h), img_h - y))
        self.x, self.y, self.w, self.h = _f(x), _f(y), _f(w), _f(h)

    # ------------------------------------------------------------- serialisation
    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": self.x, "y": self.y, "w": self.w, "h": self.h,
            "score": _f(self.score, 3), "source": self.source,
            "alive": self.alive, "stage": self.stage,
            "min_score": None if self.min_score is None else _f(self.min_score, 4),
            "manual": self.manual,
            "auto_alive": self.auto_alive,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Box":
        return cls(
            x=_f(d.get("x", 0)), y=_f(d.get("y", 0)),
            w=_f(d.get("w", 1)), h=_f(d.get("h", 1)),
            score=_f(d.get("score", 1), 3),
            source=d.get("source", "auto"),
            alive=d.get("alive"),
            stage=d.get("stage", ""),
            min_score=d.get("min_score"),
            manual=bool(d.get("manual", False)),
            auto_alive=d.get("auto_alive"),
        )

    def box_string(self) -> str:
        return f"{self.x:.0f} {self.y:.0f} {self.w:.0f} {self.h:.0f}"


@dataclass
class TaskState:
    """Full state of one Petri dish on one day."""

    bn: str
    pn: str
    date: str
    frames: List[str] = field(default_factory=list)
    base_index: int = 0
    boxes: List[Box] = field(default_factory=list)
    status: str = "pending"
    counts: List[int] = field(default_factory=list)   # detections per frame (debugging / traceability)
    note: str = ""
    review_seconds: float = 0.0                       # active operator time on this dish-day
    sharpness: Optional[float] = None                 # median Laplacian variance, higher = crisper
    sharpness_frames: int = 0                         # frames sampled for it

    @property
    def key(self) -> str:
        return f"{self.bn}|{self.date}|{self.pn}"

    @property
    def title(self) -> str:
        return f"{self.pn}  {self.date}"

    @property
    def base_frame(self) -> str:
        if not self.frames:
            return ""
        idx = max(0, min(self.base_index, len(self.frames) - 1))
        return self.frames[idx]

    @property
    def alive_count(self) -> int:
        return sum(1 for b in self.boxes if b.alive is True)

    @property
    def dead_count(self) -> int:
        return sum(1 for b in self.boxes if b.alive is False)

    @property
    def unresolved_count(self) -> int:
        return sum(1 for b in self.boxes if b.alive is None)

    @property
    def manual_count(self) -> int:
        return sum(1 for b in self.boxes if b.manual)

    @property
    def is_analyzed(self) -> bool:
        return self.status in ("analyzed", "corrected")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bn": self.bn, "pn": self.pn, "date": self.date,
            "frames": self.frames, "base_index": self.base_index,
            "boxes": [b.to_dict() for b in self.boxes],
            "status": self.status, "counts": self.counts, "note": self.note,
            "review_seconds": _f(self.review_seconds, 1),
            "sharpness": None if self.sharpness is None else round(self.sharpness, 1),
            "sharpness_frames": int(self.sharpness_frames),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TaskState":
        return cls(
            bn=d.get("bn", ""), pn=d.get("pn", ""), date=d.get("date", ""),
            frames=list(d.get("frames", [])),
            base_index=int(d.get("base_index", 0)),
            boxes=[Box.from_dict(b) for b in d.get("boxes", [])],
            status=d.get("status", "pending"),
            counts=list(d.get("counts", [])),
            note=d.get("note", ""),
            review_seconds=float(d.get("review_seconds", 0) or 0),
            sharpness=(None if d.get("sharpness") is None else float(d["sharpness"])),
            sharpness_frames=int(d.get("sharpness_frames", 0) or 0),
        )


@dataclass
class AnalysisScope:
    """Restrict statistics, tables and exports to a date window and a set of dishes.

    ``date_from`` / ``date_to`` are inclusive ``YYYY-MM-DD`` bounds; an empty
    string means "no bound". ``dishes`` holds the selected dish positions such
    as ``B1``; an empty list means every dish. ``dish`` keeps the single-dish
    form used by older project files. Dates and dishes are compared as plain
    strings because the folder scanner already normalises them to that form.

    The scope only selects rows. How the live count is corrected is decided by
    the survival model in :func:`survival_series`, which needs nothing but the
    initial count of each dish.
    """

    date_from: str = ""
    date_to: str = ""
    dish: str = ""
    dishes: List[str] = field(default_factory=list)

    def dish_list(self) -> List[str]:
        """Selected dishes as a list (empty list = all dishes)."""
        if self.dishes:
            return list(self.dishes)
        return [self.dish] if self.dish else []

    @property
    def is_all(self) -> bool:
        return not (self.date_from or self.date_to or self.dish_list())

    def contains(self, task: "TaskState") -> bool:
        if self.date_from and task.date < self.date_from:
            return False
        if self.date_to and task.date > self.date_to:
            return False
        selected = self.dish_list()
        if selected and task.pn not in selected:
            return False
        return True

    def apply(self, tasks: List["TaskState"]) -> List["TaskState"]:
        return [t for t in tasks if self.contains(t)]

    def to_dict(self) -> Dict[str, Any]:
        return {"date_from": self.date_from, "date_to": self.date_to, "dish": self.dish,
                "dishes": list(self.dishes)}

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "AnalysisScope":
        # older projects carry robust_until / late_from / interpolate; they are simply dropped
        d = d or {}
        dishes = [str(x) for x in (d.get("dishes") or []) if str(x)]
        dish = str(d.get("dish", "") or "")
        return cls(date_from=str(d.get("date_from", "") or ""),
                   date_to=str(d.get("date_to", "") or ""),
                   dish=dish,
                   dishes=dishes)


@dataclass
class SurvivalPoint:
    """Raw and corrected live count of one dish-day."""

    key: str
    bn: str
    dish: str
    date: str
    alive_raw: int
    alive: int
    dead: int
    reason: str = ""            # "scale" / "cap" / "clip", joined by "+"

    @property
    def delta(self) -> int:
        return self.alive - self.alive_raw


def suggest_phases(tasks: List[TaskState],
                   initial: Optional[Dict[str, int]] = None) -> Dict[str, str]:
    """Reasonable first guess for the three reference dates of a dataset.

    Pooled over all dish-days: the stable phase ends on the last day that still reads
    at least 95 % survival, the dying phase starts on the first day at or below 20 %,
    and the middle date is the day closest to the halfway survival rate. The operator
    can change all three afterwards.
    """
    days = sorted({t.date for t in tasks if t.is_analyzed})
    if len(days) < 4:
        return {"robust_end": "", "middle": "", "late_start": ""}
    initial = initial or {}
    points = survival_series(tasks, initial=initial)
    n0: Dict[str, int] = {}
    for t in sorted((t for t in tasks if t.is_analyzed), key=lambda t: (t.bn, t.pn, t.date)):
        key = Project.dish_key(t)
        stored = int(initial.get(key, 0) or 0)
        if stored:
            n0[key] = stored
        else:
            n0[key] = max(n0.get(key, 0), t.alive_count + t.dead_count)
    rates: Dict[str, float] = {}
    for day in days:
        live = sum(points[t.key].alive for t in tasks if t.date == day and t.is_analyzed)
        base = sum(n0.get(Project.dish_key(t), 0)
                   for t in tasks if t.date == day and t.is_analyzed)
        rates[day] = (100.0 * live / base) if base else 0.0
    stable = [d for d in days[:-3] if rates[d] >= 95.0]
    robust_end = stable[-1] if stable else days[0]
    dying = [d for d in days if d > robust_end and rates[d] <= 20.0]
    late_start = dying[0] if dying else days[-1]
    span = [d for d in days if robust_end < d < late_start]
    middle = days[0]
    if span:
        target = (rates[robust_end] + rates[late_start]) / 2.0
        middle = min(span, key=lambda d: abs(rates[d] - target))
    elif late_start == days[-1]:
        middle = days[len(days) // 2]
    return {"robust_end": robust_end, "middle": middle, "late_start": late_start}


def _least_monotone_majorant(values: List[float], cap: Optional[float] = None) -> List[float]:
    """Least non-increasing sequence that lies at or above every measurement.

    Every observed day is a lower bound on the true count (the detector can miss an
    animal but cannot invent one), so the admissible curve for the stable phase is
    ``S_i >= m_i`` with ``S`` non-increasing. The pointwise smallest such curve is the
    running maximum from the right,

        ``S_i = min(cap, max_{j >= i} m_j)``,

    which is the upper monotone envelope of the measurements and the unique least
    majorant of the phase (shape-constrained estimation under one-sided error;
    Barlow, Bartholomew, Bremner & Brunk 1972, ch. 1). ``cap`` is the seeded count
    ``N0``: a plate cannot hold more animals than were put into it.
    """
    out: List[float] = [0.0] * len(values)
    top: Optional[float] = None
    for i in range(len(values) - 1, -1, -1):
        v = float(values[i])
        top = v if top is None else max(top, v)
        out[i] = float(cap) if (cap is not None and top > cap) else top
    return out


def _least_monotone_minorant(values: List[float],
                             start_value: Optional[float] = None) -> List[float]:
    """Least non-increasing sequence that lies at or below every measurement.

    Used for the late phase, where the few animals still at risk make a single-frame
    miss a large relative error: keeping the running minimum clips the peaks while
    leaving every honest fall untouched. It is the dual of
    :func:`_least_monotone_majorant` (shape-constrained minimal repair under
    ``S_i <= m_i``), and the standard treatment of a flat survival tail
    (Kaplan & Meier 1958; late-life mortality plateau, Carey et al. 1992).
    """
    out: List[float] = []
    prev = float(start_value) if start_value is not None else None
    for v in values:
        v = float(v)
        if prev is not None:
            v = min(v, prev)
        out.append(v)
        prev = v
    return out


def _bridge_rising_troughs(values: List[float], start: int, end: int,
                           start_value: Optional[float] = None) -> List[float]:
    """Monotone piecewise-linear repair of the middle phase (indices ``start..end``).

    A day that reads higher than the day before it is treated as evidence that the
    earlier reading was a miss (detection rate ``p_i`` dropped for a frame batch).
    The trough is then replaced by the straight line joining the peak before the dip
    to the day the rise appears, and the rise itself is held at that peak, so the
    bridge is a two-point linear interpolation whose slope is never positive
    (monotone interpolation; Fritsch & Carlson 1980) and the filled valley cannot
    rise. A final pass keeps the whole phase non-increasing, which is the survival
    constraint ``S_i >= S_{i+1}`` (Kaplan & Meier 1958).
    """
    n = end - start + 1
    if n <= 0:
        return []
    raw = [float(values[start + i]) for i in range(n)]
    out = list(raw)
    i = 1
    while i < n:
        if raw[i] > raw[i - 1]:
            a = i - 1
            while a - 1 >= 0 and raw[a - 1] >= raw[a]:
                a -= 1
            peak = raw[a]
            stop = i
            target = min(peak, raw[stop])
            span = stop - a
            if span > 0:
                for t in range(a + 1, stop):
                    out[t] = peak + (target - peak) * (t - a) / span
            out[a] = peak
            out[stop] = target
            i = stop + 1
            continue
        i += 1
    prev = float(start_value) if start_value is not None else None
    for t in range(n):
        if prev is not None and out[t] > prev:
            out[t] = prev
        prev = out[t]
    return out


def survival_series(tasks: List[TaskState], scope: Optional[AnalysisScope] = None,
                    initial: Optional[Dict[str, int]] = None,
                    phases: Optional[Dict[str, str]] = None) -> Dict[str, SurvivalPoint]:
    """Correct the live count along each dish time series.

    Only the live count is corrected; the dead count and the box list stay as
    they were measured, so every correction can be traced back to the images.

    The model has two stages, applied dish by dish:

    1. **calibration** - the detector under-counts, so every day is scaled by
       ``N0 / (live count of the first analysed day)``. ``N0`` is the initial
       count of the plate: by default the **live** animals found on its first day
       (an animal already dead on day one was never seeded), editable per dish.
       Values are capped at ``N0``;
    2. **phase rules** - the three reference dates split the curve into the three
       segments of a nematode survival curve (low-mortality plateau, Gompertz
       increase, late-life plateau), and each segment is repaired with the least
       change that keeps it admissible:

       * up to *robust phase ends* survival is ~100 %, so the phase is the least
         non-increasing **majorant** of the measurements, capped at ``N0``
         (:func:`_least_monotone_majorant`) - a dip can only be a miss;
       * between the reference dates the phase is kept as measured, and a trough that
         is exposed by a later, higher reading is bridged by a monotone straight line
         (:func:`_bridge_rising_troughs`);
       * from *late phase starts* the phase is the least non-increasing **minorant**
         of the measurements (:func:`_least_monotone_minorant`) - with few animals at
         risk a single-frame miss is a large relative error, so peaks are clipped.

       With no reference dates the whole series simply never rises.

    Days are read in date order per dish, and unanalysed dish-days are skipped
    rather than breaking the series. ``initial`` maps ``"bn|pn"`` to N0; a dish
    missing from it falls back to its own first day. ``phases`` carries the three
    reference dates, which only mark the phases on the chart: they never replace
    a measured value with an interpolated one.
    """
    scope = scope or AnalysisScope()
    initial = initial or {}
    points: Dict[str, SurvivalPoint] = {}
    series: Dict[tuple, List[TaskState]] = {}
    for t in sorted(tasks, key=lambda t: (t.bn, t.pn, t.date)):
        if not t.is_analyzed:
            continue
        series.setdefault((t.bn, t.pn), []).append(t)

    for (bn, pn), tasks_of_dish in series.items():
        raw = [t.alive_count for t in tasks_of_dish]
        dead = [t.dead_count for t in tasks_of_dish]
        dates = [t.date for t in tasks_of_dish]
        robust = str((phases or {}).get("robust_end") or "")
        robust_idx = _phase_index(dates, robust) if robust else None
        late = str((phases or {}).get("late_start") or "")
        late_idx = _phase_index(dates, late) if late else None
        # the detection's own estimate of the plate: the largest daily total inside the
        # robust phase (survival is ~100 % there), the whole period if that end is unset
        window = slice(0, robust_idx + 1) if robust_idx is not None else slice(None)
        base = max((a + d for a, d in zip(raw[window], dead[window])), default=0)
        n0 = int(initial.get(f"{bn}|{pn}", 0) or 0)
        if not n0:
            # same rule as Project.default_initial: the robust-phase largest total
            n0 = base or max((a + d for a, d in zip(raw, dead)), default=raw[0])
        scaled, _capped = _calibrate(raw, dead, n0, base=base)
        # a plate never holds more animals than its initial count, so no day may read
        # above N0 — this is what keeps the measured curve at or below 100 %
        measured = [min(n0, max(0, int(round(v)))) if n0 else max(0, int(round(v)))
                    for v in scaled]
        # In the robust phase survival is ~100 %, so every day up to the chosen
        # "robust phase ends" date keeps the initial count (the larger reading
        # wins over a noisy dip). From the next day on, every day keeps its own
        # measured (reviewed) live count; the only rule that can override it is
        # the biological one — a cohort cannot gain animals, so a rise is held at
        # the corrected value of the day before.
        has_phase = robust_idx is not None or late_idx is not None
        n = len(measured)
        alive: List[float] = [float(v) for v in measured]
        if has_phase:
            # ---- phase 1: first day .. robust-phase end. A day that reads lower than a
            # later day is filled with that larger value, so the stable phase never
            # dips and reads the maximum of the window (usually the initial count).
            # This is the least non-increasing majorant of the measurements, capped at
            # the initial count (see _least_monotone_majorant).
            if robust_idx is not None:
                major = _least_monotone_majorant(measured[:robust_idx + 1], cap=n0)
                for i, v in enumerate(major):
                    alive[i] = v
            # ---- phase 2: robust-phase end .. late-phase start. A later day reading
            # higher than an earlier one means the series dropped into a trough: the
            # trough is filled by a straight line from the peak before the dip to the
            # day on which the series recovers (monotone piecewise-linear repair, see
            # _bridge_rising_troughs).
            start = robust_idx + 1 if robust_idx is not None else 0
            end = late_idx - 1 if late_idx is not None else n - 1
            if start <= end:
                for i, v in enumerate(_bridge_rising_troughs(
                        measured, start, end,
                        start_value=alive[start - 1] if start > 0 else None)):
                    alive[start + i] = v
            # the bridging pass already holds the first middle day at the level the
            # robust phase settled, so the pooled curve cannot jump up at the boundary
            # ---- phase 3: late-phase start .. end. Peaks are clipped: a day that reads
            # higher than the corrected day before it is held at that value. This is
            # the least non-increasing minorant of the measurements (see
            # _least_monotone_minorant).
            if late_idx is not None:
                minor = _least_monotone_minorant(
                    measured[late_idx:],
                    start_value=alive[late_idx - 1] if late_idx > 0 else None)
                for i, v in enumerate(minor):
                    alive[late_idx + i] = v
        else:
            # no phase dates: the whole series simply never rises
            for i in range(1, n):
                if measured[i] > alive[i - 1]:
                    alive[i] = alive[i - 1]
        alive = [max(0, int(round(v))) for v in alive]
        for i, t in enumerate(tasks_of_dish):
            parts: List[str] = []
            if int(round(scaled[i])) != raw[i]:
                parts.append("scale")
            if alive[i] != measured[i]:
                if robust_idx is not None and i <= robust_idx:
                    parts.append("robust")
                elif late_idx is not None and i >= late_idx:
                    parts.append("clip")
                elif has_phase:
                    parts.append("valley")
                else:
                    parts.append("clip")
            points[t.key] = SurvivalPoint(key=t.key, bn=t.bn, dish=t.pn, date=t.date,
                                          alive_raw=raw[i], alive=int(alive[i]),
                                          dead=dead[i], reason="+".join(parts))
    return points


PHASE_KEYS = ("robust_end", "middle", "late_start")


def _phase_index(dates: List[str], date: str) -> Optional[int]:
    """Index of the analysed day closest to ``date`` (a missing day resolves to the past)."""
    if not dates:
        return None
    exact = [i for i, d in enumerate(dates) if d == date]
    if exact:
        return exact[0]
    try:
        import datetime as _dt
        target = _dt.date.fromisoformat(date)
        parsed = [(_dt.date.fromisoformat(d), i) for i, d in enumerate(dates)]
    except (TypeError, ValueError):
        return None
    past = [(t, i) for t, i in parsed if t <= target]
    if past:
        return max(past)[1]
    return min(parsed)[1]


def _calibrate(raw: List[int], dead: List[int], n0: int,
               base: Optional[int] = None) -> tuple:
    """Scale every day by the detection rate implied by the initial count.

    ``base`` is the largest daily total (live + dead) inside the robust phase: that is
    the detection's own best estimate of how many animals the plate holds, so with the
    default count the scale is exactly 1 and no value is invented. A hand-edited count
    (the operator knows how many were seeded) scales every day by N0 / ``base``. Without
    ``base`` the largest total of the whole period is used.

    Returns ``(values, capped)``: the scaled value of each day (not clamped here — the
    phase rules of :func:`survival_series` decide where the initial count is a ceiling)
    and whether that day alone would have read higher than the plate's initial count.
    """
    if base is None:
        base = max((r + d for r, d in zip(raw, dead)), default=0)
    if n0 <= 0 or base <= 0:
        return [float(max(0, r)) for r in raw], [False] * len(raw)
    scale = n0 / float(base)
    scaled = [max(0.0, r * scale) for r in raw]
    capped = [v > n0 for v in scaled]
    return scaled, capped


DEFAULT_PARAMS: Dict[str, Any] = {
    "model": "",
    "conf": 0.5,
    "iou": 0.20,
    "expand": 8,
    "pad": 4,
    "max_frames": 50,
    "min_frames": 2,
    "heat_threshold": 12,
    "sensitivity": 0.4,
    # dish-days analysed at once during a batch run: one worker per core, capped at four
    "parallel": 1 if (os.cpu_count() or 2) <= 2 else 2,
    "auto_next": True,
    # off by default: an edit is the operator's business until they ask for a verdict
    "edit_auto": False,
}


@dataclass
class Project:
    """A review project: dataset root + all tasks + parameters."""

    root: str = ""
    output_dir: str = ""
    params: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    tasks: List[TaskState] = field(default_factory=list)
    created: str = ""
    version: int = 1
    session_start: str = ""      # ISO timestamp of the first scan of this project
    scope: Dict[str, str] = field(default_factory=dict)   # persisted analysis scope
    initial: Dict[str, int] = field(default_factory=dict)  # "bn|pn" -> animals seeded in that dish
    # three reference dates of the survival curve: "robust_end" (end of the stable
    # phase), "middle" (middle of the decline), "late_start" (start of the dying
    # phase). Empty string = that reference is not set.
    phases: Dict[str, str] = field(default_factory=dict)
    # True until the operator picks reference dates by hand: the three selectors are
    # then pre-filled from the pooled measured curve instead of left empty
    phases_auto: bool = True

    # ------------------------------------------------------------ task queries
    def task_map(self) -> Dict[str, TaskState]:
        return {t.key: t for t in self.tasks}

    def get(self, key: str) -> Optional[TaskState]:
        for t in self.tasks:
            if t.key == key:
                return t
        return None

    def ordered(self, scope: Optional["AnalysisScope"] = None) -> List[TaskState]:
        tasks = self.tasks if scope is None else scope.apply(self.tasks)
        return sorted(tasks, key=lambda t: (t.bn, t.date, t.pn))

    def dates(self) -> List[str]:
        return sorted({t.date for t in self.tasks if t.date})

    def dishes(self) -> List[str]:
        return sorted({t.pn for t in self.tasks if t.pn})

    # ------------------------------------------------------------ initial counts
    @staticmethod
    def dish_key(task: "TaskState") -> str:
        """Key of one dish across dates: the same plate keeps one initial count."""
        return f"{task.bn}|{task.pn}"

    def default_initial(self, task: "TaskState") -> int:
        """Animals the plate holds, as it stands before any edit.

        The reference is the **largest total the plate showed inside the robust phase**
        (live + dead of one day, days up to "robust phase ends"). In that phase survival
        is ~100 %, so its highest reading is the detection's own estimate of how many
        animals the dish holds; every day is then at or below it and the pooled curve
        starts at that plateau level instead of being dragged down by it.

        The whole observation period is used only when the robust-phase end is not set
        or the dish has no analysed day inside that phase. A detector can miss an animal
        but cannot invent one, which is why a daily *total* rather than the live count is
        the base: short recordings call more animals dead ("no motion seen"), so taking
        the first day's live count let later days read 110 %, even 134 %.
        """
        cut = str((self.phases or {}).get("robust_end") or "")
        best = 0
        fallback = 0
        first = None
        for t in self.tasks:
            if t.bn == task.bn and t.pn == task.pn and t.is_analyzed:
                total = t.alive_count + t.dead_count
                fallback = max(fallback, total)
                if not cut or t.date <= cut:
                    best = max(best, total)
                if first is None or (t.date, t.key) < (first.date, first.key):
                    first = t
        best = best or fallback
        if best:
            return best
        return first.alive_count if first is not None else 0

    def initial_for(self, task: "TaskState") -> int:
        """Animals seeded in the dish of ``task``: the edited value, else its first day."""
        try:
            stored = int(self.initial.get(self.dish_key(task), 0) or 0)
        except (TypeError, ValueError):
            stored = 0
        return stored or self.default_initial(task)

    def set_initial(self, task: "TaskState", value: int) -> int:
        value = max(0, int(value or 0))
        if value:
            self.initial[self.dish_key(task)] = value
        else:
            self.initial.pop(self.dish_key(task), None)
        return value

    def initial_map(self) -> Dict[str, int]:
        """``"bn|pn" -> N0`` for every dish with at least one analysed day."""
        out: Dict[str, int] = {}
        for t in sorted(self.tasks, key=lambda t: (t.bn, t.pn, t.date)):
            key = self.dish_key(t)
            if key not in out and t.is_analyzed:
                out[key] = self.initial_for(t)
        return out

    def initial_coverage(self, tasks: Optional[List["TaskState"]] = None) -> tuple:
        """(dishes whose count was edited by hand, distinct dishes) among ``tasks``."""
        tasks = self.tasks if tasks is None else tasks
        keys = {self.dish_key(t) for t in tasks}
        return len({k for k in keys if self.initial.get(k)}), len(keys)

    @property
    def total(self) -> int:
        return len(self.tasks)

    @property
    def analyzed_total(self) -> int:
        return sum(1 for t in self.tasks if t.is_analyzed)

    @property
    def all_analyzed(self) -> bool:
        return bool(self.tasks) and self.analyzed_total == len(self.tasks)

    # ------------------------------------------------------------ persistence
    def save(self, path: Optional[str] = None) -> str:
        path = path or os.path.join(self.output_dir, PROJECT_FILE)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "version": self.version,
            "root": store_path(self.root),
            "output_dir": store_path(self.output_dir),
            "params": self.params,
            "created": self.created or datetime.datetime.now().isoformat(timespec="seconds"),
            "session_start": self.session_start,
            "scope": self.scope,
            "initial": self.initial,
            "phases": self.phases,
            "phases_auto": self.phases_auto,
            "tasks": [t.to_dict() for t in self.tasks],
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str) -> "Project":
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        params = dict(DEFAULT_PARAMS)
        params.update(payload.get("params") or {})
        return cls(
            root=payload.get("root", ""),
            output_dir=payload.get("output_dir", ""),
            params=params,
            tasks=[TaskState.from_dict(t) for t in payload.get("tasks", [])],
            created=payload.get("created", ""),
            version=int(payload.get("version", 1)),
            session_start=payload.get("session_start", ""),
            scope=dict(payload.get("scope") or {}),
            initial={str(k): int(v) for k, v in (payload.get("initial") or {}).items()},
            phases={str(k): str(v) for k, v in (payload.get("phases") or {}).items()},
            phases_auto=bool(payload.get("phases_auto", True)),
        )


# ================================================================== edit log
class EditLog:
    """Append-only record of every manual intervention, so its effect can be audited.

    One row per action (``delete``, ``add``, ``split``, ``flip``, ``classify``) with the box
    rectangle, the verdict before/after, the animal count before/after and the operator time
    attributed to that action. The file is created on first use and survives restarts, so the
    audit trail does not depend on remembering to save a snapshot before review.
    """

    MAX_GAP_SECONDS = 120.0     # longer pauses are treated as idle, not review time

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        _ensure_dir(os.path.dirname(self.path))
        if not os.path.exists(self.path):
            with open(self.path, "w", newline="", encoding="utf-8-sig") as fh:
                csv.DictWriter(fh, fieldnames=EDIT_FIELDS).writeheader()

    def append(self, task: TaskState, action: str, seconds: float = 0.0,
               box: Optional[Box] = None, box_id: str = "",
               alive_before: object = "", alive_after: object = "",
               count_before: object = "", count_after: object = "") -> Dict[str, object]:
        row = {
            "BN": task.bn, "PN": task.pn, "Date": task.date,
            "Time": datetime.datetime.now().isoformat(timespec="seconds"),
            "Action": action, "BoxId": box_id,
            "X": "" if box is None else _f(box.x, 1),
            "Y": "" if box is None else _f(box.y, 1),
            "W": "" if box is None else _f(box.w, 1),
            "H": "" if box is None else _f(box.h, 1),
            "AliveBefore": "" if alive_before is None else alive_before,
            "AliveAfter": "" if alive_after is None else alive_after,
            "CountBefore": count_before,
            "CountAfter": count_after,
            "Seconds": _f(seconds, 1),
        }
        with open(self.path, "a", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=EDIT_FIELDS, extrasaction="ignore")
            writer.writerow(row)
        return row


def credit_review_seconds(task: TaskState, seconds: float,
                          max_gap: float = EditLog.MAX_GAP_SECONDS) -> float:
    """Add operator time to a task, ignoring pauses longer than ``max_gap``."""
    credit = max(0.0, min(float(seconds), max_gap))
    task.review_seconds = float(task.review_seconds or 0) + credit
    return credit


# ================================================================== export
def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _export_tasks(project: Project, tasks: Optional[List[TaskState]]) -> List[TaskState]:
    """Tasks one export covers: an explicit scope selection, otherwise the whole project."""
    return list(tasks) if tasks is not None else project.ordered()


def export_summary_csv(project: Project, path: str, tasks: Optional[List[TaskState]] = None,
                       scope: Optional[AnalysisScope] = None) -> str:
    """One row per task: total / live / dead / manually re-labelled.

    The live count is reported twice: ``Alive`` as measured on the images and
    ``AliveCorrected`` after the initial-count calibration plus the non-increasing
    rule (measured data is kept unless a day would rise above its predecessor), with
    ``Correction`` holding the signed difference and ``CorrectionMethod`` saying what
    moved the value (``scale``, ``cap``, ``clip`` or a combination). Read ``Alive`` for
    what the detector saw and ``AliveCorrected`` for the survival curve.
    """
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    selected = _export_tasks(project, tasks)
    points = survival_series(selected, scope or AnalysisScope.from_dict(project.scope),
                            project.initial_map(), project.phases)
    rows = []
    for t in selected:
        if not t.is_analyzed:
            continue
        point = points.get(t.key)
        initial = project.initial_for(t)
        rows.append({
            "BN": t.bn,
            "PN": t.pn,
            "Date": t.date,
            "Frames": len(t.frames),
            "Total": len(t.boxes),
            "TotalCorrected": ((point.alive if point is not None else t.alive_count) + t.dead_count),
            "Alive": t.alive_count,
            "AliveCorrected": point.alive if point is not None else t.alive_count,
            "Correction": point.delta if point is not None else 0,
            "CorrectionReason": point.reason if point is not None else "",
            "CorrectionMethod": ("" if point is None or not point.delta
                                 else (point.reason or "scale")),
            "Initial": initial or "",
            "AliveRate": ("" if not initial
                          else _f(100.0 * (point.alive if point is not None
                                           else t.alive_count) / initial, 2)),
            "AliveRateRaw": ("" if not initial else _f(100.0 * t.alive_count / initial, 2)),
            "Dead": t.dead_count,
            "ManualChanged": t.manual_count,
            "ReviewSeconds": _f(t.review_seconds, 1),
            "Status": STATUS_LABELS.get(t.status, t.status),
            "Sharpness": "" if t.sharpness is None else _f(t.sharpness, 1),
            "BaseFrame": os.path.basename(t.base_frame),
        })
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "BN", "PN", "Date", "Frames", "Total", "TotalCorrected", "Alive", "AliveCorrected",
            "Correction", "CorrectionReason", "CorrectionMethod",
            "Initial", "AliveRate", "AliveRateRaw", "Dead",
            "ManualChanged", "ReviewSeconds", "Status", "Sharpness", "BaseFrame"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def export_per_worm_csv(project: Project, path: str,
                        tasks: Optional[List[TaskState]] = None) -> str:
    """One row per animal: box, score, automatic verdict, final verdict, manual flag.

    ``AutoAlive`` keeps the rule's verdict even after the operator flips it, so one
    export holds both arms of the three-arm study (automatic and interactive)."""
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    rows = []
    for t in _export_tasks(project, tasks):
        if not t.is_analyzed:
            continue
        for i, b in enumerate(t.boxes, 1):
            rows.append({
                "BN": t.bn, "PN": t.pn, "Date": t.date, "BoxId": i,
                "X": b.x, "Y": b.y, "W": b.w, "H": b.h,
                "Score": b.score,
                "Source": b.source,
                "Alive": "" if b.alive is None else int(b.alive),
                "AutoAlive": "" if b.auto_alive is None else int(b.auto_alive),
                "Stage": b.stage,
                "MinScore": "" if b.min_score is None else b.min_score,
                "Manual": int(b.manual),
                "BaseFrame": os.path.basename(t.base_frame),
            })
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "BN", "PN", "Date", "BoxId", "X", "Y", "W", "H", "Score",
            "Source", "Alive", "AutoAlive", "Stage", "MinScore", "Manual", "BaseFrame"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def export_sqlite(project: Project, path: str,
                  tasks: Optional[List[TaskState]] = None) -> str:
    """Write a SQLite database with the public ElegansMainTable schema.

    BN/PN/Date form the composite primary key; box strings follow the pipeline format ``x y w h|x y w h``.
    """
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    conn = sqlite3.connect(path)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ElegansMainTable (
                BN TEXT NOT NULL,
                PN TEXT NOT NULL,
                Date DATE NOT NULL,
                Count INTEGER NOT NULL,
                PickUp INTEGER NOT NULL,
                Dead INTEGER NOT NULL,
                Alive0 INTEGER NOT NULL,
                Alive INTEGER NOT NULL,
                PicPath TEXT,
                VideoPath TEXT,
                DeadBoxes TEXT,
                AliveBoxes TEXT,
                PromotedBoxes TEXT,
                LastUpdated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (BN, PN, Date)
            )""")
        for t in _export_tasks(project, tasks):
            if not t.is_analyzed:
                # a dish-day that turned out to be an empty shot must not keep the row
                # its old verdict left behind
                conn.execute("DELETE FROM ElegansMainTable WHERE BN=? AND PN=? AND Date=?",
                             (t.bn, t.pn, f"{t.date} 00:00:00"))
                continue
            alive_boxes = "|".join(b.box_string() for b in t.boxes if b.alive is True)
            dead_boxes = "|".join(b.box_string() for b in t.boxes if b.alive is False)
            promoted = "|".join(b.box_string() for b in t.boxes if b.source == "manual")
            conn.execute(
                "INSERT OR REPLACE INTO ElegansMainTable "
                "(BN,PN,Date,Count,PickUp,Dead,Alive0,Alive,PicPath,VideoPath,"
                "DeadBoxes,AliveBoxes,PromotedBoxes,LastUpdated) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                (t.bn, t.pn, f"{t.date} 00:00:00", len(t.boxes), 0,
                 t.dead_count, t.alive_count, t.alive_count,
                 t.base_frame, "", dead_boxes, alive_boxes,
                 promoted or None))
        conn.commit()
    finally:
        conn.close()
    return path


def export_labels(project: Project, directory: str,
                  tasks: Optional[List[TaskState]] = None) -> int:
    """Export per-dish label files (x y w h alive|...) for compatibility with existing scripts."""
    _ensure_dir(directory)
    n = 0
    for t in _export_tasks(project, tasks):
        if not t.is_analyzed:
            continue
        sub = _ensure_dir(os.path.join(directory, t.bn, t.date))
        name = os.path.splitext(os.path.basename(t.base_frame))[0] + ".txt"
        with open(os.path.join(sub, name), "w", encoding="utf-8") as fh:
            for b in t.boxes:
                state = 1 if b.alive else 0
                fh.write(f"{b.x:.1f} {b.y:.1f} {b.w:.1f} {b.h:.1f} {state}\n")
        n += 1
    return n
