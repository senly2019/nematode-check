# -*- coding: utf-8 -*-
"""Survival chart: one daily total curve for the whole selection, drawn with QPainter.

The chart aggregates the dish-days of the current analysis scope by date:

* ``rate``  sum of corrected live animals / sum of the initial counts of the dishes
  measured that day (pooled survival rate);
* ``count`` sum of corrected live animals.

An optional overlay draws the same totals from the raw (uncorrected) counts as a thin
dashed line, so the correction can be judged against the data it changed. Everything is
read-only: the widget never writes into the project.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from PyQt6.QtCore import QPoint, QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import (QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen)
from PyQt6.QtWidgets import QSizePolicy, QWidget

from .i18n import tr
from .fit import lawful_curve, sigmoid_curve
from .state import SurvivalPoint, TaskState
from .scope_dialog import dish_column

CURVE_COLOR = QColor(60, 118, 200)
RAW_COLOR = QColor(190, 150, 90)
FIT_COLOR = QColor(206, 84, 60)      # the law-repaired measured line: reads as "the data"
COMPARE_COLOR = QColor(122, 90, 168)  # the second project in a side-by-side experiment
SERIES_COLORS = (
    QColor(60, 118, 200), QColor(214, 120, 60), QColor(90, 160, 100),
    QColor(155, 100, 180), QColor(200, 160, 50), QColor(60, 160, 170),
)


RAW_INK = QColor(38, 132, 84)      # measured: green, never confused with blue or red


def _raw_pen(colour: QColor, width: float) -> QPen:
    """The pen for the measured overlay: a fat green dotted line.

    It used to be the series colour at 50 % alpha (almost white), then a graphite dash (which
    the red law dash wove into). Round-capped dots at this weight read as a distinct texture
    — beads, not dashes — so the measured line never looks like the red law line even where
    the two run on top of each other.
    """
    pen = QPen(RAW_INK, width, Qt.PenStyle.CustomDashLine)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    # zero-length dashes with round caps: one bead per step, wide apart, so the measured
    # line reads as separate dots instead of a chain (the gap is in multiples of the width)
    pen.setDashPattern([0.12, 4.0])
    return pen


def _peak_day(entry: dict, dates: Sequence[str]) -> Optional[str]:
    """The day the cohort was seen at its fullest: the first day that measured the maximum."""
    present = [d for d in dates if d in entry["alive"]]
    if not present:
        return None
    peak = max((entry["raw"].get(d, 0) for d in present), default=0)
    if peak <= 0:
        peak = max(entry["alive"][d] for d in present)
    for date in present:
        if entry["raw"].get(date, 0) >= peak or entry["alive"][date] >= peak:
            return date
    return present[0]


def _lift_to_peak(entry: dict, dates: Sequence[str]) -> None:
    """Raise every day up to the peak day to the peak, for the corrected curve as well.

    The peak is the one the lifespan-law line uses — the highest *measurement* — so both
    curves share one flat top: the cohort is seen at its fullest on the peak day, and an
    earlier day that reads lower is a detection miss, not a smaller cohort. Days after the
    peak keep their own measured-and-corrected values.
    """
    alive, base, raw = entry["alive"], entry["base"], entry["raw"]
    present = [d for d in dates if d in alive]
    if len(present) < 2:
        return
    peak = max((raw.get(d, 0) for d in present), default=0) or max(alive[d] for d in present)
    if peak <= 0:
        return
    hold = next((d for d in present if raw.get(d, 0) >= peak), present[0])
    for date in present:
        if date > hold:
            break
        alive[date] = min(peak, base.get(date, peak))


class SurvivalChart(QWidget):
    """Daily total of the corrected live count across the dishes in the current scope."""

    MARGINS = (58, 38, 60, 54)      # left, top, right, bottom (room for axis labels)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        # small floor only: the vertical divider stays draggable across almost the
        # whole height, the chart just never shrinks to nothing
        self.setMinimumHeight(110)
        self.setMinimumWidth(300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.metric = "rate"            # "rate" | "count"
        self.show_raw = False
        self.show_fit = False           # measured series, repaired only where it breaks the law
        self.grouping = "all"           # "all" | "column"
        self._dates: List[str] = []
        self.phase_dates: Dict[str, str] = {}
        # one or more aggregates: "all" draws a single curve, "column" one per dish
        # column (A1…F1 share column 1). Each series keeps its own daily sums.
        self._series: List[dict] = []
        self._dishes: int = 0
        self._dish_days: int = 0
        self._hover: Optional[QPoint] = None
        self._plot_rect = QRectF()
        # a second project drawn on the same axes for an A/B experiment
        self._compare: Optional[dict] = None

    # ------------------------------------------------------------------ data
    def set_data(self, tasks: Sequence[TaskState], points: Dict[str, SurvivalPoint],
                 initial: Optional[Dict[str, int]] = None) -> None:
        """Aggregate the scoped dish-days into one total, or one per dish column."""
        initial = initial or {}
        dates = sorted({t.date for t in tasks})
        self._dates = dates
        self._series = []
        series: Dict[str, dict] = {}
        dishes = set()
        dish_days = 0
        for t in tasks:
            point = points.get(t.key)
            if point is None:
                continue
            dish_days += 1
            dishes.add((t.bn, t.pn))
            group = "all" if self.grouping == "all" else dish_column(t.pn)
            entry = series.setdefault(group, {"label": "", "alive": {}, "raw": {}, "base": {},
                                              "total": {}, "dishes": set()})
            base = int(initial.get(f"{t.bn}|{t.pn}", 0) or 0) or point.alive
            entry["alive"][t.date] = entry["alive"].get(t.date, 0) + point.alive
            entry["raw"][t.date] = entry["raw"].get(t.date, 0) + point.alive_raw
            entry["total"][t.date] = entry["total"].get(t.date, 0) + point.alive_raw + point.dead
            entry["base"][t.date] = entry["base"].get(t.date, 0) + max(0, base)
            entry["dishes"].add(t.pn)
        order = sorted(series.keys(),
                       key=lambda g: (0, "") if g == "all" else (1, len(g), g))
        for i, group in enumerate(order):
            entry = series[group]
            if group == "all":
                entry["label"] = tr("Measured, then corrected")
            else:
                entry["label"] = tr("Column") + f" {group}"
            entry["color"] = SERIES_COLORS[i % len(SERIES_COLORS)]
            entry["names"] = ", ".join(sorted(entry.pop("dishes")))
            if group == "all":
                # pooled view: the denominator is the day that *measured* the most live
                # animals — the top of the dashed measurement — so the flat part of the
                # lifespan-law curve sits exactly on the highest measurement instead of
                # hovering above it. The corrected curve is held at that same ceiling: a
                # cohort cannot hold more animals than the best day it was ever seen with.
                peak = max(entry["raw"].values(), default=0)
                if peak > 0:
                    entry["alive"] = {d: min(v, peak) for d, v in entry["alive"].items()}
                    entry["base"] = {d: peak for d in self._dates}
            _lift_to_peak(entry, self._dates)
            self._apply_literature_shape(entry, self._dates)
            self._series.append(entry)
        self._dishes = len(dishes)
        self._dish_days = dish_days
        self._recompute_fits()
        self.update()

    def set_compare(self, name: str, tasks: Sequence[TaskState],
                    points: Dict[str, SurvivalPoint],
                    initial: Optional[Dict[str, int]] = None,
                    phases: Optional[Dict[str, str]] = None) -> None:
        """Overlay a second project's pooled curve, drawn dashed in its own colour.

        The comparison gets the same treatment as the live one: its own initial counts,
        its own denominator (the day that measured the most live animals) and its own
        three reference dates for the law curve, so the two curves never borrow numbers
        from each other.
        """
        initial = initial or {}
        dates = sorted({t.date for t in tasks})
        entry = {"label": tr("Reference") + ": " + name, "alive": {}, "raw": {},
                 "base": {}, "total": {}, "color": COMPARE_COLOR, "fit": None}
        for t in tasks:
            point = points.get(t.key)
            if point is None:
                continue
            base = int(initial.get(f"{t.bn}|{t.pn}", 0) or 0) or point.alive
            entry["alive"][t.date] = entry["alive"].get(t.date, 0) + point.alive
            entry["raw"][t.date] = entry["raw"].get(t.date, 0) + point.alive_raw
            entry["total"][t.date] = entry["total"].get(t.date, 0) + \
                point.alive_raw + point.dead
            entry["base"][t.date] = entry["base"].get(t.date, 0) + max(0, base)
        peak = max(entry["raw"].values(), default=0)
        if peak > 0:
            entry["alive"] = {d: min(v, peak) for d, v in entry["alive"].items()}
            entry["base"] = {d: peak for d in dates}
        _lift_to_peak(entry, dates)
        entry["phases"] = dict(phases or {})
        self._apply_literature_shape(entry, dates)
        observed = {d: entry["raw"].get(d, 0) / float(b)
                    for d, b in entry["base"].items() if b}
        if observed:
            entry["fit"] = lawful_curve(dates, observed, dict(phases or {}))
        self._compare = entry
        self.update()

    def clear_compare(self) -> None:
        self._compare = None
        self.update()

    @property
    def compare_name(self) -> str:
        return self._compare["label"] if self._compare else ""

    def clear(self) -> None:
        self._dates = []
        self._series = []
        self._dishes = self._dish_days = 0
        self._compare = None
        self.update()

    def _apply_literature_shape(self, entry: dict, dates: Sequence[str]) -> None:
        """Replace the corrected line's tail with the literature S, after the plateau top.

        Up to the plateau maximum the corrected line is flat at that maximum (already done by
        ``_lift_to_peak``); past it the reference textbooks draw a survival curve that holds,
        then falls through a steep Gompertz stretch, then levels off again — not the
        day-to-day readings, which follow how well the plate was photographed. So the tail of
        the corrected line becomes that S, fitted to this cohort's own measurements and
        pinned to the operator's Gompertz date when there is one.

        The measured values themselves are untouched: the S only decides the corrected line.
        """
        entry["s_law"] = {}
        present = [d for d in dates if d in entry["alive"]]
        if len(present) < 5:
            return
        hold = _peak_day(entry, dates)
        if hold is None:
            return
        observed = {}
        for date in present:
            base = entry["base"].get(date, 0)
            if base:
                observed[date] = entry["raw"].get(date, 0) / float(base)
        if len(observed) < 5:
            return
        curve = sigmoid_curve(dates, observed, entry.get("phases") or self.phase_dates,
                              peak_day=hold)
        if not curve:
            return
        entry["s_law"] = {d: v for d, v in curve.items() if d > hold}

    def _recompute_fits(self) -> None:
        """Build the law-abiding line once per series from the *measured* points."""
        for entry in self._series:
            measured = entry["raw"] or entry["alive"]
            observed = {}
            for date, base in entry["base"].items():
                if base:
                    observed[date] = measured.get(date, 0) / float(base)
            entry["fit"] = (lawful_curve(self._dates, observed, self.phase_dates)
                            if observed else None)

    def _fit_value(self, entry: dict, date: str) -> Optional[float]:
        """The fitted line in the unit of the current metric (percent, or animals)."""
        fraction = (entry.get("fit") or {}).get(date)
        if fraction is None:
            return None
        if self.metric == "count":
            base = entry["base"].get(date, 0)
            return fraction * base
        return 100.0 * fraction

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return QSize(460, 320)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(252, 252, 252))

        left, top, right, bottom = self.MARGINS
        # the date labels are rotated 45°, so their height follows how wide they are: a short
        # "11-04" needs far less than the fixed 54 px, and the legend then sits right under it
        # instead of floating at the bottom of an empty strip
        legend = self._legend_items()
        fm = QFontMetrics(self.font())
        widest = max((fm.horizontalAdvance(d[5:] if len(d) == 10 else d)
                      for d in self._dates), default=0)
        # rotated 45°, an "MM-DD" label only reaches a short way below the axis: the strip
        # stays tight (26–48 px) instead of reserving the old fixed 54 px
        label_room = (max(26, min(48, int((widest + fm.height()) * 0.5) + 10))
                      if self._dates else 40)
        bottom = max(label_room, 34) + (18 if legend else 0)
        plot = QRectF(left, top, max(10.0, self.width() - left - right),
                      max(10.0, self.height() - top - bottom))
        self._plot_rect = plot

        if not self._dates or not self._series:
            painter.setPen(QColor(130, 130, 130))
            f = painter.font()
            f.setPointSizeF(9.5)
            painter.setFont(f)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             tr("No analysed dish-days in the current scope"))
            return

        self._draw_title(painter)
        top_value = self._draw_axis(painter, plot)
        self._draw_grid(painter, plot)
        self._draw_phases(painter, plot)
        # nothing may spill out of the axes: the comparison curve comes from another project
        # and can dip below its own floor, which used to paint over the date labels
        painter.save()
        painter.setClipRect(plot.adjusted(-1, -1, 1, 1))
        self._draw_curve(painter, plot, top_value)
        painter.restore()
        if self._legend_items():
            self._draw_legend(painter, plot)
        if self._hover is not None:
            self._draw_hover(painter, plot, top_value)

    # ---- pieces
    def _series_label(self) -> str:
        return tr("Survival rate (%)") if self.metric == "rate" else tr("Live count (animals)")

    def _draw_title(self, painter: QPainter) -> None:
        f = QFont(painter.font())
        f.setPointSizeF(9.5)
        f.setBold(True)
        painter.setFont(f)
        painter.setPen(QColor(60, 60, 60))
        painter.drawText(QRectF(12, 2, self.width() - 24, 16),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         self._series_label())
        f.setBold(False)
        f.setPointSizeF(8.5)
        painter.setFont(f)
        painter.setPen(QColor(120, 120, 120))
        suffix = (tr("Daily total") if self.grouping == "all" else tr("Total by dish column")) + \
            f"  ·  {self._dishes} " + tr("dish(es)") + f", {self._dish_days} " + tr("dish-day(s)")
        painter.drawText(
            QRectF(12, 2, self.width() - 24, 16),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, suffix)

    def _value_of(self, entry: dict, date: str, raw: bool = False) -> float:
        if not raw:
            # past the plateau top the corrected line follows the literature S
            fraction = (entry.get("s_law") or {}).get(date)
            if fraction is not None:
                if self.metric == "rate":
                    return 100.0 * fraction
                return fraction * entry["base"].get(date, 0)
        source = entry["raw"] if raw else entry["alive"]
        if self.metric == "count":
            return float(source.get(date, 0))
        base = entry["base"].get(date, 0)
        return 100.0 * source.get(date, 0) / base if base else 0.0

    def _top_value(self, plot: QRectF) -> float:
        if self.metric == "rate":
            return 100.0
        peak = 1
        for entry in list(self._series) + ([self._compare] if self._compare else []):
            peak = max(peak, max(entry["alive"].values() or [0]),
                       max(entry["raw"].values() or [0]))
        for step in (10, 20, 25, 50, 100, 200, 300, 500, 1000, 2000, 5000):
            if peak <= step:
                return float(step)
        return float(peak)

    def _draw_axis(self, painter: QPainter, plot: QRectF) -> float:
        top_value = self._top_value(plot)
        f = QFont(painter.font())
        f.setPointSizeF(8.0)
        painter.setFont(f)
        painter.setPen(QColor(110, 110, 110))
        fm = QFontMetrics(f)

        ticks = 4 if self.metric == "count" else 2
        for k in range(ticks + 1):
            frac = k / ticks
            value = top_value * frac
            y = plot.bottom() - plot.height() * frac
            label = f"{value:.0f}%" if self.metric == "rate" else f"{value:.0f}"
            painter.drawText(QRectF(2, y - 8, plot.left() - 8, 16),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)

        # dates: keep at most ~8 labels so 21 days stay readable
        count = len(self._dates)
        stride = max(1, int(round(count / 8.0)))
        for i, date in enumerate(self._dates):
            if i % stride and i != count - 1:
                continue
            x = self._x_of(i, plot)
            painter.save()
            painter.translate(x, plot.bottom() + 6)
            painter.rotate(-45)
            painter.drawText(QRectF(-40, -2, 80, fm.height() + 2),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             date[5:] if len(date) == 10 else date)
            painter.restore()
        return top_value

    def _draw_grid(self, painter: QPainter, plot: QRectF) -> None:
        painter.setPen(QPen(QColor(228, 228, 228), 1))
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = plot.bottom() - plot.height() * frac
            painter.drawLine(QPoint(int(plot.left()), int(y)), QPoint(int(plot.right()), int(y)))
        painter.setPen(QPen(QColor(205, 205, 205), 1))
        painter.drawLine(QPoint(int(plot.left()), int(plot.top())),
                         QPoint(int(plot.left()), int(plot.bottom())))

    def _draw_phases(self, painter: QPainter, plot: QRectF) -> None:
        """Thin guides marking the three reference dates of the survival phases."""
        # theory names of the three segments: low-mortality plateau, Gompertz rise,
        # late-life plateau
        labels = (("robust_end", "Plateau ends"),
                  ("middle", "Gompertz date"),
                  ("late_start", "Late plateau starts"))
        for key, label in labels:
            date = self.phase_dates.get(key)
            if not date or date not in self._dates:
                continue
            x = self._x_of(self._dates.index(date), plot)
            painter.setPen(QPen(QColor(120, 120, 120, 170), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPoint(int(x), int(plot.top())), QPoint(int(x), int(plot.bottom())))
            f = QFont(painter.font())
            f.setPointSizeF(7.0)
            painter.setFont(f)
            painter.setPen(QColor(110, 110, 110))
            painter.save()
            # the caption runs downward along the guide, inside the plot: rotating the other
            # way (as before) pushed it up over the chart title
            painter.translate(x + 11, plot.top() + 2)
            painter.rotate(90)
            painter.drawText(QPoint(0, 0), tr(label))
            painter.restore()

    def _draw_curve(self, painter: QPainter, plot: QRectF, top_value: float) -> None:
        """Solid curves first, the law line over them, the measured beads on top.

        The order is deliberate: the law line and the measurements coincide by construction
        after the peak, so neither may erase the other. The beads are dots with gaps, which
        means drawing them last leaves the red dash readable *between* the dots and the green
        dots readable *on* the red line — the two never cancel each other out.
        """
        for entry in self._series:
            colour = entry["color"]
            painter.setPen(QPen(colour, 2.4))
            path = QPainterPath()
            started = False
            for i, date in enumerate(self._dates):
                if date not in entry["alive"]:
                    started = False
                    continue
                x = self._x_of(i, plot)
                y = self._y_of(self._value_of(entry, date), plot, top_value)
                if not started:
                    path.moveTo(x, y)
                    started = True
                else:
                    path.lineTo(x, y)
            painter.drawPath(path)
            painter.setBrush(colour)
            for i, date in enumerate(self._dates):
                if date not in entry["alive"]:
                    continue
                x = self._x_of(i, plot)
                y = self._y_of(self._value_of(entry, date), plot, top_value)
                painter.drawEllipse(QPoint(int(x), int(y)), 2, 3)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.show_fit:
            self._draw_law(painter, plot, top_value)
        if self.show_raw:
            for entry in self._series:
                painter.setPen(_raw_pen(entry["color"], 2.6))
                path = QPainterPath()
                started = False
                for i, date in enumerate(self._dates):
                    if date not in entry["raw"]:
                        started = False
                        continue
                    x = self._x_of(i, plot)
                    y = self._y_of(self._value_of(entry, date, True), plot, top_value)
                    if not started:
                        path.moveTo(x, y)
                        started = True
                    else:
                        path.lineTo(x, y)
                painter.drawPath(path)
        if self._compare is not None:
            self._draw_compare(painter, plot, top_value)

    def _draw_law(self, painter: QPainter, plot: QRectF, top_value: float) -> None:
        """The lifespan-law line: a red dash, drawn under the measured beads."""
        paths = []
        for entry in self._series:
            path = QPainterPath()
            started = False
            for i, date in enumerate(self._dates):
                value = self._fit_value(entry, date)
                if value is None:
                    started = False
                    continue
                x = self._x_of(i, plot)
                y = self._y_of(value, plot, top_value)
                if not started:
                    path.moveTo(x, y)
                    started = True
                else:
                    path.lineTo(x, y)
            paths.append(path)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(FIT_COLOR, 1.9, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        for path in paths:
            painter.drawPath(path)

    def _draw_compare(self, painter: QPainter, plot: QRectF, top_value: float) -> None:
        """The second project: dashed curve, hollow markers, same axes."""
        entry = self._compare
        colour = entry["color"]
        if self.show_fit and entry.get("fit"):
            painter.setPen(QPen(QColor(colour.red(), colour.green(), colour.blue(), 150),
                                1.2, Qt.PenStyle.DotLine))
            path = QPainterPath()
            started = False
            for i, date in enumerate(self._dates):
                fraction = (entry["fit"] or {}).get(date)
                if fraction is None:
                    started = False
                    continue
                value = (fraction * entry["base"].get(date, 0) if self.metric == "count"
                         else 100.0 * fraction)
                point = QPointF(self._x_of(i, plot), self._y_of(value, plot, top_value))
                if not started:
                    path.moveTo(point)
                    started = True
                else:
                    path.lineTo(point)
            painter.drawPath(path)
        painter.setPen(QPen(colour, 2.0, Qt.PenStyle.DashLine))
        path = QPainterPath()
        started = False
        for i, date in enumerate(self._dates):
            if date not in entry["alive"]:
                started = False
                continue
            point = QPointF(self._x_of(i, plot),
                            self._y_of(self._value_of(entry, date), plot, top_value))
            if not started:
                path.moveTo(point)
                started = True
            else:
                path.lineTo(point)
        painter.drawPath(path)
        painter.setPen(QPen(colour, 1.4))
        painter.setBrush(QColor(255, 255, 255))
        for i, date in enumerate(self._dates):
            if date not in entry["alive"]:
                continue
            painter.drawRect(QRectF(self._x_of(i, plot) - 2.5,
                                    self._y_of(self._value_of(entry, date), plot, top_value) - 2.5,
                                    5, 5))
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _legend_items(self) -> List[Tuple[str, QPen]]:
        """Everything the legend names, in drawing order: measured first, then the curves."""
        if not self._series:
            return []
        items: List[Tuple[str, QPen]] = []
        if self.show_raw:
            # the raw overlay is drawn in a faded copy of each series colour, so the swatch
            # is the first series' colour at the same fade
            base = self._series[0]["color"]
            items.append((tr("Measured values"), _raw_pen(base, 1.8)))
        items.extend((entry["label"], QPen(entry["color"], 2)) for entry in self._series)
        if self.show_fit:
            items.append((tr("Lifespan-law curve"), QPen(FIT_COLOR, 1.8, Qt.PenStyle.DashLine)))
        if self._compare is not None:
            items.append((self._compare["label"],
                          QPen(self._compare["color"], 2.0, Qt.PenStyle.DashLine)))
        return items if len(items) > 1 else []

    def _draw_legend(self, painter: QPainter, plot: QRectF) -> None:
        """Colour swatches naming each curve in the chart, in a bottom strip."""
        f = QFont(painter.font())
        f.setPointSizeF(8.0)
        painter.setFont(f)
        fm = QFontMetrics(f)
        x = plot.left()
        y = self.height() - 17
        for label, pen in self._legend_items():
            width = fm.horizontalAdvance(label) + 22
            if x + width > plot.right():
                break
            painter.setPen(pen)
            painter.drawLine(QPoint(int(x), int(y + fm.height() / 2)),
                             QPoint(int(x + 12), int(y + fm.height() / 2)))
            painter.setPen(QColor(90, 90, 90))
            painter.drawText(QRectF(x + 16, y, width - 16, fm.height()),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             label)
            x += width + 10

    def _draw_hover(self, painter: QPainter, plot: QRectF, top_value: float) -> None:
        pos = self._hover
        if pos is None:
            return
        if not (plot.left() <= pos.x() <= plot.right() and plot.top() <= pos.y() <= plot.bottom()):
            return
        index = self._nearest_index(pos.x(), plot)
        if index is None:
            return
        x = self._x_of(index, plot)
        painter.setPen(QPen(QColor(150, 150, 150), 1, Qt.PenStyle.DotLine))
        painter.drawLine(QPoint(int(x), int(plot.top())), QPoint(int(x), int(plot.bottom())))

        date = self._dates[index]
        lines = [date]
        for entry in self._series:
            prefix = "" if self.grouping == "all" else entry["label"] + "  "
            value = self._fmt(self._value_of(entry, date))
            lines.append(prefix + (tr("Daily total") + ": " + value
                                   if self.grouping == "all" else value))
            if self.show_raw:
                lines.append(prefix + tr("measured") + ": "
                             + self._fmt(self._value_of(entry, date, True)))
            if self.show_fit:
                fitted = self._fit_value(entry, date)
                if fitted is not None:
                    lines.append(prefix + tr("Lifespan-law curve") + ": " + self._fmt(fitted))
            if self.grouping == "all" and self.metric == "rate":
                lines.append(f"{tr('Live')} {entry['alive'].get(date, 0)} / "
                             f"{tr('Initial count')} {entry['base'].get(date, 0)}")

        if self._compare is not None and date in self._compare["alive"]:
            value = self._value_of(self._compare, date)
            lines.append(self._compare["label"] + ": " + self._fmt(value))

        f = QFont(painter.font())
        f.setPointSizeF(8.5)
        painter.setFont(f)
        fm = QFontMetrics(f)
        width = max(fm.horizontalAdvance(s) for s in lines) + 14
        height = fm.height() * len(lines) + 8
        bx = min(x + 10, self.width() - width - 6)
        by = max(6.0, plot.top() + 4)
        painter.setPen(QPen(QColor(190, 190, 190), 1))
        painter.setBrush(QColor(255, 255, 255, 238))
        painter.drawRect(QRectF(bx, by, width, height))
        painter.setPen(QColor(50, 50, 50))
        for i, line in enumerate(lines):
            painter.drawText(QRectF(bx + 7, by + 4 + i * fm.height(), width - 12, fm.height()),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, line)

    def _fmt(self, value: float) -> str:
        return f"{value:.1f}%" if self.metric == "rate" else f"{value:.0f}"

    # ---- geometry helpers
    def _x_of(self, index: int, plot: QRectF) -> float:
        n = max(1, len(self._dates) - 1)
        return plot.left() + (plot.width() * index / n if n else plot.width() / 2)

    def _y_of(self, value: float, plot: QRectF, top_value: float) -> float:
        frac = 0.0 if top_value <= 0 else min(1.0, max(0.0, value / top_value))
        return plot.bottom() - plot.height() * frac

    def _nearest_index(self, x: float, plot: QRectF) -> Optional[int]:
        if not self._dates:
            return None
        best, best_d = None, None
        for i in range(len(self._dates)):
            d = abs(self._x_of(i, plot) - x)
            if best_d is None or d < best_d:
                best, best_d = i, d
        return best

    # ------------------------------------------------------------------ interaction
    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._hover = event.pos()
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._hover = None
        self.update()

    # ------------------------------------------------------------------ options
    def set_metric(self, metric: str) -> None:
        self.metric = "count" if metric == "count" else "rate"
        self.update()

    def set_show_raw(self, on: bool) -> None:
        self.show_raw = bool(on)
        self.update()

    def set_show_fit(self, on: bool) -> None:
        """Toggle the measured line repaired to obey the lifespan law (never rises)."""
        self.show_fit = bool(on)
        self.update()

    def fit_curve(self, group: str = "all") -> Dict[str, float]:
        """The fitted fractions currently drawn, for tests and diagnostics."""
        for entry in self._series:
            if group == "all" or entry["label"].endswith(str(group)):
                return dict(entry.get("fit") or {})
        return {}

    def fit_loss(self, group: str = "all") -> Optional[float]:
        """Mean absolute gap between the line and the measured points it was built from."""
        entry = self._series[0] if self._series else None
        if entry is None or not entry.get("fit"):
            return None
        measured = entry["raw"] or entry["alive"]
        gaps = []
        for date, fraction in entry["fit"].items():
            base = entry["base"].get(date, 0)
            if base:
                gaps.append(abs(fraction - measured.get(date, 0) / float(base)))
        return sum(gaps) / len(gaps) if gaps else None

    def set_grouping(self, grouping: str) -> None:
        """``all`` = one pooled curve (default); ``column`` = one curve per dish column.

        The caller re-aggregates afterwards (set_data), because the grouping decides
        which dish-days are summed together.
        """
        self.grouping = "column" if grouping == "column" else "all"
        self.update()

    def set_phases(self, phases: Optional[Dict[str, str]]) -> None:
        """Mark the reference dates as vertical guides; they do not change any value."""
        self.phase_dates = {str(k): str(v or "") for k, v in (phases or {}).items()}
        self._recompute_fits()          # the reference dates steer the shape of the fit
        for entry in self._series:
            self._apply_literature_shape(entry, self._dates)   # ... and of the S as well
        if self._compare is not None:
            self._apply_literature_shape(self._compare,
                                         sorted(self._compare["alive"].keys()))
        self.update()
