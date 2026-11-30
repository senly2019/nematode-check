# -*- coding: utf-8 -*-
"""Main window: scan folders -> detect one dish-day -> curate boxes -> classify viability -> manual curation -> export.

Three panes:
* left 'Console': dataset root, model parameters, task list (one task = one dish-day)
* central '1  Annotate and classify': canvas (delete / draw boxes), box list, viability
* central '2  Summary and export': summary table, result files and the SQLite export
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional

from PyQt6.QtCore import (Qt, QRect, QThread, QTimer, QSize, QEvent, QEventLoop,
                           pyqtSignal)
from PyQt6.QtGui import (QAction, QBrush, QColor, QKeySequence, QPainter, QShortcut)
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox,
                             QDialog, QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                             QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar,
                             QPushButton, QSpinBox, QSizePolicy, QSlider, QSplitter,
                             QStyledItemDelegate, QTableWidget,
                             QTableWidgetItem, QToolBar, QToolButton,
                             QVBoxLayout, QWidget, QTreeWidget, QTreeWidgetItem,
                             QFrame, QScrollArea)

from py_ablation.vision import imwrite

from .canvas import BoxCanvas
from .chart import SurvivalChart
from .datefield import DateField
from .engine import (SENSITIVITY_DEFAULT, Engine, limit_opencv_threads, parse_sensitivity,
                     probe_blank, release_memory, scan_folder)
from .paths import display_path, store_path
from .player import MAX_SIDE, FrameCache, RegisteredFrameCache, build_frame_list
from .state import (ANNOTATED_DIR, EDIT_LOG_CSV, LABEL_DIR, PER_WORM_CSV,
                    PROJECT_FILE, STATUS_LABELS, SUMMARY_CSV, AnalysisScope, Box, EditLog,
                    Project, TaskState, credit_review_seconds, export_labels,
                    export_per_worm_csv, export_sqlite, export_summary_csv, survival_series,
                    db_filename, suggest_phases)
from .worker import AnalysisWorker, ScanWorker, SharpnessWorker
from .yolo_export import YOLO_DIR, export_yolo_dataset
from .scope_dialog import DishScopeDialog, describe_selection
from .headfilter import FilterHeader, FilterPopup
from .i18n import LANGS, TrLabel, apply_language, lang, set_lang, settings, tr

LOG_LINES_KEPT = 20000       # run log held for the double-click window; the file keeps all

# left panel and the right-hand column: one width for both, so the image is framed evenly;
# the left panel can be dragged from DOCK_MIN_WIDTH up to whatever the central column gives
DOCK_WIDTH = 400
DOCK_MIN_WIDTH = 220

# the auto-analysis button runs one of three modes; the first one is the default
def align_verdicts(current: list, results: list, order: list = None):
    """Pair verdicts with boxes by identity, never by position.

    ``order`` is the box list the worker was launched with; ``current`` is the live
    list now. A box deleted while the run was in flight is dropped (its verdict must
    not land on a neighbour) and a box added mid-run keeps no verdict, so the caller
    can report how many were thrown away.
    """
    if order is None:
        pairs = list(zip(current, results))
        return pairs, 0
    live = {id(b) for b in current}
    kept, skipped = [], 0
    for i in range(min(len(order), len(results))):
        if id(order[i]) in live:
            kept.append((order[i], results[i]))
        else:
            skipped += 1
    return kept, skipped


AUTO_MODES = ("both", "detect", "classify")
AUTO_MODE_TEXTS = (
    ("both", "① Auto-analyse everything in the range (detect + classify)"),
    ("detect", "① Auto-analyse everything in the range (detect only)"),
    ("classify", "① Auto-analyse everything in the range (classify only)"),
)
AUTO_MODE_MENU = (
    ("both", "Detect + classify"),
    ("detect", "Detect only"),
    ("classify", "Classify only"),
)

STATUS_COLOR = {
    "blank": QColor(150, 150, 150),   # an empty recording: greyed out, nothing to judge
    "pending": QColor(150, 150, 150),
    "reviewing": QColor(220, 150, 40),
    "analyzed": QColor(60, 170, 80),
    "corrected": QColor(60, 120, 210),
}

# the stage code the classifier stored -> the words the table shows; the code itself stays
# in the cell's sort key, so sorting and the CSV keep the raw value
STAGE_TEXT = {
    "template": "Template",
    "heatmap_half": "Heat map · first half",
    "heatmap_bigger": "Heat map · growing",
    "heatmap_smaller": "Heat map · shrinking",
    "differential": "Quadrant differential",
    "adaptive_half": "Low contrast · first half",
    "adaptive_bigger": "Low contrast · growing",
    "adaptive_smaller": "Low contrast · shrinking",
    "adaptive_low_contrast": "Low contrast",
    "adaptive_quadrant": "Low contrast · differential",
    "dead_default": "No motion found",
    "insufficient_frames": "Too few frames",
}


class TaskRowDelegate(QStyledItemDelegate):
    """Draw a pale floral underline under dish-days that are not judged yet.

    The task list is the operator's to-do list: pending / reviewing rows get one soft
    line at their bottom edge, so "what is still open" reads at a glance without
    changing the text colours that already carry the status.
    """

    PENDING_FLAG = int(Qt.ItemDataRole.UserRole) + 1
    COLOR_UNADVISED = QColor(244, 196, 213)      # pale floral pink

    def paint(self, painter, option, index):      # noqa: N802 - Qt naming
        super().paint(painter, option, index)
        first = index.siblingAtColumn(0)
        if not first.data(self.PENDING_FLAG):
            return
        painter.save()
        rect = option.rect
        painter.fillRect(QRect(rect.left(), rect.bottom() - 1, rect.width(), 1),
                         self.COLOR_UNADVISED)
        painter.restore()


class ElidedTrLabel(TrLabel):
    """One-line hint label: elides the text instead of wrapping onto three lines.

    The full sentence stays available as the tooltip, so nothing is lost, but the
    bottom row keeps the height of the buttons beside it.
    """

    def minimumSizeHint(self):                    # noqa: N802 - Qt naming
        # the text is elided anyway, so a long sentence must not widen the window
        hint = super().minimumSizeHint()
        hint.setWidth(60)
        return hint

    def paintEvent(self, event):                  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setPen(QColor(136, 136, 136))
        rect = self.rect().adjusted(0, 0, -2, 0)
        text = self.fontMetrics().elidedText(self.text(),
                                             Qt.TextElideMode.ElideRight, rect.width())
        painter.drawText(rect, int(self.alignment()), text)
        painter.end()


class SummaryItem(QTableWidgetItem):
    """Table cell that shows text but sorts by an explicit key.

    The summary table mixes numbers with "-" for dish-days that are not analysed yet,
    so plain text sorting would put "9" after "10". Each cell carries a sort key of the
    form (has_value, value): missing values sort first, numbers compare as numbers,
    text compares as text.
    """

    def __init__(self, text: str, sort_key=None):
        super().__init__(text)
        self._sort_key = sort_key

    def __lt__(self, other):        # type: ignore[override]
        key_a = self._sort_key
        key_b = getattr(other, "_sort_key", None)
        if key_a is None or key_b is None:
            return super().__lt__(other)
        try:
            return key_a < key_b
        except TypeError:
            return super().__lt__(other)


class TaskTreeItem(QTreeWidgetItem):
    """Dish-day row that sorts on a typed key instead of on the displayed text.

    "3/28" and "12/4" would otherwise compare as text; the status column would sort
    by its translated label. Each of the four columns carries its own tuple, so a
    header click orders the task list the way the data reads.
    """

    def __init__(self, texts, sort_keys):
        super().__init__(texts)
        self._sort_keys = sort_keys

    def __lt__(self, other):        # type: ignore[override]
        tree = self.treeWidget()
        col = tree.sortColumn() if tree is not None else 0
        key_a = self._sort_keys[col]
        key_b = getattr(other, "_sort_keys", [None] * 5)[col]
        if key_a is None or key_b is None:
            return super().__lt__(other)
        try:
            return key_a < key_b
        except TypeError:
            return super().__lt__(other)

# live counts moved by the survival model (calibration + non-increasing projection)
CORRECTION_COLOR = QColor(200, 95, 0)

# every numeric/boolean setting the UI owns, with the type used when reading it back
PARAM_TYPES = {
    "model": str,
    "conf": float,
    "iou": float,
    "expand": int,
    "pad": int,
    "max_frames": int,
    "min_frames": int,
    "heat_threshold": int,
    "sensitivity": float,
    "parallel": int,
    "auto_next": bool,
    "edit_auto": bool,
}


def default_parallel() -> int:
    """Workers used by a batch run when the operator has not chosen a number.

    Two, because the batch turned out to be bound by frame decoding rather than by
    arithmetic: on a 16-core machine 2 workers re-classified 502 dish-days in 19.8 min,
    while 8 took 3.7 s per dish-day and would have needed about 31 min. Every dish-day
    reads a dozen JPEGs from the same disk, so more workers only fight over I/O.
    """
    cores = os.cpu_count() or 2
    return 1 if cores <= 2 else 2


def coerce_param(key: str, raw):
    """Turn a value read from QSettings or a JSON file into the type the engine expects."""
    typ = PARAM_TYPES[key]
    if typ is bool:
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    if typ is str:
        return str(raw or "")
    if typ is int:
        return int(float(raw))
    return float(raw)


def params_from_payload(payload) -> Dict[str, object]:
    """Extract a usable parameter dict from a preset file (``{"params": {...}}`` or bare)."""
    data = payload if isinstance(payload, dict) else None
    if isinstance(data, dict) and isinstance(data.get("params"), dict):
        data = data["params"]
    if not isinstance(data, dict):
        return {}
    out: Dict[str, object] = {}
    for key in PARAM_TYPES:
        if key not in data:
            continue
        try:
            out[key] = coerce_param(key, data[key])
        except (TypeError, ValueError):
            continue
    return out
CORRECTION_REASONS = {
    "scale": "Calibrated: scaled by the initial count of this dish, because the detector "
             "under-counts",
    "cap": "Capped: a plate cannot hold more live animals than its initial count, so this day "
           "stops at that number",
    "clip": "Held: measured data is used as it stands, but a day that would read higher "
            "than the corrected day before it is held at that value, because a cohort cannot gain animals",
    "robust": "Robust phase: survival is near 100 %, so the days up to the robust-phase end "
              "keep the initial count of the dish",
    "valley": "Trough filled: inside the middle phase a dip between two higher readings "
              "is replaced by a straight line joining the peak before the dip and the day "
              "the count recovers to that peak",
}

def _message(parent, icon, title: str, text: str, buttons=None, default=None) -> int:
    """A message box that cannot hide behind another program's window.

    A plain ``QMessageBox.question(parent, …)`` is only raised inside this application:
    when the operator has the microscope software, a browser or an Explorer window in
    front, the box opens *behind* it and the click on a button looks like it did nothing
    at all (exactly what happened with "analyse everything"). The box is therefore
    created here with the always-on-top flag, raised and activated before it blocks, and
    sized to the text instead of to a default rectangle.
    """
    from PyQt6.QtWidgets import QApplication

    box = QMessageBox(parent)
    box.setIcon(icon)
    box.setWindowTitle(tr(title))
    box.setText(tr(text))
    if buttons is not None:
        box.setStandardButtons(buttons)
    if default is not None:
        box.setDefaultButton(default)
    # modality first, the always-on-top flag last: setting the modality resets the window
    # flags, and a reset flag means the box can end up behind another program again
    box.setWindowModality(Qt.WindowModality.ApplicationModal)
    box.setWindowFlags(box.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
    box.show()
    box.raise_()
    box.activateWindow()
    handle = box.windowHandle()
    if handle is not None:
        handle.requestActivate()
    QApplication.processEvents()        # let it paint before the modal loop blocks
    box.raise_()
    try:
        return box.exec()
    finally:
        box.deleteLater()


def msg_information(parent, title: str, text: str, *args, **kwargs):
    buttons = args[0] if args else kwargs.pop("buttons", None)
    return _message(parent, QMessageBox.Icon.Information, title, text, buttons,
                    QMessageBox.StandardButton.Ok)


def msg_warning(parent, title: str, text: str, *args, **kwargs):
    buttons = args[0] if args else kwargs.pop("buttons", None)
    return _message(parent, QMessageBox.Icon.Warning, title, text, buttons,
                    QMessageBox.StandardButton.Ok)


def msg_critical(parent, title: str, text: str, *args, **kwargs):
    buttons = args[0] if args else kwargs.pop("buttons", None)
    return _message(parent, QMessageBox.Icon.Critical, title, text, buttons,
                    QMessageBox.StandardButton.Ok)


def msg_question(parent, title: str, text: str, *args, **kwargs):
    buttons = args[0] if args else kwargs.pop("buttons", None)
    buttons = buttons or (QMessageBox.StandardButton.Yes |
                          QMessageBox.StandardButton.No)
    return _message(parent, QMessageBox.Icon.Question, title, text, buttons,
                    QMessageBox.StandardButton.Yes)


def _is_derived_output(path: str, root: str) -> bool:
    """True when *path* is the automatic default <some dataset>/ReviewOutput.

    The folder name alone is enough: the tool only ever invents that name inside a
    dataset folder, so a field still carrying it belongs to an earlier dataset root.
    """
    if not path:
        return False
    if root and os.path.normcase(path) == os.path.normcase(os.path.join(root, "ReviewOutput")):
        return True
    return os.path.basename(os.path.normpath(path)).lower() == "reviewoutput"


class MainWindow(QMainWindow):
    FILTER_COLUMNS = (1, 2, 3)      # dish, date, status: the columns with a header filter
    log_appended = pyqtSignal(str)      # one line just went into the run log

    def __init__(self, project_root: str):
        super().__init__()
        self.project_root = project_root
        self.engine = Engine(project_root)
        self.project = Project()
        # a second project opened next to this one for an A/B experiment (chart overlay)
        self._compare_project: Optional[Project] = None
        self._compare_path = ""
        # the output folder shown in the field when it is only the derived default
        # <dataset>/ReviewOutput: a different dataset must re-derive it, not inherit it
        self._auto_output = ""
        self._last_root = ""
        # background scan state: the scan runs in its own thread and reports progress
        self._scan_worker: Optional[ScanWorker] = None
        self._scan_ctx: dict = {}
        self._scan_stage = "scan"
        self.current_key: Optional[str] = None
        self.worker: Optional[AnalysisWorker] = None
        self._sharp_worker: Optional[SharpnessWorker] = None
        self._sharp_quiet = False
        self.undo_stack: List[dict] = []
        self.edit_log: Optional[EditLog] = None
        self._last_action_ts: Dict[str, float] = {}

        # automatic-then-manual workflow: one queue for "auto-analyse everything",
        # one context for the job currently running, one debounce timer for the
        # re-classification that follows a box edit
        self._worker_ctx: Dict[str, object] = {"kind": "", "auto": False, "batch": False}
        self._batch_queue: List[str] = []
        self._batch_workers: Dict[int, dict] = {}
        self._batch_total = 0
        self._batch_done = 0
        self._batch_active = False
        self._batch_mode = "both"       # detect | classify | both, the mode of the running batch
        self._cv_threads = 0
        self._scope_dishes: List[str] = []      # empty list = every dish in the dataset
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.setInterval(450)
        self._auto_timer.timeout.connect(self._reclassify_current)

        # frame playback state
        self.play_cache = FrameCache()
        self.play_reg_cache = None          # RegisteredFrameCache, created on first registered frame
        self.play_paths: List[str] = []
        self.play_index = 0
        self._frame_list_cache: Dict[str, List[str]] = {}
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.on_play_tick)
        # deferred layout fixes run on timers owned by the window, so they can never fire
        # into a window that is already gone (maximising fires changeEvent as well)
        self._width_timer = QTimer(self)
        self._width_timer.setSingleShot(True)
        self._width_timer.timeout.connect(self._apply_initial_widths)
        self._dock_timer = QTimer(self)
        self._dock_timer.setSingleShot(True)
        self._dock_timer.timeout.connect(self._restore_dock_if_wanted)

        self.setWindowTitle("Nematode Viability Review — Annotation and Curation")
        # the work page needs the whole screen: three columns of tables, the plate and the
        # chart do not fit in a default window, so the window opens maximised (1720x980 is
        # only the fallback geometry used when the window is restored un-maximised)
        self.resize(1720, 980)
        self.setWindowState(Qt.WindowState.WindowMaximized)
        self._loading_params = True
        self._build_ui()
        self._sync_models()
        self._load_user_paths()
        try:
            self._load_user_params()
            self.apply_params_to_ui()
        finally:
            self._loading_params = False
        self._update_actions()
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.on_undo)
        QShortcut(QKeySequence("Ctrl+Left"), self, activated=self.on_prev_task)
        QShortcut(QKeySequence("Ctrl+Right"), self, activated=self.on_next_task)

    # ================================================================ UI
    def _build_ui(self) -> None:
        self._build_toolbar()
        self.setCentralWidget(self._build_central())
        self._dock = self._build_dock()
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self._dock)
        # a closed dock cannot be brought back any other way: there is no menu bar,
        # and the layout is deliberately not persisted between sessions
        self.act_console = QAction("Show/hide console", self)
        self.act_console.setCheckable(True)
        self.act_console.setChecked(True)
        self.act_console.setToolTip("Collapse or restore the left console panel (F2). The layout is "
                                    "not saved, so restarting the tool always shows it again.")
        self.act_console.setShortcut(QKeySequence("F2"))
        self._dock_wanted = True          # what the operator asked for, not what Qt reports
        self.act_console.toggled.connect(self._on_console_action)
        self._dock.visibilityChanged.connect(self._on_dock_visibility)
        self._tb.addSeparator()
        self._tb.addAction(self.act_console)
        self._build_statusbar()
        apply_language(self)
        apply_language(self)
        self._sync_tasks_title()

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main", self)
        self._tb = tb
        tb.setIconSize(QSize(18, 18))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(tb)

        self.act_open = QAction("Open data folder", self)
        self.act_open.triggered.connect(self.on_browse_root)
        tb.addAction(self.act_open)

        self.act_scan = QAction("Scan dataset", self)
        self.act_scan.triggered.connect(self.on_scan)
        tb.addAction(self.act_scan)
        tb.addSeparator()

        self.act_analyze = QAction("Auto-analyse this dish", self)
        self.act_analyze.setToolTip(tr("Analyse only the selected dish-day; the buttons at "
                                       "the bottom walk the whole analysis range"))
        self.act_analyze.triggered.connect(self.on_analyze_one)
        tb.addAction(self.act_analyze)

        self.act_confirm = QAction("Re-classify now", self)
        self.act_confirm.triggered.connect(self.on_confirm)
        tb.addAction(self.act_confirm)
        tb.addSeparator()

        self.act_cancel = QAction("Cancel job", self)
        self.act_cancel.setEnabled(False)
        self.act_cancel.triggered.connect(self.on_cancel_worker)
        tb.addAction(self.act_cancel)

        self.act_save = QAction("Save results", self)
        self.act_save.triggered.connect(self.on_save_all)
        tb.addAction(self.act_save)

        self.act_undo = QAction("Undo", self)
        self.act_undo.triggered.connect(self.on_undo)
        tb.addAction(self.act_undo)

        tb.addSeparator()
        tb.addWidget(TrLabel("Language"))
        self.combo_lang = QComboBox()
        for code, name in LANGS.items():
            self.combo_lang.addItem(name, code)
        self.combo_lang.setCurrentIndex(max(0, self.combo_lang.findData(lang())))
        self.combo_lang.currentIndexChanged.connect(self.on_language_changed)
        tb.addWidget(self.combo_lang)

    # ---------------- left panel
    def _build_dock(self) -> QDockWidget:
        dock = QDockWidget("Console", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea |
                             Qt.DockWidgetArea.RightDockWidgetArea)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # ---- dataset ----
        box_data = QGroupBox("Dataset and output")
        form = QFormLayout(box_data)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        row_root = QWidget()
        h1 = QHBoxLayout(row_root)
        h1.setContentsMargins(0, 0, 0, 0)
        self.edit_root = QLineEdit()
        self.edit_root.setPlaceholderText("Dataset folder (contains date subfolders)")
        self.btn_root = QPushButton("…")
        self.btn_root.setFixedWidth(30)
        self.btn_root.clicked.connect(self.on_browse_root)
        h1.addWidget(self.edit_root, 1)
        h1.addWidget(self.btn_root)
        form.addRow("Dataset root", row_root)

        self.edit_output = QLineEdit()
        self.edit_output.setPlaceholderText("Default: <dataset>/ReviewOutput")
        form.addRow("Output folder", self.edit_output)

        self.btn_scan = QPushButton("Scan dataset (build task list)")
        self.btn_scan.clicked.connect(self.on_scan)
        form.addRow(self.btn_scan)

        # analysis range: limits the automatic analysis, the tables, the statistics and the exports
        self.cmb_dock_from = DateField("First date included in the analysis range",
                                       empty_text="All dates")
        self.cmb_dock_to = DateField("Last date included in the analysis range",
                                     empty_text="All dates")
        for field in (self.cmb_dock_from, self.cmb_dock_to):
            field.changed.connect(self.on_scope_changed)
        form.addRow("Date from", self.cmb_dock_from)
        form.addRow("Date to", self.cmb_dock_to)

        self.btn_scope_dishes_dock = QPushButton("All dishes")
        self.btn_scope_dishes_dock.setToolTip(
            tr("All dishes, whole columns (A1, B1, C1 ... share the column number) "
               "or an explicit list"))
        self.btn_scope_dishes_dock.clicked.connect(self.on_pick_dishes)
        form.addRow("Dishes", self.btn_scope_dishes_dock)
        layout.addWidget(box_data)

        # ---- parameters ----
        box_param = QGroupBox("Model and classification")
        pf = QFormLayout(box_param)
        pf.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        row_model = QWidget()
        hm = QHBoxLayout(row_model)
        hm.setContentsMargins(0, 0, 0, 0)
        self.combo_model = QComboBox()
        self.combo_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.btn_model = QPushButton("…")
        self.btn_model.setFixedWidth(30)
        self.btn_model.setToolTip(tr("Choose an ONNX file anywhere on disk"))
        self.btn_model.clicked.connect(self.on_browse_model)
        hm.addWidget(self.combo_model, 1)
        hm.addWidget(self.btn_model)
        pf.addRow("Weights", row_model)

        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.5)
        pf.addRow("Confidence threshold", self.spin_conf)

        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.1, 0.9)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(0.20)
        pf.addRow("NMS IoU", self.spin_iou)

        self.spin_pad = QSpinBox()
        self.spin_pad.setRange(0, 40)
        self.spin_pad.setValue(4)
        pf.addRow("Crop padding (px)", self.spin_pad)

        self.spin_expand = QSpinBox()
        self.spin_expand.setRange(0, 30)
        self.spin_expand.setValue(8)
        self.spin_expand.setSuffix(" %")
        self.spin_expand.setToolTip(tr(
            "Grow every detected box outward by this share of its size, so the head and tail "
            "of a faint animal stay inside it; boxes are never shrunk."))
        pf.addRow("Box expand", self.spin_expand)

        self.spin_frames = QSpinBox()
        self.spin_frames.setRange(2, 500)
        self.spin_frames.setValue(50)
        pf.addRow("Max frames / dish-day", self.spin_frames)

        self.spin_min_frames = QSpinBox()
        self.spin_min_frames.setRange(1, 50)
        self.spin_min_frames.setValue(2)
        pf.addRow("Min frames", self.spin_min_frames)

        self.spin_heat = QSpinBox()
        # 0 = auto: the noise floor follows the measured sharpness of each dish-day
        # (T = 12 at 220 and crisper, down to 8 for the softest recordings)
        self.spin_heat.setRange(0, 60)
        self.spin_heat.setValue(12)
        self.spin_heat.setSpecialValueText(tr("Auto (follow sharpness)"))
        self.spin_heat.setToolTip(tr(
            "Difference below this many grey levels is noise. 0 lets the value follow the "
            "sharpness measured for each dish-day: 12 on a crisp plate, 9 on a soft one, "
            "8 at the bottom — a soft recording hides the same move in fewer grey levels."))
        pf.addRow("Noise threshold T", self.spin_heat)

        # trigger sensitivity: one number 0..1, bigger = higher threshold = harder to trigger.
        # It is the cut on the accumulated heat map, cut = 255 * level, so a larger value
        # needs a stronger change before an animal counts as moving.
        self.spin_sens = QDoubleSpinBox()
        self.spin_sens.setRange(0.0, 1.0)
        self.spin_sens.setDecimals(2)
        self.spin_sens.setSingleStep(0.05)
        self.spin_sens.setValue(SENSITIVITY_DEFAULT)
        self.spin_sens.setToolTip(tr(
            "0 to 1. The higher the value, the higher the trigger threshold: fewer weak "
            "movements count as alive. The lower it is, the easier faint targets are caught, "
            "and more false alarms come with it."))
        pf.addRow("Sensitivity", self.spin_sens)

        # parallel dish-days: each background worker gets its own ONNX session, so a
        # batch run keeps several CPU cores busy instead of one dish-day at a time
        self.spin_parallel = QSpinBox()
        self.spin_parallel.setRange(1, 8)
        self.spin_parallel.setValue(default_parallel())
        self.spin_parallel.setSuffix("  " + tr("dish-day(s)"))
        self.spin_parallel.setToolTip(tr(
            "How many dish-days are analysed at the same time during a batch run, and how "
            "many recordings are decoded at the same time when frames are lifted out of "
            "videos during a scan. Each analysis worker loads its own detector session, so "
            "more workers need more RAM."))
        pf.addRow("Parallel dish-days", self.spin_parallel)

        self.chk_next = QCheckBox("Jump to next dish after classification")
        self.chk_next.setChecked(True)
        pf.addRow(self.chk_next)

        # parameter presets: the settings are remembered between launches and can be
        # written to / restored from a small JSON file for use on another machine
        row_params = QWidget()
        hp = QHBoxLayout(row_params)
        hp.setContentsMargins(0, 0, 0, 0)
        self.btn_save_params = QPushButton("Save parameters…")
        self.btn_save_params.setToolTip(tr("Write the current settings to a JSON file"))
        self.btn_save_params.clicked.connect(self.on_save_params)
        self.btn_load_params = QPushButton("Load parameters…")
        self.btn_load_params.setToolTip(tr("Restore the settings from a JSON file"))
        self.btn_load_params.clicked.connect(self.on_load_params)
        hp.addWidget(self.btn_save_params)
        hp.addWidget(self.btn_load_params)
        pf.addRow(row_params)

        for widget in (self.spin_conf, self.spin_iou, self.spin_pad, self.spin_expand,
                       self.spin_frames, self.spin_min_frames, self.spin_heat, self.spin_sens,
                       self.spin_parallel):
            widget.valueChanged.connect(self.on_params_changed)
        self.chk_next.toggled.connect(self.on_params_changed)
        self.combo_model.currentIndexChanged.connect(self.on_params_changed)
        layout.addWidget(box_param)

        # ---- tasks ----
        box_task = QGroupBox("Tasks (dish × date)")
        tl = QVBoxLayout(box_task)
        self.lbl_progress = TrLabel("Not scanned yet")
        self.lbl_progress.setWordWrap(True)
        tl.addWidget(self.lbl_progress)

        # one entry per column filtered from the header: column index -> values to show
        self._col_filters: Dict[int, List[str]] = {}
        self._filter_popup = None

        # the task list follows the dish / date range picked for the analysis, so the
        # operator can narrow the queue to a few plates and afterwards widen it again
        row_filter = QWidget()
        hf = QHBoxLayout(row_filter)
        hf.setContentsMargins(0, 0, 0, 0)
        hf.setSpacing(6)
        self.lbl_task_filter = TrLabel("")
        self.lbl_task_filter.setWordWrap(True)
        hf.addWidget(self.lbl_task_filter, 1)
        self.btn_clear_filter = QPushButton(tr("Clear filter"))
        self.btn_clear_filter.setToolTip(tr("Show every dish-day again"))
        self.btn_clear_filter.clicked.connect(self.on_clear_filters)
        self.btn_clear_filter.setVisible(False)
        hf.addWidget(self.btn_clear_filter)
        self._row_task_filter = row_filter
        row_filter.setVisible(False)
        tl.addWidget(row_filter)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(6)
        # the header carries a filter arrow per column: click it to tick the values to show
        self._tree_header = FilterHeader(self.tree)
        self.tree.setHeader(self._tree_header)
        self.tree.setHeaderLabels(["#", tr("Dish"), tr("Date"), tr("Status"), tr("Dead/Live"),
                                   tr("Sharpness")])
        self.tree.headerItem().setToolTip(
            5, tr("Median Laplacian variance of the dish-day's frames (higher = crisper). "
                  "Run 'Evaluate sharpness' to fill it in."))
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        # every divider stays draggable: the columns are sized once here and the operator
        # can widen or narrow any of them by dragging the header edge
        for col, width in enumerate((32, 72, 96, 104, 58, 64)):
            self.tree.header().setSectionResizeMode(
                col, QHeaderView.ResizeMode.Interactive)
            self.tree.setColumnWidth(col, width)
        self.tree.header().setMinimumSectionSize(44)
        self._tree_header.set_filterable(self.FILTER_COLUMNS)
        self._tree_header.filterRequested.connect(self.open_column_filter)
        self.tree.itemClicked.connect(self.on_tree_clicked)
        self.tree.setToolTip(
            "A / D — previous / next dish-day   ·   X — delete the selected box")
        self.tree.installEventFilter(self)      # A / D / X must not become a tree search
        self.table.installEventFilter(self)     # nor a box-table search
        self.tree.itemSelectionChanged.connect(self.on_tree_selection_changed)
        self.tree.header().setSortIndicatorShown(True)
        self.tree.header().setSectionsClickable(True)
        self.tree.setSortingEnabled(True)
        self.tree.header().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.tree.setItemDelegate(TaskRowDelegate(self.tree))
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.on_tree_context_menu)
        tl.addWidget(self.tree, 1)
        layout.addWidget(box_task, 1)

        # ---- task-first: double-click the group title to widen the task list ----
        # After the parameters are set the operator lives in the task list; hiding the two
        # groups above it costs nothing, and one more double-click brings them back.
        self._box_data = box_data
        self._box_param = box_param
        self._box_task = box_task
        self._tasks_only = False
        self._box_task.installEventFilter(self)
        self._box_task.setToolTip(tr(
            "Double-click the title to hide the dataset and parameter groups and give the "
            "task list the whole panel; double-click again to bring them back"))
        self._sync_tasks_title()

        # a scroll area between the dock and its panel: the panel's own layout needs a
        # minimum width of its own (form labels + fields), and Qt then refuses to drag the
        # dock any narrower. With the scroll area the dock follows the mouse and the panel
        # simply scrolls when the operator squeezes it.
        self._dock_scroll = QScrollArea()
        self._dock_scroll.setWidget(panel)
        self._dock_scroll.setWidgetResizable(True)
        self._dock_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._dock_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._dock_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        dock.setWidget(self._dock_scroll)
        dock.setMinimumWidth(DOCK_MIN_WIDTH)
        dock.setMaximumWidth(16777215)
        self._refresh_scope_choices()
        return dock
    # ---------------- central area
    def _build_central(self) -> QWidget:
        # one window only: the per-dish statistics and the exports sit beside the
        # survival chart, so the old "Summary and export" tab is gone
        return self._build_work_tab()

    def _build_work_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 6, 6, 0)
        layout.setSpacing(5)

        # tool row
        row = QHBoxLayout()
        row.addWidget(TrLabel("Tool:"))
        self.btn_tool_select = QToolButton()
        self.btn_tool_select.setText("Select")
        self.btn_tool_select.setCheckable(True)
        self.btn_tool_select.setChecked(True)
        self.btn_tool_add = QToolButton()
        self.btn_tool_add.setText("Add box")
        self.btn_tool_add.setCheckable(True)
        self.btn_tool_select.setToolTip("选择 — 按 S 切到这里")
        self.btn_tool_add.setToolTip("补画框 — 按 W 切到这里")
        self.tool_group = QButtonGroup(self)
        for b in (self.btn_tool_select, self.btn_tool_add):
            self.tool_group.addButton(b)
            row.addWidget(b)
        self.btn_tool_select.clicked.connect(lambda: self._on_tool("select"))
        self.btn_tool_add.clicked.connect(lambda: self._on_tool("add"))
        self.current_tool = "select"          # mirrors the canvas tool

        row.addSpacing(12)
        self.btn_del_box = QPushButton("Delete selected (Del)")
        self.btn_del_box.clicked.connect(self.on_delete_selected)
        row.addWidget(self.btn_del_box)

        self.chk_ids = QCheckBox("Show IDs")
        self.chk_ids.setChecked(True)
        self.chk_ids.toggled.connect(lambda v: self.canvas.set_show_ids(v))
        row.addWidget(self.chk_ids)

        row.addSpacing(12)
        btn_fit = QPushButton("Fit window (F)")
        btn_fit.setToolTip("把整幅画面缩到窗口内（F）")
        btn_fit.clicked.connect(lambda: self.canvas.fit_manually())
        row.addWidget(btn_fit)
        btn_zoom_in = QPushButton("Zoom in")
        btn_zoom_in.clicked.connect(lambda: self.canvas.zoom(1.25))
        row.addWidget(btn_zoom_in)
        btn_zoom_out = QPushButton("Zoom out")
        btn_zoom_out.clicked.connect(lambda: self.canvas.zoom(0.8))
        row.addWidget(btn_zoom_out)

        # dish navigation sits right beside the zoom controls: the eye ends the
        # toolbar there, so the two arrows are the first thing after it
        row.addSpacing(12)
        self.btn_prev_task = QPushButton("◀ Prev dish")
        self.btn_prev_task.setToolTip("Previous dish-day in the task list (Ctrl+Left)")
        self.btn_prev_task.clicked.connect(self.on_prev_task)
        row.addWidget(self.btn_prev_task)
        self.btn_next_task = QPushButton("Next dish ▶")
        self.btn_next_task.setToolTip("Next dish-day in the task list (Ctrl+Right)")
        self.btn_next_task.clicked.connect(self.on_next_task)
        row.addWidget(self.btn_next_task)

        row.addStretch(1)
        self.lbl_current = ElidedTrLabel("No task selected")
        self.lbl_current.setStyleSheet("font-weight:600;")
        row.addWidget(self.lbl_current)
        layout.addLayout(row)

        self.canvas = BoxCanvas()
        self.canvas.boxAddRequested.connect(self.on_box_add)
        self.canvas.boxDeleteRequested.connect(self.on_box_delete_index)
        self.canvas.boxClicked.connect(self.on_canvas_box_clicked)
        self.canvas.boxDoubleClicked.connect(self.on_canvas_box_double_clicked)
        self.canvas.boxMenuRequested.connect(self.on_canvas_box_menu)
        self.canvas.imageMenuRequested.connect(self.on_canvas_image_menu)

        # ---- playback bar: step through every raw frame to judge motion visually ----
        play_row = QHBoxLayout()
        play_row.setContentsMargins(0, 0, 0, 0)
        self.btn_play = QPushButton("▶ Play sequence")
        self.btn_play.setMinimumWidth(112)
        self.btn_play.setToolTip("Play every raw frame of this dish-day in capture order (loops)")
        self.btn_play.clicked.connect(self.on_play_toggle)
        play_row.addWidget(self.btn_play)

        self.btn_prev_frame = QPushButton("◀")
        self.btn_prev_frame.setFixedWidth(32)
        self.btn_prev_frame.setToolTip("Previous frame (pauses)")
        self.btn_prev_frame.clicked.connect(lambda: self.on_step_frame(-1))
        play_row.addWidget(self.btn_prev_frame)

        self.btn_next_frame = QPushButton("▶")
        self.btn_next_frame.setFixedWidth(32)
        self.btn_next_frame.setToolTip("Next frame (pauses)")
        self.btn_next_frame.clicked.connect(lambda: self.on_step_frame(1))
        play_row.addWidget(self.btn_next_frame)

        play_row.addWidget(TrLabel("Rate"))
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(1, 30)
        # the camera frames are half a second apart, so 2 fps plays a dish back at its
        # real speed; 8 fps made every animal look twice as lively as it was
        self.spin_fps.setValue(2)
        self.spin_fps.setSuffix(" fps")
        self.spin_fps.setFixedWidth(84)
        self.spin_fps.valueChanged.connect(self.on_fps_changed)
        play_row.addWidget(self.spin_fps)

        # raw playback shows the drifting dish; registered playback shows what the classifier
        # judged, which is the only fair way to compare "I can see it moving" with a verdict
        self.chk_registered = QCheckBox(tr("Registered"))
        self.chk_registered.setChecked(True)
        self.chk_registered.setToolTip(
            tr("Play frames aligned to the reference frame (dish drift removed), the same "
               "geometry the alive/dead decision used. Uncheck for the raw capture."))
        self.chk_registered.toggled.connect(self.on_registered_toggled)
        play_row.addWidget(self.chk_registered)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setPageStep(10)
        self.slider.valueChanged.connect(self.on_slider_frame)
        play_row.addWidget(self.slider, 1)

        self.lbl_frame = TrLabel("0 / 0")
        self.lbl_frame.setMinimumWidth(86)
        play_row.addWidget(self.lbl_frame)

        self.chk_boxes_play = QCheckBox("Boxes")
        self.chk_boxes_play.setChecked(True)
        self.chk_boxes_play.toggled.connect(lambda v: self.canvas.set_overlay_visible(v))
        play_row.addWidget(self.chk_boxes_play)

        self.btn_base_frame = QPushButton("Base frame")
        self.btn_base_frame.clicked.connect(self.on_goto_base_frame)
        play_row.addWidget(self.btn_base_frame)

        canvas_box = QWidget()
        cl = QVBoxLayout(canvas_box)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(4)
        cl.addWidget(self.canvas, 1)
        cl.addLayout(play_row)

        table_box = QWidget()
        tl = QVBoxLayout(table_box)
        tl.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        lbl_boxlist = TrLabel("Box list: click a row to select; double-click the Live/Dead cell to toggle")
        lbl_boxlist.setWordWrap(True)
        bar.addWidget(lbl_boxlist)
        bar.addStretch(1)
        self.btn_mark_alive = QPushButton("Mark live")
        self.btn_mark_alive.clicked.connect(lambda: self.on_mark_selected(True))
        self.btn_mark_dead = QPushButton("Mark dead")
        self.btn_mark_dead.clicked.connect(lambda: self.on_mark_selected(False))
        bar.addWidget(self.btn_mark_alive)
        bar.addWidget(self.btn_mark_dead)
        tl.addLayout(bar)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["#", "Live/Dead", "Stage", "Conf.", "Min TM", "Size (px)", "Source"])
        self.table.verticalHeader().setVisible(False)
        # the table scrolls sideways rather than dictating how narrow the window may get
        self.table.horizontalHeader().setMinimumSectionSize(28)
        self.table.setMinimumWidth(180)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self.on_table_selection_changed)
        self.table.cellDoubleClicked.connect(self.on_table_double_clicked)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSortIndicatorShown(True)
        self.table.horizontalHeader().setSectionsClickable(True)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        for col, width in enumerate([50, 80, 110, 80, 100, 100]):
            self.table.setColumnWidth(col, width)
        tl.addWidget(self.table)
        # the per-worm verdict table sits to the right of the image and shares the
        # width of the per-dish statistics table below it, so the two right-hand
        # panels line up on both edges
        table_box.setMinimumWidth(300)

        # a small floor only: the divider has to stay draggable over almost the whole
        # height, we just refuse to let a panel vanish completely
        self.canvas.setMinimumHeight(120)

        # image and verdict table share one row; the table keeps the image's full height
        self._top_split = top_split = QSplitter(Qt.Orientation.Horizontal)
        top_split.addWidget(canvas_box)
        top_split.addWidget(table_box)
        top_split.setStretchFactor(0, 1)
        top_split.setStretchFactor(1, 0)
        top_split.setSizes([900, 630])
        top_split.setChildrenCollapsible(False)

        # chart panel: the same scope, drawn as one survival line per plate; it now
        # takes the slot below the image that the verdict table used to occupy, so the
        # curve is visible while a dish-day is being reviewed
        chart_box = QWidget()
        chart_layout = QVBoxLayout(chart_box)
        chart_layout.setContentsMargins(0, 0, 0, 0)
        chart_layout.setSpacing(4)
        chart_head = QHBoxLayout()
        chart_head.setSpacing(6)
        chart_head.addWidget(TrLabel("Chart"))
        self.cmb_group = QComboBox()
        self.cmb_group.addItem(tr("All dishes pooled (measured, then corrected)"), "all")
        self.cmb_group.addItem(tr("Total by dish column"), "column")
        self.cmb_group.setToolTip(
            "Pooled total of the selected dishes — the cohort maximum up to the day it peaked "
            "and the measured counts after it — or one curve per column "
            "(A1, B1, C1 … share column 1)")
        self.cmb_group.setMinimumWidth(130)
        self.cmb_group.currentIndexChanged.connect(self.on_chart_option_changed)
        chart_head.addWidget(self.cmb_group)
        self.cmb_metric = QComboBox()
        self.cmb_metric.addItem(tr("Survival rate (%)"), "rate")
        self.cmb_metric.addItem(tr("Live count (animals)"), "count")
        self.cmb_metric.setMinimumWidth(130)
        self.cmb_metric.currentIndexChanged.connect(self.on_chart_option_changed)
        chart_head.addWidget(self.cmb_metric)
        self.chk_raw = QCheckBox(tr("Show measured values"))
        self.chk_raw.setToolTip("Overlay the uncorrected counts as thin dashed lines")
        self.chk_raw.toggled.connect(self.on_chart_option_changed)
        chart_head.addWidget(self.chk_raw)

        # a second line: the measured curve itself, repaired only where it would break the law
        self.chk_fit = QCheckBox(tr("Lifespan-law curve"))
        self.chk_fit.setToolTip(tr("The reference survival curve: the cohort maximum up to the "
                                   "day it peaked, then the measured values themselves"))
        self.chk_fit.setChecked(True)
        self.chk_fit.toggled.connect(self.on_chart_option_changed)
        chart_head.addWidget(self.chk_fit)
        chart_head.addStretch(1)
        self.lbl_compare = QLabel("")
        self.lbl_compare.setStyleSheet("color:#6a5aa8;")
        self.lbl_compare.setVisible(False)
        chart_head.addWidget(self.lbl_compare)
        self.btn_compare = QToolButton()
        self.btn_compare.setText(tr("Compare…"))
        self.btn_compare.setToolTip(
            "把另一个工程的曲线叠加到这张图上（只读，不改任何数据）")
        self.btn_compare.clicked.connect(self.on_compare_project)
        chart_head.addWidget(self.btn_compare)
        chart_layout.addLayout(chart_head)

        # three reference dates for the survival correction, kept on one compact row
        # so the curve keeps the height of the panel
        phase_row = QHBoxLayout()
        phase_row.setSpacing(4)
        self.cmb_robust_end = DateField(
            "Last day of the low-mortality plateau (break point into the Gompertz rise)")
        self.cmb_middle_date = DateField(
            "Reference day inside the Gompertz mortality-rise phase")
        self.cmb_late_start = DateField("First day of the late-life mortality plateau")
        self._phase_combos: Dict[str, DateField] = {
            "robust_end": self.cmb_robust_end,
            "middle": self.cmb_middle_date,
            "late_start": self.cmb_late_start,
        }
        for label, combo in (
                ("Plateau ends", self.cmb_robust_end),
                ("Gompertz date", self.cmb_middle_date),
                ("Late plateau starts", self.cmb_late_start)):
            combo.changed.connect(self.on_phase_changed)
            phase_row.addWidget(TrLabel(label))
            phase_row.addWidget(combo)
            phase_row.addSpacing(6)
        phase_row.addStretch(1)
        chart_layout.addLayout(phase_row)
        self.chart = SurvivalChart()
        chart_layout.addWidget(self.chart, 1)
        chart_box.setMinimumHeight(200)
        chart_box.setMinimumWidth(240)

        # per-dish statistics sit to the right of the chart: one row per dish-day,
        # with its exports, so the whole workflow fits in a single window
        summary_box = self._build_summary_panel()
        summary_box.setMinimumWidth(240)

        self._bottom_split = bottom_split = QSplitter(Qt.Orientation.Horizontal)
        bottom_split.addWidget(chart_box)
        bottom_split.addWidget(summary_box)
        bottom_split.setStretchFactor(0, 1)
        bottom_split.setStretchFactor(1, 0)
        bottom_split.setSizes([900, 630])
        bottom_split.setChildrenCollapsible(False)

        # the two right-hand panels stay the same width: dragging either divider sets
        # the other one too, so the verdict table and the statistics table line up
        for s in (top_split, bottom_split):
            s.splitterMoved.connect(lambda *_, src=s: self._match_panel_widths(src))

        # the image row gets 70 % of the height by default; the divider is draggable
        self._v_split = splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(top_split)
        splitter.addWidget(bottom_split)
        splitter.setStretchFactor(0, 7)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([700, 300])
        splitter.setHandleWidth(8)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

        # a visible grip on every divider: the panels are all light, so an unstyled
        # handle disappeared between them and the drag target could not be found
        grip_style = (
            "QSplitter::handle { background: #c8ccd2; }"
            "QSplitter::handle:hover { background: #9fbddd; }"
            "QSplitter::handle:pressed { background: #7ba3cf; }")
        for sp in (splitter, top_split, bottom_split):
            sp.setStyleSheet(grip_style)

        # the dock divider is a 4 px invisible strip by default, which is why the left
        # panel looked impossible to drag: give it the same visible grip as the splitters
        self.setStyleSheet(
            "QMainWindow::separator { background:#c8ccd2; width:6px; height:6px; }"
            "QMainWindow::separator:hover, QMainWindow::separator:pressed "
            "{ background:#7ba3cf; }")

        # one-line message ticker: the console is a status strip, not a panel —
        # every extra line here is taken away from the canvas and the chart.
        # The last messages stay available as the tooltip, and a double-click opens
        # the whole run log in a scrollable window.
        self._log_lines: List[str] = []
        self._log_path: Optional[str] = None
        self._log_fh = None
        self._log_dialog = None
        self.log_view = QLineEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText(tr("Console"))
        self.log_view.setStyleSheet("QLineEdit { color:#555; border:1px solid #d0d3d8;"
                                    " background:#fafafa; padding:1px 4px; }")
        self.log_view.setToolTip(tr("Double-click the message line to read the whole run log"))
        self.log_view.installEventFilter(self)

        bottom = QHBoxLayout()
        # one button, three modes: the arrow picks detect-only / classify-only / both, the
        # body runs the mode that is currently shown on the label
        self.btn_auto_all = QToolButton()
        self.btn_auto_all.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.btn_auto_all.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._auto_menu = QMenu(self.btn_auto_all)
        self._auto_actions: Dict[str, QAction] = {}
        for mode, text in AUTO_MODE_TEXTS:
            act = self._auto_menu.addAction(tr(text))
            act.setCheckable(True)
            act.triggered.connect(lambda _checked=False, m=mode: self._set_auto_mode(m))
            self._auto_actions[mode] = act
        self.btn_auto_all.setMenu(self._auto_menu)
        self.btn_auto_all.clicked.connect(self.on_auto_analyze_all)
        self._auto_mode = AUTO_MODES[0]
        self._set_auto_mode(str(settings().value("analysis/auto_mode", AUTO_MODES[0]) or ""))
        bottom.addWidget(self.btn_auto_all)
        self.btn_reanalyze = QPushButton("Start here and finish the range")
        self.btn_reanalyze.setToolTip("Analyse the selected dish-day and then continue dish by "
                                      "dish to the end of the analysis range")
        self.btn_reanalyze.clicked.connect(self.on_analyze)
        bottom.addWidget(self.btn_reanalyze)
        bottom.addSpacing(12)
        self.btn_sharpness = QPushButton(tr("Evaluate sharpness"))
        self.btn_sharpness.setToolTip(
            tr("Measure how crisp the frames of every dish-day in the current range are "
               "(median Laplacian variance) and write the value into the task list. "
               "Dish-days that already have a value are skipped."))
        self.btn_sharpness.clicked.connect(self.on_evaluate_sharpness)
        bottom.addWidget(self.btn_sharpness)
        bottom.addSpacing(12)
        btn_csv = QPushButton("Export CSV")
        btn_csv.clicked.connect(self.on_export_csv_only)
        bottom.addWidget(btn_csv)
        btn_db = QPushButton("Export .db (SQLite)")
        btn_db.clicked.connect(self.on_export_db_only)
        bottom.addWidget(btn_db)
        btn_ann = QPushButton("Export annotated images")
        btn_ann.clicked.connect(self.on_export_annotated)
        bottom.addWidget(btn_ann)
        self.btn_yolo = QPushButton("Export YOLO dataset")
        self.btn_yolo.setToolTip("Write the reference frame of every analysed dish-day twice: "
                                 "yolo_dataset/elegans (one class, all curated boxes) for the detector "
                                 "and yolo_dataset/viability (class 0 live, class 1 dead) for the "
                                 "viability classifier, each with its own label files and data.yaml")
        self.btn_yolo.clicked.connect(self.on_export_yolo)
        bottom.addWidget(self.btn_yolo)
        self.btn_import = QPushButton("Import project…")
        self.btn_import.setToolTip("载入任意 review_project.json（可含另一台机器的路径），"
                                   "缺失的帧会在日志里统计出来")
        self.btn_import.clicked.connect(self.on_import_project)
        bottom.addWidget(self.btn_import)
        btn_save = QPushButton("Save project")
        btn_save.clicked.connect(lambda: self.save_project(True))
        bottom.addWidget(btn_save)
        bottom.addStretch(0)
        self.lbl_hint = ElidedTrLabel("Stage 1 runs on its own: 'Auto-analyse everything in the range' walks every dish-day of the analysis range. Stage 2 is yours: set the initial count, edit boxes if needed — the verdict refreshes itself.")
        self.lbl_hint.setWordWrap(False)
        self.lbl_hint.setSizePolicy(QSizePolicy.Policy.Ignored,
                                    QSizePolicy.Policy.Fixed)
        self.lbl_hint.setMinimumWidth(60)
        self.lbl_hint.setAlignment(Qt.AlignmentFlag.AlignRight |
                                   Qt.AlignmentFlag.AlignVCenter)
        bottom.addWidget(self.lbl_hint, 1)
        self.chk_edit_auto = QCheckBox(tr("Judge immediately after an edit"))
        self.chk_edit_auto.setChecked(False)
        self.chk_edit_auto.setToolTip(tr(
            "After you add, delete or relabel a box the verdict is re-run on its own; "
            "left off, you press 'Re-classify now' yourself. Off by default."))
        bottom.addWidget(self.chk_edit_auto)
        self.btn_confirm = QPushButton("Re-classify now")
        self.btn_confirm.setToolTip("Run the viability classifier again on the boxes of this dish-day")
        self.btn_confirm.clicked.connect(self.on_confirm)
        bottom.addWidget(self.btn_confirm)
        # the button row is a long sentence of buttons: in a narrow window it must scroll
        # sideways instead of forcing the whole window (and the dock) to stay wide
        bottom_row = QWidget()
        bottom_row.setLayout(bottom)
        bottom_row.setMinimumWidth(0)
        self._bottom_scroll = QScrollArea()
        self._bottom_scroll.setWidget(bottom_row)
        self._bottom_scroll.setWidgetResizable(True)
        self._bottom_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._bottom_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._bottom_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # the row is pinned to the bottom edge: exactly the buttons' height, plus the bar
        # only when the window is narrow enough to need one — no dead band under the buttons
        self._bottom_row = bottom_row
        self._bottom_bar = self._bottom_scroll.horizontalScrollBar()
        self._bottom_bar.rangeChanged.connect(lambda *_: self._fit_bottom_row())
        self._fit_bottom_row()

        # the console line and the buttons form one bar that hugs the bottom edge of the
        # window: no page margin under it, no gap between the two rows, and a hairline on
        # top so the whole block reads as the foot of the layout instead of floating text
        self._foot = foot = QWidget()
        foot.setObjectName("foot")
        foot_layout = QVBoxLayout(foot)
        foot_layout.setContentsMargins(6, 4, 6, 4)
        foot_layout.setSpacing(3)
        # line 1: the last message, the live state and the progress bar of the running job
        foot_head = QHBoxLayout()
        foot_head.setSpacing(6)
        # live state on the left, the progress bar to its right, then the one-line
        # log (the progress bar sits on the left of the log control)
        self.lbl_status = TrLabel("Ready")
        self.lbl_status.setMinimumWidth(80)
        self.lbl_status.setMaximumWidth(520)
        self.lbl_status.setSizePolicy(QSizePolicy.Policy.Preferred,
                                      QSizePolicy.Policy.Preferred)
        foot_head.addWidget(self.lbl_status, 0)
        self.prog = QProgressBar()
        self.prog.setFixedWidth(220)
        self.prog.setVisible(False)
        foot_head.addWidget(self.prog, 0)
        foot_head.addWidget(self.log_view, 1)
        foot_layout.addLayout(foot_head)
        foot_layout.addWidget(self._bottom_scroll)
        foot.setStyleSheet("#foot { background:#f4f5f7; border-top:1px solid #d7dade; }"
                           " #foot QLineEdit { border:1px solid #d0d3d8; background:#fafafa; }")
        foot.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(foot)

        self.tabs_work_layout = layout
        return page

    def _fit_bottom_row(self) -> None:
        """Height of the button strip: one row of buttons, plus its scrollbar if shown."""
        row = getattr(self, "_bottom_row", None)
        if row is None:
            return
        extra = self._bottom_bar.height() if self._bottom_bar.isVisible() else 0
        height = max(1, row.sizeHint().height() + extra)
        if self._bottom_scroll.height() != height:
            self._bottom_scroll.setFixedHeight(height)

    def _build_summary_panel(self) -> QWidget:
        """Per-dish statistics: one row per dish-day, with its export actions."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        head = QHBoxLayout()
        self.lbl_summary_title = TrLabel("Per-dish statistics")
        self.lbl_summary_title.setStyleSheet("font-weight:600;")
        head.addWidget(self.lbl_summary_title)
        head.addStretch(1)
        self.lbl_correction = TrLabel("No correction")
        head.addWidget(self.lbl_correction)
        layout.addLayout(head)

        # one compact stats line under the title; the full sentence goes into the tooltip
        self.lbl_overview = TrLabel("No data yet")
        self.lbl_overview.setStyleSheet("color:#888;")
        self.lbl_overview.setSizePolicy(QSizePolicy.Policy.Ignored,
                                        QSizePolicy.Policy.Preferred)
        layout.addWidget(self.lbl_overview)

        # analysis scope: which dish-days the table, the statistics and the exports cover
        scope_row = QHBoxLayout()
        scope_row.setSpacing(4)
        scope_row.addWidget(TrLabel("Date from"))
        self.cmb_scope_from = DateField(empty_text="All dates")
        self.cmb_scope_from.setMinimumWidth(104)
        self.cmb_scope_from.changed.connect(self.on_scope_changed)
        scope_row.addWidget(self.cmb_scope_from)
        scope_row.addWidget(TrLabel("Date to"))
        self.cmb_scope_to = DateField(empty_text="All dates")
        self.cmb_scope_to.setMinimumWidth(104)
        self.cmb_scope_to.changed.connect(self.on_scope_changed)
        scope_row.addWidget(self.cmb_scope_to)
        self.btn_scope_dishes = QPushButton("All dishes")
        self.btn_scope_dishes.setMinimumWidth(90)
        self.btn_scope_dishes.clicked.connect(self.on_pick_dishes)
        scope_row.addWidget(self.btn_scope_dishes)
        btn_scope_reset = QPushButton("Reset scope")
        btn_scope_reset.clicked.connect(self.on_reset_scope)
        scope_row.addWidget(btn_scope_reset)
        self.lbl_scope = TrLabel("In scope: 0 of 0 dish-days")
        self.lbl_scope.setMinimumWidth(120)
        self.lbl_scope.setSizePolicy(QSizePolicy.Policy.Ignored,
                                     QSizePolicy.Policy.Preferred)
        scope_row.addWidget(self.lbl_scope)
        scope_row.addStretch(1)
        layout.addLayout(scope_row)

        self.table_summary = QTableWidget(0, 10)
        self.table_summary.setHorizontalHeaderLabels(
            ["BN", "Dish", "Date", "Frames", "Total", "Live", "Live corr.", "Dead",
             tr("Initial count"), "Status"])
        self.table_summary.verticalHeader().setVisible(False)
        self.table_summary.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked)
        self.table_summary.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table_summary.horizontalHeader()
        # every column can be dragged wider/narrower, and a click on the header sorts
        # the rows by that column (second click flips the direction)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(28)
        header.setSortIndicatorShown(True)
        header.setSectionsClickable(True)
        self.table_summary.setSortingEnabled(True)
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        for c, width in enumerate((52, 44, 84, 52, 46, 46, 78, 46, 72, 72)):
            self.table_summary.setColumnWidth(c, width)
        self.table_summary.setMinimumWidth(200)
        self.table_summary.itemDoubleClicked.connect(self.on_summary_double_click)
        self.table_summary.itemChanged.connect(self.on_summary_item_changed)
        self._updating_summary = False
        layout.addWidget(self.table_summary, 1)

        self._refresh_scope_choices()
        self._refresh_phase_choices()
        return panel

    def _match_panel_widths(self, src) -> None:
        """Mirror the divider position so both right-hand panels keep one width."""
        if getattr(self, "_matching_panels", False):
            return
        self._matching_panels = True
        try:
            sizes = src.sizes()
            width = sizes[-1]
            for other in (self._top_split, self._bottom_split):
                if other is src:
                    continue
                total = sum(other.sizes())
                if total <= 0:
                    continue
                width = max(width, other.widget(1).minimumWidth())
                width = min(width, total - other.widget(0).minimumWidth())
                other.setSizes([total - width, width])
        finally:
            self._matching_panels = False

    def _build_statusbar(self) -> None:
        """No Qt status bar: its text and progress bar already live in the bottom bar.

        A real QStatusBar would add another 25 px strip under the buttons, and the operator
        asked for the log line and the buttons to sit on the window edge with every spare
        pixel going to the chart. The widgets were created inside the work page instead.
        """
        self.setStatusBar(None)

    # ================================================================ parameters
    def _sync_tasks_title(self) -> None:
        arrow = "  ▴" if self._tasks_only else "  ▾"
        self._box_task.setTitle(tr("Tasks (dish × date)") + arrow)

    def toggle_tasks_only(self) -> None:
        """Give the task list the whole column, or restore the three-group layout."""
        self._tasks_only = not self._tasks_only
        self._box_data.setVisible(not self._tasks_only)
        self._box_param.setVisible(not self._tasks_only)
        self._sync_tasks_title()

    def _sync_models(self) -> None:
        self.combo_model.clear()
        seen = set()
        names = set()

        def label(path: str) -> str:
            # two different best.onnx (shipped + one the operator picked elsewhere) must
            # not look identical in the list, so the second one shows its folder
            base = os.path.basename(path)
            if base.lower() in names:
                base = f"{base}  ({display_path(os.path.dirname(path))})"
            names.add(base.lower())
            return base

        for path in self.engine.list_models():
            self.combo_model.addItem(label(path), path)
            self.combo_model.setItemData(self.combo_model.count() - 1, display_path(path),
                                        Qt.ItemDataRole.ToolTipRole)
            seen.add(os.path.normcase(path))
        # weights the operator picked from outside the release folder, so a restart keeps them
        for path in self._recent_models():
            # a remembered entry may be relative (older settings files stored it that way),
            # so compare resolved paths or the same weights show up twice in the picker
            path = os.path.abspath(path)
            if os.path.normcase(path) in seen or not os.path.isfile(path):
                continue
            self.combo_model.addItem(label(path), path)
            self.combo_model.setItemData(self.combo_model.count() - 1,
                                        f"{display_path(path)}  ({tr('outside the project folder')})",
                                        Qt.ItemDataRole.ToolTipRole)
            seen.add(os.path.normcase(path))
        if self.combo_model.count() == 0 and self.engine.default_model():
            self.combo_model.addItem(os.path.basename(self.engine.default_model()),
                                     self.engine.default_model())

    def _recent_models(self) -> List[str]:
        raw = settings().value("models/recent", [])
        if isinstance(raw, str):
            raw = [raw] if raw.strip() else []
        return [str(p) for p in (raw or []) if str(p).strip()]

    def _model_index(self, path: str) -> int:
        """Find *path* in the picker by resolved path.

        The same weights can arrive spelled differently (forward vs back slashes, relative
        vs absolute, a remembered project file), and an exact ``findData`` then misses it
        and adds a second identical entry.
        """
        target = os.path.normcase(os.path.abspath(path)) if path else ""
        if not target:
            return -1
        for i in range(self.combo_model.count()):
            data = self.combo_model.itemData(i)
            if data and os.path.normcase(os.path.abspath(str(data))) == target:
                return i
        return -1

    def _remember_model(self, path: str) -> None:
        """Keep externally chosen weights in the picker across restarts."""
        path = os.path.abspath(path)
        keep = [p for p in self._recent_models()
                if os.path.normcase(p) != os.path.normcase(path)]
        keep.insert(0, path)
        settings().setValue("models/recent", keep[:8])

    def on_browse_model(self) -> None:
        start = str(settings().value("paths/weights", "") or "")
        if not os.path.isdir(start):
            start = os.path.join(self.project_root, "Assets", "Weights")
        path, _ = QFileDialog.getOpenFileName(self, tr("Select ONNX weights"), start,
                                             tr("ONNX model") + " (*.onnx)")
        if not path:
            return
        settings().setValue("paths/weights", os.path.dirname(path))
        self._remember_model(path)
        idx = self._model_index(path)
        if idx < 0:
            self.combo_model.addItem(os.path.basename(path), path)
            idx = self.combo_model.count() - 1
        self.combo_model.setItemData(idx, path, Qt.ItemDataRole.ToolTipRole)
        self.combo_model.setCurrentIndex(idx)

    def collect_params(self) -> dict:
        self.project.params.update({
            "model": self.combo_model.currentData() or self.engine.default_model(),
            "conf": float(self.spin_conf.value()),
            "iou": float(self.spin_iou.value()),
            "pad": int(self.spin_pad.value()),
            "expand": int(self.spin_expand.value()),
            "max_frames": int(self.spin_frames.value()),
            "min_frames": int(self.spin_min_frames.value()),
            "heat_threshold": int(self.spin_heat.value()),   # 0 = follow the sharpness
            "sensitivity": parse_sensitivity(self.spin_sens.value()),
            "parallel": max(1, min(8, int(self.spin_parallel.value()))),
            "auto_next": self.chk_next.isChecked(),
            "edit_auto": bool(getattr(self, "chk_edit_auto", None)
                              and self.chk_edit_auto.isChecked()),
        })
        return self.project.params

    def _preferred_model(self, stored: str) -> str:
        """The shipped default is ``Assets/Weights/best.onnx``.

        A stored path is honoured as long as the file is really there — an operator who
        picked another model keeps it, and an older project that names ``best11.onnx``
        keeps working. Only a path that no longer exists falls back to the shipped default.
        """
        model = stored or self.engine.default_model()
        if model and os.path.exists(model):
            return model
        shipped = os.path.join(self.project_root, "Assets", "Weights", "best.onnx")
        if os.path.basename(model) in ("best.onnx", "best11.onnx") and os.path.exists(shipped):
            # the recorded weights are one of ours but this copy no longer carries them
            return shipped
        return model

    def apply_params_to_ui(self) -> None:
        # setting widgets fires their change signals, which would write the old widget
        # values back over project.params mid-update; snapshot and mute while we fill
        prev = getattr(self, "_loading_params", False)
        self._loading_params = True
        try:
            p = dict(self.project.params)
            model = self._preferred_model(p.get("model") or "")
            idx = self._model_index(model)
            if idx < 0 and model:
                self.combo_model.addItem(os.path.basename(model), os.path.abspath(model))
                self._remember_model(model)
                idx = self._model_index(model)
            if idx >= 0:
                self.combo_model.setCurrentIndex(idx)
            self.spin_conf.setValue(float(p.get("conf", 0.5)))
            self.spin_iou.setValue(float(p.get("iou", 0.20)))
            self.spin_pad.setValue(int(p.get("pad", 4)))
            self.spin_expand.setValue(max(0, min(30, int(p.get("expand", 8) or 0))))
            self.spin_frames.setValue(int(p.get("max_frames", 50)))
            self.spin_min_frames.setValue(int(p.get("min_frames", 2)))
            _ht = p.get("heat_threshold")
            self.spin_heat.setValue(0 if _ht is None else int(_ht))
            self.spin_sens.setValue(parse_sensitivity(p.get("sensitivity")))
            self.spin_parallel.setValue(max(1, min(8, int(p.get("parallel", default_parallel()) or 1))))
            self.chk_next.setChecked(bool(p.get("auto_next", True)))
            if getattr(self, "chk_edit_auto", None) is not None:
                self.chk_edit_auto.setChecked(bool(p.get("edit_auto", False)))
        finally:
            self._loading_params = prev

    # ---- parameter persistence and presets --------------------------------
    def _coerce_param(self, key: str, raw):
        return coerce_param(key, raw)

    def _load_user_paths(self) -> None:
        """Restore the dataset and output folders used last time."""
        store = settings()
        root = str(store.value("paths/root", "") or "")
        output = str(store.value("paths/output", "") or "")
        if root and os.path.isdir(root):
            self.edit_root.setText(display_path(root))
        if not output or not os.path.isdir(output):
            return
        # an output folder that is only a derived default (…/ReviewOutput) is remembered
        # as a default, so another dataset re-derives it instead of reusing the old one
        if _is_derived_output(output, root):
            self._auto_output = output
            if root:
                self._last_root = root
            return
        self.edit_output.setText(display_path(output))

    def _resolve_output(self, root: str) -> str:
        """Turn the output field into the folder to use for *this* dataset.

        Empty stays empty (the project falls back to <root>/ReviewOutput); a field that
        still holds the default derived from an earlier dataset root is re-derived from
        the new root; anything the operator typed elsewhere is left untouched.
        """
        typed = self.edit_output.text().strip()
        output = store_path(typed)          # only for comparing, the field keeps its spelling
        derived = os.path.join(root, "ReviewOutput")
        if not output:
            self._auto_output = derived
            self.edit_output.setText(display_path(derived))
            return derived
        if _is_derived_output(output, root):
            if os.path.normcase(output) != os.path.normcase(store_path(derived)):
                # the field kept the default of the previous dataset: follow the new root
                self._auto_output = derived
                self.edit_output.setText(display_path(derived))
                self.log(tr("Output folder followed the dataset")
                         + f": {display_path(derived)}")
            return derived
        self._auto_output = ""
        return typed

    def _load_user_params(self) -> None:
        """Restore the settings used last time (stored next to the language choice)."""
        store = settings()
        for key in PARAM_TYPES:
            if not store.contains(f"params/{key}"):
                continue
            try:
                self.project.params[key] = self._coerce_param(key, store.value(f"params/{key}"))
            except (TypeError, ValueError):
                continue

    def on_params_changed(self, *_args) -> None:
        if getattr(self, "_loading_params", False):
            return
        try:
            params = self.collect_params()
        except Exception:  # noqa: BLE001 - the widgets may not exist yet while building the UI
            return
        store = settings()
        for key, value in params.items():
            store.setValue(f"params/{key}", value)

    def on_save_params(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Save parameters"),
            os.path.join(self.project.root or self.project_root or os.getcwd(),
                         "nematode_params.json"),
            "JSON (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        payload = {"app": "NematodeCheck Review", "params": dict(self.collect_params())}
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
        except OSError as ex:
            msg_critical(self, "Save parameters", str(ex))
            return
        self.log(f"参数已保存：{display_path(path)}")
        self.lbl_status.setText(tr("Parameters saved") + f": {display_path(path)}")

    def on_load_params(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Load parameters"), self.project.root or self.project_root or os.getcwd(),
            "JSON (*.json);;All files (*)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, ValueError) as ex:
            msg_critical(self, "Load parameters", str(ex))
            return
        data = payload.get("params") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            msg_warning(self, "Load parameters", "This file does not contain a parameter block")
            return
        applied = params_from_payload(payload)
        if not applied:
            msg_warning(self, "Load parameters", "No known parameter found in this file")
            return
        self.project.params.update(applied)
        self.apply_params_to_ui()
        self.on_params_changed()
        model = self.project.params.get("model", "")
        self.log(f"Parameters loaded from {display_path(path)}: {', '.join(sorted(applied))}")
        self.lbl_status.setText(tr("Parameters loaded") + f": {os.path.basename(path)}")
        if model and not os.path.exists(model):
            msg_warning(self, "Load parameters",
                        tr("Model weights not found on this machine") + f":\n{model}")

    # ================================================================ dataset / scan
    def on_browse_root(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select dataset folder", self.edit_root.text() or self.project_root)
        if not folder:
            return
        self.edit_root.setText(display_path(folder))
        self.on_scan(auto=False)     # an explicit choice should report an empty folder

    def on_scan(self, auto: bool = False) -> None:
        """Scan the dataset; a failure is reported, never allowed to abort the window.

        An exception raised inside a Qt slot cannot be handled by the caller and, in
        PyQt, ends the process without a trace; the scan is therefore guarded here.
        """
        try:
            self._scan_dataset(auto=auto)
        except Exception as ex:      # noqa: BLE001 - never let a scan kill the session
            self.log(f"扫描失败：{ex}")
            self.lbl_status.setText(f"扫描失败：{ex}")
            if not auto:
                msg_warning(self, "Notice",
                            tr("The dataset could not be scanned") + f":\n{ex}")

    # ---- background scan -------------------------------------------------
    def _scan_running(self) -> bool:
        worker = getattr(self, "_scan_worker", None)
        try:
            return worker is not None and worker.isRunning()
        except RuntimeError:     # the C++ object is already gone
            return False

    def wait_for_scan(self, timeout_ms: int = 30000) -> bool:
        """Block until the background scan finished (tests and batch scripts).

        The scan itself never runs on the GUI thread; this helper exists so a caller
        without an event loop can still wait for the outcome.
        """
        import time
        start = time.monotonic()
        while self._scan_running():
            QApplication_process(self)
            if (time.monotonic() - start) * 1000 > timeout_ms:
                return False
            time.sleep(0.01)
        QApplication_process(self)
        return True

    def _on_scan_stage(self, stage: str) -> None:
        self._scan_stage = stage
        if stage == "videos":
            self.prog.setRange(0, 1)          # one tick per recording, set by real counts
            self.prog.setValue(0)
            self.lbl_status.setText("Extracting frames from video")
        else:
            self.prog.setRange(0, 100)
            self.prog.setValue(0)
            self.lbl_status.setText("Scanning folders…")

    def _on_scan_progress(self, done: int, total: int, detail: str) -> None:
        self.prog.setRange(0, max(1, total))
        self.prog.setValue(min(done, total))
        prefix = tr("Extracting frames from video") if self._scan_stage == "videos" \
            else tr("Scanning folders…")
        self.lbl_status.setText(f"{prefix} {done}/{total}  ·  {detail}")

    def _on_scan_failed(self, message: str) -> None:
        ctx = self._scan_ctx or {}
        self.log(f"扫描失败：{message.splitlines()[0]}")
        self.lbl_status.setText(f"扫描失败：{message.splitlines()[0]}")
        if not ctx.get("auto"):
            msg_warning(self, "Notice",
                        tr("The dataset could not be scanned") + f":\n{message}")

    def _on_scan_thread_done(self) -> None:
        self.prog.setVisible(False)
        # dropping the last Python reference to a QThread that is still winding down
        # destroys the C++ object under the running thread and takes the process with it,
        # so the reference is only released once the thread has really stopped
        worker, self._scan_worker = self._scan_worker, None
        if worker is not None:
            try:
                if worker.wait(2000):
                    worker.deleteLater()
                else:
                    _keep_thread_alive(worker)
            except RuntimeError:     # already gone
                pass
        self._scan_ctx = {}
        self._update_actions()

    def _scan_dataset(self, auto: bool = False) -> None:
        if self._scan_running():
            # one scan at a time; the running one already reports its own progress
            self.lbl_status.setText("Scanning folders…")
            return
        root = self.edit_root.text().strip()
        if not root or not os.path.isdir(root):
            msg_warning(self, "Notice", "Please choose a valid dataset folder")
            return
        params = self.collect_params()
        output = self._resolve_output(root)
        self._last_root = root
        store = settings()
        store.setValue("paths/root", root)
        store.setValue("paths/output", output)

        # reuse review_project.json from the same folder when present
        existing = self.project
        proj_path = os.path.join(output, PROJECT_FILE)
        if os.path.exists(proj_path):
            try:
                loaded = Project.load(proj_path)
                if os.path.abspath(loaded.root) == os.path.abspath(root):
                    existing = loaded
                    self.log(f"载入已有工程：{display_path(proj_path)}（{len(loaded.tasks)} 个任务）")
                    self.project.params = loaded.params
                    self.apply_params_to_ui()
                    params = self.collect_params()
                    self.on_params_changed()
            except Exception as ex:      # noqa: BLE001
                self.log(f"工程文件读取失败，已忽略：{ex}")

        self._scan_ctx = {"auto": auto, "root": root, "output": output,
                          "params": params, "existing": existing, "proj_path": proj_path}
        self._scan_stage = "scan"
        self.prog.setRange(0, 0)
        self.prog.setValue(0)
        self.prog.setVisible(True)
        self.lbl_status.setText("Scanning folders…")
        self.log(tr("Scanning folders…") + f" {display_path(root)}")

        worker = ScanWorker(root, max_frames=int(params["max_frames"]),
                            min_frames=int(params["min_frames"]), fps=2.0,
                            workers=int(params.get("parallel", 2) or 2))
        self._scan_worker = worker
        worker.progress.connect(self._on_scan_progress)
        worker.stage.connect(self._on_scan_stage)
        worker.finished_scan.connect(self._on_scan_done)
        worker.failed.connect(self._on_scan_failed)
        worker.finished.connect(self._on_scan_thread_done)
        self._update_actions()
        worker.start()

    def _on_scan_done(self, tasks, written: int, touched) -> None:
        ctx = self._scan_ctx or {}
        root = ctx.get("root", "")
        output = ctx.get("output", "")
        params = ctx.get("params") or {}
        existing = ctx.get("existing") or self.project
        auto = bool(ctx.get("auto"))
        proj_path = ctx.get("proj_path", "")
        if written:
            self.log(tr("Extracted frames from video") + f": {written} @ 2 fps -> "
                     + ", ".join(os.path.basename(t) for t in touched))
        if not tasks:
            if not auto:     # a startup scan must not greet the user with a dialog
                msg_warning(self, "Notice",
                            tr("No images matching the pattern BN_PN_index_date_time.jpg were found, and no .avi recordings could be converted"))
            self.lbl_status.setText("扫描完成：0 个任务")
            self.log("扫描完成：0 个任务")
            return

        old_map = {t.key: t for t in existing.tasks}
        merged: List[TaskState] = []
        for t in tasks:
            prev = old_map.get(t.key)
            if prev is not None and prev.frames:
                merged.append(prev)      # keep results of tasks that are already done / reviewed
            else:
                merged.append(t)
        self.project = Project(root=root, output_dir=output, params=params,
                               tasks=merged, created=existing.created,
                               session_start=existing.session_start or
                               datetime.datetime.now().isoformat(timespec="seconds"))
        self.project.scope = dict(existing.scope or {})
        self.project.initial = dict(existing.initial or {})
        self.project.phases = dict(existing.phases or {})
        self.project.phases_auto = bool(getattr(existing, "phases_auto", True))
        self.edit_log = None
        self._last_action_ts.clear()
        self._apply_saved_scope()
        self._refresh_phase_choices()
        self._update_overview()
        self._update_progress_label()
        if not auto or (proj_path and os.path.exists(proj_path)):
            # a startup scan on a never-used folder must not invent a project file
            self.save_project(quiet=True)
        self.lbl_status.setText(f"扫描完成：{len(merged)} 个任务")
        self.log(f"扫描完成：{len(merged)} 个任务，输出目录 {display_path(output)}")
        self._autofill_sharpness()

    def _autofill_sharpness(self) -> None:
        """Measure every dish-day that has no sharpness yet, right after a scan or a load.

        The column then never shows "-" for a dish that is about to be analysed: the value
        is already there before the first verdict, and the analysis worker only has to fill
        in dish-days that were added later.
        """
        if self.project is None or self.worker is not None or self._batch_active:
            return
        if getattr(self, "_sharp_worker", None) is not None:
            return
        todo = [t for t in self.project.tasks if t.frames and t.sharpness is None]
        if not todo:
            return
        self.log(f"后台评估清晰度：{len(todo)} 个皿-天")
        self._start_sharpness_run(todo, quiet=True)

    def _start_sharpness_run(self, todo, quiet: bool = False) -> None:
        worker = SharpnessWorker(todo)
        worker.progress.connect(self._on_sharpness_progress, Qt.ConnectionType.QueuedConnection)
        worker.finished_all.connect(
            lambda done: self._on_sharpness_done(done, quiet), Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_sharpness_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(worker.deleteLater)
        self._sharp_worker = worker
        self._sharp_quiet = bool(quiet)
        self.btn_sharpness.setEnabled(False)
        self.prog.setVisible(True)
        self.prog.setRange(0, len(todo))
        self.prog.setValue(0)
        worker.start()

    def _rebuild_tree(self) -> None:
        self.tree.setHeaderLabels(["#", tr("Dish"), tr("Date"), tr("Status"), tr("Dead/Live"),
                                   tr("Sharpness")])
        self.tree.headerItem().setToolTip(
            5, tr("Median Laplacian variance of the dish-day's frames (higher = crisper). "
                  "Run 'Evaluate sharpness' to fill it in."))
        header = self.tree.header()
        sort_col = header.sortIndicatorSection()
        sort_order = header.sortIndicatorOrder()
        # the list only carries the dish-days inside the current range, so a narrowed
        # dish selection narrows the queue as well and 'Clear filter' widens it again
        scope = self._scope_from_controls()
        scoped = self.project.ordered(scope)
        # the header filters narrow the same queue further, without touching the range
        tasks = [t for t in scoped if self._passes_column_filters(t)]
        self._tree_header.set_active(set(self._col_filters))
        previous = self.tree.currentItem()
        previous_key = previous.data(0, Qt.ItemDataRole.UserRole) if previous is not None else None
        self.tree.setSortingEnabled(False)
        self.tree.clear()
        rank = {"pending": 0, "reviewing": 1, "analyzed": 2, "corrected": 3,
                "blank": 4}
        for number, t in enumerate(tasks, 1):
            status_text = tr(STATUS_LABELS.get(t.status, t.status))
            # dead first, then live: the column reads "dead/live", not "live/dead"
            pair_text = f"{t.dead_count}/{t.alive_count}" if t.is_analyzed else "-"
            sharp_text = "-" if t.sharpness is None else f"{t.sharpness:.0f}"
            item = TaskTreeItem(
                [str(number), t.pn, t.date, status_text, pair_text, sharp_text],
                [number, (t.pn, t.bn, t.key), (t.date, t.bn, t.pn),
                 (rank.get(t.status, 9), t.date),
                 ((t.is_analyzed, t.dead_count, t.alive_count) if t.is_analyzed
                  else (False, 0, 0)),
                 (-1.0 if t.sharpness is None else float(t.sharpness))])
            item.setData(0, Qt.ItemDataRole.UserRole, t.key)
            item.setData(0, TaskRowDelegate.PENDING_FLAG, not t.is_analyzed)
            item.setToolTip(0, f"{t.bn} / {t.pn} / {t.date}")
            item.setToolTip(1, t.bn)
            if t.sharpness is not None:
                item.setToolTip(5, tr(f"median of {t.sharpness_frames} frames"))
            item.setForeground(3, QBrush(STATUS_COLOR.get(t.status, QColor(0, 0, 0))))
            if t.is_analyzed and t.manual_count:
                item.setToolTip(4, tr(f"{t.manual_count} manually re-labelled"))
            self.tree.addTopLevelItem(item)
        self.tree.setSortingEnabled(True)
        if sort_col >= 0:
            self.tree.sortItems(sort_col, sort_order)
        self._sync_task_filter_label(scope, len(tasks))
        # keep the operator on the same dish-day when the filter is only narrowed or widened
        if previous_key:
            node = self._tree_item_for(previous_key)
            if node is not None:
                self.tree.setCurrentItem(node)
                return
        # default selection: the last reviewed dish-day, so the operator resumes where
        # the review stopped; on a fresh project the first pending dish-day
        done = [t for t in tasks if t.is_analyzed]
        if done:
            node = self._tree_item_for(done[-1].key)
            if node is not None:
                self.tree.setCurrentItem(node)
                return
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            if self.project.get(it.data(0, Qt.ItemDataRole.UserRole)).status == "pending":
                self.tree.setCurrentItem(it)
                break
        if self.tree.topLevelItemCount() and self.tree.currentItem() is None:
            self.tree.setCurrentItem(self.tree.topLevelItem(0))

    # ---- header filters -------------------------------------------------
    def _column_value(self, section: int, task: TaskState) -> str:
        """The value one task has in a filterable column, independent of the interface language."""
        if section == 1:
            return task.pn
        if section == 2:
            return task.date
        if section == 3:
            return task.status
        return ""

    def _column_label(self, section: int, value: str) -> str:
        """The words shown for one filter value (the status column is translated)."""
        if section == 3:
            return tr(STATUS_LABELS.get(value, value))
        return value

    def _column_options(self, section: int, scoped: List[TaskState]) -> List[tuple]:
        """Every value the column currently shows, with how many dish-days sit behind it."""
        counts: Dict[str, int] = {}
        for task in scoped:
            value = self._column_value(section, task)
            counts[value] = counts.get(value, 0) + 1
        if section == 3:
            rank = {"pending": 0, "reviewing": 1, "analyzed": 2, "corrected": 3,
                "blank": 4}
            return sorted(counts.items(), key=lambda kv: (rank.get(kv[0], 9), kv[0]))
        if section == 2:
            return sorted(counts.items())
        return sorted(counts.items(), key=lambda kv: (len(kv[0]), kv[0]))

    def _passes_column_filters(self, task: TaskState) -> bool:
        for section, values in self._col_filters.items():
            if values and self._column_value(section, task) not in values:
                return False
        return True

    def set_column_filter(self, section: int, values: Optional[List[str]],
                          options: Optional[List[str]] = None) -> None:
        """Pin one column to the ticked values; 'everything ticked' means no filter."""
        if not values or (options is not None and set(values) >= set(options)):
            self._col_filters.pop(section, None)
        else:
            self._col_filters[section] = list(values)
        self._rebuild_tree()
        self._update_overview()        # the summary table and the chart follow the filter

    def open_column_filter(self, section: int, global_pos) -> None:
        """The filter arrow of one header cell was clicked: tick the values to show."""
        if section not in self.FILTER_COLUMNS:
            return
        scope = self._scope_from_controls()
        scoped = self.project.ordered(scope)
        options = self._column_options(section, scoped)
        if not options:
            return
        names = {1: tr("Dish"), 2: tr("Date"), 3: tr("Status")}
        labels = {value: self._column_label(section, value) for value, _count in options}
        selected = self._col_filters.get(section)
        if selected is None:
            selected = [value for value, _count in options]
        popup = FilterPopup(names.get(section, ""), options, selected, self, labels)
        popup.changed.connect(
            lambda values, s=section, o=[v for v, _c in options]:
                self.set_column_filter(s, values, o))
        popup.adjustSize()
        popup.move(global_pos)
        popup.show()
        self._filter_popup = popup            # keep it alive while it is on screen

    def on_clear_filters(self) -> None:
        """Drop every filter: every column, every dish-day and the date range."""
        self._col_filters.clear()
        self._tree_header.set_active(set())
        self.on_reset_scope()

    def _sync_task_filter_label(self, scope: AnalysisScope, shown: int) -> None:
        """One line above the list: how many dish-days the current range leaves."""
        row = getattr(self, "_row_task_filter", None)
        label = getattr(self, "lbl_task_filter", None)
        if row is None or label is None:
            return
        total = len(self.project.tasks)
        button = getattr(self, "btn_clear_filter", None)
        if (scope.is_all and not self._col_filters) or shown == total and not self._col_filters:
            row.setVisible(False)
            if button is not None:
                button.setVisible(False)
            label.setText("")
            return
        parts = [tr("{shown} / {total} dish-days").format(shown=shown, total=total)]
        dishes = scope.dish_list()
        if dishes:
            names = ", ".join(dishes) if len(dishes) <= 6 else \
                ", ".join(dishes[:6]) + f" +{len(dishes) - 6}"
            parts.append(tr("Dish") + f": {names}")
        if scope.date_from or scope.date_to:
            parts.append((scope.date_from or "…") + " → " + (scope.date_to or "…"))
        names = {1: tr("Dish"), 2: tr("Date"), 3: tr("Status")}
        for section, values in sorted(self._col_filters.items()):
            words = [self._column_label(section, v) for v in values]
            text = ", ".join(words) if len(words) <= 3 else \
                ", ".join(words[:3]) + f" +{len(words) - 3}"
            parts.append(f"{names.get(section, '')}: {text}")
        label.setText(" · ".join(parts))
        row.setVisible(True)
        if button is not None:
            button.setVisible(True)

    def _tree_item_for(self, key: str) -> Optional[QTreeWidgetItem]:
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            if it.data(0, Qt.ItemDataRole.UserRole) == key:
                return it
        return None

    def on_tree_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if key:
            self.load_task(key)

    def on_tree_context_menu(self, pos) -> None:
        """Right-click on one dish-day: analyse just this dish, or re-run the verdict."""
        item = self.tree.itemAt(pos)
        if item is None:
            return
        self.tree.setCurrentItem(item)
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if key:
            self.load_task(key)
        t = self.current_task()
        menu = QMenu(self.tree)
        act_one = menu.addAction(tr("Auto-analyse this dish"))
        act_one.setToolTip(tr("Detect and classify only this dish-day"))
        act_one.setEnabled(t is not None and self.worker is None and not self._batch_active)
        act_one.triggered.connect(self.on_analyze_one)
        if t is not None and t.is_analyzed:
            act_rc = menu.addAction(tr("Re-classify now"))
            act_rc.setEnabled(self.worker is None and not self._batch_active)
            act_rc.triggered.connect(self.on_confirm)
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def on_tree_selection_changed(self) -> None:
        item = self.tree.currentItem()
        if item is None:
            return
        key = item.data(0, Qt.ItemDataRole.UserRole)
        if key and key != self.current_key:
            self.load_task(key)

    # ================================================================ task loading
    def current_task(self) -> Optional[TaskState]:
        return self.project.get(self.current_key) if self.current_key else None

    def _focus_on_task(self, key: str) -> None:
        """Select one dish-day in the tree and show its image, even mid-run."""
        if self.project.get(key) is None:
            return
        item = self._tree_item_for(key)
        if item is not None:
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(item)
            self.tree.blockSignals(False)
        self.current_key = key
        self.load_task(key, force=True)

    def load_task(self, key: str, force: bool = False) -> None:
        task = self.project.get(key)
        if task is None:
            return
        if self.worker is not None:
            self._warn_busy()
            return
        if key == self.current_key and self.canvas.image_size[0] > 0 and not force:
            return
        self.current_key = key
        self.undo_stack.clear()
        self._reset_playback()
        self.canvas.set_mode("correct" if task.is_analyzed else "edit")
        frame = task.base_frame or (task.frames[0] if task.frames else "")
        img = self.engine.read_color(frame) if frame else None
        self.canvas.set_image(img)
        self.canvas.set_boxes(task.boxes, -1)
        self._refresh_box_table()
        self._refresh_current_label()
        self._update_actions()

    def _refresh_current_label(self) -> None:
        t = self.current_task()
        if t is None:
            self.lbl_current.setText("No task selected")
            return
        text = tr(f"{t.bn} / {t.pn} · {t.date} · {len(t.frames)} frames")
        text += tr(f" · base frame #{t.base_index + 1}")
        if t.is_analyzed:
            text += tr(f" · {len(t.boxes)} animals: dead {t.dead_count} / live {t.alive_count}")
        else:
            text += tr(f" · {len(t.boxes)} boxes")
        order = self._scoped_order()
        keys = [x.key for x in order]
        if t.key in keys:
            text += f"   ·   {keys.index(t.key) + 1}/{len(order)}"
        self.lbl_current.setText(text)
        # the path line is longer than the panel is wide: keep it readable in the tooltip
        # instead of letting it dictate the minimum width of the whole window
        self.lbl_current.setToolTip(text)

        hint = {
            "pending": "Stage 1 runs by itself: 'Auto-analyse everything in the range' walks every dish-day of the analysis range — no need to start it dish by dish.",
            "reviewing": "Stage 2: set the initial count, delete false positives, draw missed animals — the verdict refreshes automatically.",
            "analyzed": "Classified automatically: double-click an animal in the image, or the Live/Dead cell, to override — the verdict follows your edits.",
            "corrected": "Manually curated: edits re-run the classifier only when 'Classify after each edit' is ticked; otherwise use 'Re-classify now'. Export with the buttons along the bottom.",
        }.get(t.status, "")
        self.lbl_hint.setText(hint)
        self.lbl_hint.setToolTip(tr(hint))

    def on_language_changed(self, _index: int) -> None:
        """Switch the interface language without rebuilding the window."""
        code = self.combo_lang.currentData()
        if not code:
            return
        set_lang(code)
        apply_language(self)
        for field in self._date_fields():
            field.retranslate()          # calendar month/weekday names follow the language too
        self._sync_tasks_title()
        self.spin_parallel.setSuffix("  " + tr("dish-day(s)"))
        if self._filter_popup is not None:
            self._filter_popup.close()
        self._set_auto_mode(getattr(self, "_auto_mode", AUTO_MODES[0]), remember=False)
        self._apply_saved_scope()
        self._update_overview()
        self._update_progress_label()
        if self.current_key:
            self.load_task(self.current_key, force=True)

    def _refresh_box_table(self, keep_index: Optional[int] = None) -> None:
        t = self.current_task()
        header = self.table.horizontalHeader()
        sort_col = header.sortIndicatorSection()
        sort_order = header.sortIndicatorOrder()
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        if t is not None:
            self.table.setRowCount(len(t.boxes))
            for i, b in enumerate(t.boxes):
                self._fill_row(i, b)
            self.table.setSortingEnabled(True)
            if sort_col >= 0:
                self.table.sortItems(sort_col, sort_order)
            if keep_index is not None:
                self.table.selectRow(self._box_row(keep_index))
        self.table.blockSignals(False)

    def _box_row(self, box_index: int) -> int:
        """Row that currently displays one box, or -1 (the table may be sorted)."""
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == box_index:
                return row
        return -1

    def _row_box(self, row: int) -> int:
        """Box index shown in one row, or -1 when the row is empty."""
        item = self.table.item(row, 0)
        if item is None:
            return -1
        value = item.data(Qt.ItemDataRole.UserRole)
        return int(value) if value is not None else row

    def stage_label(self, stage: Optional[str]) -> str:
        """The stage code in words, so the table is not a mix of languages."""
        if not stage:
            return "-"
        return tr(STAGE_TEXT.get(stage, stage))

    def _fill_row(self, row: int, b: Box) -> None:
        def mk(text: str, sort_key=None, box_index: Optional[int] = None) -> SummaryItem:
            it = SummaryItem(text, sort_key)
            it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            if box_index is not None:
                it.setData(Qt.ItemDataRole.UserRole, box_index)
            return it

        idx = row            # box index stays attached, so sorting never loses it
        self.table.setItem(row, 0, mk(f"{idx + 1}", idx + 1, idx))
        if b.alive is None:
            state_text, color, state_rank = "—", QColor(160, 160, 160), 2
        elif b.alive:
            state_text, color, state_rank = tr("Live"), QColor(40, 150, 70), 0
        else:
            state_text, color, state_rank = tr("Dead"), QColor(200, 60, 60), 1
        if b.manual:
            state_text += tr(" (manual)")
            color = QColor(60, 110, 210)
            state_rank += 0.5
        it_state = mk(state_text, state_rank)
        it_state.setForeground(color)
        self.table.setItem(row, 1, it_state)
        self.table.setItem(row, 2, mk(self.stage_label(b.stage), b.stage or "-"))
        self.table.setItem(row, 3, mk(f"{b.score:.2f}", b.score))
        self.table.setItem(row, 4, mk("-" if b.min_score is None else f"{b.min_score:.3f}",
                                     -1.0 if b.min_score is None else b.min_score))
        self.table.setItem(row, 5, mk(f"{b.w:.0f}×{b.h:.0f}", b.w * b.h))
        self.table.setItem(row, 6, mk(tr("Manual") if b.source == "manual" else tr("Model"),
                                     1 if b.source == "manual" else 0))

    def _update_actions(self) -> None:
        t = self.current_task()
        busy = self.worker is not None or bool(getattr(self, "_batch_workers", {}))
        scanning = self._scan_running()
        busy = busy or scanning
        has_task = t is not None
        self.act_analyze.setEnabled(has_task and not busy and not self._batch_active)
        self.btn_auto_all.setEnabled(not busy and not self._batch_active and bool(self.project.tasks))
        self.btn_sharpness.setEnabled(not busy and not self._batch_active
                                      and bool(self.project.tasks))
        self.btn_reanalyze.setEnabled(has_task and not busy and not self._batch_active)
        self.btn_prev_task.setEnabled(bool(self.project.tasks) and not busy and not self._batch_active)
        self.btn_next_task.setEnabled(bool(self.project.tasks) and not busy and not self._batch_active)
        self.act_confirm.setEnabled(has_task and not busy and len(t.boxes) > 0)
        self.btn_confirm.setEnabled(has_task and not busy and len(t.boxes) > 0)
        self.btn_del_box.setEnabled(has_task and not busy)
        can_mark = bool(t and t.is_analyzed and not busy)
        self.btn_mark_alive.setEnabled(can_mark)
        self.btn_mark_dead.setEnabled(can_mark)
        self.act_scan.setEnabled(not busy)
        self.btn_scan.setEnabled(not busy)
        self.act_cancel.setEnabled(busy or self._batch_active)
        for w in (self.btn_play, self.btn_prev_frame, self.btn_next_frame,
                  self.btn_base_frame, self.spin_fps, self.slider):
            w.setEnabled(has_task and not busy)

    # ================================================================ analysis
    def _confirm_redetect(self, t: TaskState) -> bool:
        """Ask before overwriting boxes that an operator may have curated already."""
        if t.status == "pending":
            return True
        return msg_question(self, "Re-run detection",
                            tr(f"{t.pn} {t.date} has already been detected. Re-running detects from scratch and discards the current boxes.\n")
                            + tr("(Yes = re-detect and overwrite; No = cancel)"),
                            QMessageBox.StandardButton.Yes |
                            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def on_analyze_one(self) -> None:
        """Detect and classify the selected dish-day only; the range buttons handle batches."""
        t = self.current_task()
        if t is None:
            msg_information(self, "Notice", "Select a dish in the task list first")
            return
        self._exit_playback_to_base()
        params = self.collect_params()
        model = params["model"]
        if not model or not os.path.exists(model):
            msg_warning(self, "Notice", "ONNX weights not found; check the Weights setting")
            return
        if not self._confirm_redetect(t):
            return
        self._backup_project("before-redetect")
        self._batch_active = False
        self._batch_mode = "both"
        self.log(f"自动分析：{t.pn} {t.date}，单个皿-天")
        self._start_worker(t, params, "detect", auto=True, batch=False)

    def on_analyze(self) -> None:
        t = self.current_task()
        if t is None:
            msg_information(self, "Notice", "Select a dish in the task list first")
            return
        self._exit_playback_to_base()
        params = self.collect_params()
        model = params["model"]
        if not model or not os.path.exists(model):
            msg_warning(self, "Notice", "ONNX weights not found; check the Weights setting")
            return
        if not self._confirm_redetect(t):
            return
        # start here, then keep going: the rest of the range follows in the same run
        self._batch_mode = "both"
        order = self._scoped_order()
        keys = [x.key for x in order]
        if t.key in keys:
            start = keys.index(t.key)
        else:
            # the selected dish-day is outside the range filter: never fall back to the
            # first dish-day, that would re-run the whole range and overwrite earlier work
            self.log(f"{t.pn} {t.date} " + tr("is outside the current range filter; analysing this dish-day alone"))
            todo = [t]
            self._batch_queue = [t.key]
            self._batch_total = 1
            self._batch_done = 0
            self._batch_active = True
            self._backup_project()
            self._batch_pump()
            return
        todo = [x for x in order[start:] if x.status != "corrected" or x.key == t.key]
        # the current dish-day is first in the queue, so it is started like any other
        self._batch_queue = [x.key for x in todo]
        self._batch_total = len(todo)
        self._batch_done = 0
        self._batch_active = True
        self._backup_project()
        self._batch_note = ""
        self.log(f"自动分析：从 {t.pn} {t.date} 起到范围末尾，共 {self._batch_total} 个皿-天")
        self._batch_pump()

    def _set_auto_mode(self, mode: str, remember: bool = True) -> None:
        """Pick what the range button runs; the label always shows the live mode."""
        mode = mode if mode in AUTO_MODES else AUTO_MODES[0]
        self._auto_mode = mode
        label = dict(AUTO_MODE_TEXTS)[mode]
        self.btn_auto_all.setText(tr(label))
        tips = {
            "both": "Detect every dish-day in the range that has no boxes yet, then classify "
                    "both the new ones and the ones already detected; it moves on by itself "
                    "until the range is done",
            "detect": "Only run detection: every dish-day of the range that has no boxes yet "
                      "gets boxes, no verdict is refreshed",
            "classify": "Only run viability classification: the existing boxes of every "
                        "analysed dish-day of the range are judged again, nothing is detected",
        }
        self.btn_auto_all.setToolTip(tr(tips[mode]))
        for m, text in AUTO_MODE_MENU:
            act = getattr(self, "_auto_actions", {}).get(m)
            if act is not None:
                act.setText(tr(text))
                act.setChecked(m == mode)
        if remember:
            settings().setValue("analysis/auto_mode", mode)

    def on_auto_analyze_all(self) -> None:
        """Run the selected mode (detect / classify / both) over the current range."""
        mode = getattr(self, "_auto_mode", "both")
        scope = self._scope_from_controls()
        in_range = scope.apply(self.project.tasks)
        if mode == "detect":
            # only the dish-days that have no boxes yet; blank records stay skipped
            todo = [t for t in self.project.ordered(scope)
                    if not t.boxes and t.status not in ("blank",)]
        elif mode == "classify":
            # only dishes that already carry boxes: their verdict is refreshed, nothing
            # is detected and no hand-curated dish-day is touched
            todo = [t for t in self.project.ordered(scope)
                    if t.boxes and t.status in ("reviewing", "analyzed")]
        else:
            # everything in the range except dishes already curated by hand: analysed
            # dish-days only get the cheap re-classification, so a second click refreshes
            # the whole range instead of silently skipping most of it
            todo = [t for t in self.project.ordered(scope)
                    if t.status in ("pending", "reviewing", "analyzed")]
        if not todo:
            msg_information(self, "Notice",
                            "Nothing to do: the dish-days in this range are already manually curated"
                            if mode == "both" else
                            ("Nothing to do: every dish-day in this range already has boxes"
                             if mode == "detect" else
                             "Nothing to do: no dish-day in this range has boxes to classify"))
            return
        params = self.collect_params()
        if not params["model"] or not os.path.exists(params["model"]):
            msg_warning(self, "Notice", "ONNX weights not found; check the Weights setting")
            return
        what = {"detect": "will be detected in one run (no verdict is refreshed)",
                "classify": "will be classified again in one run (nothing is detected)",
                "both": "will be analysed in one run: the dish-days without boxes are detected "
                        "and classified, the others are re-classified"}[mode]
        if msg_question(self, "Auto-analyse all",
                        tr(f"{len(todo)} of {len(in_range)} dish-day(s) in the current range "
                           f"({describe_selection(self.project.dishes(), self._scope_dishes)}, "
                           f"dates {scope.date_from or '…'} – {scope.date_to or '…'}) ")
                        + tr(what)
                        + tr(". It then moves on by itself until the range is finished; you can "
                             "cancel at any time.")
                        + "\n\n" + tr("Start now?"),
                        QMessageBox.StandardButton.Yes |
                        QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self._batch_queue = [t.key for t in todo]
        self._batch_total = len(todo)
        self._batch_done = 0
        self._batch_active = True
        self._batch_mode = mode
        self._backup_project()
        self._batch_note = ""
        self.log(f"分析全部（{self.btn_auto_all.text()}）：已排队 {self._batch_total} 个皿-天")
        self._batch_pump()

    def on_evaluate_sharpness(self) -> None:
        """Fill the sharpness column for every dish-day in the current range.

        Sharpness is a property of the recording, not of one animal: a soft dish-day makes
        every verdict on it doubtful, so it is reported per dish-day next to the counts.
        Only frame decoding is involved, so this runs in one background thread and skips
        dish-days that already carry a value.
        """
        if self.worker is not None or self._batch_active:
            self._warn_busy()
            return
        scope = self._scope_from_controls()
        todo = [t for t in self.project.ordered(scope) if t.sharpness is None and t.frames]
        if not todo:
            msg_information(self, "Notice",
                            tr("Every dish-day in this range already has a sharpness value"))
            return
        self.btn_sharpness.setEnabled(False)
        self.prog.setVisible(True)
        self.prog.setRange(0, len(todo))
        self.prog.setValue(0)
        self.log(f"评估清晰度：{len(todo)} 个皿-天")
        self._start_sharpness_run(todo)

    def _on_sharpness_progress(self, done: int, total: int, detail: str) -> None:
        self.prog.setMaximum(max(1, total))
        self.prog.setValue(done)
        if getattr(self, "_sharp_quiet", False):
            return          # a background fill must not keep overwriting the status line
        self.lbl_status.setText(f"{tr('Evaluating sharpness')} {done}/{total}  {detail}")

    def _on_sharpness_done(self, measured: int, quiet: bool = False) -> None:
        self._sharp_worker = None
        self._sharp_quiet = False
        self.prog.setVisible(self.worker is not None)
        self.btn_sharpness.setEnabled(True)
        self._rebuild_tree()
        self.save_project(quiet=True)
        if not quiet:
            self.lbl_status.setText(f"清晰度测量完成：{measured} 个皿-天")
        self.log(f"清晰度测量完成：{measured} 个皿-天")
        self._update_actions()

    def _on_sharpness_failed(self, message: str) -> None:
        self._sharp_worker = None
        self.prog.setVisible(False)
        self.btn_sharpness.setEnabled(True)
        self.log(f"清晰度测量失败：{message}")
        msg_warning(self, "Notice", tr("Sharpness evaluation failed") + f"\n{message}")

    def _limit_worker_threads(self, parallel: int) -> None:
        """Keep the workers' OpenCV fan-out inside the core budget.

        ``cv2.matchTemplate`` uses every core by default; several workers doing that at
        once spend the run fighting for cores. Each worker gets ``cores / parallel``
        threads, and a single worker is left alone so single-dish work stays fastest.
        """
        cores = os.cpu_count() or 4
        per = max(1, cores // max(1, parallel))
        self._cv_threads = limit_opencv_threads(0 if parallel <= 1 else per)

    def _release_worker_threads(self) -> None:
        if getattr(self, "_cv_threads", 0):
            limit_opencv_threads(0)
            self._cv_threads = 0

    def _batch_pump(self) -> None:
        """Keep up to *Parallel dish-days* workers busy, and close the run when done.

        Every dish-day gets its own worker and its own detector session, so a batch is
        CPU-bound on several cores at once; the window stays responsive because nothing
        runs on the GUI thread.
        """
        if not self._batch_active:
            return
        params = self.collect_params()
        if not params["model"] or not os.path.exists(params["model"]):
            msg_warning(self, "Notice", "ONNX weights not found; check the Weights setting")
            self._batch_stop()
            return

        cap = max(1, min(8, int(params.get("parallel", 1) or 1)))
        self._limit_worker_threads(cap)
        while len(self._batch_workers) < cap and self._batch_queue:
            key = self._batch_queue.pop(0)
            t = self.project.get(key)
            if t is None or t.status in ("corrected", "blank"):
                continue
            # a dish-day that is already analysed only needs a re-classification, but that
            # would never ask whether the recording is empty at all. Five frames settle it,
            # so no verdict built on a white field survives a run.
            # keep the last event (a skip, say) on screen while the next dish-day is checked
            self._batch_status(getattr(self, "_batch_note", ""))
            # a verdict-only run must not re-open the empty-shot question: the boxes it
            # judges are already there, so nothing is thrown away
            if getattr(self, "_batch_mode", "both") != "classify" and probe_blank(t):
                self._mark_blank(t)
                self._batch_done += 1
                self.log(tr("[batch {i}/{n}] {pn} {date}: blank recording, detection "
                            "and verdict skipped").format(
                    i=self._batch_done, n=self._batch_total, pn=t.pn, date=t.date))
                self._batch_note = tr("Blank check: {pn} {date} — skipped").format(
                    pn=t.pn, date=t.date)
                self._batch_bar()
                self._batch_status(self._batch_note)
                # repaint the status line and the bar before the next dish-day is
                # checked; user input stays queued, so the run cannot be re-entered
                QApplication.processEvents(
                    QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
                continue
            mode = getattr(self, "_batch_mode", "both")
            if mode == "detect" and t.boxes:
                # detection-only never overwrites boxes that are already there
                self._batch_done += 1
                continue
            if mode == "detect":
                kind = "detect"
            elif mode == "classify":
                kind = "classify"
            else:
                kind = "classify" if t.boxes else "detect"
            self._start_batch_worker(t, params, kind)

        if not self._batch_workers and not self._batch_queue:
            self._batch_active = False
            self._release_worker_threads()
            self.log(f"分析全部完成：{self._batch_done}/{self._batch_total} 个皿-天")
            self.lbl_status.setText("All tasks analysed ✓")
            self.prog.setVisible(False)
            self._update_overview()
            self._refresh_databases()      # a skipped dish-day must leave the .db too
            self._update_actions()
            self._clean_memory()
            return
        self._batch_bar()
        self._batch_status(getattr(self, "_batch_note", ""))

    def _batch_bar(self) -> None:
        """During a batch the bar counts dish-days, so a skipped one visibly adds a tick."""
        total = max(1, self._batch_total)
        self.prog.setVisible(True)
        self.prog.setMaximum(total)
        self.prog.setValue(min(self._batch_done, total))

    def _batch_status(self, note: str = "") -> None:
        """Batch progress plus the event that just happened, e.g. a skipped empty shot."""
        workers = len(self._batch_workers)
        if workers:
            text = tr("Batch {i}/{n} done · {workers} in parallel").format(
                i=self._batch_done, n=self._batch_total, workers=workers)
        else:
            # nothing is running while only the empty-shot check walks the queue
            text = tr("Batch {i}/{n} done").format(
                i=self._batch_done, n=self._batch_total)
        if note:
            text = f"{text} · {note}"
        self.lbl_status.setText(text)

    def _start_batch_worker(self, task: TaskState, params: dict, kind: str) -> None:
        """One worker (one ONNX session) for one dish-day of the batch."""
        engine = Engine(self.project_root)      # own session: sessions are never shared across threads
        worker = AnalysisWorker(engine, task, params, kind, self)
        wid = id(worker)
        self._batch_workers[wid] = {"worker": worker, "engine": engine, "key": task.key}
        if kind == "classify":
            self._batch_workers[wid]["boxes"] = list(task.boxes)
        worker.progress.connect(lambda d, total, msg, w=worker: self._batch_progress(w, d, total, msg))
        worker.detected.connect(lambda k, p, w=worker: self._batch_detected(w, k, p))
        worker.classified.connect(lambda k, r, w=worker: self._batch_classified(w, k, r))
        worker.sharpness.connect(lambda k, p, w=worker: self.on_sharpness_measured(k, p))
        worker.failed.connect(lambda k, m, w=worker: self._batch_failed(w, k, m))
        worker.cancelled.connect(lambda k, w=worker: self._batch_cancelled(w, k))
        worker.start()
        self._update_actions()

    def _take_batch_worker(self, worker) -> dict:
        """Stop one batch worker, drop its ONNX session and forget it."""
        wid = id(worker)
        entry = self._batch_workers.pop(wid, {}) or {}
        try:
            worker.quit()
            worker.wait(300)
        except (RuntimeError, AttributeError):
            pass
        engine = entry.get("engine")
        if engine is not None:
            engine.close()          # one session per worker: free its arena right here
            entry["engine"] = None
        try:
            worker.deleteLater()
        except (RuntimeError, AttributeError):
            pass
        self._update_actions()
        return entry

    def _clean_memory(self) -> None:
        """Hand the batch's freed pages back to the OS, so an idle window is not 30 GB."""
        freed = release_memory()
        if freed >= 30:
            self.log(tr(f"Analysis finished · memory released ({freed} MB)"))

    def _batch_progress(self, worker, done: int, total: int, msg: str) -> None:
        entry = self._batch_workers.get(id(worker))
        if not entry:
            return
        t = self.project.get(entry["key"])
        self._batch_note = ""
        self._batch_bar()
        label = f"{t.pn} {t.date}" if t is not None else entry["key"]
        msg = tr(msg)          # the detail comes straight from the engine, in English
        self.lbl_status.setText(tr(
            f"Batch {self._batch_done}/{self._batch_total} done · "
            f"{len(self._batch_workers)} in parallel · {label} · {msg}"))

    def _batch_detected(self, worker, key: str, payload: dict) -> None:
        self._take_batch_worker(worker)
        t = self.project.get(key)
        if t is None:
            self._batch_pump()
            return
        applied = self._apply_detection(t, payload)
        if payload.get("blank"):
            self._batch_done += 1
            self.log(tr("[batch {i}/{n}] {pn} {date}: blank recording, detection "
                        "and verdict skipped").format(
                i=self._batch_done, n=self._batch_total, pn=t.pn, date=t.date))
            self._batch_note = tr("Blank check: {pn} {date} — skipped").format(
                pn=t.pn, date=t.date)
            self._batch_pump()
            return
        if not applied:
            # the run produced nothing: whatever the dish already had stays untouched
            self._batch_done += 1
            self._batch_pump()
            return
        if t.boxes and getattr(self, "_batch_mode", "both") == "both":
            # the chain detect -> classify belongs to the "both" mode only
            self._start_batch_worker(t, self.collect_params(), "classify")
            self._batch_pump()
            return
        self._batch_done += 1
        if getattr(self, "_batch_mode", "both") == "detect":
            self.log(tr("[batch {i}/{n}] {pn} {date}: {b} box(es) detected, no verdict run").format(
                i=self._batch_done, n=self._batch_total, pn=t.pn, date=t.date, b=len(t.boxes)))
        self._batch_pump()

    def _batch_classified(self, worker, key: str, results: list) -> None:
        entry = self._take_batch_worker(worker)
        order = entry.get("boxes")
        t = self.project.get(key)
        if t is None:
            self._batch_pump()
            return
        self._apply_classification(t, results, order)
        self._batch_done += 1
        self.log(tr("[batch {i}/{n}] {pn} {date}: dead {d} / live {a} ({u} unresolved)").format(
            i=self._batch_done, n=self._batch_total, pn=t.pn, date=t.date,
            a=t.alive_count, d=t.dead_count, u=t.unresolved_count))
        self._batch_note = ""
        self._batch_pump()

    def _batch_failed(self, worker, key: str, message: str) -> None:
        self._take_batch_worker(worker)
        self._batch_done += 1
        self.log(f"批次中任务失败：{key}：{message.splitlines()[0]}")
        self._batch_note = ""
        # one bad dish-day must not abort the rest of the run
        self._batch_pump()

    def _batch_cancelled(self, worker, key: str) -> None:
        self._take_batch_worker(worker)
        self.log(f"已取消皿-天：{key}")
        self._batch_pump()

    def _batch_stop(self) -> None:
        self._batch_queue.clear()
        self._batch_active = False
        for entry in list(self._batch_workers.values()):
            try:
                entry["worker"].cancel()
                entry["worker"].wait(500)
            except (RuntimeError, AttributeError):
                pass
            engine = entry.get("engine")
            if engine is not None:
                engine.close()
        self._batch_workers.clear()
        self._release_worker_threads()
        self.prog.setVisible(False)
        self._update_overview()
        self._update_actions()
        self._clean_memory()

    def on_confirm(self) -> None:
        t = self.current_task()
        if t is None:
            return
        if not t.boxes:
            msg_warning(self, "Notice", "No boxes yet — use 'Add box' to draw the missed animals")
            return
        self._stop_play()
        params = self.collect_params()
        self._start_worker(t, params, "classify", auto=False)
        self.log(f"判定死活：{t.pn} {t.date}（{len(t.boxes)} 只）")

    def _start_worker(self, task: TaskState, params: dict, kind: str,
                      auto: bool = False, batch: bool = False) -> None:
        self._worker_ctx = {"kind": kind, "auto": auto, "batch": batch}
        if kind == "classify":
            self._worker_ctx["boxes"] = list(task.boxes)
        self.worker = AnalysisWorker(self.engine, task, params, kind, self)
        self.worker.progress.connect(self.on_worker_progress)
        self.worker.detected.connect(self.on_worker_detected)
        self.worker.classified.connect(self.on_worker_classified)
        self.worker.sharpness.connect(self.on_sharpness_measured)
        self.worker.cancelled.connect(self.on_worker_cancelled)
        self.worker.failed.connect(self.on_worker_failed)
        self.prog.setVisible(True)
        self.prog.setRange(0, 100)
        self.prog.setValue(0)
        self.lbl_status.setText("检测中…" if kind == "detect" else "判定中…")
        self._update_actions()
        self.worker.start()

    def on_sharpness_measured(self, key: str, payload: object) -> None:
        """A dish-day's sharpness was measured on the way into analysis: show it at once."""
        value, used = payload if isinstance(payload, tuple) else (payload, 0)
        task = self.project.get(key) if self.project is not None else None
        if task is not None:
            task.sharpness = float(value)
            task.sharpness_frames = int(used)
        self._set_sharpness_row(key, float(value), int(used))

    def _set_sharpness_row(self, key: str, value: float, used: int) -> None:
        """Rewrite one row's sharpness cell without rebuilding the whole list."""
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            if item is None or item.data(0, Qt.ItemDataRole.UserRole) != key:
                continue
            item.setText(5, f"{value:.0f}")
            item.setToolTip(5, tr(f"median of {used} frames") if used else "")
            keys = getattr(item, "_sort_keys", None)
            if keys is not None and len(keys) > 5:
                keys[5] = float(value)
            return

    def on_worker_progress(self, done: int, total: int, msg: str) -> None:
        self.prog.setMaximum(max(1, total))
        self.prog.setValue(done)
        msg = tr(msg)
        if self._batch_active:
            # the prefix is translated on its own: the message behind it already is
            msg = tr("Batch {i}/{n}").format(i=min(self._batch_done + 1, self._batch_total),
                                             n=self._batch_total) + " · " + msg
        self.lbl_status.setText(msg)

    def _mark_blank(self, t: TaskState) -> None:
        """The dish-day is a near-white empty recording: no detection, no verdict, no data."""
        t.boxes = []
        t.counts = []
        t.base_index = 0
        t.status = "blank"
        t.note = "空拍（接近白光），已跳过检测与判定"
        self._last_action_ts.pop(t.key, None)
        self.save_project(quiet=True)
        self._refresh_task_row(t.key)
        if t.key == self.current_key:
            self.load_task(t.key, force=True)
            self._refresh_current_label()
        if not self._batch_active:
            # a single dish-day: the export is small, so the .db keeps up right away;
            # inside a batch this waits until the run ends
            self._refresh_databases()

    def _apply_detection(self, t: TaskState, payload: dict) -> bool:
        """Write a detection payload into the task and refresh whatever shows it.

        Returns False when the payload was refused. An empty detection on a dish-day that
        already has boxes is almost never "no animals": it is a weight file the decoder
        cannot read (a one-class export next to the four-class one, or the other output
        layout), or a confidence set too high. Writing that result in emptied the boxes,
        dropped every verdict and left the row stuck on "待审核标注" — so the operator's
        boxes are kept instead, and the caller is told the run produced nothing.
        """
        if payload.get("blank"):
            self._mark_blank(t)
            return True
        if not payload.get("boxes") and t.boxes:
            self.log(f"检测结果为空：{t.pn} {t.date} —— 已保留原有 {len(t.boxes)} 个框与判定，未覆盖"
                     f"（多为权重类别数/输出布局与旧模型不一致，或置信度过高）")
            self.lbl_status.setText(f"检测 0 只，已保留原有 {len(t.boxes)} 个框（未覆盖）")
            return False
        t.base_index = int(payload.get("base_index", 0))
        t.counts = list(payload.get("counts", []))
        t.boxes = []
        for x, y, w, h, s in payload.get("boxes", []):
            box = Box(x=float(x), y=float(y), w=float(w), h=float(h), score=float(s))
            box.clamp(*self._frame_size(t))
            t.boxes.append(box)
        t.status = "reviewing"
        self._last_action_ts.pop(t.key, None)
        self.save_project(quiet=True)
        self._refresh_task_row(t.key)
        if t.key == self.current_key:
            self.load_task(t.key, force=True)
            self._refresh_current_label()
        return True

    def _apply_classification(self, t: TaskState, results: list, order: list = None) -> None:
        """Write a classification payload into the task and refresh whatever shows it.

        Boxes the operator has already judged by hand are left untouched: re-running a
        range must never throw a manual verdict away.

        ``order`` is the box list the worker was launched with. Boxes may be added or
        deleted while a run is in flight, so verdicts are matched by identity rather
        than by position: a deleted box is skipped instead of handing its verdict to a
        neighbour, and a box added mid-run simply stays unresolved.
        """
        pairs, skipped = align_verdicts(t.boxes, results, order)
        for box, res in pairs:
            if getattr(box, "manual", False):
                continue
            box.alive = res.get("alive")
            box.auto_alive = box.alive        # kept when the operator flips it later
            box.stage = res.get("stage", "")
            box.min_score = res.get("min_score")
            box.manual = False
        if order is not None and (skipped or len(order) != len(t.boxes)):
            self.log(f"{t.pn} {t.date}：运行中标注框有变动，{skipped} 条判定已丢弃，"
                     f"新增的框需再跑一次判定")
        t.status = "corrected" if any(getattr(b, "manual", False) for b in t.boxes) else "analyzed"
        self._log_edit(t, "classify", count_before=len(t.boxes))
        self.save_project(quiet=True)
        self._refresh_task_row(t.key)
        self.canvas.set_mode("correct")
        if t.key == self.current_key:
            self.canvas.set_boxes(t.boxes, -1)
            self._refresh_box_table()
            self._refresh_current_label()
        self._update_actions()

    def on_worker_detected(self, key: str, payload: dict) -> None:
        t = self.project.get(key)
        ctx = dict(self._worker_ctx)
        self._finish_worker()
        if t is None:
            return
        applied = self._apply_detection(t, payload)
        if payload.get("blank"):
            self.log(tr("Blank recording: {pn} {date} is a near-white empty shot; "
                        "detection and verdict skipped").format(pn=t.pn, date=t.date))
            self.lbl_status.setText(tr("Blank check: {pn} {date} — skipped").format(
                pn=t.pn, date=t.date))
            return
        if not applied:
            # nothing came back: keep the dish as it was, never fall into "reviewing"
            if ctx.get("auto"):
                msg_warning(self, "检测为空",
                            f"{t.pn} {t.date} 检出 0 只，已保留原有 {len(t.boxes)} 个框与判定。\n\n"
                            f"若刚换了权重文件，请确认模型与软件匹配："
                            f"四类 best.onnx 与一类 elegans 模型都可直接使用，"
                            f"换错文件才会一只也检不出。")
            return
        self.log(f"检测完成：{t.pn} {t.date}，{len(t.boxes)} 只（基准帧 #{t.base_index + 1}）")
        self.lbl_status.setText(f"已检出 {len(t.boxes)} 只，请审核标注框")
        if ctx.get("auto") and t.boxes:
            # stage 1 continues on its own: the fresh boxes are classified right away
            self._start_worker(t, self.collect_params(), "classify", auto=False, batch=False)

    def on_worker_classified(self, key: str, results: list) -> None:
        t = self.project.get(key)
        ctx = dict(self._worker_ctx)
        self._finish_worker()
        if t is None:
            return
        self._apply_classification(t, results, ctx.get("boxes"))
        self.log(f"判定完成：{t.pn} {t.date}，死 {t.dead_count} / 活 {t.alive_count}"
                 f"（未判定 {t.unresolved_count}）")
        self.lbl_status.setText(f"判定完成：死 {t.dead_count} / 活 {t.alive_count}")
        if not ctx.get("batch"):
            self._update_overview()
        if ctx.get("auto"):
            # the verdict came back after a manual box edit: stay on this dish-day
            return
        if self.chk_next.isChecked():
            self._goto_next_pending(key)

    def on_worker_failed(self, key: str, message: str) -> None:
        ctx = dict(self._worker_ctx)
        self._finish_worker()
        self.log(f"任务失败：{message}")
        if ctx.get("batch"):
            # one bad dish-day must not abort the rest of the run
            self._batch_done += 1
            self._batch_pump()
            return
        msg_critical(self, "Analysis failed", message)
        self.lbl_status.setText("失败")

    def _finish_worker(self) -> None:
        if self.worker is not None:
            self.worker.quit()
            self.worker.wait(200)
            self.worker = None
        self.prog.setVisible(False)
        self._update_actions()
        if not self._batch_active:
            self._update_overview()

    def _goto_next_pending(self, after_key: str) -> None:
        tasks = self._scoped_order()
        keys = [t.key for t in tasks]
        start = (keys.index(after_key) + 1) if after_key in keys else 0
        # a dish-day that still needs the operator: never analysed, half done, or
        # analysed but not yet curated by hand
        for t in tasks[start:] + tasks[:start]:
            if t.status in ("pending", "reviewing", "analyzed"):
                item = self._tree_item_for(t.key)
                if item is not None:
                    self.tree.setCurrentItem(item)
                    self.load_task(t.key)
                return
        self.log("当前范围内已没有待审核的皿-天")
        self.lbl_status.setText("All dish-days in the current scope are curated ✓")

    # ---- manual walk through the dish-days ----------------------------------
    def _scoped_order(self) -> List[TaskState]:
        return self.project.ordered(self._scope_from_controls())

    def on_next_task(self) -> None:
        self._step_task(1)

    def on_prev_task(self) -> None:
        self._step_task(-1)

    def _step_task(self, delta: int) -> None:
        tasks = self._scoped_order()
        if not tasks:
            return
        keys = [t.key for t in tasks]
        if self.current_key in keys:
            idx = keys.index(self.current_key)
        else:
            idx = 0 if delta > 0 else len(tasks) - 1
        idx = max(0, min(len(tasks) - 1, idx + delta))
        task = tasks[idx]
        item = self._tree_item_for(task.key)
        if item is not None:
            self.tree.setCurrentItem(item)
        self.load_task(task.key)

    # ================================================================ annotation editing
    def _frame_size(self, task: TaskState) -> tuple:
        if self.canvas.image_size[0] > 0:
            return self.canvas.image_size
        img = self.engine.read_color(task.base_frame) if task.base_frame else None
        if img is None:
            return (10_000, 10_000)
        return (img.shape[1], img.shape[0])

    def _snapshot(self) -> None:
        t = self.current_task()
        if t is None:
            return
        self.undo_stack.append({"key": t.key,
                                "boxes": [b.to_dict() for b in t.boxes],
                                "status": t.status})
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

    def _edit_logger(self) -> Optional[EditLog]:
        out = self.project.output_dir or os.path.join(self.project.root, "ReviewOutput")
        path = os.path.join(out, EDIT_LOG_CSV)
        if self.edit_log is None or os.path.abspath(self.edit_log.path) != os.path.abspath(path):
            try:
                self.project.output_dir = out
                self.edit_log = EditLog(path)
            except OSError:
                self.edit_log = None
        return self.edit_log

    def _log_edit(self, task: TaskState, action: str, box: Optional[Box] = None,
                  alive_before: object = "", alive_after: object = "",
                  count_before: object = "", box_id: str = "") -> None:
        """Record one manual action and credit the operator time to this dish-day."""
        now = time.time()
        last = self._last_action_ts.get(task.key)
        seconds = credit_review_seconds(task, now - last) if last else 0.0
        self._last_action_ts[task.key] = now
        logger = self._edit_logger()
        if logger is None:
            return
        try:
            logger.append(task, action, seconds=seconds, box=box, box_id=box_id,
                          alive_before=alive_before, alive_after=alive_after,
                          count_before=count_before, count_after=len(task.boxes))
        except OSError:
            pass

    def on_undo(self) -> None:
        if self.worker is not None:
            return
        if not self.undo_stack:
            self.lbl_status.setText("没有可撤销的操作")
            return
        snap = self.undo_stack.pop()
        t = self.project.get(snap["key"])
        if t is None:
            return
        t.boxes = [Box.from_dict(d) for d in snap["boxes"]]
        t.status = snap.get("status", t.status)
        if self.current_key != t.key:
            self.tree.setCurrentItem(self._tree_item_for(t.key))
            self.load_task(t.key)
        else:
            self.canvas.set_boxes(t.boxes, -1)
            self._refresh_box_table()
            self._refresh_current_label()
        self.save_project(quiet=True)

    def on_box_add(self, rect) -> None:
        t = self.current_task()
        if t is None:
            return
        self._snapshot()
        x, y, w, h = rect
        box = Box(x=x, y=y, w=w, h=h, score=1.0, source="manual")
        box.clamp(*self._frame_size(t))
        before = len(t.boxes)
        t.boxes.append(box)
        self._log_edit(t, "add", box=box, count_before=before,
                       box_id=str(len(t.boxes)))
        self._after_box_edit(select=len(t.boxes) - 1)

    def on_delete_selected(self) -> None:
        if self.canvas.selected >= 0:
            self.on_box_delete_index(self.canvas.selected)

    def on_box_delete_index(self, index: int) -> None:
        t = self.current_task()
        if t is None or not (0 <= index < len(t.boxes)):
            return
        if self.play_timer.isActive():
            self._exit_playback_to_base()
        self._snapshot()
        box = t.boxes[index]
        before = len(t.boxes)
        del t.boxes[index]
        self._log_edit(t, "delete", box=box, box_id=str(index + 1),
                       alive_before="" if box.alive is None else int(box.alive),
                       count_before=before)
        self._after_box_edit(select=-1)

    def _after_box_edit(self, select: int = -1) -> None:
        t = self.current_task()
        if t is None:
            return
        if t.is_analyzed:
            # a box added or removed only invalidates the box that has no verdict yet:
            # every other verdict on this dish-day is still the operator's own record and
            # is kept, so editing one animal never wipes the dish-day's results
            for b in t.boxes:
                if b.alive is None:
                    b.auto_alive = None
                    b.stage = ""
                    b.min_score = None
                    b.manual = False
            self.canvas.set_mode("edit")
        self.canvas.set_boxes(t.boxes, select)
        self._refresh_box_table()
        self._refresh_current_label()
        self._refresh_task_row(t.key)
        self._update_actions()
        self.save_project(quiet=True)
        # stage 2, optional: the verdict is refreshed on the operator's word only, by default
        # nothing runs behind an edit — a burst of corrections should not queue a classifier
        # run per click, and a half-edited dish is not worth judging
        if (self.chk_edit_auto.isChecked() and t.boxes and t.base_frame
                and not self._batch_active):
            self.lbl_status.setText("标注已改动，正在重新判定…")
            self._auto_timer.start()

    def _reclassify_current(self) -> None:
        """Debounced re-classification after a box edit (one job per burst of edits)."""
        t = self.current_task()
        if t is None or not t.boxes or not t.base_frame:
            return
        if self.worker is not None or self._batch_active:
            return
        self._start_worker(t, self.collect_params(), "classify", auto=True)
        self.log(f"Annotations changed — re-classifying {t.pn} {t.date} "
                 f"({len(t.boxes)} animals)")

    def on_cancel_worker(self) -> None:
        if self._batch_active or self._batch_workers:
            self._batch_queue.clear()
            self._batch_active = False
            for entry in list(self._batch_workers.values()):
                try:
                    entry["worker"].cancel()
                except RuntimeError:
                    pass
            self.log("批量已取消：排队与进行中的皿-天都已停止")
            self.lbl_status.setText("正在取消…")
            return
        if self.worker is None:
            self._update_actions()
            return
        self.worker.cancel()
        self.lbl_status.setText("正在取消…")

    def on_worker_cancelled(self, key: str) -> None:
        self._finish_worker()
        self.lbl_status.setText("已取消")
        self.log(f"已取消任务：{key}")
        self._update_overview()

    # ================================================================ frame playback
    def _task_frames(self) -> List[str]:
        """All raw frames of this dish-day (not the subsampled frames used for detection)."""
        t = self.current_task()
        if t is None:
            return []
        if t.key in self._frame_list_cache:
            return self._frame_list_cache[t.key]
        paths: List[str] = []
        if t.frames:
            paths = build_frame_list(os.path.dirname(t.frames[0]), t.bn, t.pn)
        if not paths:
            paths = list(t.frames)
        self._frame_list_cache[t.key] = paths
        return paths

    def _reset_playback(self) -> None:
        self._stop_play()
        self.play_paths = []
        self.play_index = 0
        self.play_cache.clear()
        if self.play_reg_cache is not None:
            self.play_reg_cache.clear()
            self.play_reg_cache = None
        # show how many frames are available even before playback starts
        total = len(self._task_frames()) if self.current_task() is not None else 0
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, total - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.lbl_frame.setText(f"1 / {total}" if total else "0 / 0")

    def _ensure_playback(self) -> bool:
        if self.play_paths:
            return True
        paths = self._task_frames()
        if not paths:
            return False
        self.play_paths = paths
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(paths) - 1)
        self.slider.blockSignals(False)
        self.play_index = 0
        self._show_play_frame(self._base_frame_pos())
        return True

    def _base_frame_pos(self) -> int:
        t = self.current_task()
        if t is None:
            return 0
        if self.play_paths and t.frames:
            base_name = os.path.basename(t.base_frame)
            for i, path in enumerate(self.play_paths):
                if os.path.basename(path) == base_name:
                    return i
        return max(0, min(t.base_index, max(0, len(self.play_paths) - 1)))

    def _show_play_frame(self, index: int) -> None:
        if not self.play_paths:
            return
        index = max(0, min(int(index), len(self.play_paths) - 1))
        self.play_index = index
        path = self.play_paths[index]
        frame = None
        if self._registered_playback():
            if self.play_reg_cache is None:
                t = self.current_task()
                base = t.base_frame if (t is not None and t.base_frame) else path
                self.play_reg_cache = RegisteredFrameCache(base)
            frame = self.play_reg_cache.get(path)
        if frame is None:
            # raw (or registration failed): still show something rather than a blank canvas
            frame = self.play_cache.get(path)
        if frame is not None:
            self.canvas.set_frame(frame, MAX_SIDE)
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        self.lbl_frame.setText(f"{index + 1} / {len(self.play_paths)}"
                               + (" · " + tr("registered") if self._registered_playback()
                                  else " · " + tr("raw")))

    def _registered_playback(self) -> bool:
        chk = getattr(self, "chk_registered", None)
        return bool(chk is not None and chk.isChecked())

    def on_registered_toggled(self, _checked: bool) -> None:
        """Re-render the current frame in the other geometry, and keep the index."""
        if self.play_reg_cache is not None:
            self.play_reg_cache.clear()
            self.play_reg_cache = None
        self.play_cache.clear()
        if self.play_paths:
            self._show_play_frame(self.play_index)
        if self.play_timer.isActive():
            self._start_play()

    def on_play_toggle(self) -> None:
        if self.play_timer.isActive():
            self._stop_play()
            return
        if not self._ensure_playback():
            self.lbl_status.setText("这个皿-天没有可播放的帧")
            return
        self._start_play()

    def _start_play(self) -> None:
        interval = max(30, int(1000 / max(1, self.spin_fps.value())))
        self.play_timer.start(interval)
        self.btn_play.setText(tr("⏸ Pause"))
        self.lbl_status.setText(
            f"Playing {len(self.play_paths)} frames @ {self.spin_fps.value()} fps (looping, "
            f"{'registered' if self._registered_playback() else 'raw'})")

    def _stop_play(self) -> None:
        self.play_timer.stop()
        if hasattr(self, "btn_play"):
            self.btn_play.setText(tr("▶ Play sequence"))

    def on_fps_changed(self, value: int) -> None:
        if self.play_timer.isActive():
            self.play_timer.start(max(30, int(1000 / max(1, value))))

    def on_play_tick(self) -> None:
        if not self.play_paths:
            self._stop_play()
            return
        self._show_play_frame((self.play_index + 1) % len(self.play_paths))

    def on_step_frame(self, delta: int) -> None:
        if not self._ensure_playback():
            return
        self._stop_play()
        self._show_play_frame(self.play_index + delta)

    def on_slider_frame(self, value: int) -> None:
        if self.play_paths:
            self._show_play_frame(value)

    def on_goto_base_frame(self) -> None:
        if not self._ensure_playback():
            return
        self._stop_play()
        self._show_play_frame(self._base_frame_pos())

    def _on_tool(self, tool: str) -> None:
        """Switch the annotation tool; editing tools first leave playback and restore the full-resolution reference frame."""
        self._set_tool(tool)

    def _set_tool(self, tool: str) -> None:
        """Apply a tool to the canvas and to the two toggle buttons alike."""
        if tool in ("add",):
            self._exit_playback_to_base()
        self.canvas.set_tool(tool)
        self.current_tool = tool
        btn = self.btn_tool_add if tool == "add" else self.btn_tool_select
        if not btn.isChecked():
            btn.setChecked(True)              # exclusive group: this unchecks the other one

    def _hotkey(self, event) -> bool:
        """The single-key shortcuts that work anywhere in the window. True = consumed."""
        key = event.key()
        plain = event.modifiers() in (Qt.KeyboardModifier.NoModifier,
                                      Qt.KeyboardModifier.KeypadModifier)
        if not plain:
            return False
        if key in (Qt.Key.Key_W, Qt.Key.Key_S):
            self._tool_key("add" if key == Qt.Key.Key_W else "select")
            return True
        if key in (Qt.Key.Key_A, Qt.Key.Key_D):
            self._step_task(-1 if key == Qt.Key.Key_A else 1)
            return True
        if key == Qt.Key.Key_F:
            self.canvas.fit_manually()       # same as the Fit button
            return True
        if key == Qt.Key.Key_X:
            row = self._focused_box_row()
            if row >= 0:
                self.on_box_delete_index(row)   # the row under the cursor in the box table
            else:
                self.on_delete_selected()       # same as Del: drop the selected box
            return True
        return False

    def _focused_box_row(self) -> int:
        """Box index of the selected box-table row, or -1 when the table is not in use."""
        if QApplication.focusWidget() is not self.table:
            return -1
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        row = rows[0].row() if rows else self.table.currentRow()
        return self._row_box(row) if row >= 0 else -1

    def keyPressEvent(self, event) -> None:
        """Keyboard shortcuts; see _hotkey for the keys and what they do."""
        if self._hotkey(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def _visible_task_items(self) -> list:
        """Task rows in the order the operator sees them (the range filter hides rows)."""
        out = []
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            if not it.isHidden():
                out.append(it)
        return out

    def _step_task(self, step: int) -> None:
        """A / D: move the task selection one row back or forward."""
        if self.worker is not None or self._batch_active:
            return                            # one dish-day at a time while a run is in flight
        items = self._visible_task_items()
        if not items:
            return
        cur = self.tree.currentItem()
        idx = items.index(cur) if cur in items else -1
        if idx < 0:
            nxt = items[0] if step > 0 else items[-1]
        else:
            nxt = items[max(0, min(len(items) - 1, idx + step))]
        if nxt is cur:
            return
        self.tree.setCurrentItem(nxt)
        key = nxt.data(0, Qt.ItemDataRole.UserRole)
        if key:
            self.load_task(key)
        self.tree.scrollToItem(nxt)

    def _tool_key(self, target: str) -> None:
        """W / S: one press switches straight to the other tool, no second-press undo."""
        if self.current_tool == target:
            return
        self._set_tool(target)
        self.log(tr("Tool: {t}").format(t=self._tool_name(target)))

    @staticmethod
    def _tool_name(tool: str) -> str:
        return tr("Add box") if tool == "add" else tr("Select")

    def _exit_playback_to_base(self) -> None:
        """Leave playback and restore the full-resolution reference frame (called before editing boxes)."""
        if self.play_timer.isActive() or self.play_paths:
            self._stop_play()
            self._reset_playback()
            t = self.current_task()
            if t is not None:
                img = self.engine.read_color(t.base_frame) if t.base_frame else None
                if img is not None:
                    self.canvas.set_image(img)
                    self.canvas.set_boxes(t.boxes, -1)

    # ================================================================ manual curation
    def on_mark_selected(self, alive: bool) -> None:
        row = self.table.currentRow()
        if row >= 0:
            self.on_set_alive(self._row_box(row), alive)

    def on_table_double_clicked(self, row: int, column: int) -> None:
        t = self.current_task()
        index = self._row_box(row)
        if t is None or not t.is_analyzed or not (0 <= index < len(t.boxes)):
            return
        if column == 1:
            b = t.boxes[index]
            self.on_set_alive(index, not (b.alive is True))

    def on_set_alive(self, index: int, alive: bool) -> None:
        t = self.current_task()
        if t is None or not t.is_analyzed or not (0 <= index < len(t.boxes)):
            return
        b = t.boxes[index]
        if b.alive is alive:
            return
        self._snapshot()            # a verdict flip is undoable like a box edit
        before_alive = "" if b.alive is None else int(bool(b.alive))
        b.alive = alive
        b.manual = True
        if "|manual" not in (b.stage or ""):
            b.stage = f"{b.stage or 'auto'}|manual"
        t.status = "corrected"
        self._log_edit(t, "flip", box=b, box_id=str(index + 1),
                       alive_before=before_alive, alive_after=int(bool(alive)),
                       count_before=len(t.boxes))
        self._refresh_box_table(keep_index=index)
        self.canvas.set_boxes(t.boxes, index)
        self._refresh_current_label()
        self._refresh_task_row(t.key)
        self.save_project(quiet=True)
        self.lbl_status.setText(f"#{index + 1} set to {'live' if alive else 'dead'}")

    def on_canvas_box_clicked(self, index: int) -> None:
        row = self._box_row(index)
        if row >= 0:
            self.table.blockSignals(True)
            self.table.selectRow(row)
            self.table.blockSignals(False)

    def on_canvas_box_double_clicked(self, index: int) -> None:
        """Double-click on an animal in the image flips its verdict, so reviewing stays on the image."""
        t = self.current_task()
        if t is None or not t.is_analyzed or not (0 <= index < len(t.boxes)):
            return
        if self.play_timer.isActive():
            self._exit_playback_to_base()
        self.on_set_alive(index, not (t.boxes[index].alive is True))

    def on_canvas_box_menu(self, index: int, global_pos) -> None:
        """Right-click menu on one animal: mark it live or dead, or delete it."""
        t = self.current_task()
        if t is None or not (0 <= index < len(t.boxes)):
            return
        menu = QMenu(self.canvas)
        if t.is_analyzed:
            menu.addAction(tr("Mark live"), lambda: self.on_set_alive(index, True))
            menu.addAction(tr("Mark dead"), lambda: self.on_set_alive(index, False))
            menu.addSeparator()
        menu.addAction(tr("Delete selected (Del)"), lambda: self.on_box_delete_index(index))
        menu.addSeparator()
        menu.addAction(tr("Show this image in Explorer"), self.on_reveal_frame)
        menu.exec(global_pos)

    def _build_image_menu(self) -> QMenu:
        menu = QMenu(self.canvas)
        action = menu.addAction(tr("Show this image in Explorer"), self.on_reveal_frame)
        action.setEnabled(bool(self.current_frame_path()))
        return menu

    def on_canvas_image_menu(self, global_pos) -> None:
        """Right-click on the image itself (no animal under the cursor)."""
        self._build_image_menu().exec(global_pos)

    def current_frame_path(self) -> Optional[str]:
        """The file on disk for whatever the canvas is showing right now."""
        if self.play_paths and 0 <= self.play_index < len(self.play_paths):
            return self.play_paths[self.play_index]
        t = self.current_task()
        return (t.base_frame or None) if t is not None else None

    def on_reveal_frame(self) -> None:
        """Open the system file browser with the current frame selected."""
        path = self.current_frame_path()
        if not path or not os.path.exists(path):
            self.log(f"无法定位图片：{path or '（当前没有显示图片）'}")
            return
        if os.environ.get("NEMATODE_NO_OPEN_FOLDER"):
            return                      # tests and batch scripts never pop a window
        try:
            if sys.platform.startswith("win"):
                # /select, highlights the file instead of opening the folder unanchored;
                # explorer only accepts the switch when path and switch form one argument
                subprocess.Popen(f'explorer /select,"{os.path.normpath(path)}"')
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", path])
            else:
                subprocess.Popen(["xdg-open", os.path.dirname(path)])
        except Exception as ex:         # noqa: BLE001 - nothing to repair, just report
            self.log(f"无法打开资源管理器：{ex}")

    def on_table_selection_changed(self) -> None:
        row = self.table.currentRow()
        if row >= 0:
            index = self._row_box(row)
            if index >= 0:
                self.canvas.set_selected(index)

    # ================================================================ export helpers
    def open_folder(self, path: Optional[str] = None) -> None:
        """Show the folder that received the export in the system file browser."""
        folder = path
        if not folder and self.project is not None:
            folder = self.project.output_dir
        if not folder or not os.path.isdir(folder):
            return
        if os.environ.get("NEMATODE_NO_OPEN_FOLDER"):
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(folder)          # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
        except Exception as ex:     # noqa: BLE001 - the export itself already succeeded
            self.log(f"无法打开文件夹：{ex}")

    # ================================================================ save / export
    def _backup_project(self, tag: str = "before-batch") -> None:
        """Keep a dated copy of the project file before a run that can rewrite results.

        A batch re-detects and re-classifies dozens of dish-days in one go; if anything
        goes wrong the operator can drop the copy back in place instead of losing a day of
        hand curation.
        """
        try:
            out = self.project.output_dir or os.path.join(self.project.root, "ReviewOutput")
            src = os.path.join(out, "review_project.json")
            if not os.path.exists(src):
                return
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            dst = os.path.join(out, f"review_project.{tag}-{stamp}.json")
            import shutil
            shutil.copy2(src, dst)
            self.log(tr("Backup written") + f": {os.path.basename(dst)}")
        except Exception as ex:      # noqa: BLE001
            self.log(tr("Backup failed") + f": {ex}")

    def save_project(self, quiet: bool = False) -> None:
        if not self.project.tasks:
            return
        try:
            out = self.project.output_dir or os.path.join(self.project.root, "ReviewOutput")
            self.project.output_dir = out
            self.project.params = self.collect_params()
            path = self.project.save()
            if not quiet:
                self.log(f"工程已保存：{display_path(path)}")
        except Exception as ex:     # noqa: BLE001
            if not quiet:
                msg_critical(self, "Save failed", str(ex))

    def _project_label(self, project: Project, path: str) -> str:
        """A short name for a project: its output folder, else the file's folder."""
        folder = os.path.dirname(os.path.abspath(path))
        name = os.path.basename(folder.rstrip("\\")) or folder
        if name.lower() == "reviewoutput":
            parent = os.path.dirname(folder.rstrip("\\"))
            name = os.path.basename(parent) or name
        return name

    def on_import_project(self) -> None:
        """Load a saved project from anywhere on disk.

        Unlike the reuse that happens during a scan, this does not insist that the dataset
        still sits at the path recorded inside the file: frames that are missing are
        counted and reported, so a project can be reopened on another machine (or after a
        drive got another letter) while the operator is told exactly how much is gone.
        """
        if self.worker is not None or self._batch_active:
            self._warn_busy()
            return
        start = getattr(self, "_last_root", "") or os.getcwd()
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Choose a project file"), start,
            "review_project.json (review_project.json);;JSON (*.json)")
        if not path:
            return
        self._load_project_file(path)

    def _load_project_file(self, path: str) -> bool:
        """Swap the window over to the project stored at *path*; True when it opened."""
        try:
            loaded = Project.load(path)
        except Exception as ex:      # noqa: BLE001
            msg_critical(self, "Load failed", str(ex))
            return False
        if not loaded.tasks:
            msg_warning(self, "Notice", "That project file holds no dish-day")
            return False
        self.current_key = None
        self.undo_stack.clear()
        self.project = loaded
        self._compare_project = None
        self._compare_path = ""
        if hasattr(self, "chart"):
            self.chart.clear_compare()
        if hasattr(self, "lbl_compare"):
            self.lbl_compare.setVisible(False)
            self.btn_compare.setText(tr("Compare…"))
        out = loaded.output_dir or os.path.dirname(os.path.abspath(path))
        self.edit_root.setText(loaded.root)
        self.edit_output.setText(out)
        self._last_root = loaded.root
        self.apply_params_to_ui()
        missing = sum(1 for t in loaded.tasks
                      if t.base_frame and not os.path.exists(t.base_frame))
        self._rebuild_tree()
        self._update_overview()
        first = next((t for t in loaded.ordered() if t.is_analyzed), None) or loaded.tasks[0]
        self.load_task(first.key, force=True)
        self.log(tr("Loaded project: {path} ({n} dish-day(s), {missing} base frame(s) "
                    "not found on this machine)")
                 .format(path=display_path(path), n=len(loaded.tasks), missing=missing))
        self.lbl_status.setText(
            tr("Project loaded: {n} dish-day(s)").format(n=len(loaded.tasks))
            + (tr(", {n} frame(s) missing").format(n=missing) if missing else ""))
        return True

    def on_compare_project(self) -> None:
        """Overlay a second project on the chart, or clear the overlay again."""
        if self._compare_project is not None:
            self._compare_project = None
            self._compare_path = ""
            if hasattr(self, "lbl_compare"):
                self.lbl_compare.setVisible(False)
            self.btn_compare.setText(tr("Compare…"))
            self.chart.clear_compare()
            self.log("已取消对照工程")
            return
        start = self._last_root or os.getcwd()
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Choose a comparison project"), start,
            "review_project.json (review_project.json);;JSON (*.json)")
        if not path:
            return
        if os.path.abspath(path) == os.path.abspath(os.path.join(
                self.project.output_dir, PROJECT_FILE)):
            msg_warning(self, "Notice", "That is the project already on screen")
            return
        try:
            loaded = Project.load(path)
        except Exception as ex:      # noqa: BLE001
            msg_critical(self, "Load failed", str(ex))
            return
        analyzed = [t for t in loaded.ordered() if t.is_analyzed]
        if not analyzed:
            msg_warning(self, "Notice", "That project has no analysed dish-day yet")
            return
        self._compare_project = loaded
        self._compare_path = path
        name = self._project_label(loaded, path)
        self.btn_compare.setText(tr("Clear comparison"))
        self.lbl_compare.setVisible(True)
        self.lbl_compare.setText(tr("Reference") + f": {name} · {len(analyzed)} "
                                  + tr("dish-day(s)"))
        self.lbl_compare.setToolTip(display_path(path))
        self._update_overview()
        missing = sum(1 for t in analyzed if t.base_frame and not os.path.exists(t.base_frame))
        self.log(tr("Compare project: {name} ({n} analysed dish-day(s), {missing} base "
                    "frame(s) missing): {path}")
                 .format(name=name, n=len(analyzed), missing=missing,
                         path=display_path(path)))

    def _apply_compare(self) -> None:
        """Feed the second project into the chart, if one is open."""
        if self._compare_project is None or not hasattr(self, "chart"):
            return
        project = self._compare_project
        tasks = [t for t in project.ordered() if t.is_analyzed]
        if not tasks:
            return
        points = survival_series(tasks, None, project.initial_map(), project.phases)
        name = self._project_label(project, self._compare_path)
        if hasattr(self, "lbl_compare"):
            self.lbl_compare.setVisible(True)
            self.lbl_compare.setText(tr("Reference") + f": {name} · {len(tasks)} "
                                     + tr("dish-day(s)"))
            self.lbl_compare.setToolTip(display_path(self._compare_path))
            self.btn_compare.setText(tr("Clear comparison"))
        self.chart.set_compare(name, tasks, points,
                               {project.dish_key(t): project.initial_for(t) for t in tasks},
                               project.phases)

    def on_save_all(self) -> None:
        if not self.project.tasks:
            msg_information(self, "Notice", "No tasks yet — scan the dataset first")
            return
        tasks = self.scoped_tasks()
        if not tasks:
            msg_information(self, "Notice", "Nothing in the current analysis scope")
            return
        pending = sum(1 for t in tasks if not t.is_analyzed)
        if pending:
            ret = msg_question(
                self, "Not finished yet",
                tr(f"{pending} task(s) not classified yet;")
                + tr("only completed tasks will be exported. Continue?"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if ret != QMessageBox.StandardButton.Yes:
                return
        try:
            self.save_project(quiet=True)
            out = self.project.output_dir
            summary = export_summary_csv(self.project, os.path.join(out, SUMMARY_CSV),
                                         tasks=tasks, scope=self._scope_from_controls())
            worms = export_per_worm_csv(self.project, os.path.join(out, PER_WORM_CSV),
                                        tasks=tasks)
            dbs = self._export_databases(out, tasks)
            labels_dir = os.path.join(out, LABEL_DIR)
            cnt = export_labels(self.project, labels_dir, tasks=tasks)
            self.log(f"范围内：{len(tasks)}/{self.project.total} 个皿-天")
            self.log(f"汇总 CSV 已导出：{summary}")
            self.log(f"逐只 CSV 已导出：{worms}")
            for path in dbs:
                self.log(f"数据库已导出：{display_path(path)}")
            self.log(f"标注文件已导出：{cnt} 个 → {labels_dir}")
            self._update_overview()
            msg_information(
                self, "Saved",
                tr("Results saved to:\n")
                + f"{out}\n\n"
                + tr(f"· {SUMMARY_CSV} (per dish-day)\n")
                + tr(f"· {PER_WORM_CSV} (per animal)\n")
                + "".join(tr(f"· {os.path.basename(p)} (SQLite, ElegansMainTable schema)\n")
                          for p in dbs)
                + tr(f"· {LABEL_DIR}/ (label text files)"))
        except Exception as ex:     # noqa: BLE001
            msg_critical(self, "Export failed", str(ex))

    def _refresh_databases(self) -> None:
        """Bring the ``Elegans-<batch>.db`` files in the output folder up to date.

        An export only ever adds rows, so a dish-day that later turns out to be an empty
        shot would otherwise sit in the database with its old verdict for ever.
        """
        out = self.project.output_dir
        if not out or not os.path.isdir(out):
            return
        by_batch: Dict[str, List[TaskState]] = {}
        for task in self.project.tasks:
            by_batch.setdefault(task.bn, []).append(task)
        updated = 0
        for bn, group in sorted(by_batch.items()):
            path = os.path.join(out, db_filename(bn))
            if not os.path.exists(path):
                continue            # the operator has not exported this batch yet
            try:
                export_sqlite(self.project, path, tasks=group)
                updated += 1
            except Exception as ex:     # noqa: BLE001 - a locked file must not stop the run
                self.log(tr(f"Database update failed: {display_path(path)}: {ex}"))
        if updated:
            self.log(tr("Databases updated: {n} file(s)").format(n=updated))

    def _export_databases(self, out: str, tasks: List[TaskState]) -> List[str]:
        """One ``Elegans-<batch>.db`` per batch: a batch is what gets compared, so a
        single file mixing batches would only blur the rows."""
        by_batch: Dict[str, List[TaskState]] = {}
        for task in tasks:
            by_batch.setdefault(task.bn, []).append(task)
        written = []
        for bn, group in sorted(by_batch.items()):
            path = export_sqlite(self.project, os.path.join(out, db_filename(bn)),
                                 tasks=group)
            written.append(path)
        return written

    def on_export_csv_only(self) -> None:
        try:
            out = self.project.output_dir
            tasks = self.scoped_tasks()
            export_summary_csv(self.project, os.path.join(out, SUMMARY_CSV), tasks=tasks,
                               scope=self._scope_from_controls())
            export_per_worm_csv(self.project, os.path.join(out, PER_WORM_CSV), tasks=tasks)
            self.log("CSV 已导出")
            self._update_overview()
            self.open_folder(out)
        except Exception as ex:     # noqa: BLE001
            msg_critical(self, "Export failed", str(ex))

    def on_export_db_only(self) -> None:
        try:
            paths = self._export_databases(self.project.output_dir, self.scoped_tasks())
            for path in paths:
                self.log(f"数据库已导出：{display_path(path)}")
            target = os.path.dirname(paths[0]) if paths else self.project.output_dir
            self.open_folder(target)
        except Exception as ex:     # noqa: BLE001
            msg_critical(self, "Export failed", str(ex))

    def on_export_annotated(self) -> None:
        if not self.project.output_dir:
            return
        done = plain = unreadable = 0
        plain_keys = []
        try:
            for t in self.scoped_tasks():
                img = self.engine.render_annotated(t)
                if img is None:
                    unreadable += 1
                    continue
                sub = os.path.join(self.project.output_dir, ANNOTATED_DIR, t.bn, t.date)
                os.makedirs(sub, exist_ok=True)
                name = f"{t.pn}_{os.path.basename(t.base_frame)}"
                imwrite(os.path.join(sub, name), img)
                done += 1
                if not t.is_analyzed:
                    plain += 1
                    plain_keys.append(t.key)
            msg = tr("Annotated images exported: {done} → {path}").format(
                done=done, path=os.path.join(self.project.output_dir, ANNOTATED_DIR))
            if plain:
                msg += tr("; {n} dish-day(s) not analysed yet, exported as bare frame: {keys}").format(
                    n=plain, keys=", ".join(plain_keys))
            if unreadable:
                msg += tr("; {n} image(s) could not be read").format(n=unreadable)
            self.log(msg)
            if plain or unreadable:
                msg_information(self, "Notice", msg)
            self.open_folder(os.path.join(self.project.output_dir, ANNOTATED_DIR))
        except Exception as ex:     # noqa: BLE001
            msg_critical(self, "Export failed", str(ex))

    def on_export_yolo(self) -> None:
        if not self.project.output_dir:
            return
        try:
            stats = export_yolo_dataset(self.project,
                                        os.path.join(self.project.output_dir, YOLO_DIR),
                                        self.engine.read_color, tasks=self.scoped_tasks())
            self.log(f"YOLO dataset exported: {stats['images']} image(s), "
                     f"elegans {stats['elegans_boxes']} box(es), "
                     f"viability {stats['viability_boxes']} box(es) → {stats['directory']}")
            if not stats["images"]:
                msg_information(self, "Notice",
                                "No analysed dish-day in the current scope, so nothing was written")
            else:
                self.open_folder(stats["directory"])
        except Exception as ex:     # noqa: BLE001
            msg_critical(self, "Export failed", str(ex))

    # ================================================================ analysis scope
    def _scope_from_controls(self) -> AnalysisScope:
        if not hasattr(self, "cmb_dock_from"):
            return AnalysisScope()
        return AnalysisScope(date_from=self.cmb_dock_from.value(),
                             date_to=self.cmb_dock_to.value(),
                             dishes=list(self._scope_dishes))

    def scoped_tasks(self) -> List[TaskState]:
        """Dish-days covered by the summary table, the statistics and every export."""
        return self.project.ordered(self._scope_from_controls())

    def _refresh_scope_choices(self) -> None:
        scope = AnalysisScope.from_dict(self.project.scope)
        known = self.project.dishes()
        self._scope_dishes = [d for d in scope.dish_list() if d in known]
        combos = [(self.cmb_scope_from, scope.date_from),
                  (self.cmb_scope_to, scope.date_to)]
        if hasattr(self, "cmb_dock_from"):
            combos = [(self.cmb_dock_from, scope.date_from),
                      (self.cmb_dock_to, scope.date_to)] + combos
        for field, current in combos:
            values = list(self.project.dates())
            # a persisted bound that falls between two recorded dates must survive
            # a reload, otherwise the scope silently widens to the whole experiment
            if current and current not in values:
                values.append(current)
                values.sort()
            field.blockSignals(True)
            field.set_value(current, values)
            field.blockSignals(False)
        self._sync_dish_buttons()

    def _apply_saved_scope(self) -> None:
        """Restore the saved range and dish selection, then build the queue from it.

        Order matters: the list filters itself with whatever ``_scope_dishes`` already
        holds, so rebuilding it before the saved selection is read would show every plate
        while the dish button already reads the saved column.
        """
        self._refresh_scope_choices()
        self._rebuild_tree()

    def _sync_dish_buttons(self) -> None:
        text = describe_selection(self.project.dishes(), self._scope_dishes)
        for name in ("btn_scope_dishes", "btn_scope_dishes_dock"):
            button = getattr(self, name, None)
            if button is not None:
                button.setText(text)

    def on_pick_dishes(self) -> None:
        if not self.project.tasks:
            msg_information(self, "Notice", "Scan the dataset first — there are no dishes yet")
            return
        dialog = DishScopeDialog(self.project.dishes(), self._scope_dishes, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._scope_dishes = dialog.selected_dishes()
        self._sync_dish_buttons()
        self.on_scope_changed()

    def on_scope_changed(self) -> None:
        if not hasattr(self, "cmb_dock_from"):
            return
        scope = self._scope_from_controls()
        if scope.date_from and scope.date_to and scope.date_from > scope.date_to:
            # the range would be empty: the end follows the new start instead
            self.cmb_dock_to.set_allowed(self._scope_allowed(self.cmb_dock_to, scope.date_from))
            self._set_date_value(self.cmb_dock_to, scope.date_from)
            scope.date_to = scope.date_from
        # the summary tab mirrors the range picked in 'Dataset and output'
        for field, value in ((self.cmb_scope_from, scope.date_from),
                             (self.cmb_scope_to, scope.date_to)):
            field.set_allowed(self._scope_allowed(field, value))
            self._set_date_value(field, value)
        self.project.scope = scope.to_dict()
        # the task list is the review queue: it follows the range, otherwise a dish
        # selection would only change the summary while the list kept every plate
        self._rebuild_tree()
        if scope.dish_list() and self.project.tasks:
            # say it out loud: the list is narrowed, not broken
            self.log(f"范围内：{len(self.project.ordered(scope))}/{self.project.total} 个皿-天"
                     f"（培养皿 {'、'.join(scope.dish_list())}）")
        self._update_overview()

    def _date_fields(self) -> List[DateField]:
        """Every calendar field of the window: the three references and the two range bounds."""
        fields = list(getattr(self, "_phase_combos", {}).values())
        for name in ("cmb_dock_from", "cmb_dock_to", "cmb_scope_from", "cmb_scope_to"):
            field = getattr(self, name, None)
            if field is not None:
                fields.append(field)
        return fields

    def _scope_allowed(self, field: DateField, extra: str = "") -> List[str]:
        """The days this bound may name: every recorded day, plus ``extra`` when a bound was
        carried over from a project that no longer records that day."""
        values = list(self.project.dates())
        if extra and extra not in values:
            values.append(extra)
            values.sort()
        return values

    def _set_date_value(self, field: DateField, value: str) -> str:
        """Show ``value`` without re-emitting the change signal; returns what is now shown."""
        field.blockSignals(True)
        field.set_value(value)
        field.blockSignals(False)
        return field.value()

    def on_reset_scope(self) -> None:
        for field in (self.cmb_scope_from, self.cmb_scope_to,
                      self.cmb_dock_from, self.cmb_dock_to):
            field.blockSignals(True)
            field.clear()
            field.blockSignals(False)
        self._scope_dishes = []
        self._sync_dish_buttons()
        self.on_scope_changed()

    def _update_overview(self) -> None:
        if not hasattr(self, "table_summary"):
            return
        # a scan or a finished batch changes the dates (a longer recording, a new day) and
        # the data behind the suggested references; the three selectors are rebuilt here
        # so they never keep offering the list they were filled with at start-up
        if not self._scan_running() and self._phase_signature() != getattr(self, "_phase_sig", None):
            self._refresh_phase_choices()
        scope = self._scope_from_controls()
        # the header filters narrow the statistics and the chart the same way they narrow
        # the queue: what the operator filters is what the summary counts
        tasks = [t for t in self.project.ordered(scope) if self._passes_column_filters(t)]
        points = survival_series(tasks, scope, self.project.initial_map(), self.project.phases)
        self.table_summary.setRowCount(0)
        self.table_summary.setRowCount(len(tasks))
        header = self.table_summary.horizontalHeader()
        sort_column = header.sortIndicatorSection()
        sort_order = header.sortIndicatorOrder()
        self.table_summary.setSortingEnabled(False)
        self._updating_summary = True
        for i, t in enumerate(tasks):
            point = points.get(t.key)
            initial = self.project.initial_for(t)
            edited = bool(self.project.initial.get(self.project.dish_key(t)))
            texts = [t.bn, t.pn, t.date, str(len(t.frames)),
                     str(len(t.boxes)) if t.is_analyzed else "-",
                     str(t.alive_count) if t.is_analyzed else "-",
                     str(point.alive) if point is not None else "-",
                     str(t.dead_count) if t.is_analyzed else "-",
                     str(initial) if initial else "",
                     tr(STATUS_LABELS.get(t.status, t.status))]
            keys = [(1, t.bn), (1, t.pn), (1, t.date), (1, len(t.frames)),
                    (1, len(t.boxes)) if t.is_analyzed else (0, 0),
                    (1, t.alive_count) if t.is_analyzed else (0, 0),
                    (1, point.alive) if point is not None else (0, 0),
                    (1, t.dead_count) if t.is_analyzed else (0, 0),
                    (1, initial) if initial else (0, 0),
                    (1, texts[9])]
            for c, text in enumerate(texts):
                item = SummaryItem(text, keys[c])
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                item.setData(Qt.ItemDataRole.UserRole, t.key)
                if c == 4 and point is not None and point.delta:
                    # the correction moves the total with the live count, so a row never
                    # reads "more alive than detected"
                    item.setText(str(point.alive + point.dead))
                    item.setForeground(CORRECTION_COLOR)
                    item.setToolTip(tr("Measured {n} box(es); corrected to {total} (live {delta})")
                                    .format(n=len(t.boxes), total=point.alive + point.dead,
                                            delta=f"{point.delta:+d}"))
                elif c == 8:
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                                  | Qt.ItemFlag.ItemIsEditable)
                    item.setToolTip(
                        tr("Initial count: {value}, edited — double-click to change")
                        .format(value=initial) if edited else
                        tr("Initial count: {value}, taken from the live count of the first "
                           "day of this dish — double-click to change").format(value=initial))
                    if edited:
                        item.setForeground(CORRECTION_COLOR)
                elif c == 9:
                    item.setForeground(STATUS_COLOR.get(t.status, QColor(0, 0, 0)))
                elif c == 6 and point is not None and point.delta:
                    item.setForeground(CORRECTION_COLOR)
                    item.setText(f"{point.alive} ({point.delta:+d})")
                    item.setToolTip(" · ".join(tr(CORRECTION_REASONS[p])
                                               for p in point.reason.split("+") if p))
                self.table_summary.setItem(i, c, item)
        self._updating_summary = False
        self.table_summary.setSortingEnabled(True)
        if sort_column >= 0:
            # keep the column and direction the user picked before the refresh
            self.table_summary.sortItems(sort_column, sort_order)
        done = sum(1 for t in tasks if t.is_analyzed)
        alive = sum(p.alive for p in points.values())
        alive_raw = sum(p.alive_raw for p in points.values())
        dead = sum(p.dead for p in points.values())
        corrected = [p for p in points.values() if p.delta]
        up = sum(p.delta for p in corrected if p.delta > 0)
        down = -sum(p.delta for p in corrected if p.delta < 0)
        numerator, denominator, numerator_raw = 0.0, 0.0, 0.0
        for t in tasks:
            initial = self.project.initial_for(t)
            point = points.get(t.key)
            alive_now = point.alive if point is not None else t.alive_count
            base = float(initial) if initial else float(alive_now + t.dead_count)
            numerator += alive_now
            numerator_raw += t.alive_count
            denominator += base
        edited, dishes = self.project.initial_coverage(tasks)
        rate = 100.0 * numerator / denominator if denominator else 0.0
        rate_raw = 100.0 * numerator_raw / denominator if denominator else 0.0
        self.lbl_scope.setText(f"{len(tasks)}/{self.project.total}")
        self.lbl_scope.setToolTip(
            tr("In range: {shown}/{total} dish-days").format(
                shown=len(tasks), total=self.project.total)
            + ("" if tasks else tr(" — nothing in this range")))
        initial_note = (tr(f" · initial count: {edited}/{dishes} dish(es) edited, the rest "
                           "take the first day") if edited
                        else tr(f" · initial count taken from the first day ({dishes} dish(es))"))
        self.lbl_overview.setText(
            f"{done}/{len(tasks)} " + tr("dish-days")
            + f" · {alive} " + tr("Live") + f" / {dead} " + tr("Dead")
            + f" · {rate:.1f}%"
            + (f" (raw {rate_raw:.1f}%)" if corrected else ""))
        self.lbl_overview.setToolTip(
            tr(f"Progress {done}/{len(tasks)}")
            + (tr(" (all done — ready to export)") if tasks and done == len(tasks) else "")
            + tr(f" · live {alive} / dead {dead} · viability {rate:.1f}%")
            + (tr(f" (raw {rate_raw:.1f}%)") if corrected else "")
            + initial_note
            + tr(f" · manually re-labelled {sum(t.manual_count for t in tasks)}"))
        self.lbl_correction.setText(
            tr(f"Corrected {len(corrected)} live value(s) (+{up} / -{down})")
            if corrected else tr("No correction"))
        if hasattr(self, "chart"):
            # the option widgets are the source of truth; applying them before the data keeps
            # a saved grouping (per column) correct on the very first frame
            self._sync_chart_options(allow_refresh=False)
            # a complete map, so a dish without an edited initial count still uses
            # its own first-day live count as the rate base (not the day's value)
            self.chart.set_data(tasks, points,
                                {self.project.dish_key(t): self.project.initial_for(t)
                                 for t in tasks})
            self.chart.set_phases(self.project.phases)
            self._apply_compare()

    def _sync_chart_options(self, allow_refresh: bool = True) -> None:
        """Push metric / overlay / fit / grouping into the chart."""
        if not hasattr(self, "chart"):
            return
        self.chart.set_metric(str(self.cmb_metric.currentData() or "rate"))
        self.chart.set_show_raw(self.chk_raw.isChecked())
        self.chart.set_show_fit(self.chk_fit.isChecked())
        grouping = str(self.cmb_group.currentData() or "all")
        changed = grouping != self.chart.grouping
        self.chart.set_grouping(grouping)
        if changed and allow_refresh:
            self._update_overview()     # grouping changes which dish-days are summed

    def on_chart_option_changed(self, _value=None) -> None:
        """Metric / measured overlay / fit line / grouping: only the drawing changes."""
        self._sync_chart_options(allow_refresh=True)

    def _phase_values(self) -> Dict[str, str]:
        return {key: field.value() for key, field in self._phase_combos.items()}

    def _legal_phase_dates(self, values: Dict[str, str]) -> Dict[str, List[str]]:
        """Dates each selector may offer, given what the other two already hold.

        The three references run along the curve, so they must stay ordered:
        plateau end < Gompertz date < late plateau start. A selector therefore never
        lists a date that would contradict a neighbour, and an illegal pick cannot
        even be made from the drop-down.
        """
        dates = list(self.project.dates())
        end = values.get("robust_end", "")
        mid = values.get("middle", "")
        late = values.get("late_start", "")
        return {
            "robust_end": [d for d in dates if (not mid or d < mid) and (not late or d < late)],
            "middle": [d for d in dates if (not end or d > end) and (not late or d < late)],
            "late_start": [d for d in dates if (not mid or d > mid) and (not end or d > end)],
        }

    def _clean_phase_values(self, values: Dict[str, str],
                            keep: str = "") -> Dict[str, str]:
        """Drop dates that break the order; `keep` is the selector the operator just set."""
        cleaned = dict(values)
        for _ in range(3):        # clearing one value frees the next, so re-check each round
            legal = self._legal_phase_dates(cleaned)
            dropped = False
            for key in ("robust_end", "middle", "late_start"):
                if key == keep:
                    continue
                value = cleaned.get(key, "")
                if value and value not in legal[key]:
                    cleaned[key] = ""
                    dropped = True
                    break
            if not dropped:
                break
        return cleaned

    def _fill_phase_combos(self, values: Dict[str, str]) -> None:
        # every selector shows the whole dataset on its calendar: squeezing the choice down to
        # the dates that fit the current neighbours left 'Plateau ends' with two days to pick.
        # The order is still enforced, but by clearing the neighbours a pick contradicts.
        offered = list(self.project.dates())
        self._updating_phases = True
        try:
            for key, field in self._phase_combos.items():
                field.blockSignals(True)
                field.set_value(values.get(key, ""), offered)
                field.blockSignals(False)
        finally:
            self._updating_phases = False
        self.project.phases = dict(values)

    def _phase_signature(self) -> tuple:
        """What the three reference-date selectors depend on: the days and how much of them is analysed."""
        return (tuple(self.project.dates()),
                sum(1 for t in self.project.tasks if t.is_analyzed))

    def _refresh_phase_choices(self) -> None:
        """Fill the three reference-date selectors with the dates of the dataset."""
        if not hasattr(self, "_phase_combos"):
            return
        dates = self.project.dates()
        self._phase_sig = self._phase_signature()
        stored = {key: str(self.project.phases.get(key, "") or "") for key in self._phase_combos}
        if any(stored.values()):
            # dates already in the project are the operator's decision: opening the file (or
            # a fresh scan) must never replace them with a suggestion
            self.project.phases_auto = False
        if self.project.phases_auto and dates:
            # the suggestion follows the analysed curve, so it is recomputed each time the
            # data behind it changes instead of being frozen at the first scan
            suggested = suggest_phases(self.project.tasks, self.project.initial_map())
            if any(suggested.get(k) for k in ("robust_end", "middle", "late_start")):
                self.project.phases = dict(suggested)
        values = self._clean_phase_values(
            {key: str(self.project.phases.get(key, "") or "") for key in self._phase_combos})
        self._fill_phase_combos(values)

    def on_phase_changed(self, *_args) -> None:
        """A new reference date re-anchors the survival correction."""
        if getattr(self, "_updating_phases", False) or not hasattr(self, "_phase_combos"):
            return
        sender = self.sender()
        keep = next((k for k, c in self._phase_combos.items() if c is sender), "")
        values = self._phase_values()
        cleaned = self._clean_phase_values(values, keep=keep)
        cleared = [k for k in values if values[k] and not cleaned.get(k)]
        self._fill_phase_combos(cleaned)
        if cleared:
            labels = {"robust_end": tr("Plateau ends"), "middle": tr("Gompertz date"),
                      "late_start": tr("Late plateau starts")}
            self.log(tr("The three reference dates must stay in order "
                        "(plateau end → Gompertz date → late plateau start); cleared: ")
                     + " / ".join(labels[k] for k in cleared))
        self.project.phases_auto = False       # the operator took over the references
        if self.project.tasks:
            self._update_overview()
            self.save_project(quiet=True)

    def on_summary_item_changed(self, item: QTableWidgetItem) -> None:
        """An edited initial count applies to every date of the same dish."""
        if getattr(self, "_updating_summary", False) or item.column() != 8:
            return
        t = self.project.get(item.data(Qt.ItemDataRole.UserRole) or "")
        if t is None:
            return
        text = item.text().strip()
        try:
            value = max(0, int(text)) if text else 0
        except ValueError:
            value = self.project.initial_for(t)
        self.project.set_initial(t, value)
        self._update_overview()

    def on_summary_double_click(self, item: QTableWidgetItem) -> None:
        if item.column() == 8:      # the initial-count cell edits in place
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        if not key:
            return
        node = self._tree_item_for(key)
        if node is not None:
            self.tree.setCurrentItem(node)
        self.load_task(key)

    # ================================================================ misc
    def _refresh_task_row(self, key: str) -> None:
        item = self._tree_item_for(key)
        t = self.project.get(key)
        if item is None or t is None:
            return
        item.setText(3, tr(STATUS_LABELS.get(t.status, t.status)))
        item.setForeground(3, QBrush(STATUS_COLOR.get(t.status, QColor(0, 0, 0))))
        item.setText(4, f"{t.dead_count}/{t.alive_count}" if t.is_analyzed else "-")
        item.setData(0, TaskRowDelegate.PENDING_FLAG, not t.is_analyzed)
        keys = getattr(item, "_sort_keys", None)
        if keys is not None:
            keys[3] = ({"pending": 0, "reviewing": 1, "analyzed": 2,
                        "corrected": 3}.get(t.status, 9), t.date)
            keys[4] = (t.is_analyzed, t.dead_count, t.alive_count)
        header = self.tree.header()
        sort_col = header.sortIndicatorSection()
        if sort_col >= 0:
            self.tree.sortItems(sort_col, header.sortIndicatorOrder())
        self._update_overview()
        self._update_progress_label()

    def _update_progress_label(self) -> None:
        total = self.project.total
        done = self.project.analyzed_total
        self.lbl_progress.setText(tr(f"{done}/{total} tasks completed") if total else tr("Not scanned yet"))

    def _warn_busy(self) -> None:
        msg_information(self, "Please wait", "A background job is running; wait for it or cancel first")

    def log(self, message: str) -> None:
        if not hasattr(self, "log_view"):
            return
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {tr(message)}"
        self._log_lines.append(line)
        del self._log_lines[:-LOG_LINES_KEPT]
        self._mirror_log_line(line)
        self.log_view.setText(line)
        self.log_view.setCursorPosition(0)
        self.log_view.setToolTip(tr("Double-click the message line to read the whole run log"))
        self.log_appended.emit(line)

    def log_file_path(self) -> str:
        """Session log on disk: the in-memory tail can be trimmed, the file is not."""
        if self._log_path is None:
            base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
            folder = os.path.join(base, "NematodeCheck", "logs")
            try:
                os.makedirs(folder, exist_ok=True)
            except OSError:
                folder = self.project_root
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            self._log_path = os.path.join(folder, f"run-{stamp}.log")
        return self._log_path

    def _mirror_log_line(self, line: str) -> None:
        try:
            if self._log_fh is None:
                self._log_fh = open(self.log_file_path(), "a", encoding="utf-8", buffering=1)
            self._log_fh.write(line + "\n")
        except OSError:
            self._log_fh = None

    def eventFilter(self, obj, event):     # noqa: N802 - Qt naming convention
        """Double-clicks: the one-line ticker opens the full log, the task title toggles."""
        if (event.type() == QEvent.Type.KeyPress
                and obj in (getattr(self, "tree", None), getattr(self, "table", None))):
            # the tree would otherwise swallow A / D / X as its type-to-search prefix
            if self._hotkey(event):
                return True
        if event.type() == QEvent.Type.MouseButtonDblClick:
            if obj is getattr(self, "log_view", None):
                self.show_full_log()
                return True
            if obj is getattr(self, "_box_task", None):
                self.toggle_tasks_only()
                return True
        return super().eventFilter(obj, event)

    def show_full_log(self) -> None:
        """Double-click action: window with the whole run log, kept up to date while it runs."""
        dialog = getattr(self, "_log_dialog", None)
        if dialog is not None:
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
            return
        dialog = self.build_log_dialog()
        self._log_dialog = dialog
        dialog.finished.connect(lambda *_: setattr(self, "_log_dialog", None))
        dialog.show()

    def build_log_dialog(self) -> QDialog:
        """Everything this run wrote (last LOG_LINES_KEPT lines), scrollable and copyable."""
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("Console — full log"))
        dialog.resize(820, 420)
        lay = QVBoxLayout(dialog)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setPlainText("\n".join(self._log_lines) or tr("(empty)"))
        view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        font = view.font()
        font.setFamily("Consolas")
        font.setPointSize(9)
        view.setFont(font)
        lay.addWidget(view, 1)

        # the window stays open during a batch run, so every new line is appended live
        # instead of the view freezing at the moment it was opened
        def append(line: str) -> None:
            bar = view.verticalScrollBar()
            at_bottom = bar.value() >= bar.maximum() - 4
            view.appendPlainText(line)
            if at_bottom:
                bar.setValue(bar.maximum())

        self.log_appended.connect(append)
        dialog.finished.connect(lambda *_: self._disconnect_log_append(append))

        row = QHBoxLayout()
        btn_copy = QPushButton(tr("Copy all"))
        btn_copy.clicked.connect(
            lambda: QApplication.clipboard().setText("\n".join(self._log_lines)))
        btn_file = QPushButton(tr("Open log file"))
        btn_file.setToolTip(self.log_file_path())
        btn_file.clicked.connect(lambda: self._open_path(self.log_file_path()))
        btn_close = QPushButton(tr("Close"))
        btn_close.clicked.connect(dialog.accept)
        row.addWidget(btn_file)
        row.addStretch(1)
        row.addWidget(btn_copy)
        row.addWidget(btn_close)
        lay.addLayout(row)

        view.verticalScrollBar().setValue(view.verticalScrollBar().maximum())
        return dialog

    def _disconnect_log_append(self, slot) -> None:
        try:
            self.log_appended.disconnect(slot)
        except TypeError:
            pass     # already gone

    def _open_path(self, path: str) -> None:
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)      # noqa: S606 - user-requested reveal
            else:
                subprocess.Popen(["xdg-open", path])
        except OSError as ex:
            self.log(f"无法打开文件夹：{ex}")

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming convention
        super().resizeEvent(event)

    def _on_console_action(self, checked: bool) -> None:
        """The operator pressed F2 or the toolbar button: honour it and remember it."""
        if not self.isMinimized() and self.isVisible():
            self._dock_wanted = bool(checked)
        self._dock.setVisible(bool(checked))

    def _on_dock_visibility(self, visible: bool) -> None:
        """Keep the F2 action in step with the panel -- but not while the window is hidden.

        Minimising a window hides every child widget, so Qt reports the dock as hidden
        even though the user never closed it. Feeding that report back into the action
        unchecked it, and the action then hid the dock for real: one minimise and the
        task list was gone until the next start. A minimised window still answers
        ``isVisible() == True``, so the state flag is what has to be checked here.
        """
        if not visible and self.isMinimized():
            return
        if self.act_console.isChecked() != visible:
            self.act_console.setChecked(visible)

    def _restore_dock_if_wanted(self) -> None:
        if getattr(self, "_dock", None) is None or self.isMinimized():
            return
        if self._dock_wanted and not self._dock.isVisible():
            self.act_console.blockSignals(True)
            self.act_console.setChecked(True)
            self.act_console.blockSignals(False)
            self._dock.setVisible(True)

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt naming convention
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and not self.isMinimized():
            # restore the panel after a minimise/maximise cycle, once Qt has laid out again.
            # The timer is owned by the window: a queued singleShot can fire after the
            # window is gone and takes the process down with it.
            self._dock_timer.start(0)

    def showEvent(self, event) -> None:    # noqa: N802 - Qt naming convention
        """On the first show, set the panel widths once: left dock and right column agree."""
        super().showEvent(event)
        if not getattr(self, "_dock_width_set", False) and getattr(self, "_dock", None):
            self._dock_width_set = True
            self._width_timer.start(0)

    def _apply_initial_widths(self) -> None:
        """Left panel ends up as wide as the right-hand column, both at DOCK_WIDTH.

        The task list on the left and the verdict / statistics column on the right frame
        the image, so an equal width reads as one layout instead of two unrelated panels.
        """
        self.resizeDocks([self._dock], [DOCK_WIDTH], Qt.Orientation.Horizontal)
        self._matching_panels = True
        try:
            for split in (self._top_split, self._bottom_split):
                total = sum(split.sizes()) or split.width()
                if total <= 0:
                    continue
                left_min = split.widget(0).minimumWidth()
                width = min(DOCK_WIDTH, max(1, total - left_min))
                split.setSizes([max(1, total - width), width])
        finally:
            self._matching_panels = False

    def closeEvent(self, event) -> None:   # noqa: N802 - Qt naming convention
        self._stop_play()
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(1500)
        for entry in list(getattr(self, "_batch_workers", {}).values()):
            try:
                entry["worker"].cancel()
                entry["worker"].wait(1500)
            except (RuntimeError, AttributeError):
                pass
            engine = entry.get("engine")
            if engine is not None:
                engine.close()
        self.engine.close()
        sharp = getattr(self, "_sharp_worker", None)
        if sharp is not None:
            # its result slot is a lambda on this window: let the pass stop before the
            # widgets go away, otherwise the queued call lands on deleted C++ objects
            try:
                sharp.cancel()
                sharp.wait(2000)
            except RuntimeError:
                pass
        if self._scan_running():
            self._scan_worker.cancel()
            self._scan_worker.wait(2000)
            _keep_thread_alive(self._scan_worker)
        try:
            self.save_project(quiet=True)
        except Exception:      # noqa: BLE001
            pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
        super().closeEvent(event)


def QApplication_process(window) -> None:
    """Give the status bar one repaint while scanning (no business logic change)."""
    from PyQt6.QtWidgets import QApplication
    QApplication.processEvents()


# threads that outlived their window: the Python reference is held here so the wrapped
# C++ QThread is never destroyed underneath the code still running inside it
_LINGERING_THREADS: list = []


def _keep_thread_alive(thread) -> None:
    if thread is None:
        return
    try:
        if thread.isRunning():
            _LINGERING_THREADS.append(thread)
    except RuntimeError:
        pass

