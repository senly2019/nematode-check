# -*- coding: utf-8 -*-
"""Analysis engine: folder scan, single-dish detection, cropping and viability classification.

Detection and classification reuse the shared analysis package ``py_ablation``:
* ``YoloOnnxDetector``          -- supports both YOLOv5 and YOLOv8-11 export layouts
* ``activity.classify_full``    -- template matching -> three heat maps -> 2x2 quadrant difference

Three design goals shaped this front end:
1. on-demand analysis of a single dish-day instead of one long batch run, so each dish can be reviewed;
2. images are read once for detection and once more for per-box crops, so hundreds of large frames are never held in RAM;
3. every long step reports progress, can be cancelled, and never blocks the UI.
"""
from __future__ import annotations

import ctypes
import gc
import math
import os
import re
import glob
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from py_ablation.activity import classify_full, noise_threshold
from py_ablation.detector import YoloOnnxDetector
from py_ablation.vision import imread

from .state import Box, TaskState

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
SKIP_MARKERS = ("-repaired", "-temp", "saveasforpaper")

# ---- field jitter -----------------------------------------------------------
# A stage that is bumped between exposures shifts the whole field by a few pixels. Every
# animal then "moves" inside its box, so a dead worm looks alive and a live worm's motion
# is lost in the translation. The shift is measured against the reference frame with phase
# correlation, and each crop is then taken at the whole-pixel offset that lines the animal
# up with the reference crop again, so only the animal's own motion remains. Whole pixels
# only: resampling a crop (even by half a pixel) blurs one frame more than the next and eats
# the very motion the verdict is built on. A frame that is off by more than
# ``JITTER_ALIGN_LIMIT`` cannot be brought back without inventing content at the crop border;
# if such frames are a minority of the burst they are left out instead.
JITTER_ROI = 512              # phase correlation window, centred, full resolution
JITTER_ALIGN_LIMIT = 12.0     # px beyond which a frame is dropped instead of shifted
JITTER_BOX_SEARCH = 2         # per-crop alignment search radius, px
JITTER_MIN_SCORE = 0.5        # best alignment below this is ignored (no reliable lock)

# ---- whole-dish registration ------------------------------------------------
# A stage that is bumped between exposures does not translate the field rigidly: there is
# always some rotation, so a pure shift leaves a residual that grows towards the rim, and a
# per-crop search cannot tell that residual from a worm that crawls. The frame is therefore
# registered onto the reference with an Euclidean ECC fit (shift + rotation) over the whole
# image, and the boxes are then cut at fixed coordinates from the registered frame. Only the
# animal's own motion survives; the dish motion is gone for every box alike.
ECC_SCALE = 0.25              # fit on a quarter-resolution image: same answer, 20x faster
ECC_ITERS = 40
ECC_EPS = 1e-5

# ---- empty (near-white) recordings ------------------------------------------
# Some recordings never hold a plate worth reading: the stage was moved, the light was
# switched on with the camera still running, or the plate on the stage is simply empty. Such
# a frame is a bright field with no animals on it, and running the detector on it produces
# nothing at best and a spurious box at worst, so the day is skipped before the model is
# touched. Two cuts describe it: the frame is bright (a plate full of worms measures a mean
# grey of 131..187 with at most 26 % of the pixels at the top of the range, an empty bright
# plate 236..249 with 73..92 %), and it holds almost no dark structure (a real plate keeps
# 35..76 % of its pixels below 180, an empty one 4..10 %). Demanding both means a well-lit
# plate that does carry worms is never thrown away.
BLANK_MEAN = 205.0            # average grey of the frame
BLANK_SHARE = 0.50            # share of pixels at the top of the range
BLANK_DARK_CUT = 180          # a pixel this dark counts as structure (an animal, debris)
BLANK_DARK_MAX = 0.25         # share of such pixels still tolerated on an empty frame


BLANK_PROBE = 5               # frames looked at before a whole run is started on a day


def probe_blank(task, samples: int = BLANK_PROBE) -> bool:
    """Cheap emptiness test on a few frames of a dish-day, before any worker is started.

    Reading five frames costs a fraction of a detection pass and settles the question for a
    whole dish-day, including one that was already analysed before this check existed: an
    empty recording must never keep a verdict that was invented on white pixels.
    """
    frames = list(getattr(task, "frames", []) or [])
    if not frames:
        return False
    n = max(1, min(samples, len(frames)))
    step = max(1, len(frames) // n)
    seen = 0
    for path in frames[::step][:n]:
        bgr = imread(path)
        if bgr is None or not getattr(bgr, "size", 0):
            continue
        seen += 1
        if not blank_shot(bgr):
            return False
    return seen > 0


def blank_shot(bgr: Optional[np.ndarray]) -> bool:
    """True when the frame is a near-white field with nothing on it to detect."""
    if bgr is None or not getattr(bgr, "size", 0):
        return False
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
    if float(small.mean()) < BLANK_MEAN:
        return False
    if float((small >= 240).mean()) < BLANK_SHARE:
        return False
    return float((small < BLANK_DARK_CUT).mean()) <= BLANK_DARK_MAX


# ---- image sharpness --------------------------------------------------------
# One number per dish-day so a soft recording cannot quietly spoil a whole plate's verdict.
# Frames are scaled to the same longest side before the Laplacian, otherwise the value would
# only reflect the resolution of the camera; a handful of frames is enough for a recording.
SHARPNESS_SIDE = 1024         # longest side of the copy the Laplacian runs on
SHARPNESS_SAMPLES = 5         # evenly spaced frames per dish-day

# ---- trigger sensitivity ----------------------------------------------------
# One number, 0..1, and bigger means a higher trigger threshold: the accumulated heat map
# has to reach a higher cut before it counts as activity, so fewer weak movers are caught
# and fewer false alarms appear. Small values are the other way round.
SENSITIVITY_DEFAULT = 0.4     # same operating point as the old 1-10 dial at 6


def parse_sensitivity(value) -> float:
    """Threshold level 0..1 from a stored parameter, accepting the legacy 1-10 dial.

    Old project files hold an integer 1-10 (10 was the loosest cut); new ones hold a float
    in 0..1. Anything above 1 — or the bare integer ``1`` — is read as the old dial, ``1.0``
    as the new one.
    """
    legacy = isinstance(value, int) and not isinstance(value, bool) and value == 1
    try:
        level = float(value)
    except (TypeError, ValueError):
        return SENSITIVITY_DEFAULT
    if legacy or level > 1.0:
        return round(1.0 - max(1.0, min(10.0, level)) / 10.0, 2)
    return max(0.0, min(1.0, level))


def _ui_text(template: str, *args) -> str:
    """A progress line in the interface language.

    The engine itself holds no translated text; the catalogue lives in ``i18n`` and is read
    here lazily so the CLI tools can import this module without Qt.
    """
    try:
        from .i18n import tr
        template = tr(template)
    except Exception:                     # noqa: BLE001 - no Qt, keep the English source
        pass
    return template.format(*args) if args else template


def _center_roi(gray: Optional[np.ndarray], side: int = JITTER_ROI) -> Optional[np.ndarray]:
    """Centred square of the frame as float32, the window used for the shift estimate."""
    if gray is None:
        return None
    h, w = gray.shape[:2]
    s = int(min(side, h, w))
    if s < 32:
        return None
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    return gray[y0:y0 + s, x0:x0 + s].astype(np.float32)


def frame_sharpness(path: str, max_side: int = SHARPNESS_SIDE) -> Optional[float]:
    """Laplacian variance of one frame, on a fixed-size copy (higher = crisper).

    Every frame is scaled to the same longest side first, so the number compares across
    dishes and days instead of tracking the lens setting. Variance of the Laplacian is the
    standard autofocus measure: it collapses as soon as an edge stops being an edge.
    """
    gray = imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return None
    h, w = gray.shape[:2]
    if max_side and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        gray = cv2.resize(gray, (max(1, int(round(w * scale))),
                                 max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def task_sharpness(task, samples: int = SHARPNESS_SAMPLES) -> Tuple[Optional[float], int]:
    """(median sharpness, frames used) over evenly spaced frames of one dish-day.

    A dish-day is one recording, so the median of a handful of frames describes it; using
    the median rather than the mean stops a single soft frame (the first one after a move)
    from deciding the verdict.
    """
    frames = [p for p in getattr(task, "frames", []) if p]
    if not frames:
        return None, 0
    n = max(1, min(int(samples), len(frames)))
    if n == 1:
        picks = [frames[len(frames) // 2]]
    else:
        step = (len(frames) - 1) / float(n - 1)
        picks = [frames[int(round(i * step))] for i in range(n)]
    values = [v for v in (frame_sharpness(p) for p in picks) if v is not None]
    if not values:
        return None, 0
    return float(np.median(values)), len(values)


def estimate_shift(base_roi: Optional[np.ndarray],
                   gray: Optional[np.ndarray]) -> Optional[Tuple[float, float]]:
    """(dx, dy) of ``gray`` against the reference window, in pixels (content moved by +dx)."""
    roi = _center_roi(gray)
    if base_roi is None or roi is None or roi.shape != base_roi.shape:
        return None
    try:
        (dx, dy), _response = cv2.phaseCorrelate(base_roi, roi)
    except cv2.error:
        return None
    return float(dx), float(dy)


def integer_shift(shift: Optional[Tuple[float, float]]) -> Tuple[int, int]:
    """Whole-pixel (sx, sy) of a measured shift.

    Only whole pixels are used: the crop window is simply taken that much to the side, so
    the pixels reach the classifier untouched. Resampling the crop (even by a fraction of
    a pixel) blurs every frame differently and eats the very motion the verdict depends on.
    """
    if shift is None:
        return 0, 0
    return int(round(shift[0])), int(round(shift[1]))


def align_crop(template: Optional[np.ndarray], gray: Optional[np.ndarray],
               box: Tuple[float, float, float, float],
               pad_x: int, pad_y: int,
               radius: int = JITTER_BOX_SEARCH) -> Optional[np.ndarray]:
    """Crop ``box`` out of ``gray`` at the whole-pixel offset that matches ``template``.

    ``template`` is this animal's crop on the reference frame. The search window is the same
    box widened by ``radius`` pixels, so the answer is a plain whole-pixel translation; the
    crop itself is taken from the untouched frame, never resampled. A frame whose best match
    is too weak (``JITTER_MIN_SCORE``) is returned unshifted rather than mis-aligned.
    """
    if gray is None:
        return None
    bx, by, bw, bh = box
    x0 = max(0, int(bx) - pad_x)
    y0 = max(0, int(by) - pad_y)
    x1 = min(gray.shape[1], int(bx + bw) + pad_x)
    y1 = min(gray.shape[0], int(by + bh) + pad_y)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    if template is None or radius <= 0:
        return crop

    sx0 = max(0, x0 - radius)
    sy0 = max(0, y0 - radius)
    sx1 = min(gray.shape[1], x1 + radius)
    sy1 = min(gray.shape[0], y1 + radius)
    window = gray[sy0:sy1, sx0:sx1]
    if (window.shape[0] < template.shape[0] or window.shape[1] < template.shape[1]):
        return crop
    try:
        res = cv2.matchTemplate(window.astype(np.float32), template.astype(np.float32),
                                cv2.TM_CCOEFF_NORMED)
    except cv2.error:
        return crop
    if res.size == 0 or not np.isfinite(res).any():
        return crop
    py, px = np.unravel_index(int(np.nanargmax(res)), res.shape)
    if float(res[py, px]) < JITTER_MIN_SCORE:
        return crop
    dx = int(px) + sx0 - x0
    dy = int(py) + sy0 - y0
    if dx == 0 and dy == 0:
        return crop
    ax0 = max(0, x0 + dx)
    ay0 = max(0, y0 + dy)
    ax1 = min(gray.shape[1], x1 + dx)
    ay1 = min(gray.shape[0], y1 + dy)
    out = gray[ay0:ay1, ax0:ax1]
    return out if out.shape == crop.shape else crop


def registration_matrix(base: Optional[np.ndarray],
                        gray: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Shift+rotation that brings ``gray`` onto ``base`` at full resolution; None when unchanged."""
    if base is None or gray is None or base.shape != gray.shape:
        return None
    small_b = cv2.resize(base, None, fx=ECC_SCALE, fy=ECC_SCALE, interpolation=cv2.INTER_AREA)
    small_g = cv2.resize(gray, None, fx=ECC_SCALE, fy=ECC_SCALE, interpolation=cv2.INTER_AREA)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, ECC_ITERS, ECC_EPS)
    try:
        _cc, warp = cv2.findTransformECC(small_b, small_g, warp, cv2.MOTION_EUCLIDEAN,
                                         criteria, None, 5)
    except cv2.error:
        return None
    if not np.isfinite(warp).all():
        return None
    scale = np.array([[ECC_SCALE, 0.0, 0.0], [0.0, ECC_SCALE, 0.0], [0.0, 0.0, 1.0]])
    full = (np.linalg.inv(scale) @ np.vstack([warp, [0.0, 0.0, 1.0]]) @ scale)[:2]
    if float(np.abs(full - np.array([[1, 0, 0], [0, 1, 0]])).max()) < 1e-3:
        return None          # already registered to within a thousandth of a pixel
    return full.astype(np.float32)


def register_frame(base: Optional[np.ndarray],
                   gray: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Warp ``gray`` onto ``base`` (shift + rotation), so the dish motion disappears.

    An Euclidean ECC fit is run on a quarter-resolution copy and scaled back up; the frame
    is then resampled once, at full resolution. Resampling here is what makes the whole
    thing work -- it is applied to the *frame* (up to two dozen pixels wide), not to the
    animal's 40-pixel crop, and it removes one common motion for every box instead of a
    different one per box. A fit that does not converge leaves the frame untouched, so a
    blank or half-corrupted frame can never be dragged around.
    """
    full = registration_matrix(base, gray)
    if full is None:
        return gray
    return cv2.warpAffine(gray, full, (base.shape[1], base.shape[0]),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def register_image(base: Optional[np.ndarray], gray: Optional[np.ndarray],
                   image: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Apply the frame's registration to a colour image, so playback matches the judgement."""
    if image is None:
        return None
    full = registration_matrix(base, gray)
    if full is None:
        return image
    h, w = image.shape[:2]
    return cv2.warpAffine(image, full, (w, h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def plan_jitter(shifts: List[Optional[Tuple[float, float]]],
                limit: float = JITTER_ALIGN_LIMIT,
                min_keep: int = 2) -> Dict[str, object]:
    """Decide per frame: align it, or drop it when it is a minority that jumped too far.

    Frames further than ``limit`` are only dropped when they are a minority and enough
    frames remain; otherwise the whole sequence is treated as a genuine repositioning and
    every frame is kept unchanged, so a run can never be emptied by the filter.
    """
    n = len(shifts)
    far = [i for i, s in enumerate(shifts)
           if s is not None and math.hypot(s[0], s[1]) > limit]
    if far and len(far) < (n / 2.0) and (n - len(far)) >= max(2, min_keep):
        return {"align": [i for i in range(n) if i not in far], "dropped": far,
                "shifts": shifts}
    return {"align": list(range(n)), "dropped": [], "shifts": shifts}


def _rss_bytes() -> int:
    """Resident set of this process, or 0 when the platform does not expose it."""
    if os.name != "nt":
        try:
            with open("/proc/self/statm", encoding="utf-8") as fh:
                pages = int(fh.read().split()[1])
            return pages * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, AttributeError):
            return 0

    class _Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]

    try:
        counters = _Counters()
        counters.cb = ctypes.sizeof(counters)
        if ctypes.WinDLL("psapi").GetProcessMemoryInfo(
                ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
    except (OSError, AttributeError):
        pass
    return 0


def release_memory() -> int:
    """Collect garbage, drop the session cache and hand the freed pages back to the OS.

    ONNX Runtime keeps its per-session arenas mapped until the session object goes away;
    Python then holds the pages in the working set even though nothing uses them. Emitting
    an explicit ``gc.collect()`` plus ``EmptyWorkingSet`` returns them, so a finished batch
    does not sit on tens of gigabytes while the window is idle. Returns the RSS drop in MB.
    """
    before = _rss_bytes()
    gc.collect()
    if os.name == "nt":
        try:
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.SetProcessWorkingSetSize(
                ctypes.c_void_p(-1), ctypes.c_size_t(-1), ctypes.c_size_t(-1))
            ctypes.WinDLL("psapi").EmptyWorkingSet(ctypes.c_void_p(-1))
        except (OSError, AttributeError):
            pass
    after = _rss_bytes()
    return max(0, int((before - after) // (1024 * 1024)))
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
UNDATED_DIR = "undated"        # pooled recordings whose files carry no date
TRAINING_DIR = "training"      # older name, still accepted when scanning
SKIP_DIR_NAMES = ("ReviewOutput", "labels", "annotated", "predicted", "results", ".git")

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]


# ----------------------------------------------------------------------- scan
def _list_images(folder: str) -> List[str]:
    out = []
    try:
        for name in os.listdir(folder):
            lower = name.lower()
            if not lower.endswith(IMAGE_EXTS):
                continue
            if any(m in lower for m in SKIP_MARKERS):
                continue
            out.append(os.path.join(folder, name))
    except OSError:
        return []
    return out


def _safe_listdir(folder: str) -> List[str]:
    """os.listdir that treats an unreadable folder as empty.

    A dataset folder picked by mistake (Documents, a network share, a folder the user
    cannot read) must never abort a scan: one protected sub-folder is skipped, the rest
    still scans.
    """
    try:
        return os.listdir(folder)
    except OSError:
        return []


def _parse_frame_name(path: str) -> Optional[Tuple[str, str, int, str, str]]:
    """``BN_PN_idx_YYYYMMDD_HHMMSS`` -> (bn, pn, idx, date, time)。"""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    if len(parts) >= 5 and len(parts[3]) == 8 and parts[3].isdigit() and parts[2].isdigit():
        return parts[0], parts[1], int(parts[2]), parts[3], parts[4]
    if len(parts) >= 2:
        # fallback for non-conforming names: second token is the dish ID, rest sorted lexicographically
        return parts[0], parts[1], 0, "", stem
    return None


def _subsample(paths: List[str], max_frames: int) -> List[str]:
    """Uniform sampling; the first and last frames are always kept."""
    if max_frames <= 0 or len(paths) <= max_frames:
        return paths
    positions = np.linspace(0, len(paths) - 1, num=max_frames)
    keep = sorted({int(round(p)) for p in positions})
    return [paths[i] for i in keep]


def _is_day_folder(name: str) -> bool:
    """A date folder, or the ``undated`` folder that pools undated recordings."""
    return bool(DATE_RE.match(name)) or name.lower() in (UNDATED_DIR, TRAINING_DIR)


def looks_like_dataset(root: str, depth: int = 2) -> bool:
    """Cheap check: does *root* hold a date-named folder within *depth* levels?

    Used to decide whether a remembered folder is worth scanning at start-up, so the
    tool does not walk a whole Documents folder on every launch.
    """
    if not root or not os.path.isdir(root):
        return False
    stack = [(os.path.abspath(root), 0)]
    while stack:
        folder, level = stack.pop()
        for name in _safe_listdir(folder):
            full = os.path.join(folder, name)
            if not os.path.isdir(full):
                continue
            if _is_day_folder(name):
                return True
            if level + 1 < depth and name not in SKIP_DIR_NAMES:
                stack.append((full, level + 1))
    return False


def scan_folder(root: str, max_frames: int = 50, min_frames: int = 2,
                progress: Optional[Callable[[int, int, str], None]] = None) -> List[TaskState]:
    """Scan the dataset folder and return the (dish x date) task list.

    Two folder layouts are supported:
    * ``root`` holds date folders directly -- ``root`` itself is one dish batch (BN);
    * ``root`` holds batch folders, each batch holding date folders.

    ``progress(done, total, detail)`` is called once per date folder, so a background
    scan can report how far it got without blocking the window.
    """
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        return []

    children = [os.path.join(root, d) for d in sorted(_safe_listdir(root))]
    date_children = [p for p in children if os.path.isdir(p)
                     and _is_day_folder(os.path.basename(p))]
    # sub-folders that are not days are batch folders; both layouts may coexist, which
    # happens when undated recordings add an "undated" folder beside a dated one
    batch_dirs = [p for p in children if os.path.isdir(p) and p not in date_children]

    # the structure is discovered first, so the caller can show a total up front
    plan: List[Tuple[str, str, str]] = []      # (bn, date, folder)
    root_bn = os.path.basename(root.rstrip("\\/")) or "BN"
    for folder in date_children:               # days that sit directly in the root
        plan.append((root_bn, os.path.basename(folder), folder))
    for bn_dir in batch_dirs:                  # days inside a batch folder
        bn = os.path.basename(bn_dir.rstrip("\\/")) or "BN"
        # real days first, the pooled undated plate last
        dates = sorted((d for d in _safe_listdir(bn_dir)
                        if os.path.isdir(os.path.join(bn_dir, d)) and _is_day_folder(d)),
                       key=lambda d: (d.lower() in (UNDATED_DIR, TRAINING_DIR), d))
        for date in dates:
            plan.append((bn, date, os.path.join(bn_dir, date)))

    tasks: List[TaskState] = []
    for done, (bn, date, folder) in enumerate(plan, start=1):
        if progress is not None:
            progress(done, len(plan), f"{bn} {date}")
        grouped: Dict[str, List[Tuple[Tuple[str, int, str], str]]] = {}
        for path in _list_images(folder):
            parsed = _parse_frame_name(path)
            if parsed is None:
                continue
            _bn, pn, idx, _date, tm = parsed
            grouped.setdefault(pn, []).append(((tm, idx, path), path))
        for pn, items in sorted(grouped.items()):
            items.sort(key=lambda it: it[0])
            frames = _subsample([p for _, p in items], max_frames)
            if len(frames) < max(1, min_frames):
                continue
            tasks.append(TaskState(bn=bn, pn=pn, date=date, frames=frames))
    return tasks


# --------------------------------------------------------------------- engine
def limit_opencv_threads(per_worker: int = 0) -> int:
    """Cap OpenCV\'s internal parallelism for batch runs.

    ``cv2.matchTemplate`` and ``cv2.absdiff`` fan out over every core by default. When
    several workers each do that, the batch spends its time fighting for cores instead
    of using them: capping each worker keeps the sum roughly at the core count. Pass 0
    to hand the decision back to OpenCV (single-dish work and the GUI).
    """
    value = max(1, int(per_worker)) if per_worker else (os.cpu_count() or 4)
    cv2.setNumThreads(value)
    return value


class Engine:
    """Owns the single in-process ONNX session (rebuilt only when model or thresholds change)."""

    def __init__(self, project_root: str):
        self.project_root = project_root
        self._detector: Optional[YoloOnnxDetector] = None
        self._det_key: Optional[tuple] = None
        # report of the last classify_task run: which frames were dropped as jitter
        self.last_jitter: Dict[str, object] = {}

    # --------------------------------------------------------------- models
    def default_model(self) -> str:
        folder = os.path.join(self.project_root, "Assets", "Weights")
        for name in ("best.onnx", "best11.onnx"):
            path = os.path.join(folder, name)
            if os.path.exists(path):
                return path
        return ""

    def list_models(self) -> List[str]:
        folder = os.path.join(self.project_root, "Assets", "Weights")
        models = sorted(glob.glob(os.path.join(folder, "*.onnx")))
        # best.onnx is the shipped default and comes first; best11.onnx stays available for
        # older projects; any other weights come last
        models.sort(key=lambda p: (
            0 if os.path.basename(p) == "best.onnx" else
            1 if os.path.basename(p) == "best11.onnx" else 2,
            os.path.getsize(p)))
        return models

    def detector(self, model: str, conf: float, iou: float) -> YoloOnnxDetector:
        key = (os.path.abspath(model), round(float(conf), 4), round(float(iou), 4))
        if self._detector is None or key != self._det_key:
            self._detector = YoloOnnxDetector(
                model, conf=float(conf), iou=float(iou), intra_threads=2)
            self._det_key = key
        return self._detector

    def close(self) -> None:
        """Drop the ONNX session; one batch worker owns one session, so this is its end."""
        self._detector = None
        self._det_key = None

    # ----------------------------------------------------------- detection
    def detect_task(self, task: TaskState, params: Dict[str, object],
                    progress: Optional[ProgressFn] = None,
                    should_stop: Optional[CancelFn] = None) -> Dict[str, object]:
        """Detect on all sampled frames of the day; the frame with the most detections becomes the reference frame."""
        det = self.detector(str(params.get("model") or self.default_model()),
                            float(params.get("conf", 0.5)),
                            float(params.get("iou", 0.20)))
        # the bubble and oversized-box rejections are always on: they are properties of
        # the detector, not operator choices, so they are fixed here instead of exposed
        counts: List[int] = []
        boxes_by_frame: List[List[Tuple[float, float, float, float, float]]] = []
        # snapshot: the window may re-scan this dish-day while the worker is reading it
        frames = list(task.frames)
        total = len(frames)
        blanks = 0
        for i, path in enumerate(frames, 1):
            if should_stop and should_stop():
                raise RuntimeError("Cancelled by user")
            bgr = imread(path)
            if bgr is None:
                counts.append(0)
                boxes_by_frame.append([])
            elif blank_shot(bgr):
                # a white field: nothing to detect on it, so the frame contributes no count.
                # Mixing white and real frames is common (the light comes on mid-recording),
                # so a single white frame never condemns the day: only a recording with no
                # usable frame left is skipped as a whole.
                blanks += 1
                counts.append(0)
                boxes_by_frame.append([])
            else:
                dets = det.detect_elegans(bgr, bubble_filter=True,
                                          size_filter=True,
                                          expand=float(params.get("expand", 0) or 0) / 100.0)
                counts.append(int(len(dets)))
                boxes_by_frame.append([
                    (float(d[0]), float(d[1]), float(d[2]), float(d[3]), float(d[4]))
                    for d in dets])
            if progress:
                progress(i, total, _ui_text("Detecting frame {}/{}", i, total))

        if not counts:
            raise RuntimeError("No usable images for this task")
        if blanks == len(counts):
            if progress:
                progress(total, total, _ui_text("Empty recording — skipped"))
            return {"blank": True, "base_index": 0, "counts": [], "boxes": []}
        base_index = int(np.argmax(counts))     # ties are resolved by taking the earliest frame
        out = {"base_index": base_index, "counts": counts,
               "boxes": boxes_by_frame[base_index]}
        return out

    # ---------------------------------------------------------- classification
    def classify_task(self, task: TaskState, params: Dict[str, object],
                      progress: Optional[ProgressFn] = None,
                      should_stop: Optional[CancelFn] = None,
                      ) -> List[Dict[str, object]]:
        """Classify the viability of every box in the final list.

        All grayscale frames are read sequentially and every animal is cropped in memory;
        each frame is decoded once and the crops total only a few hundred KB to a few MB.
        """
        pad_w = int(params.get("pad", 4))
        pad_h = int(params.get("pad", 4))
        # a soft dish-day gets a lower grey cut: its motion is a few levels weaker, and a
        # fixed T = 12 would read a real crawl as a still animal. An explicit parameter
        # still wins, so a caller can pin the threshold.
        heat_t = params.get("heat_threshold")
        # 0 / None means "follow the sharpness of this dish-day": a soft recording hides
        # the same 4 px move in half the grey levels, so the noise floor comes from the
        # measured sharpness instead of one fixed number
        heat_t = int(noise_threshold(getattr(task, "sharpness", None))) \
            if not heat_t else int(heat_t)
        sens_level = parse_sensitivity(params.get("sensitivity"))
        sensitivity = 1.0 - sens_level
        self.last_jitter = {}
        if not task.boxes:
            return []

        # Both lists are snapshotted: the window can re-scan the very dish-day that one
        # worker is classifying (another task selected, a folder refreshed), which replaces
        # task.frames/task.boxes under the running thread. Reading the live lists made a
        # longer frame list walk past the end of the crop table (IndexError) and made the
        # box indices drift between the crop table and the final result list.
        frames = list(task.frames)
        boxes = list(task.boxes)
        # crops[k][frame_index] -> ndarray or None (placeholder when a frame cannot be read)
        crops: List[List[Optional[np.ndarray]]] = [[None] * len(frames) for _ in boxes]
        base_index = max(0, min(task.base_index, len(frames) - 1)) if frames else 0
        # one extra decode gives the reference frame twice over: the window used to measure
        # the field shift, and the per-animal crops every later frame is aligned against
        base_gray = imread(frames[base_index], cv2.IMREAD_GRAYSCALE) if frames else None
        base_roi = _center_roi(base_gray)
        # every frame is registered onto the base frame first (shift + rotation of the whole
        # dish), then cut at the box coordinates the detector produced on that base frame --
        # no per-animal recentring, exactly as the reference implementation does: a search
        # around the box would absorb the animal's own slow crawl and turn a visibly moving
        # worm into a static crop
        def crop(b: object, gray: Optional[np.ndarray]) -> Optional[np.ndarray]:
            return align_crop(None, gray, (b.x, b.y, b.w, b.h), pad_w, pad_h, radius=0) \
                if gray is not None else None

        shifts: List[Optional[Tuple[float, float]]] = []
        total = len(frames)
        for i, path in enumerate(frames):
            if should_stop and should_stop():
                raise RuntimeError("Cancelled by user")
            if i == base_index:
                gray = base_gray
            else:
                raw = imread(path, cv2.IMREAD_GRAYSCALE)
                shifts.append(estimate_shift(base_roi, raw))
                gray = register_frame(base_gray, raw)
            if i == base_index:
                shifts.append((0.0, 0.0))
            for k, b in enumerate(boxes):
                crops[k][i] = crop(b, gray)
            if progress:
                progress(i + 1, total,
                             _ui_text("Registering and cropping frame {}/{}", i + 1, total))

        # a frame that jumped too far to be brought back without inventing content is left
        # out, as long as it stays a minority; then only the animals' own motion remains
        plan = plan_jitter(shifts, min_keep=max(2, int(params.get("min_frames", 2) or 2)))
        self.last_jitter = plan
        for i in plan.get("dropped") or []:
            for k in range(len(boxes)):
                crops[k][i] = None

        results: List[Dict[str, object]] = []
        for k in range(len(boxes)):
            valid = [(i, c) for i, c in enumerate(crops[k])
                     if c is not None and getattr(c, "size", 0) > 0]
            if len(valid) < 2:
                results.append({"alive": None, "stage": "insufficient_frames",
                                "min_score": None})
                continue
            frames = [c for _, c in valid]
            base_pos = next((pos for pos, (i, _) in enumerate(valid)
                             if i == base_index), 0)
            res = classify_full(frames, base_pos, heat_threshold=heat_t,
                                sensitivity=sensitivity)
            alive = res.get("alive")
            results.append({
                "alive": None if alive is None else bool(alive),
                "stage": res.get("stage", ""),
                "min_score": res.get("min_score"),
                "heat_area": res.get("heat_area"),
                "active_frame_ratio": res.get("active_frame_ratio"),
            })
            if progress:
                progress(k + 1, len(boxes), f"Classifying animal {k + 1}/{len(boxes)}")
        return results

    # --------------------------------------------------------- render / export
    @staticmethod
    def read_color(path: str) -> Optional[np.ndarray]:
        return imread(path, cv2.IMREAD_COLOR)

    @staticmethod
    def render_annotated(task: TaskState) -> Optional[np.ndarray]:
        """Reference frame with green (live) / red (dead) / grey (unresolved) boxes for exported check images."""
        img = imread(task.base_frame, cv2.IMREAD_COLOR)
        if img is None:
            return None
        for i, b in enumerate(task.boxes, 1):
            if b.alive is True:
                color = (60, 180, 60)
            elif b.alive is False:
                color = (50, 50, 220)
            else:
                color = (200, 200, 200)
            p1 = (int(round(b.x)), int(round(b.y)))
            p2 = (int(round(b.x + b.w)), int(round(b.y + b.h)))
            cv2.rectangle(img, p1, p2, color, 2)
            cv2.putText(img, str(i), (p1[0], max(12, p1[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        return img
