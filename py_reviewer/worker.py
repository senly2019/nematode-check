# -*- coding: utf-8 -*-
"""Background analysis thread: detection / viability classification.

All ONNX inference and image decoding run inside the thread; the UI only shows progress and results,
so long jobs never freeze the window and event processing stays responsive.
"""
from __future__ import annotations

from PyQt6.QtCore import QThread, pyqtSignal

from .engine import SHARPNESS_SAMPLES, Engine
from .state import TaskState


class AnalysisWorker(QThread):
    """kind is either "detect" or "classify"."""

    progress = pyqtSignal(int, int, str)
    detected = pyqtSignal(str, object)      # task key, {base_index, counts, boxes}
    classified = pyqtSignal(str, object)    # task key, [ {alive, stage, ...} ]
    sharpness = pyqtSignal(str, object)     # task key, (value, frames used)
    cancelled = pyqtSignal(str)             # task key
    failed = pyqtSignal(str, str)

    def __init__(self, engine: Engine, task: TaskState, params: dict,
                 kind: str, parent=None):
        super().__init__(parent)
        self._engine = engine
        self._task = task
        self._params = dict(params)
        self._kind = kind
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _should_stop(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        key = self._task.key
        try:
            # sharpness comes first: it describes the recording this verdict will be based
            # on, so a soft dish-day is flagged in the task list before its counts are trusted
            if self._task.sharpness is None:
                from .engine import task_sharpness
                value, used = task_sharpness(self._task)
                if value is not None:
                    self._task.sharpness = value
                    self._task.sharpness_frames = used
                    self.sharpness.emit(key, (value, used))
            if self._kind == "detect":
                payload = self._engine.detect_task(
                    self._task, self._params, self.progress.emit, self._should_stop)
                if self._cancelled:
                    self.cancelled.emit(key)
                    return
                self.detected.emit(key, payload)
            else:
                results = self._engine.classify_task(
                    self._task, self._params, self.progress.emit, self._should_stop)
                if self._cancelled:
                    self.cancelled.emit(key)
                    return
                self.classified.emit(key, results)
        except RuntimeError as ex:           # user cancelled
            if str(ex) == "Cancelled by user":
                self.cancelled.emit(key)
            else:
                self.failed.emit(key, str(ex))
        except Exception as ex:              # noqa: BLE001 - every exception must reach the UI
            import traceback
            self.failed.emit(key, f"{ex}\n{traceback.format_exc(limit=3)}")


class SharpnessWorker(QThread):
    """Measure how crisp each dish-day's frames are, in the background.

    One number per dish-day (median Laplacian variance over a few evenly spaced frames):
    a soft recording is a plate-wide problem, so it belongs on the task list rather than in
    each animal's verdict. Frames are only decoded, no model runs, so this is cheap.
    """

    progress = pyqtSignal(int, int, str)    # done, total, detail
    finished_all = pyqtSignal(int)          # number of dish-days measured
    failed = pyqtSignal(str)

    def __init__(self, tasks, samples: int = SHARPNESS_SAMPLES,
                 skip_measured: bool = True, parent=None):
        super().__init__(parent)
        self._tasks = list(tasks)
        self._samples = int(samples)
        self._skip = bool(skip_measured)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        from .engine import task_sharpness

        done = 0
        total = len(self._tasks)
        try:
            for i, task in enumerate(self._tasks, 1):
                if self._cancelled:
                    break
                if not (self._skip and task.sharpness is not None):
                    value, used = task_sharpness(task, self._samples)
                    if value is not None:
                        task.sharpness = value
                        task.sharpness_frames = used
                        done += 1
                self.progress.emit(i, total, f"{task.pn} {task.date}")
            self.finished_all.emit(done)
        except Exception as ex:              # noqa: BLE001 - a measurement must report, never crash
            import traceback
            self.failed.emit(f"{ex}\n{traceback.format_exc(limit=3)}")


class ScanWorker(QThread):
    """Scan a dataset in the background: video frames first, then the dish-day tasks.

    The window stays interactive while this runs — nothing is executed on the GUI
    thread, and every step reports progress, so the scan never takes the window over.
    """

    progress = pyqtSignal(int, int, str)    # done, total, detail
    stage = pyqtSignal(str)                 # "videos" / "scan"
    finished_scan = pyqtSignal(object, int, list)   # tasks, frames written, folders touched
    failed = pyqtSignal(str)

    def __init__(self, root: str, max_frames: int, min_frames: int,
                 fps: float = 2.0, extract: bool = True, workers: int = 2, parent=None):
        super().__init__(parent)
        self._root = root
        self._max_frames = int(max_frames)
        self._min_frames = int(min_frames)
        self._fps = float(fps)
        self._extract = extract
        self._workers = max(1, min(8, int(workers or 1)))
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        written, touched = 0, []
        try:
            if self._extract:
                from py_ablation.ingest import ingest_videos

                self.stage.emit("videos")

                def _video(done: int, total: int, detail: str) -> None:
                    self.progress.emit(done, total, detail)

                written, touched = ingest_videos(self._root, fps=self._fps,
                                                 progress=_video,
                                                 cancel=lambda: self._cancelled,
                                                 workers=self._workers)
            if self._cancelled:
                return
            from .engine import scan_folder

            self.stage.emit("scan")
            tasks = scan_folder(self._root, max_frames=self._max_frames,
                                min_frames=self._min_frames,
                                progress=lambda d, t, s: self.progress.emit(d, t, s))
            if self._cancelled:
                return
            self.finished_scan.emit(tasks, written, list(touched))
        except Exception as ex:              # noqa: BLE001 - a scan must report, never crash
            import traceback
            self.failed.emit(f"{ex}\n{traceback.format_exc(limit=3)}")
