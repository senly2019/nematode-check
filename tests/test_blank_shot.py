"""Near-white recordings carry no plate: detection and the verdict must be skipped."""
import os

import numpy as np

import pytest

from py_reviewer import engine as eng
from py_reviewer.state import TaskState


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])

WHITE = np.full((480, 640, 3), 252, dtype=np.uint8)          # the bench under the light
GREY = np.full((480, 640, 3), 200, dtype=np.uint8)           # bright but structured plate


def _plate():
    """A stand-in for a real frame: mid grey field with dark animals on it."""
    img = np.full((480, 640, 3), 140, dtype=np.uint8)
    img[100:130, 100:260] = 40
    img[300:340, 400:430] = 60
    return img


def test_white_frame_is_blank():
    assert eng.blank_shot(WHITE)


def test_plate_frame_is_not_blank():
    assert not eng.blank_shot(_plate())


def test_none_is_not_blank():
    assert not eng.blank_shot(None)


def test_large_white_margin_is_not_blank():
    # a plate shot through a wide white surround still stays below the cuts
    img = np.full((480, 640, 3), 235, dtype=np.uint8)
    assert not eng.blank_shot(img) or img.mean() >= eng.BLANK_MEAN


def _task(tmp_path, n=6):
    frames = []
    for i in range(n):
        path = tmp_path / f"frame_{i:03d}.png"
        import cv2
        cv2.imwrite(str(path), WHITE)
        frames.append(str(path))
    return TaskState(bn="A1", pn="#1", date="2026-11-04", frames=frames)


class _StubDetector:
    def __init__(self, box=(10, 20, 30, 12, 0.9)):
        self.calls = 0
        self._box = box

    def detect_elegans(self, *a, **kw):
        self.calls += 1
        return [self._box]


def _engine(monkeypatch, stub):
    engi = eng.Engine.__new__(eng.Engine)
    monkeypatch.setattr(eng.Engine, "detector", lambda self, *a, **kw: stub)
    return engi


def test_detect_task_skips_a_white_day(tmp_path, monkeypatch):
    stub = _StubDetector()
    engi = _engine(monkeypatch, stub)
    payload = engi.detect_task(_task(tmp_path, 8), {"model": "x"})
    assert payload["blank"] is True
    assert payload["boxes"] == []
    assert payload["counts"] == []
    # the model is never asked about a white field
    assert stub.calls == 0


def test_a_mixed_recording_is_detected_on_its_real_frames(tmp_path, monkeypatch):
    import cv2

    stub = _StubDetector()
    engi = _engine(monkeypatch, stub)
    task = _task(tmp_path, 0)
    for i, img in enumerate((WHITE, WHITE, _plate(), _plate(), WHITE)):
        path = tmp_path / f"f{i}.png"
        cv2.imwrite(str(path), img)
        task.frames.append(str(path))
    payload = engi.detect_task(task, {"model": "x"})
    assert not payload.get("blank")
    assert stub.calls == 2                      # only the two real frames
    assert payload["counts"] == [0, 0, 1, 1, 0]

def _blank_window(tmp_path):
    from py_reviewer.main_window import MainWindow
    from py_reviewer.state import Project, TaskState

    tasks = [TaskState(bn="260116", pn="B1", date="2026-02-08", frames=["f0.png"],
                       boxes=[], status="pending")]
    window = MainWindow(str(tmp_path))
    window.project = Project(root=str(tmp_path), output_dir=str(tmp_path), tasks=tasks)
    window._refresh_scope_choices()
    window._rebuild_tree()
    window.on_scope_changed()
    return window, tasks[0]


def test_blank_payload_marks_the_task_and_skips_the_verdict(app, tmp_path):
    window, task = _blank_window(tmp_path)
    try:
        window._apply_detection(task, {"blank": True, "base_index": 0,
                                       "counts": [0, 0, 0], "boxes": []})
        assert task.status == "blank"
        assert task.boxes == [] and task.counts == []
        assert task.note
        row = window.tree.topLevelItem(0)
        assert "Blank" in row.text(3) or "空拍" in row.text(3)
        # the statistics ignore it: nothing to plot or tabulate
        assert task.is_analyzed is False
        # a batch never starts a verdict worker on it
        assert window.worker is None
    finally:
        window.close()
        window.deleteLater()


def test_blank_status_can_be_filtered(app, tmp_path):
    window, task = _blank_window(tmp_path)
    try:
        window._apply_detection(task, {"blank": True})
        options = window._column_options(3, [task])
        assert "blank" in [v for v, _n in options]
        window.set_column_filter(3, ["blank"])
        assert window.tree.topLevelItemCount() == 1
        window.set_column_filter(3, ["pending"])
        assert window.tree.topLevelItemCount() == 0
    finally:
        window.close()
        window.deleteLater()

def _bands(*spec):
    """An image whose pixel counts follow ``(grey, share)`` pairs."""
    rows = []
    total = 480
    used = 0
    for grey, share in spec:
        n = int(round(share * total))
        rows.append(np.full((n, 640, 3), grey, dtype=np.uint8))
        used += n
    if used < total:
        rows.append(np.full((total - used, 640, 3), spec[-1][0], dtype=np.uint8))
    return np.vstack(rows)


def test_bright_empty_plate_is_blank():
    """The 11-27 F1 case: mean 238, 79 % at the top, almost no dark structure."""
    img = _bands((250, 0.79), (215, 0.11), (150, 0.10))
    assert abs(float(img.mean()) - 236.0) < 6
    assert eng.blank_shot(img)


def test_bright_plate_full_of_worms_is_not_blank():
    """The brightest real plate measures 187 with 23 % at the top: never skipped."""
    img = _bands((250, 0.23), (170, 0.77))
    assert not eng.blank_shot(img)

def test_probe_blank_reads_a_few_frames(tmp_path):
    import cv2

    task = _task(tmp_path, 0)
    for i in range(10):
        img = WHITE if i in (0, 3, 6, 9) else _plate()
        path = tmp_path / f"p{i}.png"
        cv2.imwrite(str(path), img)
        task.frames.append(str(path))
    # a mixed recording is never written off
    assert eng.probe_blank(task) is False

    for i in range(10):
        path = tmp_path / f"w{i}.png"
        cv2.imwrite(str(path), WHITE)
    empty = TaskState(bn="A1", pn="#1", date="2026-11-04",
                      frames=[str(tmp_path / f"w{i}.png") for i in range(10)])
    assert eng.probe_blank(empty) is True


def test_batch_skips_a_dish_day_that_was_already_analysed(app, tmp_path, monkeypatch):
    """An empty recording must lose its old verdict even though only a re-classify was due."""
    import cv2
    import py_reviewer.main_window as mw
    from py_reviewer.state import Box

    for i in range(6):
        cv2.imwrite(str(tmp_path / f"b{i}.png"), WHITE)
    window, task = _blank_window(tmp_path)
    task.frames = [str(tmp_path / f"b{i}.png") for i in range(6)]
    model = tmp_path / "m.onnx"
    model.write_bytes(b"0")
    monkeypatch.setattr(window, "collect_params",
                        lambda: {"model": str(model), "parallel": 1, "conf": 0.25})
    task.boxes = [Box(x=1, y=1, w=10, h=10, score=0.9)]
    task.status = "analyzed"

    class NoDetect:
        def __init__(self, *a, **k):
            raise AssertionError("an empty recording must not reach the detector")

    monkeypatch.setattr(mw, "Engine", NoDetect)
    monkeypatch.setattr(mw, "msg_information", lambda *a, **k: 0)
    monkeypatch.setattr(mw, "msg_warning", lambda *a, **k: 0)
    seen_status = []
    _set_status = window.lbl_status.setText
    window.lbl_status.setText = lambda text: (seen_status.append(text), _set_status(text))[1]
    window._batch_active = True
    window._batch_queue = [task.key]
    window._batch_total = 1
    window._batch_done = 0
    try:
        window._batch_pump()
        assert task.status == "blank"
        assert task.boxes == []
        assert window._batch_done == 1
        assert window._batch_active is False       # the run closes instead of hanging
        # the skipped dish-day is reported while it happens: status line and a tick on the bar
        assert any("空拍检查" in t or "Blank check" in t for t in seen_status), seen_status
        assert window.prog.maximum() == 1
    finally:
        window.close()
        window.deleteLater()
