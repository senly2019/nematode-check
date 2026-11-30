# -*- coding: utf-8 -*-
"""静态图 → AVI：把 ``BN_PN_index_YYYYMMDD_HHMMSS.jpg`` 之类的一批照片，按“日期 + 培养皿”
合成每个皿-天一个 AVI，文件名保持 ``BN_PN_0000_YYYYMMDD_HHMMSS.avi``。

合成的 AVI 可以直接被 NematodeCheck 的“数据目录扫描”当作录像再拆帧，所以客户电脑上只有
静态图的实验，也能打包成录像拷到别处做测试。

命令行::

    python tools/images_to_avi.py --root <静态图目录> --out <AVI 输出目录> [--fps 2]
                                 [--codec MJPG] [--zip] [--dry-run]

图形界面::

    python tools/images_to_avi.py --gui
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import zipfile
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
# BN_PN_index_YYYYMMDD_HHMMSS  (客户机上的相机帧)
NAME_RE = re.compile(r"^(?P<bn>[^_]+)_(?P<pn>[^_]+)_(?P<idx>\d+)_(?P<date>\d{8})_(?P<time>\d{6})")
# 只有日期与序号、皿名藏在文件夹名里的情况
LOOSE_RE = re.compile(r"^(?P<prefix>.*?)_?(?P<idx>\d+)_(?P<date>\d{8})_(?P<time>\d{6})")


def _is_image(name: str) -> bool:
    low = name.lower()
    if low.endswith(IMAGE_EXTS) is False:
        return False
    # camera repair copies sit next to the originals and hold the same frame
    return "-repaired" not in low and "_repaired" not in low


def parse_frame_name(path: str, root: str) -> Optional[Dict[str, str]]:
    """``path`` → {bn, pn, date, time, idx}; None when the name carries no frame numbering."""
    stem = os.path.splitext(os.path.basename(path))[0]
    hit = NAME_RE.match(stem)
    if hit:
        d = {k: hit.group(k) for k in ("bn", "pn", "idx", "date", "time")}
        return d
    hit = LOOSE_RE.match(stem)
    if not hit:
        return None
    # bend the folder name into the dish name: "<BN>/2026-01-16/Dish3_0007_..." -> Dish3
    folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
    tokens = [t for t in re.split(r"[_\- ]+", hit.group("prefix")) if t]
    bn = tokens[0] if tokens else (os.path.basename(os.path.abspath(root)) or "BN")
    pn = "_".join(tokens[1:]) if len(tokens) > 1 else folder or "P1"
    return {"bn": bn, "pn": pn, "idx": hit.group("idx"),
            "date": hit.group("date"), "time": hit.group("time")}


def collect(root: str, recursive: bool = True) -> Tuple[Dict[Tuple[str, str, str], List[Tuple[int, str, str]]],
                                                        List[str]]:
    """Group the images of ``root`` into dish-days, sorted by frame index.

    Returns ({ (bn, pn, date): [(index, time, path), ...] }, [skipped names]).
    """
    groups: Dict[Tuple[str, str, str], List[Tuple[int, str, str]]] = defaultdict(list)
    skipped: List[str] = []
    walker = os.walk(root) if recursive else [(root, [], os.listdir(root))]
    for folder, _dirs, files in walker:
        for name in files:
            if not _is_image(name):
                continue
            path = os.path.join(folder, name)
            meta = parse_frame_name(path, root)
            if meta is None:
                skipped.append(name)
                continue
            key = (meta["bn"], meta["pn"], f"{meta['date'][:4]}-{meta['date'][4:6]}-{meta['date'][6:]}")
            groups[key].append((int(meta["idx"]), meta["time"], path))
    for items in groups.values():
        items.sort(key=lambda t: (t[0], t[1]))
    return groups, skipped


def _read_color(path: str):
    """cv2.imread that also works for a Chinese / non-ASCII path on Windows."""
    import cv2
    import numpy as np

    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        pass
    return cv2.imread(path, cv2.IMREAD_COLOR)


def write_avi(items: List[Tuple[int, str, str]], out_path: str, fps: float,
              codec: str = "MJPG", size: Optional[Tuple[int, int]] = None) -> Tuple[int, int]:
    """Write one AVI; frames are resized to the first frame when a stray size shows up.

    Returns (frames written, bytes written); (0, 0) when nothing readable was found.
    """
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = None
    written = 0
    for _idx, _time, path in items:
        frame = _read_color(path)
        if frame is None:
            continue
        if size is None:
            size = (frame.shape[1], frame.shape[0])
            writer = cv2.VideoWriter(out_path, fourcc, float(fps), size)
            if not writer.isOpened():
                raise RuntimeError(f"cannot open {out_path} (codec {codec})")
        if (frame.shape[1], frame.shape[0]) != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        writer.write(frame)
        written += 1
    if writer is not None:
        writer.release()
    if not written:
        return 0, 0
    return written, os.path.getsize(out_path)


def convert(root: str, out_dir: str, fps: float = 2.0, codec: str = "MJPG",
            recursive: bool = True, overwrite: bool = False, zip_it: bool = False,
            dry_run: bool = False, log=print) -> Dict[str, object]:
    """Build one AVI per dish-day; returns a summary dictionary."""
    groups, skipped = collect(root, recursive=recursive)
    if not groups:
        raise SystemExit(f"no numbered frames under {root}")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    total_frames = total_bytes = 0
    for key in sorted(groups):
        bn, pn, date = key
        items = groups[key]
        first_idx, first_time = items[0][0], items[0][1]
        stem = f"{bn}_{pn}_{first_idx:04d}_{date.replace('-', '')}_{first_time}"
        target = os.path.join(out_dir, stem + ".avi")
        if os.path.exists(target) and not overwrite:
            log(f"skip (exists): {stem}.avi")
            continue
        if dry_run:
            log(f"would write: {stem}.avi  ({len(items)} frames)")
            rows.append([stem + ".avi", bn, pn, date, len(items), fps, 0])
            continue
        frames, size = write_avi(items, target, fps, codec)
        total_frames += frames
        total_bytes += size
        log(f"{stem}.avi  {frames} frames  {size / 1e6:.1f} MB")
        rows.append([stem + ".avi", bn, pn, date, frames, fps, round(size / 1e6, 2)])

    index = os.path.join(out_dir, "avi_list.csv")
    with open(index, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["File", "BN", "PN", "Date", "Frames", "FPS", "MB"])
        w.writerows(rows)

    zpath = ""
    if zip_it and not dry_run:
        zpath = out_dir.rstrip("\\/") + ".zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for root_dir, _d, files in os.walk(out_dir):
                for name in files:
                    p = os.path.join(root_dir, name)
                    zf.write(p, os.path.relpath(p, out_dir))
        log(f"zipped: {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB)")

    summary = {"videos": len(rows), "frames": total_frames,
               "mb": round(total_bytes / 1e6, 1), "index": index,
               "zip": zpath, "skipped": skipped[:20], "skipped_count": len(skipped)}
    log(f"done: {summary['videos']} AVI, {summary['frames']} frames, "
        f"{summary['mb']} MB -> {out_dir}")
    if skipped:
        log(f"{len(skipped)} image(s) had no frame numbering and were ignored "
            f"(e.g. {', '.join(skipped[:3])})")
    return summary


# --------------------------------------------------------------------------- GUI
def run_gui() -> int:                                  # pragma: no cover - dialog
    from PyQt6.QtCore import QThread, pyqtSignal
    from PyQt6.QtWidgets import (QApplication, QCheckBox, QDoubleSpinBox, QFileDialog,
                                 QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                                 QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout,
                                 QWidget)

    class Worker(QThread):
        line = pyqtSignal(str)
        done = pyqtSignal(dict)
        failed = pyqtSignal(str)

        def __init__(self, kwargs):
            super().__init__()
            self._kw = kwargs

        def run(self):
            try:
                self.done.emit(convert(log=self.line.emit, **self._kw))
            except BaseException as ex:                # noqa: BLE001
                self.failed.emit(str(ex))

    class Window(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("静态图 → AVI（按日期 + 培养皿合成）")
            self.resize(760, 520)
            self.worker = None
            lay = QVBoxLayout(self)
            form = QFormLayout()

            self.edit_root = QLineEdit()
            btn_root = QPushButton("浏览…")
            btn_root.clicked.connect(self.pick_root)
            row = QHBoxLayout()
            row.addWidget(self.edit_root, 1)
            row.addWidget(btn_root)
            form.addRow("静态图目录", row)

            self.edit_out = QLineEdit()
            btn_out = QPushButton("浏览…")
            btn_out.clicked.connect(self.pick_out)
            row2 = QHBoxLayout()
            row2.addWidget(self.edit_out, 1)
            row2.addWidget(btn_out)
            form.addRow("AVI 输出目录", row2)

            self.spin_fps = QDoubleSpinBox()
            self.spin_fps.setRange(0.5, 60.0)
            self.spin_fps.setDecimals(2)
            self.spin_fps.setValue(2.0)
            self.spin_fps.setToolTip("相机帧间通常是 0.5 s，所以 2 fps 最接近原始节奏")
            form.addRow("帧率 (fps)", self.spin_fps)

            self.chk_recursive = QCheckBox("包含子文件夹")
            self.chk_recursive.setChecked(True)
            self.chk_overwrite = QCheckBox("覆盖已存在的 AVI")
            self.chk_zip = QCheckBox("完成后打包成 zip")
            form.addRow(self.chk_recursive)
            form.addRow(self.chk_overwrite)
            form.addRow(self.chk_zip)
            lay.addLayout(form)

            self.btn_go = QPushButton("开始合成")
            self.btn_go.clicked.connect(self.start)
            lay.addWidget(self.btn_go)
            self.bar = QProgressBar()
            self.bar.setRange(0, 0)
            self.bar.setVisible(False)
            lay.addWidget(self.bar)
            self.log_view = QPlainTextEdit()
            self.log_view.setReadOnly(True)
            lay.addWidget(QLabel("日志"))
            lay.addWidget(self.log_view, 1)

        def pick_root(self):
            path = QFileDialog.getExistingDirectory(self, "选择静态图目录")
            if path:
                self.edit_root.setText(path)
                if not self.edit_out.text():
                    self.edit_out.setText(path.rstrip("\\/") + "_avi")

        def pick_out(self):
            path = QFileDialog.getExistingDirectory(self, "选择 AVI 输出目录")
            if path:
                self.edit_out.setText(path)

        def start(self):
            root = self.edit_root.text().strip()
            out = self.edit_out.text().strip()
            if not os.path.isdir(root):
                QMessageBox.warning(self, "提示", "请先选择存在静态图的目录")
                return
            if not out:
                out = root.rstrip("\\/") + "_avi"
                self.edit_out.setText(out)
            self.btn_go.setEnabled(False)
            self.bar.setVisible(True)
            self.log_view.clear()
            self.worker = Worker({"root": root, "out_dir": out, "fps": self.spin_fps.value(),
                                  "recursive": self.chk_recursive.isChecked(),
                                  "overwrite": self.chk_overwrite.isChecked(),
                                  "zip_it": self.chk_zip.isChecked()})
            self.worker.line.connect(self.log_view.appendPlainText)
            self.worker.done.connect(self.finished)
            self.worker.failed.connect(self.failed)
            self.worker.start()

        def finished(self, summary):
            self.bar.setVisible(False)
            self.btn_go.setEnabled(True)
            self.log_view.appendPlainText(f"完成：{summary['videos']} 个 AVI，"
                                          f"{summary['frames']} 帧，{summary['mb']} MB")
            if summary.get("zip"):
                self.log_view.appendPlainText("已打包：" + summary["zip"])

        def failed(self, message):
            self.bar.setVisible(False)
            self.btn_go.setEnabled(True)
            self.log_view.appendPlainText("失败：" + message)
            QMessageBox.critical(self, "失败", message)

    app = QApplication(sys.argv)
    win = Window()
    win.show()
    return app.exec()


def main(argv: Optional[List[str]] = None) -> int:
    # a windowed exe has no console: printing must not raise
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="按“日期 + 培养皿”把静态图合成 AVI（文件名 BN_PN_index_YYYYMMDD_HHMMSS）")
    parser.add_argument("--root", help="静态图所在目录")
    parser.add_argument("--out", help="AVI 输出目录（默认 <root>_avi）")
    parser.add_argument("--fps", type=float, default=2.0, help="帧率，默认 2")
    parser.add_argument("--codec", default="MJPG", help="fourcc，默认 MJPG")
    parser.add_argument("--no-recursive", action="store_true", help="只看第一层")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有 AVI")
    parser.add_argument("--zip", action="store_true", help="完成后打包 zip")
    parser.add_argument("--dry-run", action="store_true", help="只列出将要生成的 AVI")
    parser.add_argument("--gui", action="store_true", help="打开图形界面")
    args = parser.parse_args(argv)

    if args.gui or not args.root:
        return run_gui()
    convert(args.root, args.out or args.root.rstrip("\\/") + "_avi", fps=args.fps,
            codec=args.codec, recursive=not args.no_recursive, overwrite=args.overwrite,
            zip_it=args.zip, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
