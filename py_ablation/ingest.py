# -*- coding: utf-8 -*-
"""Ingest recordings that were delivered as videos only.

A batch folder sometimes holds nothing but ``.avi`` files. The reviewer works on frames, so
the frames are lifted out of the video at 2 fps into a folder named after the day
(``2026-11-04``), using the same ``BN_PN_index_date_time.jpg`` convention the scanner expects.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
from typing import Callable, Dict, List, Optional, Tuple

import cv2

from .vision import imwrite

VIDEO_EXTS = (".avi", ".mp4", ".mkv", ".mov", ".m4v", ".wmv")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
DATE_DASH = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
DATE_PLAIN = re.compile(r"(\d{4})(\d{2})(\d{2})")
TIME_RE = re.compile(r"\b(\d{2})(\d{2})(\d{2})\b")

# recordings whose name carries no date land in this one folder and are reviewed as
# a single plate, because neither a day nor a dish can be told from the file itself
UNDATED_DIR = "undated"        # folder that pools undated recordings
UNDATED_PN = "P1"              # the one plate they are reviewed as


def _is_video(name: str) -> bool:
    return name.lower().endswith(VIDEO_EXTS)


def _token(text: str, default: str = "BN") -> str:
    """Batch / dish id safe inside ``BN_PN_index_...`` (no dashes, spaces or underscores)."""
    cleaned = re.sub(r"[^0-9A-Za-z]+", "", text or "")
    return cleaned or default


def _is_image(name: str) -> bool:
    return name.lower().endswith(IMAGE_EXTS)


def date_in(text: str) -> Optional[str]:
    """Pull a calendar day out of a folder or file name, returned as ``YYYY-MM-DD``."""
    m = DATE_DASH.search(text)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m = DATE_PLAIN.search(text)
    if m:
        try:
            _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def parse_video_name(path: str) -> Dict[str, str]:
    """``BN_PN_index_YYYYMMDD_HHMMSS.avi`` -> bn / pn / date / time (best effort)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    # "named": the stem itself tells a batch and a dish apart; a hand-named file
    # (plate A run1.avi) does not, so its frames are pooled into the undated plate
    out: Dict[str, str] = {"bn": "", "pn": "", "date": date_in(stem) or "",
                           "time": "", "named": "1" if len(parts) >= 2 else "0"}
    if len(parts) >= 5 and parts[2].isdigit():
        out["bn"], out["pn"] = parts[0], parts[1]
        if len(parts[3]) == 8 and parts[3].isdigit():
            out["date"] = f"{parts[3][:4]}-{parts[3][4:6]}-{parts[3][6:]}"
        if len(parts[4]) >= 6 and parts[4][:6].isdigit():
            out["time"] = parts[4][:6]
        return out
    if len(parts) >= 2:
        out["bn"], out["pn"] = parts[0], parts[1]
    if not out["pn"]:
        out["pn"] = "P1"
    m = TIME_RE.search(stem)
    if m:
        out["time"] = "".join(m.groups())
    return out


def _already_extracted(target: str, bn: str, pn: str) -> bool:
    """Frames for this dish already sit in ``target`` (so a rescan does not re-decode)."""
    if not os.path.isdir(target):
        return False
    prefix = f"{bn}_{pn}_"
    for name in os.listdir(target):
        if name.startswith(prefix) and _is_image(name):
            return True
    return False


def _video_folders(root: str) -> List[str]:
    """Folders under ``root`` (or ``root`` itself) that hold videos and no images."""
    found = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in {"ReviewOutput", "labels", "annotated"}]
        vids = [f for f in files if _is_video(f)]
        imgs = [f for f in files if _is_image(f)]
        if vids and not imgs:
            found.append(base)
    return sorted(found)


def extract_frames_2fps(video: str, out_dir: str, fps: float = 2.0,
                        start_time: str = "", bn: str = "", pn: str = "",
                        date: str = "", quality: int = 92,
                        index_offset: int = 0,
                        progress: Optional[Callable[[int, str], None]] = None,
                        cancel: Optional[Callable[[], bool]] = None) -> Tuple[int, int]:
    """Write every ``1/fps`` second of a recording into ``out_dir`` as a JPEG.

    Frame names follow ``BN_PN_index_YYYYMMDD_HHMMSS.jpg`` so ``scan_folder`` groups them
    exactly like camera frames. ``index_offset`` continues the numbering of the previous
    recording of the same dish. Existing files are left alone; returns
    ``(frames written, index after the last frame)``.
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return 0, index_offset
    native = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(native / max(0.1, fps))) if native >= fps else 1)
    ymd = (date or date_in(os.path.basename(video)) or "").replace("-", "")
    base_bn = bn or os.path.basename(os.path.dirname(os.path.abspath(video))) or "BN"
    base_pn = pn or parse_video_name(video)["pn"] or "P1"
    clock = start_time or parse_video_name(video)["time"]
    if clock and len(clock) >= 6 and clock[:6].isdigit():
        t0 = _dt.datetime.combine(_dt.date.today(),
                                  _dt.time(int(clock[:2]) % 24, int(clock[2:4]) % 60,
                                           int(clock[4:6]) % 60))
    else:
        t0 = None

    os.makedirs(out_dir, exist_ok=True)
    written = 0
    index = index_offset
    grabbed = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if cancel is not None and grabbed % 40 == 0 and cancel():
            cap.release()
            return written, index
        if grabbed % step == 0:
            stamp = ""
            if t0 is not None:
                stamp = (t0 + _dt.timedelta(seconds=int(grabbed / max(1e-6, native)))).strftime("%H%M%S")
            if not ymd:
                ymd = _dt.date.today().strftime("%Y%m%d")
            name = f"{base_bn}_{base_pn}_{index:04d}_{ymd}_{stamp or '000000'}.jpg"
            target = os.path.join(out_dir, name)
            if not os.path.exists(target):
                if imwrite(target, frame):
                    written += 1
            index += 1
            if progress is not None and written and written % 10 == 0:
                progress(written, name)
        grabbed += 1
    cap.release()
    return written, index


def _plan_videos(root: str) -> Tuple[List[dict], List[List[dict]]]:
    """Decide, before any decoding starts, which video writes into which folder.

    Returns ``(single, chains)``: ``single`` holds independent recordings that can be
    decoded at the same time, ``chains`` groups recordings that share one output folder and
    therefore have to keep their frame numbering in order.
    """
    single: List[dict] = []
    chains: Dict[str, List[dict]] = {}
    for folder in _video_folders(os.path.abspath(root)):
        videos = sorted(f for f in os.listdir(folder) if _is_video(f))
        parent = os.path.dirname(os.path.abspath(folder))
        folder_date = date_in(os.path.basename(folder))
        folder_is_undated = os.path.basename(folder).lower() == UNDATED_DIR
        for name in videos:
            path = os.path.join(folder, name)
            info = parse_video_name(path)
            day = folder_date or info["date"] or date_in(name)
            pooled = (not day) or info.get("named") != "1"
            if not pooled:
                bn = _token(info["bn"] or (os.path.basename(parent) if folder_date
                                           else os.path.basename(folder)))
                pn = _token(info["pn"], "P1")
                target = folder if folder_date else os.path.join(folder, day)
                if _already_extracted(target, bn, pn):
                    continue
                single.append(dict(path=path, target=target, bn=bn, pn=pn,
                                   date=day, offset=0, label=f"{os.path.basename(folder)}/{name}"))
                continue
            # the file itself says neither dish nor (sometimes) day: one folder, one dish,
            # and the frame numbering continues across the recordings
            bn = _token(os.path.basename(parent) if (folder_date or folder_is_undated)
                        else os.path.basename(folder))
            pn = UNDATED_PN
            if folder_date or folder_is_undated:
                target = folder
            elif day:
                target = os.path.join(folder, day)           # day known: keep the day folder
            else:
                target = os.path.join(folder, UNDATED_DIR)
            if target not in chains and _already_extracted(target, bn, pn):
                chains[target] = []                          # marks it as done
                continue
            chains.setdefault(target, []).append(
                dict(path=path, target=target, bn=bn, pn=pn, date=day or "undated",
                     offset=0, label=f"{os.path.basename(folder)}/{name}"))
    return single, [c for c in chains.values() if c]


def ingest_videos(root: str, fps: float = 2.0,
                  progress: Optional[Callable[[int, int, str], None]] = None,
                  cancel: Optional[Callable[[], bool]] = None,
                  workers: int = 2) -> Tuple[int, List[str]]:
    """Extract frames for every video-only folder under ``root``.

    Rule: a day that can be read from the folder or file name decides the output folder —
    inside the video folder when that folder is already a date (``2026-11-04``), otherwise
    in a ``<video folder>/<date>`` subfolder. Recordings whose name carries no date
    (hand-named files from a colleague) are pooled into one ``undated`` folder and
    reviewed as one plate (``P1``), because their days cannot be told apart.

    Recordings are decoded ``workers`` at a time, the same way dish-days are analysed
    ``workers`` at a time: reading a video and encoding a JPEG both spend most of their time
    outside Python, so a second and a third decoder really do finish early. Recordings that
    land in the same folder still run one after another, because their frame indices
    continue each other.
    Returns (frames written, folders touched).
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, min(8, int(workers or 1)))
    single, chains = _plan_videos(root)
    total_videos = max(1, len(single) + sum(len(c) for c in chains))
    lock = threading.Lock()
    state = {"done": 0, "written": 0}
    touched: List[str] = []

    def report(detail: str) -> None:
        if progress is not None:
            progress(state["done"], total_videos, detail)

    def run_one(job: dict) -> Tuple[int, int]:
        if cancel is not None and cancel():
            return 0, job["offset"]

        def _cb(count: int, _name: str, _label=job["label"]) -> None:
            with lock:
                report(f"{_label}: {count} frames")

        written, next_index = extract_frames_2fps(
            job["path"], job["target"], fps=fps, bn=job["bn"], pn=job["pn"],
            date=job["date"], index_offset=job["offset"], progress=_cb, cancel=cancel)
        with lock:
            state["done"] += 1
            state["written"] += written
            if written and job["target"] not in touched:
                touched.append(job["target"])
            report(f"{job['label']}: {written} frames")
        return written, next_index

    def run_chain(jobs: List[dict]) -> Tuple[int, int]:
        offset = 0
        written = 0
        for job in jobs:
            if cancel is not None and cancel():
                break
            w, offset = run_one(dict(job, offset=offset))
            written += w
        return written, offset

    if workers == 1 or total_videos <= 1:
        for job in single:
            run_one(job)
        for chain in chains:
            run_chain(chain)
        return state["written"], sorted(touched)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, job) for job in single]
        futures += [pool.submit(run_chain, chain) for chain in chains]
        for fut in futures:
            fut.result()
    return state["written"], sorted(touched)
