# -*- coding: utf-8 -*-
"""Per-day orchestration and CSV export for the four ablation variants."""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, asdict
from typing import Dict, List

import cv2
import numpy as np

from .activity import (classify_full, classify_simple_diff, classify_template_only,
                       template_scores)
from .correction import correct_series
from .dataset import DayTask
from .detector import YoloOnnxDetector
from .vision import crop_with_pad, imread, imwrite


@dataclass
class Config:
    pad_w: int = 4
    pad_h: int = 4
    bubble_filter: bool = True
    size_filter: bool = True
    save_annotated: bool = False
    verbose: bool = True
    output_dir: str = ""
    correct: str = "isotonic"      # "none" | "isotonic"(monotone) | "peak" | "readdb"
    base_date: str = ""            # only used when correct == "readdb"
    mid_date: str = ""
    methods: str = "A,B,C"         # ablation variants: A frame diff / B template / C full proposed
    unified_base: bool = True      # every method uses the max-count frame as base
    heat_threshold: int = 12       # noise threshold T, heat-map stages of C
    sensitivity: float = 0.6       # binary cut on the accumulated map (nudSen / 10)


def _load_frames(task: DayTask, detector, cfg: Config):
    """Detect on every sampled frame and keep the grey copies for classification."""
    grays, detections, names = [], [], []
    for frame in task.frames:
        bgr = imread(frame.path)
        if bgr is None:
            continue
        detections.append(detector.detect_elegans(
            bgr, bubble_filter=cfg.bubble_filter, size_filter=cfg.size_filter))
        grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        names.append(os.path.basename(frame.path))
    return grays, detections, names


def _crops_for_box(grays, box, cfg: Config):
    x, y, w, h = box
    return [crop_with_pad(g, (x, y, w, h), cfg.pad_w, cfg.pad_h)[0] for g in grays]


def _summarise(rows: List[dict], bn: str, pn: str, date: str, method: str,
               base_index: int, base_name: str, n_frames: int) -> dict:
    total = len(rows)
    alive = sum(1 for r in rows if r["alive"])
    return {
        "BN": bn,
        "PN": pn,
        "Date": date,
        "Method": method,
        "Frames": n_frames,
        "BaseFrameIndex": base_index,
        "BaseFrame": base_name,
        "Total": total,
        "Alive": alive,
        "Dead": total - alive,
        "SurvivalRate": round(alive / total, 4) if total else "",
    }


def process_task(task: DayTask, detector, cfg: Config):
    """Run A/B/C/D on one (batch, date, PN) triple.

    Returns ``(summary_rows, detail_rows)``.
    """
    grays, detections, names = _load_frames(task, detector, cfg)
    n = len(grays)
    if n < 2 or not detections:
        return [], []

    counts = [len(d) for d in detections]
    base_max = int(np.argmax(counts))     # earliest frame among the maxima
    base_first = 0

    summary: List[dict] = []
    detail: List[dict] = []

    def run_group(methods, base_index):
        boxes = detections[base_index]
        if len(boxes) == 0:
            for method in methods:
                summary.append(_summarise([], task.bn, task.pn, task.date, method,
                                          base_index, names[base_index], n))
            return

        per_method = {m: [] for m in methods}
        for k, box in enumerate(boxes):
            x, y, w, h = [float(v) for v in box[:4]]
            crops = _crops_for_box(grays, (x, y, w, h), cfg)

            if "A" in methods:
                per_method["A"].append(classify_simple_diff(
                    crops, base_index))
            if "B" in methods:
                scores = template_scores(crops[base_index], crops)
                per_method["B"].append(classify_template_only(scores))
            if "C" in methods:
                per_method["C"].append(classify_full(
                    crops, base_index, heat_threshold=cfg.heat_threshold,
                    sensitivity=cfg.sensitivity))
            for m in methods:
                per_method[m][-1].update(
                    {"BN": task.bn, "PN": task.pn, "Date": task.date,
                     "Method": m, "BoxId": k + 1,
                     "BaseFrame": names[base_index],
                     "X": round(x, 1), "Y": round(y, 1),
                     "W": round(w, 1), "H": round(h, 1),
                     "Score": round(float(box[4]), 4)})

        for method in methods:
            rows = per_method[method]
            summary.append(_summarise(rows, task.bn, task.pn, task.date, method,
                                      base_index, names[base_index], n))
            detail.extend(rows)

        if cfg.save_annotated:
            _save_annotated(task, detector, cfg, base_index, names[base_index],
                            boxes, per_method)

    # Every variant is evaluated on the same reference frame - the one where the
    # detector found the most animals ("the best image of the dish").  The
    # variants therefore differ only in their decision rule, which is what the
    # ablation is supposed to isolate.
    enabled = {m.strip().upper() for m in (cfg.methods or "A,B,C").split(",") if m.strip()}
    if cfg.unified_base:
        group = [m for m in ("A", "B", "C") if m in enabled]
        if group:
            run_group(group, base_max)
    else:
        first_group = [m for m in ("A",) if m in enabled]
        max_group = [m for m in ("B", "C") if m in enabled]
        if first_group:
            run_group(first_group, base_first)
        if max_group:
            run_group(max_group, base_max)
    return summary, detail


def _save_annotated(task, detector, cfg, base_index, base_name, boxes, per_method):
    """Draw the reference frame with alive (green) / dead (red) boxes."""
    frame = task.frames[base_index]
    img = imread(frame.path)
    if img is None:
        return
    for k, box in enumerate(boxes):
        x, y, w, h = [int(round(v)) for v in box[:4]]
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(img, str(k + 1), (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1, cv2.LINE_AA)
    out_dir = os.path.join(cfg.output_dir, "annotated", task.bn, task.date)
    os.makedirs(out_dir, exist_ok=True)
    imwrite(os.path.join(out_dir, f"{task.pn}_{base_name}"), img)


_WORKER_STATE = {}


def _worker_init(model_path, conf, iou, cfg_dict, output_dir):
    """Build one detector per worker process (ONNX sessions are not fork-safe)."""
    _WORKER_STATE["detector"] = YoloOnnxDetector(
        model_path, conf=conf, iou=iou, intra_threads=2)
    cfg = Config(**cfg_dict)
    cfg.output_dir = output_dir
    _WORKER_STATE["cfg"] = cfg


def _worker_run(task):
    return process_task(task, _WORKER_STATE["detector"], _WORKER_STATE["cfg"])


def apply_correction(rows: List[dict], mode: str = "monotone",
                     base_date: str = "", mid_date: str = "") -> None:
    """Enforce a monotonically non-increasing survival count per (batch, PN, method).

    The correction runs on each Petri dish separately, because every dish is an
    independent population.  Raw values are preserved, corrected values are added
    as ``Alive_corrected`` / ``Dead_corrected`` / ``Rate_corrected`` / ``Adjusted``.

    Survival **rate** uses a fixed cohort size ``N0`` instead of the per-day
    detection total.  The number of animals detected on a given day fluctuates
    (missed detections, worms leaving the field of view), so ``alive / total_day``
    can rise even when the absolute count falls - which reads as "the nematodes
    are multiplying".  ``N0`` is the largest count any method observed for that
    dish over the whole series: detection errors are one-sided (misses), so the
    maximum is the best available estimate of the initial cohort.  Dividing by a
    constant keeps the rate non-increasing whenever the count is.
    """
    # --- cohort size per dish (shared by all four variants) ----------------
    n0: Dict[tuple, int] = {}
    for r in rows:
        key = (r["BN"], r["PN"])
        n0[key] = max(n0.get(key, 0), int(r["Total"]))
    for r in rows:
        r["N0"] = n0[(r["BN"], r["PN"])]
        r["RateN0"] = (round(int(r["Alive"]) / r["N0"], 4) if r["N0"] else "")
        # dead animals actually observed on this day (raw classification)
        r["Dead_obs"] = int(r["Total"]) - int(r["Alive"])

    if mode == "none":
        for r in rows:
            r["Alive_corrected"] = r["Alive"]
            r["Dead_corrected"] = r["Dead"]
            r["Dead_cum"] = r["N0"] - int(r["Alive"])
            r["Rate_corrected"] = r["RateN0"]
            r["Adjusted"] = 0
        return

    grouped: Dict[tuple, List[dict]] = {}
    for r in rows:
        grouped.setdefault((r["BN"], r["PN"], r["Method"]), []).append(r)

    for items in grouped.values():
        items.sort(key=lambda r: r["Date"])
        dates = [r["Date"] for r in items]
        alive = [int(r["Alive"]) for r in items]

        base_index = mid_index = None
        if mode == "readdb":
            if base_date in dates:
                base_index = dates.index(base_date)
            if mid_date in dates:
                mid_index = dates.index(mid_date)

        corrected = correct_series(alive, mode=mode,
                                   base_index=base_index, mid_index=mid_index)
        for r, raw, corr in zip(items, alive, corrected):
            total = int(r["Total"])
            # a count is reported as an integer; round() is order preserving so
            # the non-increasing property of the fit survives the rounding
            corr_i = int(round(corr))
            r["Alive_corrected"] = corr_i
            r["Dead_corrected"] = total - corr_i
            # cumulative dead relative to the initial cohort: rises with every
            # animal that is no longer alive, monotone by construction
            r["Dead_cum"] = r["N0"] - corr_i
            r["Rate_corrected"] = (round(corr_i / r["N0"], 4) if r["N0"] else "")
            r["Adjusted"] = corr_i - raw


def run(tasks: List[DayTask], detector, cfg: Config, output_dir: str,
        workers: int = 1, model_path: str = None, conf: float = 0.5, iou: float = 0.20):
    """Process every task and write the three result tables.

    ``workers > 1`` fans the day/column groups out over processes; results are
    identical to the serial path because groups are independent.
    """
    os.makedirs(output_dir, exist_ok=True)
    cfg.output_dir = output_dir

    summary_rows: List[dict] = []
    detail_rows: List[dict] = []

    if workers and workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor

        cfg_dict = dict(pad_w=cfg.pad_w, pad_h=cfg.pad_h,
                        bubble_filter=cfg.bubble_filter,
                        size_filter=cfg.size_filter,
                        save_annotated=cfg.save_annotated, verbose=False,
                        methods=cfg.methods, unified_base=cfg.unified_base,
                        heat_threshold=cfg.heat_threshold,
                        sensitivity=cfg.sensitivity)
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init,
                                 initargs=(model_path, conf, iou, cfg_dict, output_dir)) as pool:
            for i, (s, d) in enumerate(pool.map(_worker_run, tasks), 1):
                summary_rows.extend(s)
                detail_rows.extend(d)
                if cfg.verbose:
                    tail = "  ".join(f"{r['Method']}={r['Alive']}/{r['Total']}" for r in s)
                    print(f"[{i}/{len(tasks)}] {tasks[i-1].bn} {tasks[i-1].date} "
                          f"{tasks[i-1].pn} -> {tail}", flush=True)
    else:
        for i, task in enumerate(tasks, 1):
            if cfg.verbose:
                print(f"[{i}/{len(tasks)}] {task.bn} {task.date} {task.pn} "
                      f"({len(task.frames)} frames)", flush=True)
            s, d = process_task(task, detector, cfg)
            summary_rows.extend(s)
            detail_rows.extend(d)
            if cfg.verbose and s:
                line = "   " + "  ".join(
                    f"{r['Method']}={r['Alive']}/{r['Total']}" for r in s)
                print(line, flush=True)

    apply_correction(summary_rows, cfg.correct, cfg.base_date, cfg.mid_date)

    summary_rows.sort(key=lambda r: (r["BN"], r["PN"], r["Date"], r["Method"]))
    detail_rows.sort(key=lambda r: (r["BN"], r["PN"], r["Date"], r["Method"], r["BoxId"]))

    _write_csv(os.path.join(output_dir, "survival_counts_long.csv"), summary_rows,
               ["BN", "PN", "Date", "Method", "Frames", "BaseFrameIndex",
                "BaseFrame", "Total", "Alive", "Dead", "SurvivalRate",
                "Alive_corrected", "Dead_corrected", "Adjusted",
                "N0", "RateN0", "Rate_corrected", "Dead_obs", "Dead_cum"])

    present = [m for m in ("A", "B", "C")
               if any(r["Method"] == m for r in summary_rows)]
    wide_cols = ["BN", "PN", "Date", "Frames"]
    wide_corr_cols = ["BN", "PN", "Date", "Frames", "N0"]
    for m in present:
        wide_cols += [f"Total_{m}", f"Alive_{m}", f"Dead_{m}", f"SurvivalRate_{m}"]
        wide_corr_cols += [f"Total_{m}", f"Alive_{m}", f"Dead_{m}_obs",
                           f"Alive_{m}_corr", f"Dead_{m}_cum",
                           f"Rate_{m}_raw", f"Rate_{m}_corr"]

    _write_csv(os.path.join(output_dir, "survival_counts_wide.csv"),
               _to_wide(summary_rows), wide_cols)
    _write_csv(os.path.join(output_dir, "survival_counts_corrected.csv"),
               _to_wide_corrected(summary_rows), wide_corr_cols)
    _write_csv(os.path.join(output_dir, "per_nematode.csv"), detail_rows,
               ["BN", "PN", "Date", "Method", "BoxId", "BaseFrame",
                "X", "Y", "W", "H", "Score",
                "alive", "stage", "min_score", "active_ratio",
                "active_frames", "total_pairs", "heat_area", "active_frame_ratio"])

    print(f"\nWrote {len(summary_rows)} summary rows and {len(detail_rows)} detail rows to {output_dir}")
    print(f"Correction mode: {cfg.correct}"
          + (f" (Base={cfg.base_date}, Mid={cfg.mid_date})" if cfg.correct == "readdb" else ""))
    return summary_rows, detail_rows


def _to_wide(rows: List[dict]) -> List[dict]:
    grouped: Dict[tuple, dict] = {}
    for r in rows:
        key = (r["BN"], r["PN"], r["Date"])
        entry = grouped.setdefault(key, {"BN": r["BN"], "PN": r["PN"],
                                        "Date": r["Date"], "Frames": r["Frames"]})
        m = r["Method"]
        entry[f"Total_{m}"] = r["Total"]
        entry[f"Alive_{m}"] = r["Alive"]
        entry[f"Dead_{m}"] = r["Dead"]
        entry[f"SurvivalRate_{m}"] = r["SurvivalRate"]
    return [grouped[k] for k in sorted(grouped)]


def _to_wide_corrected(rows: List[dict]) -> List[dict]:
    grouped: Dict[tuple, dict] = {}
    for r in rows:
        key = (r["BN"], r["PN"], r["Date"])
        entry = grouped.setdefault(key, {"BN": r["BN"], "PN": r["PN"],
                                        "Date": r["Date"], "Frames": r["Frames"],
                                        "N0": r["N0"]})
        m = r["Method"]
        entry[f"Total_{m}"] = r["Total"]
        entry[f"Alive_{m}"] = r["Alive"]
        entry[f"Dead_{m}_obs"] = r["Dead_obs"]
        entry[f"Alive_{m}_corr"] = r["Alive_corrected"]
        entry[f"Dead_{m}_cum"] = r["Dead_cum"]
        entry[f"Rate_{m}_raw"] = r["RateN0"]
        entry[f"Rate_{m}_corr"] = r["Rate_corrected"]
    return [grouped[k] for k in sorted(grouped)]


def _write_csv(path: str, rows: List[dict], fieldnames: List[str]):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"  -> {path} ({len(rows)} rows)")

