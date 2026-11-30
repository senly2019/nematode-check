# -*- coding: utf-8 -*-
"""Quantitative evaluation utilities for the Nematode Viability Review tool.

Four measurements, each writing a CSV and printing a Markdown table that can be pasted
into the manuscript:

* ``detect``    -- frame-level detection precision / recall / F1 against reference boxes
* ``viability`` -- agreement between the tool's verdict and a reference verdict
                   (confusion matrix, accuracy, sensitivity, specificity, Cohen's kappa)
* ``gain``      -- effect of the manual review step, by diffing two saved project files
                   (one exported before review, one after)
* ``sampling``  -- sensitivity of the verdict to the number of sampled frames

Reference data formats are documented in ``docs/evaluation_guide.md``.

Examples::

    python tools/evaluate.py detect --data demo_data --out eval_results
    python tools/evaluate.py viability --pred review_per_worm.csv --gt gt.csv
    python tools/evaluate.py gain --auto before.json --review after.json
    python tools/evaluate.py sampling --data demo_data --frames-a 12 --frames-b 50
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from py_reviewer.engine import Engine, scan_folder       # noqa: E402
from py_reviewer.state import Box, Project, TaskState   # noqa: E402

Rect = Tuple[float, float, float, float]


# ----------------------------------------------------------------- primitive math
def iou(a: Rect, b: Rect) -> float:
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def greedy_match(preds: Sequence[Rect], gts: Sequence[Rect],
                 thr: float = 0.5) -> Tuple[int, int, int, List[Tuple[int, int]]]:
    """Match predictions to references one-to-one, highest IoU first."""
    pairs: List[Tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            v = iou(p, g)
            if v >= thr:
                pairs.append((v, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g, kept = set(), set(), []
    for _v, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        kept.append((pi, gi))
    tp = len(kept)
    return tp, len(preds) - tp, len(gts) - tp, kept


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def cohen_kappa(tp: int, fn: int, fp: int, tn: int) -> float:
    n = tp + fn + fp + tn
    if n == 0:
        return 0.0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


# ------------------------------------------------------------------ I/O helpers
def read_boxes(path: str) -> List[Rect]:
    """Read ``x y w h [score]`` label rows (top-left corner convention)."""
    out: List[Rect] = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                out.append((float(parts[0]), float(parts[1]),
                            float(parts[2]), float(parts[3])))
            except ValueError:
                continue
    return out


def read_gt_viability(path: str) -> Dict[str, List[Tuple[float, float, int]]]:
    """Read a reference verdict table.

    Accepted header: ``image,cx,cy,alive`` where ``image`` is the frame file name and
    ``alive`` is 1/0 (``true``/``false`` also accepted).
    """
    table: Dict[str, List[Tuple[float, float, int]]] = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower().strip() for c in (reader.fieldnames or [])}
        if not {"image", "alive"} <= cols:
            raise SystemExit("GT table needs at least the columns: image,cx,cy,alive")
        key_x = "cx" if "cx" in cols else "x"
        key_y = "cy" if "cy" in cols else "y"
        for row in reader:
            img = (row.get("image") or "").strip()
            if not img:
                continue
            try:
                x, y = float(row[key_x]), float(row[key_y])
            except (TypeError, ValueError):
                continue
            raw = str(row.get("alive", "")).strip().lower()
            alive = 1 if raw in {"1", "true", "yes", "alive", "a"} else 0
            table.setdefault(os.path.basename(img), []).append((x, y, alive))
    return table


def ensure_out(path: str) -> str:
    if path and not path.lower().endswith(".csv"):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, "results.csv")
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


def write_csv(path: str, rows: List[Dict[str, object]], fields: List[str]) -> str:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def md_table(header: List[str], rows: List[List[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ detect
def cmd_detect(args) -> int:
    engine = Engine(ROOT)
    model = args.weights or engine.default_model()
    if not model or not os.path.exists(model):
        raise SystemExit("No ONNx weights found; pass --weights <path>")
    tasks = scan_folder(args.data, max_frames=args.max_frames)
    if args.limit:
        tasks = tasks[:args.limit]
    if not tasks:
        raise SystemExit(f"No frames found under {args.data}")

    det = engine.detector(model, args.conf, args.iou)
    rows: List[Dict[str, object]] = []
    tp = fp = fn = 0
    frames_used = 0
    t0 = time.time()
    for task in tasks:
        for path in task.frames:
            if args.gt_dir:
                gt_path = os.path.join(args.gt_dir,
                                       os.path.splitext(os.path.basename(path))[0] + ".txt")
            else:
                gt_path = os.path.splitext(path)[0] + ".txt"
            gts = read_boxes(gt_path)
            if not gts:
                continue
            bgr = engine.read_color(path)
            if bgr is None:
                continue
            preds = [tuple(float(v) for v in d[:4])
                     for d in det.detect_elegans(bgr, bubble_filter=True, size_filter=True)]
            a, b, c, _ = greedy_match(preds, gts, args.match_iou)
            tp, fp, fn = tp + a, fp + b, fn + c
            frames_used += 1
            rows.append({"BN": task.bn, "PN": task.pn, "Date": task.date,
                         "Frame": os.path.basename(path),
                         "Pred": len(preds), "Ref": len(gts),
                         "TP": a, "FP": b, "FN": c})
    if not frames_used:
        raise SystemExit("No reference label files (*.txt) matched the sampled frames")
    p, r, f = prf(tp, fp, fn)
    elapsed = time.time() - t0
    out = write_csv(os.path.join(ensure_out(args.out).rsplit(".", 1)[0] + "_frames.csv")
                    if os.path.basename(ensure_out(args.out)) == "results.csv"
                    else ensure_out(args.out), rows,
                    ["BN", "PN", "Date", "Frame", "Pred", "Ref", "TP", "FP", "FN"])
    summary = [{"Frames": frames_used, "TP": tp, "FP": fp, "FN": fn,
                "Precision": round(p, 4), "Recall": round(r, 4), "F1": round(f, 4),
                "Seconds": round(elapsed, 1),
                "MsPerFrame": round(elapsed * 1000 / frames_used, 1)}]
    print(md_table(["Frames", "TP", "FP", "FN", "Precision", "Recall", "F1",
                    "ms/frame"], [[frames_used, tp, fp, fn, f"{p:.3f}", f"{r:.3f}",
                                   f"{f:.3f}", f"{elapsed * 1000 / frames_used:.1f}"]]))
    print(f"\nper-frame table: {out}")
    print("Note: this measures agreement with the supplied reference boxes; "
          "use expert annotations for the manuscript numbers.")
    return 0


# --------------------------------------------------------------- viability
def cmd_viability(args) -> int:
    gt = read_gt_viability(args.gt)
    rows: List[Dict[str, object]] = []
    with open(args.pred, "r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("Alive", "") == "":
                continue
            rows.append(row)
    if not rows:
        raise SystemExit("Prediction table has no classified animals")

    by_frame: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        by_frame.setdefault(os.path.basename(row.get("BaseFrame", "")), []).append(row)

    tp = fn = fp = tn = 0
    unmatched_pred = unmatched_gt = 0
    matched = 0
    detail: List[Dict[str, object]] = []
    for image, items in by_frame.items():
        refs = gt.get(image, [])
        preds = [(float(r["X"]), float(r["Y"]), float(r["W"]), float(r["H"]), r)
                 for r in items]
        cand: List[Tuple[float, int, int]] = []
        for pi, (x, y, w, h, _r) in enumerate(preds):
            cx, cy = x + w / 2, y + h / 2
            for gi, (gx, gy, _alive) in enumerate(refs):
                dist = math.hypot(cx - gx, cy - gy)
                if dist <= args.radius:
                    cand.append((dist, pi, gi))
        cand.sort()
        used_p, used_g = set(), set()
        for _d, pi, gi in cand:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            pred_alive = 1 if float(preds[pi][4]["Alive"]) > 0 else 0
            ref_alive = refs[gi][2]
            matched += 1
            if pred_alive and ref_alive:
                tp += 1
            elif pred_alive and not ref_alive:
                fp += 1
            elif (not pred_alive) and ref_alive:
                fn += 1
            else:
                tn += 1
            detail.append({"Image": image, "CX": round(preds[pi][0] + preds[pi][2] / 2, 1),
                           "CY": round(preds[pi][1] + preds[pi][3] / 2, 1),
                           "PredAlive": pred_alive, "RefAlive": ref_alive,
                           "Agree": int(pred_alive == ref_alive)})
        unmatched_pred += len(preds) - len(used_p)
        unmatched_gt += len(refs) - len(used_g)

    n = tp + fp + fn + tn
    acc = (tp + tn) / n if n else 0.0
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    kappa = cohen_kappa(tp, fn, fp, tn)
    lo, hi = wilson_ci(tp + tn, n)
    print(md_table(
        ["Matched", "TP", "FN", "FP", "TN", "Accuracy (95% CI)", "Sensitivity",
         "Specificity", "Precision", "kappa", "Unmatched pred", "Unmatched ref"],
        [[matched, tp, fn, fp, tn, f"{acc:.3f} ({lo:.3f}-{hi:.3f})",
          f"{sens:.3f}", f"{spec:.3f}", f"{prec:.3f}", f"{kappa:.3f}",
          unmatched_pred, unmatched_gt]]))
    out = ensure_out(args.out) if args.out.endswith(".csv") else os.path.join(args.out, "viability.csv")
    write_csv(out, detail, ["Image", "CX", "CY", "PredAlive", "RefAlive", "Agree"])
    print(f"\nper-animal table: {out}")
    return 0


# ------------------------------------------------------------- three-arm study
ARM_FIELDS = ("BN", "PN", "Date", "Frame", "X", "Y", "W", "H", "Alive")


def load_arm(path: str) -> List[Dict[str, object]]:
    """Read one arm's per-animal table (columns are matched case-insensitively)."""
    rows: List[Dict[str, object]] = []
    if not os.path.exists(path):
        raise SystemExit(f"arm table not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise SystemExit(f"arm table has no header: {path}")
        lookup = {name.strip().lower(): name for name in reader.fieldnames}
        missing = [f for f in ("alive", "x", "y") if f not in lookup]
        if missing:
            raise SystemExit(f"{os.path.basename(path)}: missing column(s) {missing}")
        for raw in reader:
            value = raw.get(lookup["alive"], "")
            alive = str(value).strip().lower()
            if alive in ("", "none", "?"):
                continue
            rows.append({
                "BN": str(raw.get(lookup.get("bn", ""), "") or "").strip(),
                "PN": str(raw.get(lookup.get("pn", ""), "") or "").strip(),
                "Date": str(raw.get(lookup.get("date", ""), "") or "").strip(),
                "Frame": os.path.basename(str(raw.get(lookup.get("frame", ""), "") or "").strip()),
                "X": float(raw[lookup["x"]] or 0),
                "Y": float(raw[lookup["y"]] or 0),
                "W": float(raw[lookup.get("w", lookup["x"])] or 0),
                "H": float(raw.get(lookup.get("h", lookup["y"]) or 0)),
                "Alive": 1 if alive in ("1", "1.0", "true", "yes", "alive", "live") else 0,
            })
    if not rows:
        raise SystemExit(f"arm table has no classified animals: {path}")
    return rows


def _arm_groups(rows: Sequence[Dict[str, object]]) -> Dict[Tuple[str, str, str, str],
                                                          List[Dict[str, object]]]:
    out: Dict[Tuple[str, str, str, str], List[Dict[str, object]]] = {}
    for row in rows:
        key = (str(row["BN"]), str(row["PN"]), str(row["Date"]), str(row["Frame"]))
        out.setdefault(key, []).append(row)
    return out


def score_arm(pred: Sequence[Dict[str, object]], gold: Sequence[Dict[str, object]],
              radius: float = 25.0) -> Dict[str, object]:
    """Score one arm against the manual arm, animal by animal, frame by frame."""
    gold_groups = _arm_groups(gold)
    tp = fn = fp = tn = 0
    matched = 0
    unmatched_pred = unmatched_gold = 0
    detail: List[Dict[str, object]] = []
    for key, preds in _arm_groups(pred).items():
        refs = gold_groups.get(key, [])
        cand: List[Tuple[float, int, int]] = []
        for pi, p in enumerate(preds):
            cx, cy = float(p["X"]) + float(p["W"]) / 2, float(p["Y"]) + float(p["H"]) / 2
            for gi, g in enumerate(refs):
                gx, gy = float(g["X"]) + float(g["W"]) / 2, float(g["Y"]) + float(g["H"]) / 2
                dist = math.hypot(cx - gx, cy - gy)
                if dist <= radius:
                    cand.append((dist, pi, gi))
        cand.sort()
        used_p, used_g = set(), set()
        for _d, pi, gi in cand:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            a, m = int(preds[pi]["Alive"]), int(refs[gi]["Alive"])
            matched += 1
            if a and m:
                tp += 1
            elif a and not m:
                fp += 1
            elif m:
                fn += 1
            else:
                tn += 1
            detail.append({"BN": key[0], "PN": key[1], "Date": key[2], "Frame": key[3],
                           "CX": round(float(preds[pi]["X"]) + float(preds[pi]["W"]) / 2, 1),
                           "CY": round(float(preds[pi]["Y"]) + float(preds[pi]["H"]) / 2, 1),
                           "ArmAlive": a, "ManualAlive": m, "Agree": int(a == m)})
        unmatched_pred += len(preds) - len(used_p)
        unmatched_gold += len(refs) - len(used_g)
    for key, refs in gold_groups.items():
        if key not in _arm_groups(pred):
            unmatched_gold += len(refs)
    n = tp + fp + fn + tn
    acc = (tp + tn) / n if n else 0.0
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    kappa = cohen_kappa(tp, fn, fp, tn)
    lo, hi = wilson_ci(tp + tn, n)
    return {"matched": matched, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "accuracy": acc, "ci": (lo, hi), "sensitivity": sens, "specificity": spec,
            "precision": prec, "kappa": kappa, "unmatched_pred": unmatched_pred,
            "unmatched_manual": unmatched_gold, "animals": n, "detail": detail}



def review_arms(path: str) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Split one ``review_per_worm.csv`` export into the automatic and interactive arms.

    The export carries ``AutoAlive`` (the rule's verdict, frozen at classification)
    next to ``Alive`` (what the operator finally accepted), so a single reviewed
    export yields both rows of the three-arm comparison. Accepts the CSV itself or
    the ``ReviewOutput`` folder that holds it. Files written before ``AutoAlive``
    existed fall back to ``Alive`` for untouched animals and leave flipped ones out
    of the automatic arm rather than inventing a verdict.
    """
    if os.path.isdir(path):
        path = os.path.join(path, "review_per_worm.csv")
    if not os.path.exists(path):
        raise SystemExit(f"no review export at {path}")
    auto: List[Dict[str, object]] = []
    inter: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        lookup = {name.strip().lower(): name for name in (csv.DictReader(fh).fieldnames or [])}
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        for raw in csv.DictReader(fh):
            alive = str(raw.get(lookup.get("alive", ""), "") or "").strip()
            if alive == "":
                continue
            auto_alive = str(raw.get(lookup.get("autoalive", ""), "") or "").strip()
            if auto_alive == "":
                # pre-AutoAlive exports: only an untouched automatic box can stand in
                source = str(raw.get(lookup.get("source", ""), "") or "").strip().lower()
                flipped = str(raw.get(lookup.get("manual", ""), "") or "").strip() in ("1", "1.0")
                auto_alive = alive if (source == "auto" and not flipped) else ""
            base = {"BN": str(raw.get(lookup.get("bn", ""), "") or "").strip(),
                    "PN": str(raw.get(lookup.get("pn", ""), "") or "").strip(),
                    "Date": str(raw.get(lookup.get("date", ""), "") or "").strip(),
                    "Frame": os.path.basename(str(raw.get(lookup.get("baseframe", ""), "") or "").strip()),
                    "X": float(raw[lookup["x"]] or 0), "Y": float(raw[lookup["y"]] or 0),
                    "W": float(raw.get(lookup.get("w", lookup["x"])) or 0),
                    "H": float(raw.get(lookup.get("h", lookup["y"])) or 0)}
            if auto_alive != "":
                auto.append(dict(base, Alive=1 if float(auto_alive) > 0 else 0))
            inter.append(dict(base, Alive=1 if float(alive) > 0 else 0))
    if not auto or not inter:
        raise SystemExit(f"{path}: no classified animals to compare")
    return auto, inter


def cmd_arms(args) -> int:
    """Score the automatic and interactive arms against the fully manual arm."""
    if not args.review and not (args.auto and args.interactive):
        raise SystemExit("pass --review <review_per_worm.csv> or both --auto and --interactive")
    gold = load_arm(args.manual)
    if args.review:
        auto_rows, inter_rows = review_arms(args.review)
        pairs = (("Fully automatic", auto_rows), ("Interactive corrected", inter_rows))
    else:
        pairs = (("Fully automatic", load_arm(args.auto)),
                 ("Interactive corrected", load_arm(args.interactive)))
    arms = []
    for label, rows in pairs:
        score = score_arm(rows, gold, radius=args.radius)
        score["label"] = label
        arms.append(score)

    rows = []
    detail_rows: List[Dict[str, object]] = []
    for score in arms:
        lo, hi = score["ci"]
        rows.append([score["label"], score["matched"], score["tp"], score["fn"], score["fp"],
                     score["tn"], f"{score['accuracy']:.3f} ({lo:.3f}-{hi:.3f})",
                     f"{score['sensitivity']:.3f}", f"{score['specificity']:.3f}",
                     f"{score['precision']:.3f}", f"{score['kappa']:.3f}",
                     score["unmatched_pred"], score["unmatched_manual"]])
        for row in score["detail"]:
            row["Arm"] = score["label"]
            detail_rows.append(row)

    print(f"manual arm: {len(gold)} animals (gold standard)\n")
    print(md_table(["Arm", "Matched", "TP", "FN", "FP", "TN", "Accuracy (95% CI)",
                    "Sensitivity", "Specificity", "Precision", "kappa",
                    "Only in arm", "Only in manual"], rows))

    out_dir = args.out if not args.out.endswith(".csv") else os.path.dirname(args.out)
    ensure_out(out_dir or ".")
    summary_path = os.path.join(out_dir or ".", "arms_summary.csv")
    write_csv(summary_path, [{"Arm": s["label"], "Animals": s["animals"], "Matched": s["matched"],
                              "TP": s["tp"], "FN": s["fn"], "FP": s["fp"], "TN": s["tn"],
                              "Accuracy": round(s["accuracy"], 4),
                              "CI_low": round(s["ci"][0], 4), "CI_high": round(s["ci"][1], 4),
                              "Sensitivity": round(s["sensitivity"], 4),
                              "Specificity": round(s["specificity"], 4),
                              "Precision": round(s["precision"], 4),
                              "Kappa": round(s["kappa"], 4),
                              "OnlyInArm": s["unmatched_pred"],
                              "OnlyInManual": s["unmatched_manual"]} for s in arms],
              ["Arm", "Animals", "Matched", "TP", "FN", "FP", "TN", "Accuracy",
               "CI_low", "CI_high", "Sensitivity", "Specificity", "Precision", "Kappa",
               "OnlyInArm", "OnlyInManual"])
    detail_path = os.path.join(out_dir or ".", "arms_per_animal.csv")
    write_csv(detail_path, detail_rows, ["Arm", "BN", "PN", "Date", "Frame",
                                         "CX", "CY", "ArmAlive", "ManualAlive", "Agree"])
    print(f"\nsummary table: {summary_path}\nper-animal table: {detail_path}")
    return 0



# ---------------------------------------------------------------------- gain
def cmd_gain(args) -> int:
    before = Project.load(args.auto)
    after = Project.load(args.review)
    rows: List[Dict[str, object]] = []
    tot_removed = tot_added = tot_switched = tot_kept = 0
    for key, t_after in after.task_map().items():
        t_before = before.get(key)
        if t_before is None:
            continue
        a_boxes = [(b.x, b.y, b.w, b.h) for b in t_before.boxes]
        b_boxes = [(b.x, b.y, b.w, b.h) for b in t_after.boxes]
        _tp, removed, added, pairs = greedy_match(b_boxes, a_boxes, 0.5)
        switched = 0
        for bi, ai in pairs:
            if t_after.boxes[bi].alive is None or t_before.boxes[ai].alive is None:
                continue
            if bool(t_after.boxes[bi].alive) != bool(t_before.boxes[ai].alive):
                switched += 1
        kept = len(pairs)
        if not (removed or added or switched):
            continue
        rows.append({"BN": t_after.bn, "PN": t_after.pn, "Date": t_after.date,
                     "AutoBoxes": len(a_boxes), "FinalBoxes": len(b_boxes),
                     "Removed": removed, "Added": added, "VerdictSwitch": switched,
                     "Retained": kept})
        tot_removed += removed
        tot_added += added
        tot_switched += switched
        tot_kept += kept
    if not rows:
        print("No difference between the two project files.")
        return 0
    out = ensure_out(args.out) if args.out.endswith(".csv") else os.path.join(args.out, "gain.csv")
    write_csv(out, rows, ["BN", "PN", "Date", "AutoBoxes", "FinalBoxes", "Removed",
                          "Added", "VerdictSwitch", "Retained"])
    reviewable = tot_removed + tot_added + tot_switched + tot_kept
    print(md_table(["Tasks changed", "Retained", "Removed FP", "Added FN",
                    "Verdict switched", "Share of animals touched"],
                   [[len(rows), tot_kept, tot_removed, tot_added, tot_switched,
                     f"{(tot_removed + tot_added + tot_switched) / reviewable * 100:.1f}%"
                     if reviewable else "-"]]))
    print(f"\nper-task table: {out}")
    return 0


# ------------------------------------------------------------------ sampling
def _subset(frames: List[str], base_path: str, count: int) -> Tuple[List[str], int]:
    if count >= len(frames):
        return list(frames), frames.index(base_path)
    others = [f for f in frames if f != base_path]
    keep = max(0, count - 1)
    picked = [others[int(round(i * (len(others) - 1) / (keep - 1)))] for i in range(keep)] \
        if keep > 1 else others[:keep]
    chosen = sorted(set(picked + [base_path]), key=frames.index)
    return chosen, chosen.index(base_path)


def cmd_sampling(args) -> int:
    engine = Engine(ROOT)
    model = args.weights or engine.default_model()
    tasks = scan_folder(args.data, max_frames=max(args.frames_a, args.frames_b))
    if args.limit:
        tasks = tasks[:args.limit]
    rows = []
    agree_all = total_all = 0
    for task in tasks:
        params = {"model": model, "conf": args.conf, "iou": args.iou,
                  "bubble_filter": True, "size_filter": True,
                  "pad": 4, "heat_threshold": args.heat_threshold}
        det = engine.detect_task(task, params)
        base_path = task.frames[det["base_index"]]
        task.boxes = [Box(x=b[0], y=b[1], w=b[2], h=b[3], score=b[4], source="auto")
                      for b in det["boxes"]]
        if not task.boxes:
            continue
        verdicts: Dict[int, List[Optional[bool]]] = {}
        times: Dict[int, float] = {}
        for count in (args.frames_a, args.frames_b):
            frames, base_index = _subset(task.frames, base_path, count)
            probe = TaskState(bn=task.bn, pn=task.pn, date=task.date, frames=frames)
            probe.boxes = [Box(**{k: getattr(b, k) for k in
                                  ("x", "y", "w", "h", "score", "source", "alive",
                                   "stage", "min_score", "manual")})
                           for b in task.boxes]
            probe.base_index = base_index
            t0 = time.time()
            res = engine.classify_task(probe, params)
            times[count] = time.time() - t0
            verdicts[count] = [r["alive"] for r in res]
        agree = sum(1 for a, b in zip(verdicts[args.frames_a], verdicts[args.frames_b])
                    if a is not None and a == b)
        judged = sum(1 for a in verdicts[args.frames_a] if a is not None)
        agree_all += agree
        total_all += judged
        rows.append({"BN": task.bn, "PN": task.pn, "Date": task.date,
                     "Animals": len(task.boxes), "Judged": judged, "Agree": agree,
                     "SecondsShort": round(times[args.frames_a], 2),
                     "SecondsLong": round(times[args.frames_b], 2)})
    if not rows:
        raise SystemExit("No tasks with detections")
    out = ensure_out(args.out) if args.out.endswith(".csv") else os.path.join(args.out, "sampling.csv")
    write_csv(out, rows, ["BN", "PN", "Date", "Animals", "Judged", "Agree",
                          "SecondsShort", "SecondsLong"])
    print(md_table([f"Frames {args.frames_a}", f"Frames {args.frames_b}",
                    "Animals compared", "Verdict agreement", "Time short (s)",
                    "Time long (s)"],
                   [[args.frames_a, args.frames_b, total_all,
                     f"{(agree_all / total_all * 100) if total_all else 0:.1f}%",
                     f"{sum(r['SecondsShort'] for r in rows):.1f}",
                     f"{sum(r['SecondsLong'] for r in rows):.1f}"]]))


# --------------------------------------------------------------------- edits
def cmd_edits(args) -> int:
    """Summarise review_edits.csv: what the operator changed and how long it took."""
    import statistics

    path = args.log
    if not path and args.data:
        path = os.path.join(args.data, "ReviewOutput", "review_edits.csv")
    if not path:
        raise SystemExit("pass --log review_edits.csv or --data <dataset root>")
    if not os.path.exists(path):
        raise SystemExit(f"no edit log at {path} — review at least one dish-day first")
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("the edit log is empty")

    tasks: Dict[str, Dict[str, object]] = {}
    for row in rows:
        key = f"{row.get('BN', '')}|{row.get('Date', '')}|{row.get('PN', '')}"
        rec = tasks.setdefault(key, {"BN": row.get("BN", ""), "PN": row.get("PN", ""),
                                     "Date": row.get("Date", ""), "delete": 0, "add": 0,
                                     "split": 0, "flip": 0, "classify": 0,
                                     "seconds": 0.0, "animals": 0})
        action = (row.get("Action") or "").strip()
        if action in rec:
            rec[action] = int(rec[action]) + 1
        try:
            rec["seconds"] = float(rec["seconds"]) + float(row.get("Seconds") or 0)
        except ValueError:
            pass
        try:
            rec["animals"] = max(int(rec["animals"]), int(row.get("CountAfter") or 0))
        except ValueError:
            pass

    out_rows = []
    for key, rec in tasks.items():
        touched = int(rec["delete"]) + int(rec["add"]) + int(rec["flip"])
        animals = int(rec["animals"]) or 1
        out_rows.append({"BN": rec["BN"], "PN": rec["PN"], "Date": rec["Date"],
                         "Animals": rec["animals"], "DeletedFalse": rec["delete"],
                         "AddedMissed": rec["add"], "Splits": rec["split"],
                         "VerdictFlips": rec["flip"], "ReviewSeconds": round(rec["seconds"], 1),
                         "TouchedShare": round(touched / animals, 3)})
    out_rows.sort(key=lambda r: (r["BN"], r["Date"], r["PN"]))

    total_sec = sum(r["ReviewSeconds"] for r in out_rows)
    per_task = [r["ReviewSeconds"] for r in out_rows]
    touched_total = sum(r["DeletedFalse"] + r["AddedMissed"] + r["VerdictFlips"] for r in out_rows)
    animals_total = sum(r["Animals"] for r in out_rows) or 1
    print(md_table(["Dish-days", "Deleted FP", "Added FN", "Splits", "Verdict flips",
                    "Animals", "Touched share", "Review time (min)",
                    "Median s / dish-day"],
                   [[len(out_rows),
                     sum(r["DeletedFalse"] for r in out_rows),
                     sum(r["AddedMissed"] for r in out_rows),
                     sum(r["Splits"] for r in out_rows),
                     sum(r["VerdictFlips"] for r in out_rows),
                     animals_total,
                     f"{touched_total / animals_total * 100:.1f}%",
                     f"{total_sec / 60:.1f}",
                     f"{statistics.median(per_task):.1f}"]]))

    out = (ensure_out(args.out) if args.out.endswith(".csv")
           else os.path.join(args.out, "edits.csv"))
    write_csv(out, out_rows, ["BN", "PN", "Date", "Animals", "DeletedFalse", "AddedMissed",
                              "Splits", "VerdictFlips", "ReviewSeconds", "TouchedShare"])
    print(f"\nper dish-day table: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Evaluation utilities for the review tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect", help="frame-level detection precision / recall / F1")
    d.add_argument("--data", required=True, help="dataset root (date folders or batch folders)")
    d.add_argument("--weights", default="", help="ONNX model (default: Assets/Weights/best.onnx)")
    d.add_argument("--gt-dir", default="",
                   help="folder holding reference <frame>.txt files; default: beside the images")
    d.add_argument("--conf", type=float, default=0.5)
    d.add_argument("--iou", type=float, default=0.20)
    d.add_argument("--match-iou", type=float, default=0.5)
    d.add_argument("--max-frames", type=int, default=50)
    d.add_argument("--limit", type=int, default=0, help="only the first N dish-days")
    d.add_argument("--out", default="eval_results/detect.csv")
    d.set_defaults(func=cmd_detect)

    v = sub.add_parser("viability", help="verdict agreement, confusion matrix and kappa")
    v.add_argument("--pred", required=True, help="review_per_worm.csv written by the tool")
    v.add_argument("--gt", required=True, help="reference CSV: image,cx,cy,alive")
    v.add_argument("--radius", type=float, default=25.0, help="centre match radius in px")
    v.add_argument("--out", default="eval_results/viability.csv")
    v.set_defaults(func=cmd_viability)

    g = sub.add_parser("gain", help="how much the manual review step changed the result")
    g.add_argument("--auto", required=True, help="project JSON saved before review")
    g.add_argument("--review", required=True, help="project JSON saved after review")
    g.add_argument("--out", default="eval_results/gain.csv")
    g.set_defaults(func=cmd_gain)

    e = sub.add_parser("edits", help="review_edits.csv summary: changes made and review time")
    e.add_argument("--log", default="", help="review_edits.csv (default: <data>/ReviewOutput)")
    e.add_argument("--data", default="", help="dataset root, used to build the default log path")
    e.add_argument("--out", default="eval_results/edits.csv")
    e.set_defaults(func=cmd_edits)

    a = sub.add_parser("arms", help="automatic / interactive / manual verdict agreement")
    a.add_argument("--review", default="",
                   help="review_per_worm.csv (or its ReviewOutput folder); derives both arms "
                        "from its Alive and AutoAlive columns")
    a.add_argument("--auto", default="", help="per-animal table of the untouched tool")
    a.add_argument("--interactive", default="", help="per-animal table after operator correction")
    a.add_argument("--manual", required=True, help="per-animal table judged entirely by hand (gold)")
    a.add_argument("--radius", type=float, default=25.0, help="centre match radius in px")
    a.add_argument("--out", default="eval_results/arms_summary.csv")
    a.set_defaults(func=cmd_arms)

    s = sub.add_parser("sampling", help="verdict stability versus number of sampled frames")
    s.add_argument("--data", required=True)
    s.add_argument("--weights", default="")
    s.add_argument("--conf", type=float, default=0.5)
    s.add_argument("--iou", type=float, default=0.20)
    s.add_argument("--heat-threshold", type=int, default=12)
    s.add_argument("--frames-a", type=int, default=12)
    s.add_argument("--frames-b", type=int, default=50)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--out", default="eval_results/sampling.csv")
    s.set_defaults(func=cmd_sampling)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

