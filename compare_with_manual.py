# -*- coding: utf-8 -*-
"""Compare the automatic viability labels (A/B/D) against the manual ones (M).

Both sides use the same 5-column format ``<status> cx cy w h`` (1 = alive,
0 = dead).  Boxes are matched by IoU, so the manual file may add, delete or
re-order boxes freely.

Outputs (next to the label folders)::

    compare_by_image.csv   one row per image and method
    compare_summary.csv    per-method totals

Usage::

    python compare_with_manual.py --root Result_ByFourMethods --methods A,B,C
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Tuple

DEFAULT_IOU = 0.5


def load_labels(path: str) -> List[Dict]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            f = line.strip().split()
            if len(f) < 5:
                continue
            try:
                status = int(float(f[0]))
                cx, cy, w, h = (float(v) for v in f[1:5])
            except ValueError:
                continue
            out.append({"line": i, "alive": 1 if status == 1 else 0,
                        "cx": cx, "cy": cy, "w": w, "h": h,
                        "id": int(f[5]) if len(f) > 5 else i})
    return out


def iou(a: Dict, b: Dict) -> float:
    ax1, ay1 = a["cx"] - a["w"] / 2, a["cy"] - a["h"] / 2
    ax2, ay2 = a["cx"] + a["w"] / 2, a["cy"] + a["h"] / 2
    bx1, by1 = b["cx"] - b["w"] / 2, b["cy"] - b["h"] / 2
    bx2, by2 = b["cx"] + b["w"] / 2, b["cy"] + b["h"] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def match(manual: List[Dict], pred: List[Dict], thr: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Greedy IoU matching, highest overlap first."""
    pairs = []
    for i, m in enumerate(manual):
        for j, p in enumerate(pred):
            v = iou(m, p)
            if v >= thr:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_m, used_p, kept = set(), set(), []
    for v, i, j in pairs:
        if i in used_m or j in used_p:
            continue
        used_m.add(i)
        used_p.add(j)
        kept.append((i, j))
    fn = [i for i in range(len(manual)) if i not in used_m]
    fp = [j for j in range(len(pred)) if j not in used_p]
    return kept, fn, fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="Result_ByFourMethods")
    ap.add_argument("--manual", default="M", help="folder with the manual labels")
    ap.add_argument("--methods", default="A,B,C")
    ap.add_argument("--iou", type=float, default=DEFAULT_IOU)
    args = ap.parse_args()

    methods = [m.strip().upper() for m in args.methods.split(",") if m.strip()]
    man_dir = os.path.join(args.root, args.manual)
    names = sorted(f[:-4] for f in os.listdir(man_dir)
                   if f.endswith(".txt") and f.lower() != "classes.txt")
    if not names:
        raise SystemExit(f"no manual labels in {man_dir}")

    rows = []
    for name in names:
        manual = load_labels(os.path.join(man_dir, name + ".txt"))
        for m in methods:
            pred = load_labels(os.path.join(args.root, m, name + ".txt"))
            kept, fn, fp = match(manual, pred, args.iou)

            tp = sum(1 for i, j in kept if manual[i]["alive"] == 1 and pred[j]["alive"] == 1)
            tn = sum(1 for i, j in kept if manual[i]["alive"] == 0 and pred[j]["alive"] == 0)
            fp_status = sum(1 for i, j in kept if manual[i]["alive"] == 0 and pred[j]["alive"] == 1)
            fn_status = sum(1 for i, j in kept if manual[i]["alive"] == 1 and pred[j]["alive"] == 0)
            n_man_alive = sum(1 for x in manual if x["alive"] == 1)
            n_pred_alive = sum(1 for x in pred if x["alive"] == 1)
            acc = (tp + tn) / len(kept) if kept else 0.0
            prec = tp / (tp + fp_status) if (tp + fp_status) else 1.0
            rec = tp / (tp + fn_status) if (tp + fn_status) else 1.0
            rows.append({
                "Image": name, "Method": m,
                "ManualN": len(manual), "ManualAlive": n_man_alive,
                "PredN": len(pred), "PredAlive": n_pred_alive,
                "Matched": len(kept), "BoxFP": len(fp), "BoxFN": len(fn),
                "TP": tp, "TN": tn, "FP_status": fp_status, "FN_status": fn_status,
                "StatusCorrect": tp + tn,
                "StatusAcc": round(acc, 4),
                "AlivePrecision": round(prec, 4),
                "AliveRecall": round(rec, 4),
                "AliveF1": round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0,
                "AliveCountErr": n_pred_alive - n_man_alive,
            })

    out_by_img = os.path.join(args.root, "compare_by_image.csv")
    with open(out_by_img, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for m in methods:
        rs = [r for r in rows if r["Method"] == m]
        n = len(rs)
        if not n:
            continue
        tp = sum(r["TP"] for r in rs)
        tn = sum(r["TN"] for r in rs)
        fps = sum(r["FP_status"] for r in rs)
        fns = sum(r["FN_status"] for r in rs)
        matched = tp + tn + fps + fns
        prec = tp / (tp + fps) if (tp + fps) else 1.0
        rec = tp / (tp + fns) if (tp + fns) else 1.0
        summary.append({
            "Method": m, "Images": n,
            "ManualN": sum(r["ManualN"] for r in rs),
            "PredN": sum(r["PredN"] for r in rs),
            "StatusAcc": round((tp + tn) / matched, 4) if matched else 0,
            "AlivePrecision": round(prec, 4),
            "AliveRecall": round(rec, 4),
            "AliveF1": round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0,
            "AliveCountMAE": round(sum(abs(r["AliveCountErr"]) for r in rs) / n, 3),
            "BoxFP_total": sum(r["BoxFP"] for r in rs),
            "BoxFN_total": sum(r["BoxFN"] for r in rs),
        })
    out_sum = os.path.join(args.root, "compare_summary.csv")
    with open(out_sum, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"manual labels: {len(names)} images in {man_dir}")
    print(f"saved {out_by_img}\nsaved {out_sum}\n")
    hdr = f"{'Method':6} {'Images':>6} {'StatusAcc':>10} {'AliveP':>8} {'AliveR':>8} {'AliveF1':>8} {'CntMAE':>7}"
    print(hdr)
    for r in summary:
        print(f"{r['Method']:6} {r['Images']:6d} {r['StatusAcc']:10.4f} "
              f"{r['AlivePrecision']:8.4f} {r['AliveRecall']:8.4f} "
              f"{r['AliveF1']:8.4f} {r['AliveCountMAE']:7.3f}")


if __name__ == "__main__":
    main()
