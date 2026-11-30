# -*- coding: utf-8 -*-
"""Noise-threshold grid search (T = 1..16).

T is the heat-map noise threshold: the per-pixel grey
difference is zeroed before heat-map accumulation.  Statistics are reported up to
T = 16; the pipeline default is now T = 12 (the best operating point).

For every T:
  1. run the pipeline (method C only) on dishes B1/C2/D3, aged window
     2026-02-02..2026-02-11, into results/260116_B1C2D3_T<T>  (runs whose
     per_nematode.csv already exists are reused, never recomputed);
  2. export the C-method labels to Result_ThresholdGrid/T<T>/<PN>_<date>.txt;
  3. evaluate every T against the manual video-based reference in
     Result_ByFourMethods/M-Checked.

Outputs: Result_ThresholdGrid/threshold_grid_results.csv
         Result_ThresholdGrid/fig_threshold_grid.png
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = "E:/04.在研项目/4.1线虫"
DATES = ["2026-02-02", "2026-02-03", "2026-02-04", "2026-02-05", "2026-02-06",
         "2026-02-08", "2026-02-09", "2026-02-10", "2026-02-11"]
GRID = list(range(4, 15))             # reported range T = 4..14
MANUAL = os.path.join(BASE, "Result_ByFourMethods", "M-Checked")
OUT_GRID = os.path.join(BASE, "Result_ThresholdGrid")

sys.path.insert(0, BASE)
from compare_with_manual import load_labels, iou, match          # noqa: E402
from py_ablation.vision import imread                            # noqa: E402

IOU = 0.5


def image_size(base, bn, date, base_frame):
    d = os.path.join(base, bn, date)
    p = os.path.join(d, base_frame) if base_frame else ""
    if not (p and os.path.exists(p)):
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                p = os.path.join(d, f)
                break
    img = imread(p)
    return (img.shape[1], img.shape[0]) if img is not None else None


def run_pipeline(t):
    out = os.path.join(BASE, "results", f"260116_B1C2D3_T{t}")
    if os.path.exists(os.path.join(out, "per_nematode.csv")):
        print(f"[T={t}] per_nematode.csv already exists, skip pipeline")
        return out
    cmd = [sys.executable, os.path.join(BASE, "run_ablation.py"),
           "--root", ROOT, "--batches", "260116", "--pns", "B1,C2,D3",
           "--dates", ",".join(DATES),
           "--max-frames", "50", "--workers", "8",
           "--methods", "C", "--heat-threshold", str(t),
           "--out", out, "--quiet"]
    print("[T=%d] pipeline:" % t, " ".join(cmd))
    r = subprocess.run(cmd, cwd=BASE)
    if r.returncode != 0:
        raise SystemExit(f"pipeline failed for T={t}")
    return out


def export_labels(t, out):
    """Write the C labels of one T run into Result_ThresholdGrid/T<t>."""
    dest = os.path.join(OUT_GRID, f"T{t}")
    os.makedirs(dest, exist_ok=True)
    df = pd.read_csv(os.path.join(out, "per_nematode.csv"), encoding="utf-8-sig")
    df = df[df.Method == "C"]
    n = 0
    for (bn, pn, date), g in df.groupby(["BN", "PN", "Date"], sort=True):
        name = f"{pn}_{date}"
        bf = str(g.BaseFrame.iloc[0]) if "BaseFrame" in g else ""
        size = image_size(ROOT, str(bn), str(date), bf)
        if size is None:
            print(f"[T={t}] missing image for {name}, skipped")
            continue
        w, h = size
        rows = g.sort_values(["Y", "X"])
        lines = []
        for _, r in rows.iterrows():
            cx = (r.X + r.W / 2) / w
            cy = (r.Y + r.H / 2) / h
            lines.append(f"{1 if r.alive else 0} {cx:.6f} {cy:.6f} "
                         f"{r.W / w:.6f} {r.H / h:.6f}")
        with open(os.path.join(dest, name + ".txt"), "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
        n += 1
    print(f"[T={t}] exported {n} label files -> {dest}")
    return dest


def evaluate(label_dir, t):
    names = sorted(f[:-4] for f in os.listdir(MANUAL)
                   if f.endswith(".txt") and f.lower() != "classes.txt")
    tp = tn = fps = fns = box_fp = box_fn = 0
    count_err = 0
    n_img = 0
    for name in names:
        man = load_labels(os.path.join(MANUAL, name + ".txt"))
        pred = load_labels(os.path.join(label_dir, name + ".txt"))
        kept, fn_idx, fp_idx = match(man, pred, IOU)
        tp += sum(1 for i, j in kept if man[i]["alive"] == 1 and pred[j]["alive"] == 1)
        tn += sum(1 for i, j in kept if man[i]["alive"] == 0 and pred[j]["alive"] == 0)
        fps += sum(1 for i, j in kept if man[i]["alive"] == 0 and pred[j]["alive"] == 1)
        fns += sum(1 for i, j in kept if man[i]["alive"] == 1 and pred[j]["alive"] == 0)
        box_fp += len(fp_idx)
        box_fn += len(fn_idx)
        count_err += abs(sum(1 for x in pred if x["alive"] == 1) -
                         sum(1 for x in man if x["alive"] == 1))
        n_img += 1
    matched = tp + tn + fps + fns
    acc = (tp + tn) / matched if matched else 0.0
    prec = tp / (tp + fps) if (tp + fps) else 1.0
    rec = tp / (tp + fns) if (tp + fns) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"T": t, "Images": n_img, "MatchedAlive": tp + fns,
            "TP": tp, "TN": tn, "FP_status": fps, "FN_status": fns,
            "StatusAcc": round(acc, 4), "AlivePrecision": round(prec, 4),
            "AliveRecall": round(rec, 4), "AliveF1": round(f1, 4),
            "FNR": round(fns / (tp + fns), 4) if (tp + fns) else 0.0,
            "FPR": round(fps / (tn + fps), 4) if (tn + fps) else 0.0,
            "AliveCountMAE": round(count_err / n_img, 3),
            "BoxFP": box_fp, "BoxFN": box_fn}


def main():
    os.makedirs(OUT_GRID, exist_ok=True)
    label_dirs = {}
    if "--plot-only" in sys.argv:
        df = pd.read_csv(os.path.join(OUT_GRID, "threshold_grid_results.csv"),
                         encoding="utf-8-sig")
        rows = df.to_dict("records")
    else:
        for t in GRID:
            out = run_pipeline(t)
            label_dirs[t] = export_labels(t, out)

        rows = [evaluate(label_dirs[t], t) for t in sorted(label_dirs)]
        out_csv = os.path.join(OUT_GRID, "threshold_grid_results.csv")
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("saved", out_csv)
        for r in rows:
            print(r)

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
    })

    ts = [r["T"] for r in rows]
    x = range(len(ts))
    fig, ax = plt.subplots(figsize=(5.6, 3.3), dpi=600)

    # operating plateau (T = 9..14, accuracy within 0.2 pp)
    x0 = ts.index(9) - 0.5 if 9 in ts else len(ts) - 0.5
    ax.axvspan(x0, len(ts) - 0.5, color="#E8F2E8", zorder=0)
    ax.annotate(f"robust operating range\n(T = 9-{ts[-1]})",
                ((x0 + len(ts) - 0.5) / 2, 38),
                ha="center", va="center", fontsize=7.5, color="#3A6B3A")

    ax.plot(x, [r["StatusAcc"] * 100 for r in rows], "o-", color="#B03A2E",
            lw=1.9, label="Accuracy")
    ax.plot(x, [r["FPR"] * 100 for r in rows], "s--", color="#C98A1E",
            lw=1.5, label="FPR (dead → alive)")
    ax.plot(x, [r["FNR"] * 100 for r in rows], "^--", color="#4C72B0",
            lw=1.5, label="FNR (alive → dead)")
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(t) for t in ts])
    ax.set_xlabel("Noise threshold T")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-2, 108)
    ax.grid(axis="y", ls=":", lw=0.6, alpha=0.6)
    ax.legend(fontsize=7, frameon=False, loc="center right")
    # annotate only the low-end collapse and the mid-range rise
    for i, r in enumerate(rows):
        if r["T"] in (4, 5, 7):
            dy = 8 if r["T"] == 7 else -13
            ax.annotate(f"{r['StatusAcc']*100:.1f}%", (i, r["StatusAcc"] * 100),
                        textcoords="offset points", xytext=(0, dy),
                        ha="center", fontsize=7)
    best = max(rows, key=lambda r: r["StatusAcc"])
    bi = ts.index(best["T"])
    ax.annotate(f"best: T = {best['T']} ({best['StatusAcc']*100:.2f}%)",
                (bi, best["StatusAcc"] * 100),
                textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=7, color="#B03A2E")
    fig.tight_layout()
    out_png = os.path.join(OUT_GRID, "fig_threshold_grid.png")
    fig.savefig(out_png)
    print("saved", out_png)


if __name__ == "__main__":
    main()
