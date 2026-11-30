# -*- coding: utf-8 -*-
"""Write ID + alive/dead annotated images and extended YOLO labels.

The detections come from ``per_nematode.csv`` produced by ``run_ablation.py``
(method D by default), so the annotated images and the reported survival counts
always describe exactly the same individuals.

Output tree (default ``results/<dataset>/annotations``)::

    images/<BN>/<PN>_<date>.jpg      reference frame with ID + state drawn
    labels/<BN>/<PN>_<date>.txt      <cls> <cx> <cy> <w> <h> <id> <status> [conf]
    annotations.csv                  one row per animal (all metadata)
    classes.txt / dataset.yaml / FORMAT.md

Usage::

    python run_annotate.py --per-nematode results/260116_B1C2D3/per_nematode.csv \
        --root "E:/04.在研项目/4.1线虫" --method C \
        --out results/260116_B1C2D3/annotations
"""
from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List

import pandas as pd

from py_ablation.annotation import (ALIVE, draw, write_format_docs, write_labels)
from py_ablation.vision import imread, imwrite


def image_path(root: str, bn: str, date: str, base_frame: str) -> str | None:
    date_dir = os.path.join(root, bn, date)
    if base_frame:
        p = os.path.join(date_dir, base_frame)
        if os.path.exists(p):
            return p
    # fall back: first image in the date folder (keeps the tool usable on old
    # tables that predate the BaseFrame column)
    if os.path.isdir(date_dir):
        for f in sorted(os.listdir(date_dir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                return os.path.join(date_dir, f)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-nematode", required=True, help="per_nematode.csv")
    ap.add_argument("--root", required=True, help="dataset root (batch folders live here)")
    ap.add_argument("--method", default="C", choices=list("ABC"))
    ap.add_argument("--out", required=True, help="annotation output folder")
    ap.add_argument("--with-conf", action="store_true",
                    help="append the detector confidence as an 8th field")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images")
    args = ap.parse_args()

    df = pd.read_csv(args.per_nematode, encoding="utf-8-sig")
    df = df[df.Method == args.method]
    if df.empty:
        raise SystemExit(f"no rows for method {args.method}")

    out_img = os.path.join(args.out, "images")
    out_lbl = os.path.join(args.out, "labels")
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lbl, exist_ok=True)
    write_format_docs(args.out, args.with_conf)

    index: List[Dict] = []
    groups = list(df.groupby(["BN", "PN", "Date"], sort=True))
    if args.limit:
        groups = groups[:args.limit]

    for i, ((bn, pn, date), g) in enumerate(groups, 1):
        base = str(g.BaseFrame.iloc[0]) if "BaseFrame" in g and pd.notna(g.BaseFrame.iloc[0]) else ""
        src = image_path(args.root, str(bn), str(date), base)
        if src is None:
            print(f"[{i}/{len(groups)}] {bn} {pn} {date}: image missing, skipped")
            continue
        img = imread(src)
        if img is None:
            print(f"[{i}/{len(groups)}] {bn} {pn} {date}: unreadable {src}")
            continue
        h, w = img.shape[:2]

        rows = g.sort_values(["Y", "X"])
        items = []
        for k, (_, r) in enumerate(rows.iterrows(), 1):
            items.append({
                "id": k,
                "cls": 0,
                "x": float(r.X), "y": float(r.Y),
                "w": float(r.W), "h": float(r.H),
                "score": float(r.Score),
                "status": ALIVE if bool(r.alive) else 0,
                "stage": r.get("stage", ""),
                "min_score": float(r.get("min_score", 0) or 0),
            })
            index.append({
                "BN": bn, "PN": pn, "Date": date, "Image": os.path.basename(src),
                "Method": args.method, "ID": k, "Class": 0,
                "X": round(float(r.X), 1), "Y": round(float(r.Y), 1),
                "W": round(float(r.W), 1), "H": round(float(r.H), 1),
                "Score": round(float(r.Score), 4),
                "Status": "alive" if items[-1]["status"] == ALIVE else "dead",
                "StatusValue": items[-1]["status"],
                "Stage": r.get("stage", ""),
                "ImgWidth": w, "ImgHeight": h,
            })

        title = f"{bn} {pn} {date}"
        vis = draw(img, items, title=title, stats={"n": len(items)})
        imwrite(os.path.join(out_img, str(bn), f"{pn}_{date}.jpg"), vis)
        write_labels(os.path.join(out_lbl, str(bn), f"{pn}_{date}.txt"),
                     items, w, h, args.with_conf)
        n_alive = sum(1 for it in items if it["status"] == ALIVE)
        print(f"[{i}/{len(groups)}] {bn} {pn} {date}: {len(items)} boxes "
              f"(alive {n_alive} / dead {len(items) - n_alive})")

    csv_path = os.path.join(args.out, "annotations.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(index[0].keys()) if index else ["BN"])
        writer.writeheader()
        writer.writerows(index)
    print(f"\nwrote {len(index)} annotations -> {args.out}")
    print("  images/  labels/  annotations.csv  FORMAT.md  dataset.yaml  classes.txt")


if __name__ == "__main__":
    main()
