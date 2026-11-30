# -*- coding: utf-8 -*-
"""Create a small, redistributable demo dataset from a recording folder.

The demo keeps only a handful of raw frames per dish so the repository stays small,
while the folder layout and file naming stay exactly the same as in production.

Usage:
    python tools/make_demo.py <source folder with BN_PN_index_date_time.jpg> <dst folder> --dishes A1,B1 --frames 10
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

DERIVED = ("-repaired", "-temp", "saveasforpaper")


def is_raw(path: str) -> bool:
    name = os.path.basename(path).lower()
    return name.endswith(".jpg") and not any(tag in name for tag in DERIVED)


def collect(folder: str, dish: str) -> list:
    files = [f for f in os.listdir(folder)
             if is_raw(f) and f"_{dish}_" in f]
    return sorted(os.path.join(folder, f) for f in files)


def pick(paths: list, count: int) -> list:
    if not paths:
        return []
    if len(paths) <= count:
        return list(paths)
    step = (len(paths) - 1) / (count - 1)
    idx = sorted({int(round(i * step)) for i in range(count)})
    return [paths[i] for i in idx]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="folder holding the raw images of one date")
    ap.add_argument("dest", help="demo root (a date subfolder is created inside)")
    ap.add_argument("--dishes", default="A1", help="comma separated dish IDs, e.g. A1,B1")
    ap.add_argument("--frames", type=int, default=10, help="frames kept per dish")
    ap.add_argument("--date", default=None, help="date folder name (default: source folder name)")
    args = ap.parse_args()

    date = args.date or os.path.basename(os.path.normpath(args.source))
    out_dir = os.path.join(args.dest, date)
    os.makedirs(out_dir, exist_ok=True)

    total = 0
    for dish in [d.strip() for d in args.dishes.split(",") if d.strip()]:
        frames = pick(collect(args.source, dish), args.frames)
        if not frames:
            print(f"[warn] no raw frames found for dish {dish}")
            continue
        for src in frames:
            shutil.copy2(src, out_dir)
            total += 1
            txt = os.path.splitext(src)[0] + ".txt"
            if os.path.exists(txt):
                shutil.copy2(txt, out_dir)
        print(f"{dish}: {len(frames)} frames")
    size = sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir))
    print(f"copied {total} images -> {out_dir} ({size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
