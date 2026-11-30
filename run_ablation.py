# -*- coding: utf-8 -*-
"""Command line entry point for the A/B/C survival-count ablation.

Examples
--------
Smoke test on the small batch (9 days, ~10 frames/day)::

    python run_ablation.py --root "E:/04.在研项目/4.1线虫" --batches 260919 \
        --out results/260919

Sampled run on the large batch (50 frames per day and column)::

    python run_ablation.py --root "E:/04.在研项目/4.1线虫" --batches 260116 \
        --max-frames 50 --out results/260116
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from py_ablation.dataset import scan_dataset
from py_ablation.detector import YoloOnnxDetector
from py_ablation.pipeline import Config, run

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(PROJECT_ROOT, "Assets", "Weights", "best.onnx")


def _split(value):
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser():
    p = argparse.ArgumentParser(
        description="Nematode survival-count ablation (A simple differencing / "
                    "B template only / C full proposed).")
    p.add_argument("--root", required=True,
                   help="dataset root containing <BN>/<yyyy-MM-dd>/ folders")
    p.add_argument("--batches", default=None,
                   help="comma separated batch names, e.g. 260116 or 260919,260116")
    p.add_argument("--pns", default=None,
                   help="comma separated column names to restrict (e.g. A1,B1)")
    p.add_argument("--dates", default=None,
                   help="comma separated dates (yyyy-MM-dd) to restrict")
    p.add_argument("--max-frames", type=int, default=50,
                   help="evenly sample at most N frames per day and column (0 = all)")
    p.add_argument("--min-frames", type=int, default=2,
                   help="skip day/column groups with fewer frames")
    p.add_argument("--model", default=DEFAULT_MODEL, help="ONNX weight path")
    p.add_argument("--conf", type=float, default=0.5, help="detection confidence")
    p.add_argument("--iou", type=float, default=0.20, help="NMS IoU")
    p.add_argument("--pad", type=int, default=4, help="crop padding in pixels")
    p.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results"),
                   help="output directory")
    p.add_argument("--save-annotated", action="store_true",
                   help="also write the annotated reference frame per day")
    p.add_argument("--no-bubble-filter", action="store_true",
                   help="disable the near-square bubble rejection")
    p.add_argument("--no-size-filter", action="store_true",
                   help="disable the 2x-mean size outlier rejection")
    p.add_argument("--correct", choices=["none", "isotonic", "monotone", "peak", "readdb"],
                   default="isotonic",
                   help="post-hoc correction of the daily series: isotonic/monotone = "
                        "non-increasing least-squares fit (PAVA, default); peak = "
                        "ReadDB-style peak removal; readdb = peak + Base/Mid plateau "
                        "semantics")
    p.add_argument("--base", default="", help="Base date (yyyy-MM-dd) for --correct readdb")
    p.add_argument("--mid", default="", help="Mid date (yyyy-MM-dd) for --correct readdb")
    p.add_argument("--limit", type=int, default=0,
                   help="process only the first N day/column groups (debug)")
    p.add_argument("--methods", default="A,B,C",
                   help="ablation variants to run, comma separated (default A,B,C; "
                        "C = full proposed method)")
    p.add_argument("--no-unified-base", action="store_true",
                   help="give A its own first-frame reference instead of the shared "
                        "max-count base frame (old paired design)")
    p.add_argument("--heat-threshold", type=int, default=12,
                   help="noise threshold T: zeroing level for "
                        "per-pixel grey differences before heat-map accumulation "
                        "(affects the heat-map stages of the full method C)")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel worker processes (0/1 = serial)")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    if not os.path.exists(args.model):
        print(f"model not found: {args.model}", file=sys.stderr)
        return 2

    tasks = scan_dataset(
        args.root,
        batches=_split(args.batches),
        pns=_split(args.pns),
        dates=_split(args.dates),
        max_frames=args.max_frames,
        min_frames=args.min_frames,
    )
    if args.limit:
        tasks = tasks[:args.limit]

    if not tasks:
        print("no frame groups found — check --root / --batches / --pns", file=sys.stderr)
        return 1

    total_frames = sum(len(t.frames) for t in tasks)
    print(f"{len(tasks)} day/column groups, {total_frames} sampled frames, "
          f"model={os.path.basename(args.model)}")

    detector = YoloOnnxDetector(args.model, conf=args.conf, iou=args.iou)
    cfg = Config(
        pad_w=args.pad,
        pad_h=args.pad,
        bubble_filter=not args.no_bubble_filter,
        size_filter=not args.no_size_filter,
        save_annotated=args.save_annotated,
        verbose=not args.quiet,
        correct=args.correct,
        base_date=args.base,
        mid_date=args.mid,
        methods=args.methods,
        unified_base=not args.no_unified_base,
        heat_threshold=args.heat_threshold,
    )

    started = time.time()
    run(tasks, detector, cfg, args.out,
        workers=args.workers, model_path=args.model, conf=args.conf, iou=args.iou)
    print(f"done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

