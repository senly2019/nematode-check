# -*- coding: utf-8 -*-
"""Export the 27-frame manual reference (M-Checked) into reference_data/ and the prediction CSVs."""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from py_ablation.vision import imread


def frame_map(src):
    d = {}
    with open(os.path.join(src, "labels_index.csv"), encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            d[(row["PN"], row["Date"])] = row["SourceFrame"]
    return d


def read_labels(path):
    out = []
    for line in open(path, encoding="utf-8"):
        f = line.split()
        if len(f) < 5:
            continue
        out.append((1 if int(float(f[0])) == 1 else 0, *map(float, f[1:5])))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="Result_ByFourMethods", help="folder with M/, M-Checked/, C/, labels_index.csv")
    ap.add_argument("--out", default="reference_data", help="output reference folder")
    ap.add_argument("--pred-out", default=os.path.join("reference_data", "predictions"), help="where to write pred_A/B/C.csv")
    args = ap.parse_args(argv)

    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out)
    frames = frame_map(src)
    boxes_dir = os.path.join(out, "boxes")
    os.makedirs(boxes_dir, exist_ok=True)
    os.makedirs(os.path.abspath(args.pred_out), exist_ok=True)

    gt_rows, n_frames = [], 0
    for name in sorted(os.listdir(os.path.join(src, "M-Checked"))):
        if not name.endswith(".txt") or "_" not in name:
            continue
        pn, date = name[:-4].split("_", 1)
        frame = frames[(pn, date)]
        img = imread(os.path.join(src, "M", name[:-4] + ".jpg"))
        H, W = img.shape[:2]
        lines = []
        for alive, cx, cy, w, h in read_labels(os.path.join(src, "M-Checked", name)):
            lines.append("%.2f %.2f %.2f %.2f" % ((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H))
            gt_rows.append((frame, "%.2f" % (cx * W), "%.2f" % (cy * H), alive))
        with open(os.path.join(boxes_dir, frame[:-4] + ".txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        n_frames += 1

    with open(os.path.join(out, "verdicts.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "cx", "cy", "alive"])
        w.writerows(gt_rows)

    for method in ("A", "B", "C"):
        rows = []
        for name in sorted(os.listdir(os.path.join(src, method))):
            if not name.endswith(".txt") or "_" not in name:
                continue
            pn, date = name[:-4].split("_", 1)
            frame = frames[(pn, date)]
            img = imread(os.path.join(src, "M", name[:-4] + ".jpg"))
            H, W = img.shape[:2]
            for alive, cx, cy, w, h in read_labels(os.path.join(src, method, name)):
                rows.append({"BaseFrame": frame, "X": "%.2f" % ((cx - w / 2) * W),
                             "Y": "%.2f" % ((cy - h / 2) * H), "W": "%.2f" % (w * W),
                             "H": "%.2f" % (h * H), "Alive": alive, "Stage": "auto"})
        path = os.path.join(os.path.abspath(args.pred_out), f"pred_{method}.csv")
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["BaseFrame", "X", "Y", "W", "H", "Alive", "Stage"])
            w.writeheader()
            w.writerows(rows)
        print(f"{method}: {len(rows)} boxes -> {path}")

    print(f"reference: {n_frames} frames, {len(gt_rows)} animals -> {boxes_dir}, verdicts.csv")


if __name__ == "__main__":
    main()

