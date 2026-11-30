# -*- coding: utf-8 -*-
"""Export the per-method viability labels into ``Result_ByFourMethods``.

Layout (all three variants share the same base image - the frame with the most
detected animals, i.e. "the best image of the dish")::

    Result_ByFourMethods/
      A/<PN>_<date>.txt        simple frame differencing
      B/<PN>_<date>.txt        template matching only
      C/<PN>_<date>.txt        full proposed method
      M/<PN>_<date>.jpg        base image (max-count frame)
      M/<PN>_<date>.txt        C's labels, for manual proof-reading
      preview/<PN>_<date>.jpg  base image with ID + alive/dead drawn (C)
      README.md
      labels_index.csv

Label file (one line per animal)::

    <status> <cx> <cy> <w> <h> [<id>]

``status`` 1 = alive, 0 = dead - this is the FIRST column, unlike the generic
YOLO nematode labels where the first column is the class id.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from typing import Dict, List

import pandas as pd

from py_ablation.annotation import ALIVE, draw
from py_ablation.vision import imread, imwrite


def image_path(root: str, bn: str, date: str, base_frame: str) -> str | None:
    date_dir = os.path.join(root, bn, date)
    if base_frame:
        p = os.path.join(date_dir, base_frame)
        if os.path.exists(p):
            return p
    if os.path.isdir(date_dir):
        for f in sorted(os.listdir(date_dir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                return os.path.join(date_dir, f)
    return None


def video_path(root: str, bn: str, pn: str, date: str) -> str | None:
    """The recording of that dish/day, e.g. ``260116_B1_0000_20260116_165138.avi``."""
    batch_dir = os.path.join(root, bn)
    if not os.path.isdir(batch_dir):
        return None
    stamp = date.replace("-", "")
    cands = sorted(f for f in os.listdir(batch_dir)
                   if f.lower().endswith((".avi", ".mp4", ".mov"))
                   and f.startswith(f"{bn}_{pn}_") and f"_{stamp}_" in f)
    return os.path.join(batch_dir, cands[0]) if cands else None


def label_line(item: Dict, w: int, h: int, with_id: bool) -> str:
    cx = (item["x"] + item["w"] / 2) / w
    cy = (item["y"] + item["h"] / 2) / h
    parts = [f"{item['status']}", f"{cx:.6f}", f"{cy:.6f}",
             f"{item['w'] / w:.6f}", f"{item['h'] / h:.6f}"]
    if with_id:
        parts.append(f"{item['id']}")
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-nematode", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="Result_ByFourMethods")
    ap.add_argument("--methods", default="A,B,C")
    ap.add_argument("--base-method", default="C",
                    help="method whose labels are copied into M for proof-reading")
    ap.add_argument("--with-id", action="store_true",
                    help="append the instance id as a 6th column")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--no-video", action="store_true",
                    help="do not copy the dish/day recording into M")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.per_nematode, encoding="utf-8-sig")
    methods = [m.strip().upper() for m in args.methods.split(",") if m.strip()]

    for m in methods:
        os.makedirs(os.path.join(args.out, m), exist_ok=True)
    os.makedirs(os.path.join(args.out, "M"), exist_ok=True)
    if not args.no_preview:
        os.makedirs(os.path.join(args.out, "preview"), exist_ok=True)

    index: List[Dict] = []
    groups = list(df.groupby(["BN", "PN", "Date"], sort=True))
    if args.limit:
        groups = groups[:args.limit]

    base_frames = {}
    for i, ((bn, pn, date), g_all) in enumerate(groups, 1):
        name = f"{pn}_{date}"
        stats = []
        base_img = None
        for m in methods:
            g = g_all[g_all.Method == m]
            if g.empty:
                stats.append(f"{m}:0")
                continue
            bf = (str(g.BaseFrame.iloc[0])
                  if "BaseFrame" in g and pd.notna(g.BaseFrame.iloc[0]) else "")
            if base_img is None:
                src = image_path(args.root, str(bn), str(date), bf)
                if src is None:
                    print(f"[{i}/{len(groups)}] {bn} {pn} {date}: image missing")
                    continue
                base_img = imread(src)
                if base_img is None:
                    print(f"[{i}/{len(groups)}] {bn} {pn} {date}: unreadable {src}")
                    continue
                base_frames[name] = os.path.basename(src)
                imwrite(os.path.join(args.out, "M", f"{name}.jpg"), base_img)
                if not args.no_video:
                    vsrc = video_path(args.root, str(bn), str(pn), str(date))
                    if vsrc:
                        shutil.copy2(vsrc, os.path.join(args.out, "M", f"{name}.avi"))
                        stats.append("video")
                    else:
                        stats.append("no-video")
            h, w = base_img.shape[:2]

            rows = g.sort_values(["Y", "X"])
            items = []
            for k, (_, r) in enumerate(rows.iterrows(), 1):
                alive = bool(r.alive)
                items.append({"id": k, "x": float(r.X), "y": float(r.Y),
                              "w": float(r.W), "h": float(r.H),
                              "score": float(r.Score),
                              "status": ALIVE if alive else 0})
                index.append({
                    "Method": m, "BN": bn, "PN": pn, "Date": date,
                    "LabelFile": f"{m}/{name}.txt",
                    "BaseImage": f"M/{name}.jpg",
                    "SourceFrame": base_frames[name],
                    "ID": k, "Status": "alive" if alive else "dead",
                    "StatusValue": ALIVE if alive else 0,
                    "X": round(float(r.X), 1), "Y": round(float(r.Y), 1),
                    "W": round(float(r.W), 1), "H": round(float(r.H), 1),
                    "Score": round(float(r.Score), 4),
                })

            lp = os.path.join(args.out, m, f"{name}.txt")
            with open(lp, "w", encoding="utf-8", newline="\n") as fh:
                for it in items:
                    fh.write(label_line(it, w, h, args.with_id) + "\n")

            if m == args.base_method:
                # identical copy in M, so the proof-reader works on the same file
                with open(os.path.join(args.out, "M", f"{name}.txt"),
                          "w", encoding="utf-8", newline="\n") as fh:
                    for it in items:
                        fh.write(label_line(it, w, h, args.with_id) + "\n")
                if not args.no_preview:
                    vis = draw(base_img, items, title=f"{bn} {pn} {date}  [C]",
                               stats={"n": len(items)})
                    imwrite(os.path.join(args.out, "preview", f"{name}.jpg"), vis)

            n_alive = sum(1 for it in items if it["status"] == ALIVE)
            stats.append(f"{m}:{len(items)}(a{n_alive}/d{len(items) - n_alive})")
        print(f"[{i}/{len(groups)}] {bn} {pn} {date}: " + "  ".join(stats))

    with open(os.path.join(args.out, "labels_index.csv"), "w", newline="",
              encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(index[0].keys()))
        writer.writeheader()
        writer.writerows(index)

    write_readme(args.out, methods, args.with_id, args.base_method)
    print(f"\n{len(index)} labels -> {args.out}")
    for m in methods:
        print(f"  {m}/  {len(os.listdir(os.path.join(args.out, m)))} txt")
    print(f"  M/  {len(os.listdir(os.path.join(args.out, 'M')))} files (jpg + txt)")


def write_readme(out: str, methods: List[str], with_id: bool, base_method: str):
    txt = f"""# Result_ByFourMethods

两步走的**第一步**产物：各方法自动判定的死活状态标注，全部基于**同一张基准图**
（当天检出线虫数量最多的那一帧，即“最好的一张图”）。

```
A/        <PN>_<date>.txt            简单帧差法
B/        <PN>_<date>.txt            仅模板匹配
C/        <PN>_<date>.txt            本文方法
M/        <PN>_<date>.jpg + .txt     基准图 + {base_method} 的标注（人工校对用）
          <PN>_<date>.avi            当天的原始录像（可播放核对活动状态）
preview/  <PN>_<date>.jpg            基准图叠加 ID 与死活（绿=活，红=死），仅供查看
labels_index.csv                     所有框的汇总（坐标/状态/置信度）
```

三个方法用同一张输入图、同一批检测框，**唯一差别是死活判定规则**，
因此差异可以直接归因于方法本身。

## 标注文件格式

每张图一个 `.txt`，每行一只虫：

```
<status> <cx> <cy> <w> <h>{' <id>' if with_id else ''}
```

| 列 | 含义 |
|---|---|
| `status` | **第一列：1 = 活，0 = 死**（通用 YOLO 第一列是类别号，这里改成了死活状态） |
| `cx, cy` | 框中心，按基准图宽高归一化（0~1） |
| `w, h` | 框宽高，归一化 |
{'| `id` | 图内实例编号 1..N（左上→右下） |' if with_id else ''}

---

# 调用示例

环境：Windows + Anaconda，`D:\\ProgramData\\anaconda3\\python.exe`
（依赖 numpy / opencv-python / onnxruntime / pandas / matplotlib）。
以下命令均在项目根目录 `F:\\AIProjects\\NematodeCheck\\NematodeCheck` 下执行，
把 `python` 换成 `D:/ProgramData/anaconda3/python.exe` 即可。

## 1. 跑消融（A / B / C），得到每皿每天的存活/死亡统计

```bat
python run_ablation.py ^
  --root "E:/04.在研项目/4.1线虫" ^
  --batches 260116 --pns B1,C2,D3 ^
  --max-frames 50 --workers 8 ^
  --methods A,B,C --correct isotonic ^
  --out results/260116_B1C2D3
```

产出：`results/260116_B1C2D3/` 下的 `survival_counts_long.csv`、
`survival_counts_corrected.csv`、`per_nematode.csv`（逐虫明细）。

常用开关：`--dates 2026-02-02,2026-02-05` 限定日期；`--no-unified-base`
让 A 用首帧参考；`--correct none` 关闭单调修正。

## 2. 导出本目录（标注 + 基准图 + 视频）

```bat
python export_annotations.py ^
  --per-nematode results/260116_B1C2D3/per_nematode.csv ^
  --root "E:/04.在研项目/4.1线虫" ^
  --out Result_ByFourMethods --methods A,B,C --base-method C
```

加 `--with-id` 会在每行追加第 6 列实例编号；`--no-video` 不复制录像。

## 3. 生成带 ID / 死活的标注图（可选）

```bat
python run_annotate.py ^
  --per-nematode results/260116_B1C2D3/per_nematode.csv ^
  --root "E:/04.在研项目/4.1线虫" ^
  --method C --out results/260116_B1C2D3/annotations
```

## 4. 统计与作图

```bat
python analyze_results.py                          :: 全周期指标 + fig_ablation.png
python window_stats.py --start 2026-02-02 --end 2026-02-11   :: 任意时间窗
```

## 5. 人工标注完成后：自动标注 vs 金标准

```bat
python compare_with_manual.py --root Result_ByFourMethods --methods A,B,C
```

产出 `compare_summary.csv`（每方法：状态准确率 / 活虫查准查全 F1 / 存活数 MAE）
和 `compare_by_image.csv`（逐图明细）。

---

# Python 调用示例

## 读取一个标注文件

```python
import os

def load_labels(path):
    \"\"\"返回 [{{'alive': 1/0, 'cx','cy','w','h'}}]，坐标为归一化值。\"\"\"
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            f = line.split()
            if len(f) < 5:
                continue
            status = int(float(f[0]))
            cx, cy, w, h = map(float, f[1:5])
            out.append(dict(alive=1 if status == 1 else 0,
                            cx=cx, cy=cy, w=w, h=h))
    return out

items = load_labels("Result_ByFourMethods/C/B1_2026-01-16.txt")
print(len(items), "animals,", sum(i["alive"] for i in items), "alive")
```

## 转成像素坐标并画到图上

```python
import cv2
import numpy as np

def imread_u(path):                       # 中文路径必须这样读
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

img = imread_u("Result_ByFourMethods/M/B1_2026-01-16.jpg")
H, W = img.shape[:2]
for it in items:
    x = int((it["cx"] - it["w"] / 2) * W)
    y = int((it["cy"] - it["h"] / 2) * H)
    w = int(it["w"] * W)
    h = int(it["h"] * H)
    color = (0, 200, 0) if it["alive"] else (0, 0, 220)   # BGR: 绿活 / 红死
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
cv2.imwrite("check.jpg", img)
```

## 批量读成一张表（pandas）

```python
import glob
import os
import pandas as pd

rows = []
for m in ["A", "B", "C"]:
    for path in glob.glob(f"Result_ByFourMethods/{{m}}/*.txt"):
        name = os.path.basename(path)[:-4]
        pn, date = name.split("_", 1)
        for k, it in enumerate(load_labels(path), 1):
            rows.append(dict(Method=m, PN=pn, Date=date, ID=k, **it))
df = pd.DataFrame(rows)
print(df.groupby(["Method", "Date"]).alive.agg(["sum", "count"]).head())
```

---

## 金标准（M）的定义

**M 是人工基于视频进行死活识别判断得到的金标准**：判读人以当天的原始录像
（`.avi`）为依据，观察每只线虫在一段时间内是否有自主运动，判定其为
活（1）或死（0）；基准图（`.jpg`）与标注文件（`.txt`）只用来定位个体、
记录框坐标和填写状态值。

## 人工校对流程

1. 播放 `M/` 里当天的 `.avi` 录像，观察各线虫是否运动（死活判定的依据）；
2. 对照 `M/` 的同名 `.jpg` 与 `preview/` 的同名图找到每个编号对应的个体，
   框上的编号与 `.txt` 行号一一对应（第 k 行 = 图中第 k 号）；
3. 把 `.txt` 第一列改成正确的 1 / 0，保存。M 的 txt 即为金标准，
   用 `compare_with_manual.py` 评估 A / B / C 自动标注的准确率。

注意：自动方法只看一帧序列（50 帧），人工判读可看完整录像并回放，
因此金标准可能比任何自动方法都更可靠；被人工判定"检出框里其实没有虫"
的行可直接删除，漏检的个体也可在文件末尾按同样格式补行——
`compare_with_manual.py` 按 IoU 匹配，支持增删与乱序。
"""
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)


if __name__ == "__main__":
    main()
