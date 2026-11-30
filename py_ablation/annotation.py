# -*- coding: utf-8 -*-
"""Draw ID / alive-dead annotations and write the extended YOLO label files.

Label format (one line per animal, 7 fields by default)::

    <class_id> <cx> <cy> <w> <h> <id> <status> [<conf>]

* ``class_id``  0 = nematode (kept identical to the generic YOLO layout)
* ``cx cy w h``  box centre / size, normalised by the image width and height
* ``id``         instance number inside this image, 1..N (ordered top-left -> bottom-right)
* ``status``    1 = alive, 0 = dead
* ``conf``      detector confidence (optional, ``--with-conf``)

The first five fields are byte-for-byte compatible with a generic YOLO label
file, so any YOLO loader still works; the extra columns carry the identity and
the viability state that the proposed method predicts.
"""
from __future__ import annotations

import os
from typing import Dict, List, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ALIVE, DEAD = 1, 0
GREEN = (60, 180, 60)
RED = (50, 50, 220)
WHITE = (255, 255, 255)
BLACK = (30, 30, 30)

# Times New Roman for all in-image text (Windows font path, with fallbacks)
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
]


def _load_font(px: int) -> ImageFont.FreeTypeFont:
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, px)
            except Exception:
                continue
    return ImageFont.load_default()


# --------------------------------------------------------------------------- #
# label files
# --------------------------------------------------------------------------- #
def to_yolo_line(item: Dict, img_w: int, img_h: int, with_conf: bool = False) -> str:
    cx = (item["x"] + item["w"] / 2.0) / img_w
    cy = (item["y"] + item["h"] / 2.0) / img_h
    nw = item["w"] / img_w
    nh = item["h"] / img_h
    fields = [f"{int(item.get('cls', 0))}",
              f"{cx:.6f}", f"{cy:.6f}", f"{nw:.6f}", f"{nh:.6f}",
              f"{int(item['id'])}", f"{int(item['status'])}"]
    if with_conf:
        fields.append(f"{float(item.get('score', 0.0)):.4f}")
    return " ".join(fields)


def write_labels(path: str, items: Sequence[Dict], img_w: int, img_h: int,
                 with_conf: bool = False) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(to_yolo_line(item, img_w, img_h, with_conf) + "\n")


def write_format_docs(out_dir: str, with_conf: bool = False) -> None:
    """``classes.txt`` + ``dataset.yaml`` + a human readable format note."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "classes.txt"), "w", encoding="utf-8") as fh:
        fh.write("0 nematode\n")

    cols = ("class_id, cx, cy, w, h, id, status" + (", conf" if with_conf else ""))
    yaml = f"""# Extended YOLO labels: {cols}
# 0 = nematode, status: 1 = alive, 0 = dead
path: {out_dir.replace(chr(92), '/')}
train: images
val: images

nc: 1
names: ['nematode']

# extra per-line fields appended after the 5 standard YOLO columns
extra_fields: ['id', 'status'{', conf' if with_conf else ''}]
status_map: {{1: alive, 0: dead}}
"""
    with open(os.path.join(out_dir, "dataset.yaml"), "w", encoding="utf-8") as fh:
        fh.write(yaml)

    note = f"""# Extended YOLO annotation format (`yolo-id-viability`)

One text file per image, one line per animal:

```
<class_id> <cx> <cy> <w> <h> <id> <status>{' <conf>' if with_conf else ''}
```

| field | meaning |
|---|---|
| `class_id` | 0 = nematode (same as generic YOLO) |
| `cx`, `cy` | box centre, normalised by image width / height |
| `w`, `h` | box size, normalised |
| `id` | instance number in this image, 1..N, ordered top-left -> bottom-right |
| `status` | **1 = alive, 0 = dead** (the extra prediction of this method) |
{'| `conf` | detector confidence, 0..1 |' if with_conf else ''}

The first five fields are identical to a generic YOLO label, so existing
loaders keep working and simply ignore the trailing columns.

## Loader

```python
def load_extra(path, img_w, img_h):
    out = []
    for line in open(path, encoding="utf-8"):
        f = line.split()
        if len(f) < 7:
            continue
        cls, cx, cy, w, h = int(f[0]), *map(float, f[1:5])
        out.append(dict(cls=cls,
                        box=[(cx - w / 2) * img_w, (cy - h / 2) * img_h,
                             w * img_w, h * img_h],
                        id=int(f[5]), alive=int(f[6])))
    return out
```
"""
    with open(os.path.join(out_dir, "FORMAT.md"), "w", encoding="utf-8") as fh:
        fh.write(note)


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def draw(img, items: Sequence[Dict], title: str = "", stats: Dict = None,
         compact: bool = False):
    """Return a copy of ``img`` with numbered, colour-coded boxes.

    ``compact=True`` writes only the instance number (useful for dense scenes);
    otherwise each box is labelled ``<id>:ALIVE`` / ``<id>:DEAD``.
    All text is rendered in Times New Roman (PIL / TrueType).
    """
    canvas = img.copy()
    h, w = canvas.shape[:2]
    thick = max(2, int(round(w / 720.0 * 2)))
    scale = max(0.42, w / 1600.0 * 0.9)

    font_px = max(12, int(round(26 * scale)))
    font = _load_font(font_px)

    for item in items:
        x, y = int(round(item["x"])), int(round(item["y"]))
        bw, bh = int(round(item["w"])), int(round(item["h"]))
        alive = int(item["status"]) == ALIVE
        color = GREEN if alive else RED
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, thick)

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    drawer = ImageDraw.Draw(pil)

    def draw_label(text, x, y_top, color_bgr, fnt):
        rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        l, t, r, b = drawer.textbbox((0, 0), text, font=fnt)
        tw, th = r - l, b - t
        drawer.rectangle([x - 1, y_top, x + tw + 5, y_top + th + 6], fill=rgb)
        drawer.text((x + 2, y_top + 2), text, font=fnt, fill=(255, 255, 255))

    for item in items:
        x, y = int(round(item["x"])), int(round(item["y"]))
        bw, bh = int(round(item["w"])), int(round(item["h"]))
        alive = int(item["status"]) == ALIVE
        color = GREEN if alive else RED

        if compact:
            text = str(item["id"])
        else:
            text = f"{item['id']}:{'ALIVE' if alive else 'DEAD'}"
        l, t, r, b = drawer.textbbox((0, 0), text, font=font)
        th = b - t
        ty = y - th - 9 if y - th - 12 > 0 else y + bh + 4
        draw_label(text, x, ty, color, font)

    if title or stats:
        n_alive = sum(1 for i in items if int(i["status"]) == ALIVE)
        n_dead = len(items) - n_alive
        line = title
        if stats:
            line = (f"{line}   alive {n_alive}   dead {n_dead}   total {len(items)}")
        title_font = _load_font(int(font_px * 1.25))
        l, t, r, b = drawer.textbbox((0, 0), line, font=title_font)
        tw, th = r - l, b - t
        drawer.rectangle([8, 8, 20 + tw, 16 + th + 8], fill=(30, 30, 30))
        drawer.text((14, 12), line, font=title_font, fill=(240, 240, 240))

    canvas = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return canvas
