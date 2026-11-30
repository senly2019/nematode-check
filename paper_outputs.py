# -*- coding: utf-8 -*-
"""Build the tables and figures needed by the manuscript.

Inputs
------
``Result_ByFourMethods/{A,B,C,M}``   viability labels (5 columns, 1=alive/0=dead)
``results/<dataset>/survival_counts_corrected.csv``   per dish/day counts

Outputs (``paper/``)
--------------------
``tables/table1_daily_counts.csv``       every dish/day/method, counts + rates
``tables/table2_ablation_summary.csv``   per-method survival end points
``tables/table3_manual_agreement.csv``   per-method agreement with the M labels
``tables/table4_per_dish.csv``           per dish survival end-points, LT50
``figures/fig1_survival_curves.png``     survival curves, mean +- SD
``figures/fig2_method_comparison.png``   count distribution + manual agreement
``figures/fig3_qualitative.png``         annotated examples (early / late)
``README.md``                            what each item is + English captions
"""
from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
import pandas as pd

from compare_with_manual import load_labels, match

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results", "260116_B1C2D3")
ANN = os.path.join(ROOT, "Result_ByFourMethods")
OUT = os.path.join(ROOT, "paper")
BN = "260116"
PNS = ("B1", "C2", "D3")
METHODS = ("A", "B", "C")
LABELS = {"A": "Simple frame differencing", "B": "Template matching only",
          "C": "Proposed method"}
COLORS = {"A": "#8C8C86", "B": "#C98A1E", "C": "#B03A2E"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 600,
    "figure.dpi": 120,
})


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_counts() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RESULTS, "survival_counts_corrected.csv"),
                     encoding="utf-8-sig")
    df["Date"] = df["Date"].astype(str)
    return df


def lt50(days: np.ndarray, survival: np.ndarray):
    """Day index where the survival fraction first drops to <= 50 %.

    Returns ``None`` when the curve is already at or below 50 % on the first
    measurement day (the crossing is undatable from the sampled window).
    """
    if len(survival) and survival[0] <= 0.5:
        return None
    for i, s in enumerate(survival):
        if s <= 0.5:
            if i == 0:
                return None
            s0, s1 = survival[i - 1], survival[i]
            d0, d1 = days[i - 1], days[i]
            if s0 == s1:
                return float(d1)
            return float(d0 + (s0 - 0.5) * (d1 - d0) / (s0 - s1))
    return float("nan")


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def table1(counts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in counts.iterrows():
        for m in METHODS:
            rows.append({
                "Batch": r.BN, "Dish": r.PN, "Date": r.Date, "Method": m,
                "N0": int(r.N0),
                "Detected": int(r[f"Total_{m}"]),
                "Alive_raw": int(r[f"Alive_{m}"]),
                "Alive_corrected": int(r[f"Alive_{m}_corr"]),
                "Dead_observed": int(r[f"Dead_{m}_obs"]),
                "Survival_raw": round(float(r[f"Rate_{m}_raw"]), 4),
                "Survival_corrected": round(float(r[f"Rate_{m}_corr"]), 4),
            })
    df = pd.DataFrame(rows).sort_values(["Date", "Dish", "Method"])
    df.to_csv(os.path.join(OUT, "tables", "table1_daily_counts.csv"),
              index=False, encoding="utf-8-sig")
    return df


def table2(counts: pd.DataFrame) -> pd.DataFrame:
    """Per-method aggregates computed only from our own measurements."""
    rows = []
    for m in METHODS:
        per_dish = []
        for pn, g in counts.groupby("PN"):
            g = g.sort_values("Date")
            surv = (g[f"Alive_{m}_corr"] / g.N0).values.astype(float)
            per_dish.append({
                "first": float(g[f"Alive_{m}_corr"].iloc[0]),
                "last": float(g[f"Alive_{m}_corr"].iloc[-1]),
                "mean_alive": float(g[f"Alive_{m}_corr"].mean()),
                "mean_surv": float(surv.mean() * 100),
                "lt50": lt50(np.arange(len(g), dtype=float), surv),
            })
        lt = [d["lt50"] for d in per_dish if d["lt50"] is not None]
        rows.append({
            "Method": m, "Description": LABELS[m],
            "Day1_alive_mean": round(float(np.mean([d["first"] for d in per_dish])), 2),
            "Final_alive_mean": round(float(np.mean([d["last"] for d in per_dish])), 2),
            "Total_drop_mean": round(float(np.mean([d["first"] - d["last"] for d in per_dish])), 2),
            "Mean_alive": round(float(np.mean([d["mean_alive"] for d in per_dish])), 2),
            "Mean_survival_pct": round(float(np.mean([d["mean_surv"] for d in per_dish])), 2),
            "LT50_mean_day": round(float(np.mean(lt)), 2) if lt else "",
            "LT50_dishes": len(lt),
            "Monotone": bool(all((s.diff().dropna() <= 0).all()
                                 for _, s in counts.groupby("PN")[f"Alive_{m}_corr"])),
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "tables", "table2_ablation_summary.csv"),
              index=False, encoding="utf-8-sig")
    return df


def manual_dir() -> str:
    """The proof-read labels (M-Checked) if present, else the raw M copies."""
    chk = os.path.join(ANN, "M-Checked")
    return chk if os.path.isdir(chk) else os.path.join(ANN, "M")


def table3() -> pd.DataFrame:
    man_dir = manual_dir()
    names = sorted(f[:-4] for f in os.listdir(man_dir)
                  if f.endswith(".txt") and f.lower() != "classes.txt")
    stats: Dict[str, Dict] = {}
    for name in names:
        manual = load_labels(os.path.join(man_dir, name + ".txt"))
        for m in METHODS:
            pred = load_labels(os.path.join(ANN, m, name + ".txt"))
            kept, fn, fp = match(manual, pred, 0.5)
            s = stats.setdefault(m, dict(tp=0, tn=0, fps=0, fns=0, boxfp=0, boxfn=0,
                                         cnt_err=0, n=0, man_alive=0))
            s["tp"] += sum(1 for i, j in kept if manual[i]["alive"] and pred[j]["alive"])
            s["tn"] += sum(1 for i, j in kept if not manual[i]["alive"] and not pred[j]["alive"])
            s["fps"] += sum(1 for i, j in kept if not manual[i]["alive"] and pred[j]["alive"])
            s["fns"] += sum(1 for i, j in kept if manual[i]["alive"] and not pred[j]["alive"])
            s["boxfp"] += len(fp)
            s["boxfn"] += len(fn)
            s["cnt_err"] += abs(sum(1 for p in pred if p["alive"]) -
                                sum(1 for q in manual if q["alive"]))
            s["n"] += 1
            s["man_alive"] += sum(1 for q in manual if q["alive"])
    rows = []
    for m, s in stats.items():
        prec = s["tp"] / (s["tp"] + s["fps"]) if (s["tp"] + s["fps"]) else 1.0
        rec = s["tp"] / (s["tp"] + s["fns"]) if (s["tp"] + s["fns"]) else 1.0
        matched = s["tp"] + s["tn"] + s["fps"] + s["fns"]
        rows.append({
            "Method": m, "Images": s["n"],
            "Status_accuracy": round((s["tp"] + s["tn"]) / matched, 4) if matched else 0,
            "Alive_precision": round(prec, 4),
            "Alive_recall": round(rec, 4),
            "Alive_F1": round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0,
            "Alive_count_MAE": round(s["cnt_err"] / s["n"], 3),
            "Box_false_pos": s["boxfp"], "Box_missed": s["boxfn"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "tables", "table3_manual_agreement.csv"),
              index=False, encoding="utf-8-sig")
    return df


def table4(counts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pn, g in counts.groupby("PN"):
        g = g.sort_values("Date")
        days = np.arange(len(g), dtype=float)
        for m in METHODS:
            surv = (g[f"Alive_{m}_corr"] / g.N0).values
            lt = lt50(days, surv)
            rows.append({
                "Dish": pn, "Method": m, "N0": int(g.N0.iloc[0]),
                "Day1_alive": int(g[f"Alive_{m}_corr"].iloc[0]),
                "Final_alive": int(g[f"Alive_{m}_corr"].iloc[-1]),
                "Total_drop": int(g[f"Alive_{m}_corr"].iloc[0] - g[f"Alive_{m}_corr"].iloc[-1]),
                "Mean_survival_pct": round(float(surv.mean() * 100), 2),
                "LT50_day": ("" if lt is None else round(lt, 2)),
                "LT50_note": ("below 50% at first day" if lt is None else ""),
                "Measurement_days": len(g),
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "tables", "table4_per_dish.csv"),
              index=False, encoding="utf-8-sig")
    return df


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def fig1(counts: pd.DataFrame, path: str):
    dates = sorted(counts.Date.unique())
    x = np.arange(len(dates))
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    for m in METHODS:
        sub = counts.pivot(index="Date", columns="PN", values=f"Rate_{m}_corr").loc[dates]
        mu = sub.mean(axis=1).values * 100
        sd = sub.std(axis=1, ddof=1).values * 100
        ax.plot(x, mu, color=COLORS[m], lw=1.8, marker="o", ms=2.8,
                label=LABELS[m])
        ax.fill_between(x, mu - sd, mu + sd, color=COLORS[m], alpha=0.13, lw=0)
    step = max(1, len(dates) // 7)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([d[5:] for d in dates[::step]], rotation=0)
    ax.set_xlabel("Date (2026)")
    ax.set_ylabel("Survival (% of initial cohort)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.2, lw=0.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig2(counts: pd.DataFrame, t3: pd.DataFrame, path: str, pending: bool):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0),
                             gridspec_kw={"width_ratios": [1, 1.15]})
    x = np.arange(len(METHODS))
    w = 0.36

    ax = axes[0]
    data = [counts[f"Alive_{m}_corr"].values.astype(float) for m in METHODS]
    bp = ax.boxplot(data, positions=x, widths=0.5, patch_artist=True,
                    showfliers=False, medianprops=dict(color="white", lw=1.2))
    for patch, m in zip(bp["boxes"], METHODS):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.55)
        patch.set_edgecolor(COLORS[m])
    rng = np.random.default_rng(0)
    for i, (d, m) in enumerate(zip(data, METHODS)):
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(d)), d, s=5,
                   color=COLORS[m], alpha=0.55, lw=0)
    for i, d in enumerate(data):
        ax.text(i, np.median(d) + 0.16, f"{np.median(d):.1f}", ha="center", fontsize=6.2)
    ax.set_xticks(x)
    ax.set_xticklabels(list(METHODS))
    ax.set_ylabel("Alive animals per dish-day")
    ax.set_title("(a) Distribution of daily alive counts", fontsize=8.5, loc="left")
    ax.grid(axis="y", alpha=0.2, lw=0.5)
    ax.set_axisbelow(True)

    ax2 = axes[1]
    acc = [float(t3.loc[t3.Method == m, "Status_accuracy"].iloc[0]) for m in METHODS]
    f1 = [float(t3.loc[t3.Method == m, "Alive_F1"].iloc[0]) for m in METHODS]
    ax2.bar(x - w / 2, acc, w, color=[COLORS[m] for m in METHODS], alpha=0.45,
            label="status accuracy")
    ax2.bar(x + w / 2, f1, w, color=[COLORS[m] for m in METHODS], label="alive F1")
    for i, v in enumerate(acc):
        ax2.text(i - w / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.2)
    for i, v in enumerate(f1):
        ax2.text(i + w / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(list(METHODS))
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Score (vs. video-based manual labels)")
    ax2.set_title("(b) Agreement with video-based ground truth", fontsize=8.5, loc="left")
    ax2.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax2.grid(axis="y", alpha=0.2, lw=0.5)
    ax2.set_axisbelow(True)
    if pending:
        fig.text(0.5, -0.02, "M labels not yet proof-read (identical to method D)",
                 ha="center", fontsize=6.5, color="#A33")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig3(path: str):
    """Qualitative panel: base image + D's boxes with instance IDs."""
    from py_ablation.annotation import ALIVE, draw
    from py_ablation.vision import imread

    picks = [("D3_2026-01-16", "(a) Day 1"),
             ("D3_2026-02-05", "(b) Day 17")]
    imgs = []
    for name, cap in picks:
        img_p = os.path.join(ANN, "M", name + ".jpg")
        lbl_p = os.path.join(ANN, "C", name + ".txt")
        if not (os.path.exists(img_p) and os.path.exists(lbl_p)):
            return
        img = imread(img_p)
        if img is None:
            return
        H, W = img.shape[:2]
        items = []
        for k, line in enumerate(open(lbl_p, encoding="utf-8"), 1):
            f = line.split()
            if len(f) < 5:
                continue
            status, cx, cy, bw, bh = int(float(f[0])), *map(float, f[1:5])
            items.append({"id": k, "status": status,
                          "x": (cx - bw / 2) * W, "y": (cy - bh / 2) * H,
                          "w": bw * W, "h": bh * H})
        n_alive = sum(1 for it in items if it["status"] == ALIVE)
        vis = draw(img, items, compact=True)
        vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w = vis.shape[:2]
        scale = 900 / max(h, w)
        vis = cv2.resize(vis, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
        imgs.append((vis, cap, len(items), n_alive))

    fig, axes = plt.subplots(1, len(imgs), figsize=(7.2, 3.3))
    for ax, (img, cap, n, na) in zip(axes, imgs):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{cap}: {n} animals, {na} alive", fontsize=8, loc="left")
    fig.text(0.5, 0.015, "Green: alive    Red: dead    number = instance ID",
             ha="center", fontsize=6.8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)

    counts = load_counts()

    t1 = table1(counts)
    t2 = table2(counts)
    t3 = table3()
    t4 = table4(counts)

    import filecmp
    man = manual_dir()
    pending = all(filecmp.cmp(os.path.join(man, f), os.path.join(ANN, "C", f),
                              shallow=False)
                  for f in os.listdir(man) if f.endswith(".txt"))

    fig1(counts, os.path.join(OUT, "figures", "fig1_survival_curves.png"))
    fig2(counts, t3, os.path.join(OUT, "figures", "fig2_method_comparison.png"), pending)
    fig3(os.path.join(OUT, "figures", "fig3_qualitative.png"))

    print("=== table2 ablation ===")
    print(t2.to_string(index=False))
    print("\n=== table3 manual agreement ===")
    print(t3.to_string(index=False))
    print("\n=== table4 per dish ===")
    print(t4.to_string(index=False))
    print(f"\nM proof-read: {not pending}")
    print(f"outputs -> {OUT}")


if __name__ == "__main__":
    main()
