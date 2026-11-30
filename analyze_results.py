# -*- coding: utf-8 -*-
"""Summarise the ablation CSVs and draw the overview figure (own data only)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results", "260116_B1C2D3")
PNS = ("B1", "C2", "D3")
METHODS = ("A", "B", "C")
LABELS = {"A": "A  simple frame differencing",
          "B": "B  template matching only",
          "C": "C  full proposed"}
COLORS = {"A": "#888780", "B": "#BA7517", "C": "#A32D2D"}

plt.rcParams["font.family"] = "DejaVu Sans"


def main():
    wide = pd.read_csv(os.path.join(RESULTS, "survival_counts_corrected.csv"),
                       encoding="utf-8-sig")
    wide["Date"] = wide["Date"].astype(str)

    metrics = []
    for m in METHODS:
        per_dish = []
        for pn, g in wide.groupby("PN"):
            g = g.sort_values("Date")
            surv = (g[f"Alive_{m}_corr"] / g.N0).values.astype(float)
            per_dish.append((float(g[f"Alive_{m}_corr"].iloc[0]),
                             float(g[f"Alive_{m}_corr"].iloc[-1]),
                             float(g[f"Alive_{m}_corr"].mean()),
                             float(surv.mean() * 100)))
        metrics.append({
            "Method": m,
            "Description": LABELS[m],
            "AdjustedTotal": int((wide[f"Alive_{m}_corr"] - wide[f"Alive_{m}"]).abs().sum()),
            "Day1_alive_mean": round(float(np.mean([d[0] for d in per_dish])), 2),
            "Final_alive_mean": round(float(np.mean([d[1] for d in per_dish])), 2),
            "Total_drop_mean": round(float(np.mean([d[0] - d[1] for d in per_dish])), 2),
            "Mean_alive": round(float(np.mean([d[2] for d in per_dish])), 2),
            "MeanSurvivalRate_corr": round(float(np.mean([d[3] for d in per_dish])), 2),
            "Monotone": bool(all((s.diff().dropna() <= 0).all()
                                 for _, s in wide.groupby("PN")[f"Alive_{m}_corr"])),
            "RateMonotone": bool(all((s.diff().dropna() <= 1e-9).all()
                                     for _, s in wide.groupby("PN")[f"Rate_{m}_corr"])),
        })
    mdf = pd.DataFrame(metrics)
    mdf.to_csv(os.path.join(RESULTS, "summary_metrics.csv"), index=False,
               encoding="utf-8-sig")
    print("=== ablation summary ===")
    print(mdf.to_string(index=False))
    print("\n=== cohort size N0 ===")
    for pn, v in wide.groupby("PN")["N0"].first().items():
        print(f"  {pn}: N0 = {int(v)}")

    dates = sorted(wide.Date.unique())
    x = np.arange(len(dates))

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0),
                             gridspec_kw={"width_ratios": [1.75, 1]})
    ax = axes[0]
    for m in METHODS:
        sub = wide.pivot(index="Date", columns="PN", values=f"Rate_{m}_corr").loc[dates]
        mu = sub.mean(axis=1).values * 100
        sd = sub.std(axis=1, ddof=1).values * 100
        ax.plot(x, mu, marker="o", ms=3.1, lw=1.9, color=COLORS[m], label=LABELS[m])
        ax.fill_between(x, mu - sd, mu + sd, color=COLORS[m], alpha=0.10, lw=0)
    step = max(1, len(dates) // 8)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([d[5:] for d in dates[::step]])
    ax.set_xlabel("Date (2026)")
    ax.set_ylabel("Survival (% of initial cohort)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.set_title("Corrected survival (mean of B1 / C2 / D3)", fontsize=10)

    ax2 = axes[1]
    for pn in PNS:
        g = wide[wide.PN == pn].sort_values("Date").reset_index(drop=True)
        ax2.plot(range(len(g)), g["Alive_C"], color="#B4B2A9", lw=1.0, ls="--",
                 marker="o", ms=2.2, label="raw" if pn == PNS[0] else None)
        ax2.plot(range(len(g)), g["Alive_C_corr"], color=COLORS["C"], lw=1.9,
                 label="corrected" if pn == PNS[0] else None)
    ax2.set_xlabel("Measurement day")
    ax2.set_ylabel("Alive count")
    ax2.grid(alpha=0.25, lw=0.6)
    ax2.legend(fontsize=7.5, frameon=False)
    ax2.set_title("Proposed method: raw vs corrected", fontsize=10)

    fig.tight_layout()
    out = os.path.join(RESULTS, "fig_ablation.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
