# -*- coding: utf-8 -*-
"""Statistics restricted to a date window (default 2026-02-02 .. 2026-02-11).

Reads the corrected ablation tables and writes:

* ``window_detail_long.csv``   - one row per dish / date / method
* ``window_by_date.csv``       - mean (+-SD) across the three dishes, per date
* ``window_by_method.csv``     - period aggregates per method and per dish
* ``fig_window.png``           - alive counts, observed dead counts, N0 survival

Two different "dead" numbers are reported:

``Dead_obs``  animals classified as dead **in that day's images**.  The same
              carcass is still in the dish on later days, so this is a daily
              standing stock, not a running total.
``Dead_cum``  cumulative loss against the initial cohort, ``N0 - Alive``; this
              one is monotone and counts every animal that is gone, including
              the ones the detector no longer sees.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = r"F:\AIProjects\NematodeCheck\NematodeCheck"
RESULTS = os.path.join(ROOT, "results", "260116_B1C2D3")
BN = "260116"
PNS = ("B1", "C2", "D3")
METHODS = ("A", "B", "C")
NAMES = {"A": "simple frame differencing", "B": "template matching only",
         "C": "full proposed"}
COLORS = {"A": "#888780", "B": "#BA7517", "C": "#A32D2D"}

plt.rcParams["font.family"] = "DejaVu Sans"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-02-02")
    ap.add_argument("--end", default="2026-02-11")
    args = ap.parse_args()

    wide = pd.read_csv(os.path.join(RESULTS, "survival_counts_corrected.csv"),
                       encoding="utf-8-sig")
    win = wide[(wide.Date >= args.start) & (wide.Date <= args.end)].copy()

    # ---- detail (long) ----------------------------------------------------
    detail = win.melt(id_vars=["BN", "PN", "Date", "N0"],
                      value_vars=[f"Alive_{m}" for m in METHODS],
                      var_name="Method", value_name="Alive_raw")
    detail["Method"] = detail["Method"].str.replace("Alive_", "", regex=False)
    corr = win.melt(id_vars=["BN", "PN", "Date"],
                    value_vars=[f"Alive_{m}_corr" for m in METHODS],
                    var_name="Method", value_name="Alive_corrected")
    corr["Method"] = (corr["Method"].str.replace("Alive_", "", regex=False)
                                   .str.replace("_corr", "", regex=False))
    detail = detail.merge(corr, on=["BN", "PN", "Date", "Method"])
    dead = win.melt(id_vars=["BN", "PN", "Date"],
                    value_vars=[f"Dead_{m}_obs" for m in METHODS],
                    var_name="Method", value_name="Dead_obs")
    dead["Method"] = (dead["Method"].str.replace("Dead_", "", regex=False)
                                   .str.replace("_obs", "", regex=False))
    detail = detail.merge(dead, on=["BN", "PN", "Date", "Method"])
    detail["Dead_cum"] = detail.N0 - detail.Alive_corrected
    detail["Rate_raw"] = (detail.Alive_raw / detail.N0).round(4)
    detail["Rate_corrected"] = (detail.Alive_corrected / detail.N0).round(4)
    detail = detail[["BN", "PN", "Date", "Method", "N0", "Alive_raw", "Alive_corrected",
                     "Dead_obs", "Dead_cum", "Rate_raw", "Rate_corrected"]]
    detail = detail.sort_values(["Date", "PN", "Method"])
    detail.to_csv(os.path.join(RESULTS, "window_detail_long.csv"), index=False,
                  encoding="utf-8-sig")

    # ---- by date ----------------------------------------------------------
    by_date = []
    for dt, g in detail.groupby("Date"):
        for m in METHODS:
            s = g[g.Method == m]
            by_date.append({
                "Date": dt, "Method": m,
                "MeanAlive": round(s.Alive_corrected.mean(), 2),
                "SD_Alive": round(s.Alive_corrected.std(ddof=1), 2),
                "MinAlive": int(s.Alive_corrected.min()),
                "MaxAlive": int(s.Alive_corrected.max()),
                "MeanDead_obs": round(s.Dead_obs.mean(), 2),
                "SD_Dead_obs": round(s.Dead_obs.std(ddof=1), 2),
                "TotalDead_obs": int(s.Dead_obs.sum()),
                "MeanDead_cum": round(s.Dead_cum.mean(), 2),
                "MeanRate_pct": round(s.Rate_corrected.mean() * 100, 1),
            })
    bdf = pd.DataFrame(by_date).sort_values(["Date", "Method"])
    bdf.to_csv(os.path.join(RESULTS, "window_by_date.csv"), index=False,
               encoding="utf-8-sig")

    # ---- by method / dish -------------------------------------------------
    by_method = []
    scopes = list(PNS) + ["MEAN of 3 dishes"]
    for m in METHODS:
        s = detail[detail.Method == m]
        for pn in scopes:
            d = (s[s.PN == pn].sort_values("Date") if pn in PNS
                 else s.groupby("Date").agg(
                     Alive_corrected=("Alive_corrected", "mean"),
                     Dead_obs=("Dead_obs", "mean"),
                     Dead_cum=("Dead_cum", "mean"),
                     Alive_raw=("Alive_raw", "mean"),
                     N0=("N0", "mean")).reset_index())
            by_method.append({
                "Scope": pn, "Method": m, "Days": len(d),
                "Alive_start": round(float(d.Alive_corrected.iloc[0]), 2),
                "Alive_end": round(float(d.Alive_corrected.iloc[-1]), 2),
                "Drop": round(float(d.Alive_corrected.iloc[0] - d.Alive_corrected.iloc[-1]), 2),
                "Dead_obs_total": int(d.Dead_obs.sum()),
                "Dead_obs_per_day": round(float(d.Dead_obs.mean()), 2),
                "Dead_obs_max": round(float(d.Dead_obs.max()), 2),
                "Dead_cum_end": round(float(d.Dead_cum.iloc[-1]), 2),
                "MeanAlive": round(float(d.Alive_corrected.mean()), 2),
                "MeanRate_pct": round(float((d.Alive_corrected / d.N0).mean() * 100), 1),
            })
    mdf = pd.DataFrame(by_method)
    mdf.to_csv(os.path.join(RESULTS, "window_by_method.csv"), index=False,
               encoding="utf-8-sig")

    # ---- figure -----------------------------------------------------------
    dates = sorted(win.Date.unique())
    x = np.arange(len(dates))
    fig = plt.figure(figsize=(15.6, 4.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.2, 0.95], wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    for m in METHODS:
        mu = np.array([bdf[(bdf.Date == d) & (bdf.Method == m)].MeanAlive.iloc[0] for d in dates], float)
        sd = np.array([bdf[(bdf.Date == d) & (bdf.Method == m)].SD_Alive.iloc[0] for d in dates], float)
        ax.plot(x, mu, marker="o", ms=3.4, lw=1.9, color=COLORS[m], label=f"{m}  {NAMES[m]}")
        ax.fill_between(x, mu - sd, mu + sd, color=COLORS[m], alpha=0.10, lw=0)
    ax.set_xticks(x); ax.set_xticklabels([d[5:] for d in dates], fontsize=7.5)
    ax.set_xlabel("Date (2026)")
    ax.set_ylabel("Alive count (mean $\\pm$ SD, n=3)")
    ax.set_title("Alive animals", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")

    # observed dead per day, grouped bars
    ax2 = fig.add_subplot(gs[0, 1])
    w = 0.2
    for k, m in enumerate(METHODS):
        vals = [bdf[(bdf.Date == d) & (bdf.Method == m)].MeanDead_obs.iloc[0] for d in dates]
        ax2.bar(x + (k - 1.5) * w, vals, width=w, color=COLORS[m], label=m)
    ax2.set_xticks(x); ax2.set_xticklabels([d[5:] for d in dates], fontsize=7.5)
    ax2.set_xlabel("Date (2026)")
    ax2.set_ylabel("Dead animals in the image (mean of 3 dishes)")
    ax2.set_title("Observed dead per day ($Dead_{obs}$)", fontsize=10)
    ax2.grid(axis="y", alpha=0.25, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(fontsize=7.5, frameon=False, ncol=4, loc="upper left")

    ax3 = fig.add_subplot(gs[0, 2])
    rate = win.groupby("Date")[[f"Rate_{m}_corr" for m in METHODS]].mean() * 100
    for m in METHODS:
        ax3.plot(x, rate[f"Rate_{m}_corr"].values, marker="o", ms=3.4, lw=1.9,
                 color=COLORS[m], label=m)
    ax3.set_xticks(x); ax3.set_xticklabels([d[5:] for d in dates], fontsize=7.5)
    ax3.set_xlabel("Date (2026)")
    ax3.set_ylabel("Survival fraction of N0 (%)")
    ax3.set_title("N0-normalised survival", fontsize=10)
    ax3.grid(alpha=0.25, lw=0.6)
    ax3.legend(fontsize=7.5, frameon=False, loc="upper right")

    out = os.path.join(RESULTS, "fig_window.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("saved", out)

    # ---- console report ---------------------------------------------------
    pd.set_option("display.width", 220)
    print(f"\nwindow {args.start} .. {args.end}: {len(dates)} measurement days, "
          f"{len(detail)} dish-day-method rows")
    print("\n=== alive / dead per day (mean of B1/C2/D3) ===")
    for dt in dates:
        cells = []
        for m in METHODS:
            r = bdf[(bdf.Date == dt) & (bdf.Method == m)].iloc[0]
            cells.append(f"{m}: alive {r.MeanAlive:4.1f}±{r.SD_Alive:3.1f}  dead {r.MeanDead_obs:4.1f}")
        print(dt, " | ".join(cells))
    print("\n=== period aggregates ===")
    print(mdf.to_string(index=False))


if __name__ == "__main__":
    main()
