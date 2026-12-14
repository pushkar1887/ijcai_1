"""Stage K figure: isolated detection vs false blame in unseen regimes, one panel per dataset.

For each budget f on a dense log grid, every method is read at its own h*(f) (smallest h whose pooled FB, and
the FB at every larger h, is <= f), exactly as in the registered statistic; the shaded band is the registered
range 1x to 100x the nominal bound b. Colours: slots 1-4 of the reference categorical order (dataviz palette.md,
validated adjacent-pair order); classical and earlier baselines in grey with dashes. Every coloured line is also
labelled directly. Reads caf/results/kill/curves.csv, writes caf/results/kill/frontier.png.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\kill_figure.py
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path(__file__).resolve().parents[2] / "caf" / "results" / "kill"
B = {"pamap2": math.exp(-math.log(1000)) / (128 / 100 / 3600), "tep": math.exp(-math.log(1000)) * 5}
STYLE = {  # name -> (label, colour, linestyle, width)
    "critic": ("Critic (density ratio)", "#257de0", "-", 2.0),
    "critic_pairmin": ("Critic, pairwise min", "#f47230", "-", 2.0),
    "reg_homo": ("Regression, residual", "#00b894", "-", 2.0),
    "reg_hetero": ("Regression, heteroscedastic", "#f2a600", "-", 2.0),
    "recon_fd": ("Recon-FD (summary stats)", "#8a8a8a", "--", 1.2),
    "pca_rbc": ("PCA reconstruction", "#5f5f5f", ":", 1.4),
    "gos_arx": ("GOS-ARX", "#b0b0b0", "-.", 1.2),
}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"


def matched(fb, idv, f):
    ok = fb <= f
    tail = np.flip(np.cumprod(np.flip(ok)))
    i = np.flatnonzero(tail)
    return idv[i[0]] if i.size else np.nan


def main():
    rows = defaultdict(lambda: defaultdict(list))
    with open(R / "curves.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[r["dataset"]][r["method"]].append((float(r["h"]), float(r["FB_unseen"]), float(r["ID"])))
    dss = [d for d in ("pamap2", "tep") if d in rows]
    fig, axes = plt.subplots(1, len(dss), figsize=(6.2 * len(dss), 4.4), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        b = B[ds]
        fgrid = b * np.logspace(-0.5, 2.5, 200)
        ax.axvspan(b, 100 * b, color="#f3f3f3", zorder=0)
        ends = []
        for m, (lab, col, ls, lw) in STYLE.items():
            if m not in rows[ds]:
                continue
            arr = np.array(rows[ds][m])
            y = np.array([matched(arr[:, 1], arr[:, 2], f) for f in fgrid])
            ax.plot(fgrid, y, color=col, ls=ls, lw=lw, label=lab, zorder=3 if ls == "-" else 2,
                    drawstyle="steps-post")
            if ls == "-":
                ends.append((y[-1], lab, col))
        # direct labels for the coloured lines, nudged apart vertically
        ends.sort()
        last = -1.0
        for yv, lab, col in ends:
            yy = max(yv, last + 0.035)
            ax.annotate(lab.split(" (")[0], xy=(fgrid[-1], yv), xytext=(fgrid[-1] * 1.25, yy), textcoords="data",
                        va="center", fontsize=7.5, color=INK,
                        arrowprops=dict(arrowstyle="-", color="#bdbdbd", lw=0.6, shrinkA=0, shrinkB=2))
            ax.plot([fgrid[-1]], [yv], marker="o", ms=4, color=col, mec="white", mew=1.0, zorder=4)
            last = yy
        ax.set_xscale("log")
        ax.set_xlim(fgrid[0], fgrid[-1] * 9)
        ax.set_ylim(0, None)
        unit = "IMU" if ds == "pamap2" else "group"
        regime = "held-out activities" if ds == "pamap2" else "unseen process faults"
        ax.set_xlabel(f"False blame per {unit}-hour during {regime} (log)", color=INK2, fontsize=9)
        ax.set_ylabel("Isolated detection of injected sensor faults", color=INK2, fontsize=9)
        ax.set_title({"pamap2": "PAMAP2, leave-activities-out", "tep": "TEP, trained on fault-free runs only"}[ds],
                     color=INK, fontsize=10, loc="left")
        ax.text(math.sqrt(b * 100 * b), ax.get_ylim()[1] * 0.97, "registered range (1x to 100x bound)",
                ha="center", va="top", fontsize=7, color=INK2)
        ax.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bdbdbd")
        ax.tick_params(colors=INK2, labelsize=8)
    h, lab = max((a.get_legend_handles_labels() for a in axes[0]), key=lambda t: len(t[0]))
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(R / "frontier.png", dpi=180, bbox_inches="tight", facecolor="white")
    print(f"wrote {R / 'frontier.png'}")


if __name__ == "__main__":
    main()
