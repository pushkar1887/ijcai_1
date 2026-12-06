"""Paper figures (static, light surface). Palette and chrome follow the dataviz skill's reference
instance: categorical slots in fixed order (blue, orange, aqua, yellow), status colours only for
states (correct / abstain / miscorrect) and always with a letter label, hairline grid, 2 px lines.
Slots 1-3 are the documented all-pairs-safe set (light mode); Node is not installed on this
machine, so the validator script was not re-run here.
"""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
STATUS = {"good": "#0ca30c", "warning": "#fab219", "critical": "#d03b3b"}
NEUTRAL = "#c3c2b7"


def style():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "lines.linewidth": 2.0, "lines.markersize": 6.5, "legend.frameon": False, "legend.fontsize": 8.5,
    })


def _save(fig, path):
    fig.savefig(str(path) + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(str(path) + ".pdf", bbox_inches="tight")
    plt.close(fig)


def outcome_class(row):
    if row["correct_emit"] >= 0.5:
        return "correct"
    if row["abstain"] >= 0.5:
        return "abstain"
    if row["wrong_emit"] >= 0.5:
        return "miscorrect"
    return "mixed"


def predicted_class(M, e, s):
    v = 2 * e + s
    return "correct" if v < M else ("abstain" if v == M else "miscorrect")


CLASS_STYLE = {"correct": (STATUS["good"], "C", "#ffffff"), "abstain": (STATUS["warning"], "A", INK),
               "miscorrect": (STATUS["critical"], "W", "#ffffff"), "mixed": (NEUTRAL, "?", INK)}


def fig_phase(rows_a, path, Ms=(3, 5, 7)):
    """Errors-and-erasures phase diagram: observed outcome per (e, s) vs the line 2e + s = M."""
    style()
    fig, axes = plt.subplots(1, len(Ms), figsize=(3.0 * len(Ms), 3.2), constrained_layout=True)
    for ax, M in zip(np.atleast_1d(axes), Ms):
        cells = [r for r in rows_a if r["M"] == M]
        for r in cells:
            col, letter, txt = CLASS_STYLE[outcome_class(r)]
            ax.add_patch(Rectangle((r["e"] - 0.46, r["s"] - 0.46), 0.92, 0.92, facecolor=col, edgecolor="none"))
            mism = outcome_class(r) != predicted_class(M, r["e"], r["s"])
            ax.text(r["e"], r["s"], letter + ("*" if mism else ""), ha="center", va="center",
                    color=txt, fontsize=8, fontweight="semibold")
        e_line = np.linspace(-0.5, M / 2 + 0.5, 50)
        ax.plot(e_line, M - 2 * e_line, color=INK, linewidth=1.2)
        ax.set_xlim(-0.6, M + 0.6)
        ax.set_ylim(-0.6, M + 0.6)
        ax.set_aspect("equal")
        ax.set_xticks(range(M + 1))
        ax.set_yticks(range(M + 1))
        ax.grid(False)
        ax.set_title(f"M = {M} channels")
        ax.set_xlabel("silent errors e")
        if M == Ms[0]:
            ax.set_ylabel("flagged erasures s")
    from matplotlib.lines import Line2D
    handles = [Patch(color=CLASS_STYLE[k][0], label=lab) for k, lab in
               (("correct", "C  emits the right state"), ("abstain", "A  detects, abstains"),
                ("miscorrect", "W  emits a wrong state"))]
    handles.append(Line2D([], [], color=INK, linewidth=1.2, label="theory boundary 2e + s = M"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    fig.suptitle("Errors and erasures: one step, no time. Below the line every cell is correct, "
                 "on it the decoder abstains, above it errors win", x=0.01, ha="left", fontsize=9, color=INK2)
    _save(fig, path)


def fig_wall(rows_b, path):
    """Le Cam wall: best achievable advantage vs lag, one channel vs three channels."""
    style()
    fig, ax = plt.subplots(figsize=(5.2, 3.3), constrained_layout=True)
    series = [((1, 2.0), SERIES[0], "1 channel, informative quality (κ = 2)"),
              ((1, 0.0), SERIES[1], "1 channel, no quality signal (κ = 0)"),
              ((3, 0.0), SERIES[2], "3 channels, no quality signal")]
    for (M, kap), col, lab in series:
        rr = sorted([r for r in rows_b if r["M"] == M and r["kappa"] == kap], key=lambda r: r["lag"])
        lags = [r["lag"] for r in rr]
        ax.plot(lags, [r["erase"] for r in rr], color=col, marker="o", label=lab)
        if M == 1 and kap == 2.0:
            ax.plot(lags, [r["tv"] for r in rr], color=INK2, linewidth=1.2, linestyle=(0, (4, 3)),
                    label="Le Cam bound for 1 channel (TV of quality laws)")
    ax.set_xlabel("steps since the change / burst began")
    ax.set_ylabel("best advantage  (1 − miss − false accept)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("One channel cannot beat its quality signal; three channels can")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.36))
    _save(fig, path)


def fig_ladder(ladder, path):
    """Redundancy ladder: detect / isolate / correct vs number of channels."""
    style()
    fig, ax = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
    Ms = [r["M"] for r in ladder]
    lines = [("detect", SERIES[0], "detect a mimic (within 100 steps)"),
             ("isolate", SERIES[1], "name the faulty channel"),
             ("correct_e1", SERIES[2], "correct 1 silent error"),
             ("correct_e1s1", SERIES[3], "correct 1 silent + 1 flagged")]
    for key, col, lab in lines:
        xs = [r["M"] for r in ladder if r.get(key) is not None]
        ys = [r[key] for r in ladder if r.get(key) is not None]
        ax.plot(xs, ys, color=col, marker="o", label=lab)
    ax.plot(Ms, [r["false_alarm"] for r in ladder], color=MUTED, linewidth=1.2, marker="",
            label="false-alarm rate on clean data (same window)")
    ax.set_xticks(Ms)
    ax.set_xlabel("number of channels M")
    ax.set_ylabel("rate")
    ax.set_ylim(-0.04, 1.06)
    ax.set_title("The ladder: detect from M = 2, isolate and correct from M = 3, one erasure more needs M = 4")
    ax.title.set_fontsize(9)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42))
    _save(fig, path)


def fig_delay_law(rows_c4, path, M_main=3, a_main=1.0):
    """Delay law: (A) delay grows linearly in h with slope 1/L; persistence adds an offset.
    (B) slope x L across every configuration (ideal = 1)."""
    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5), constrained_layout=True)
    rhos = sorted({r["rho"] for r in rows_c4})
    colours = {0.01: SERIES[0], 0.05: SERIES[1], 0.2: SERIES[2]}
    for rho in rhos:
        rr = sorted([r for r in rows_c4 if r["M"] == M_main and r["a"] == a_main and r["rho"] == rho],
                    key=lambda r: r["h"])
        if not rr:
            continue
        col = colours.get(rho, MUTED)
        lab = f"ρ = {rho:g}" + ("  (state redrawn each step)" if rho >= 0.7 else "")
        hs = np.array([r["h"] for r in rr])
        d = np.array([r["delay"] for r in rr])
        L = rr[0]["L_cond"]
        C = float(np.mean(d - hs / L))
        ax1.plot(hs, d, color=col, marker="o", linestyle="none", label=lab)
        hh = np.linspace(hs.min() * 0.9, hs.max() * 1.05, 20)
        ax1.plot(hh, hh / L + C, color=col, linewidth=1.4)
    ax1.set_xlabel("alarm threshold h  (false-alarm time ≥ e^h)")
    ax1.set_ylabel("mean detection delay (steps)")
    ax1.set_title(f"(A) Delay = h / L + C   (M = {M_main}, a = {a_main:g})")
    ax1.legend(loc="upper left", title="state persistence", title_fontsize=8)
    ms = {1.0: "o", 2.0: "s"}
    mcol = {2: SERIES[0], 3: SERIES[1], 5: SERIES[2]}
    seen = set()
    for r in rows_c4:
        if r["h"] != max(x["h"] for x in rows_c4) or "slope_ratio" not in r:
            continue
        key = (r["M"], r["a"])
        lab = f"M = {r['M']}, a = {r['a']:g}" if key not in seen else None
        seen.add(key)
        ax2.plot(r["rho"], r["slope_ratio"], marker=ms[r["a"]], color=mcol[r["M"]], linestyle="none",
                 label=lab, markeredgecolor=SURF, markeredgewidth=1.0)
    ax2.axhspan(0.8, 1.2, color=GRID, alpha=0.6, linewidth=0)
    ax2.axhline(1.0, color=INK2, linewidth=1.0)
    ax2.set_xscale("log")
    ax2.set_xlabel("state switch probability per step ρ (log)")
    ax2.set_ylabel("fitted slope × L   (theory = 1)")
    ax2.set_ylim(0.5, 1.5)
    ax2.set_title("(B) The slope law holds at every persistence")
    ax2.legend(loc="lower right", ncol=2, fontsize=7.5)
    _save(fig, path)
