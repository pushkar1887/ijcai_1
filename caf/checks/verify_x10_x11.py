"""X10 + X11 self-check. Recompute headline numbers from the result JSONs independently of the summary code, compare
with the summaries, and check the numbers quoted in the plan's X10 / X11 status blocks.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x10_x11.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
R = Path(r"D:\ijcai\caf\results")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
S10 = (R / "x10" / "summary.txt").read_text(encoding="utf-8")
S11 = (R / "x11" / "summary.txt").read_text(encoding="utf-8")
S10c = (R / "x10" / "cinc" / "summary.txt").read_text(encoding="utf-8") if (R / "x10" / "cinc" / "summary.txt").exists() else ""
S11c = (R / "x11" / "cinc" / "summary.txt").read_text(encoding="utf-8") if (R / "x11" / "cinc" / "summary.txt").exists() else ""
HS = (math.log(20), math.log(100), math.log(1000), math.log(1e4))
fails = 0


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


# ---- X10: recompute every channel's slope x L_hat and the dataset medians
for key, name in (("pamap2", "PAMAP2"), ("tep", "TEP"), ("sleep", "Sleep-EDF")):
    d = json.loads((R / "x10" / f"{key}.json").read_text(encoding="utf-8"))
    run1 = json.loads((R / "x10" / f"{key}_run1.json").read_text(encoding="utf-8"))
    vals = []
    for ch, c in d.items():
        check(c["episodes"] == run1[ch]["episodes"] and abs(c["L"] - run1[ch]["L"]) < 1e-9,
              f"X10 {name} {ch}: delays and L_hat identical to the registered first run")
        allh = [e for e in c["episodes"] if all(x is not None for x in e)]
        md = [np.mean([e[i] for e in allh]) for i in range(4)]
        sl = np.polyfit(HS, md, 1)[0]
        check(f"{ch:<18}{c['L']:>8.3f}" in S10 and f"{sl:>8.2f}{sl * c['L']:>9.2f}" in S10,
              f"X10 {name} {ch}: slope {sl:.2f}, slope x L {sl * c['L']:.2f}")
        check(len(c["L_eps"]) == len(c["episodes"]), f"X10 {name} {ch}: one in-sample L per episode")
        if len(allh) >= 10:
            vals.append(sl * c["L"])
    med = float(np.median(vals))
    check(f"{name:<10} median slope x L_hat {med:.2f}" in S10, f"X10 {name} dataset median {med:.2f}")

# ---- X11: recompute A0 corrupted-changing and the A6 / A2 differences (subject means of schedule means)
folds = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((R / "x11" / "folds").glob("fold*.json"))]
check(len(folds) == 8, "X11: 8 LOSO folds")
check(all(len(f["streams"]) == 11 for f in folds), "X11: clean + 10 faulted schedules per subject")


def subj(row, cell):
    return np.array([np.nanmean([st[row][cell] for k, st in f["streams"].items() if k != "clean"]) for f in folds])


a0 = subj("A0 full v3.1 (critic)", "corrupted-changing acc")
check(f"A0 full v3.1 (critic)" in S11 and f"{a0.mean():.3f}" in S11, f"X11 A0 corrupted-changing {a0.mean():.3f}")
for row in ("A2 z syndrome only", "A6 gated HMM fused", "A1 no syndrome (flags-only)"):
    d = subj(row, "corrupted-changing acc") - a0
    check(f"{row:<30} corrupted-changing acc   {d.mean():+.3f}" in S11, f"X11 {row} - A0 = {d.mean():+.3f}")
check(all(f["streams"]["clean"]["A4 no exogenous flags"]["alarm_events"] == f["streams"]["clean"]["A0 full v3.1 (critic)"]["alarm_events"]
          for f in folds), "X11 A4 = A0 on clean streams (no flat/clip flags fire on clean data)")

# ---- X10 CinC post-hoc diagnostic recomputed from the GitHub fold JSONs
eps = [e for p in sorted((R / "x10" / "cinc").glob("fold*.json")) for e in json.loads(p.read_text())["episodes"]]
mean_le = {r: np.mean([e["mean_le"] for e in eps if e["role"] == r]) for r in ("ECG", "ABP", "PLETH")}
pos = {r: np.mean([e["mean_le"] > 0 for e in eps if e["role"] == r]) for r in ("ECG", "ABP", "PLETH")}
det = {r: np.mean([e["mean_le"] for e in eps if e["role"] == r and all(d is not None for d in e["delays"])]) for r in ("ECG", "ABP", "PLETH")}
q = f"{mean_le['ECG']:.3f} / {mean_le['ABP']:.3f} / {mean_le['PLETH']:.3f}"
check(q in plan, f"X10 CinC test-episode mean log e {q} quoted")
check(f"{min(pos.values()):.0%}"[:-1] + "–" + f"{max(pos.values()):.0%}" in plan, f"X10 CinC positive share {min(pos.values()):.2f}-{max(pos.values()):.2f}")
check(f"(mean {min(det.values()):.2f}–{max(det.values()):.2f})" in plan, f"X10 CinC detected-episode mean {min(det.values()):.2f}-{max(det.values()):.2f}")

# ---- plan quotes, filled in after the write-up: (text in the plan, [(summary, text in it), ...])
SRC = {"S10": S10, "S11": S11, "S10c": S10c, "S11c": S11c}
CASES = [
    ("Median slope × L̂: PAMAP2 **1.05**, TEP **1.00** (in band); Sleep-EDF **1.43**, CinC **−0.30** (out)",
     [("S10", "PAMAP2     median slope x L_hat 1.05"), ("S10", "TEP        median slope x L_hat 1.00"),
      ("S10", "Sleep-EDF  median slope x L_hat 1.43"), ("S10", "CinC       median slope x L_hat -0.30"),
      ("S10", "X10-1 delay law: 2 of 4 datasets in band")]),
    ("Spearman(1 / L̂, slope) = **0.61** over 12 points", [("S10", "Spearman(1 / L_hat, slope) = 0.61 over 12")]),
    ("Offsets C: PAMAP2 4.9, TEP 1.4, Sleep-EDF 4.3, CinC 6.4 steps",
     [("S10", "median C 4.9 steps"), ("S10", "median C 1.4 steps"), ("S10", "median C 4.3 steps"), ("S10", "median C 6.4 steps")]),
    ("PAMAP2 1.13, TEP 0.96, Sleep-EDF 1.33", [("S10", "median 1.13"), ("S10", "median 0.96"), ("S10", "median 1.33")]),
    ("PAMAP2 **0.82**, TEP **0.81**, Sleep-EDF **0.91**",
     [("S10", "[0.82, 0.82, 0.69]; median 0.82"), ("S10", "median 0.81 (Jensen"), ("S10", "[0.93, 0.91, 0.7]; median 0.91")]),
    ("corrupted-changing **−0.001 [−0.014, +0.015]**", [("S11", "A1 no syndrome (flags-only)    corrupted-changing acc   -0.001 [-0.014, +0.015]")]),
    ("corrupted-changing **−0.035 [−0.057, −0.012]**", [("S11", "A2 z syndrome only             corrupted-changing acc   -0.035 [-0.057, -0.012]")]),
    ("924 clean alarms vs 173", [("S11", "A0 173, A2 924, A3 450")]),
    ("corrupted-changing −0.006 [−0.018, +0.001]", [("S11", "-0.006 [-0.018, +0.001]")]),
    ("**−0.025 [−0.055, −0.004]**; mimic control +0.000", [("S11", "acc in stuck+saturation  -0.025 [-0.055, -0.004]"), ("S11", "acc in mimic (control)   +0.000")]),
    ("clean-changing **+0.037 [+0.016, +0.060]**; corrupted-stable −0.046 [−0.056, −0.036]",
     [("S11", "clean-changing acc       +0.037 [+0.016, +0.060]"), ("S11", "corrupted-stable acc     -0.046 [-0.056, -0.036]")]),
    ("corrupted-changing **−0.079 [−0.105, −0.047]**", [("S11", "A6 gated HMM fused             corrupted-changing acc   -0.079 [-0.105, -0.047]")]),
    ("detection −0.035 [−0.206, +0.084]; median delay 17.2 → 11.2 windows; clean alarms 173 → 121",
     [("S11", "detection rate           -0.035 [-0.206, +0.084]"), ("S11", "median delay 17.2 vs 11.2 windows"), ("S11", "CUSUM 173 vs per-step 121")]),
    ("corrupted-changing +0.002 [−0.017, +0.033]; attribution AUROC +0.026 [−0.003, +0.052]",
     [("S11", "+0.002 [-0.017, +0.033]"), ("S11", "attr_AUROC               +0.026 [-0.003, +0.052]")]),
    ("score **−0.93 [−3.07, +0.97]**; TNR +0.022 [+0.009, +0.038]; 17 of 750 decisions differ",
     [("S11c", "score -0.93 [-3.07, +0.97], TNR +0.022 [+0.009, +0.038]"), ("S11c", "decisions differ on 17 of 750 records")]),
    ("Differences reach 0.179", [("S11", "per-schedule cell accuracy = 0.179")]),
]
for txt, srcs in CASES:
    check(txt.replace("\u2212", "-") in plan, f"plan quotes: {txt[:70]}")
    for k, s in srcs:
        check(s in SRC[k], f"   {k} has: {s[:70]}")

print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
