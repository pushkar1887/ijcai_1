"""X13 self-check: recompute cells, alarm ratios and the h-sweep from caf/results/x13/settings/*.json independently of the
summary code; check the summary and the quotes in the plan's X13 status block.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x13.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
R = Path(r"D:\ijcai\caf\results\x13")
S = (R / "summary.txt").read_text(encoding="utf-8")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
SET = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (R / "settings").glob("*.json")}
fails = 0
CELLS = ("clean-stable acc", "corrupted-stable acc", "corrupted-changing acc")
HOP = {"S7_win512": 256}
H = {"S1_log20": math.log(20), "S1_log100": math.log(100), "S1_log1e4": math.log(1e4)}


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


def cell(name, c):
    return np.mean([np.nanmean([st[c] for k, st in r["streams"].items() if k != "clean"]) for r in SET[name]])


def rate(name):
    ev = sum(r["streams"]["clean"]["alarm_events"] for r in SET[name])
    hrs = sum(r["streams"]["clean"]["hours"] for r in SET[name]) * 3
    bound = 3600.0 / (HOP.get(name, 128) / 100.0) * math.exp(-H.get(name, math.log(1000)))
    return ev / hrs, bound


check(len(SET) == 15, f"15 settings present ({len(SET)})")
check(all(len(v) == 8 and all(len(r["streams"]) == 4 for r in v) for v in SET.values()), "8 folds x (clean + 3 schedules) per setting")
for name in SET:
    vals = [cell(name, c) for c in CELLS]
    r_, b = rate(name)
    check(f"{name:<12}" + "".join(f"{v:>20.3f}" for v in vals) in S, f"{name}: cells {[round(v, 3) for v in vals]}")
    check(f"{r_:>20.2f}{r_ / b:>8.1f}" in S, f"{name}: clean alarms {r_:.2f} per IMU-h, {r_ / b:.1f}x bound")
s0 = [cell("S0", c) for c in CELLS]
for name in ("S1_log20", "S1_log100", "S1_log1e4"):
    check(np.allclose([cell(name, c) for c in CELLS], s0), f"{name}: accuracy identical to S0 (h only marks alarms)")
check(all(r["jitter_imu"] == q["jitter_imu"] for n in ("S3_50ms", "S3_100ms", "S3_200ms") for r, q in zip(SET[n], SET["S0"])),
      "the lagged IMU is the same per subject across offsets (and recorded for S0)")

# ---- post-hoc numbers, recomputed from the JSONs
ev = {n: {r["subject"]: r["streams"]["clean"]["alarm_events"] for r in SET[n]} for n in ("S0", "S3_50ms", "S3_100ms", "S3_200ms")}
check(sum(ev["S0"].values()) == 173 and ev["S0"][108] == 137, f"S0 clean events 173, subject 108 gives 137 ({sum(ev['S0'].values())}, {ev['S0'][108]})")
no108 = {n: sum(v for s, v in d.items() if s != 108) for n, d in ev.items()}
check(no108 == {"S0": 36, "S3_50ms": 80, "S3_100ms": 401, "S3_200ms": 810}, f"without 108: {no108}")
check(f"{no108['S3_50ms'] / no108['S0']:.1f}" == "2.2" and f"{no108['S3_100ms'] / no108['S0']:.1f}" == "11.1"
      and f"{no108['S3_200ms'] / no108['S0']:.1f}" == "22.5", "ratios without 108: 2.2 / 11.1 / 22.5")
check(sum(ev["S3_100ms"][s] > ev["S0"][s] for s in ev["S0"] if s != 108) == 6 and ev["S3_100ms"][107] == 0,
      "100 ms: 6 of the other 7 subjects rise, 107 stays at 0")
check(all(ev["S3_200ms"][s] > ev["S0"][s] for s in ev["S0"]), "200 ms: all 8 subjects rise")
check(all(SET["S0"][i]["streams"]["clean"]["hours"] == SET[n][i]["streams"]["clean"]["hours"]
          for n in ("S3_50ms", "S3_100ms", "S3_200ms") for i in range(8)), "S0 and S3 clean hours identical per subject")
r20, r1e4 = rate("S1_log20")[0], rate("S1_log1e4")[0]
check(f"{r20 / r1e4:.1f}" == "3.5", f"clean alarms fall {r20 / r1e4:.2f}x from log 20 to log 1e4 (bound 500x)")
P = (R / "s7_matched_posthoc.txt").read_text(encoding="utf-8")
M = json.loads((R / "posthoc" / "S7_win512_wc4.json").read_text(encoding="utf-8"))
SET["S7m"] = M
for c, want in zip(CELLS, ("0.871", "0.827", "0.485")):
    check(f"{cell('S7m', c):.3f}" == want and f"S7 matched {want}" in P, f"S7 matched {c} = {want}")
d = 100 * np.mean([np.nanmean([st["corrupted-changing acc"] for k, st in a["streams"].items() if k != "clean"])
                   - np.nanmean([st["corrupted-changing acc"] for k, st in b["streams"].items() if k != "clean"])
                   for a, b in zip(M, SET["S0"])])
check(f"{d:+.1f}" == "+5.2", f"S7 matched corrupted-changing vs S0 {d:+.1f}")
check(all(len(r["streams"]) == 4 for r in M) and [r["subject"] for r in M] == [r["subject"] for r in SET["S0"]], "S7 matched: same subjects, 4 streams")

CASES = [
    ("| S7 window 5.12 s | 0.872 | 0.823 | 0.680 | **24.7** | 24.7 | 0.224 | 0.692 | 3.94 (2.8\u00d7) |",
     ["S7_win512                  0.872               0.823               0.680          24.7    24.7   0.224   0.692                3.94     2.8"]),
    ("| S3 lag 200 ms | 0.861 | 0.827 | 0.408 | 2.5 | 2.5 | 0.392 | **0.438** | 40.50 (14.4\u00d7) |",
     ["S3_200ms                   0.861               0.827               0.408           2.5     2.5   0.392   0.438               40.50    14.4"]),
    ("| S4 \u0394 = 10 s | 0.867 | 0.836 | 0.412 | 2.1 | 2.1 | 0.385 | 0.734 | 8.18 (2.9\u00d7) |",
     ["S4_gap10s                  0.867               0.836               0.412           2.1     2.1   0.385   0.734                8.18     2.9"]),
    ("| S0 (cached) | 0.879 | 0.840 | 0.433 | 0.0 | 1.3 | 0.390 | 0.707 | 7.25 (2.6\u00d7) |",
     ["S0                         0.879               0.840               0.433           0.0     1.3   0.390   0.707                7.25     2.6"]),
    ("Clean alarms vs S0 (7.25 per IMU-h): 50 ms 1.3\u00d7, 100 ms 3.2\u00d7, 200 ms 5.6\u00d7. Tolerance (\u2264 2\u00d7) = **50 ms**",
     ["offset 50 ms: clean alarms 9.60 per IMU-hour = 1.3x S0", "offset 100 ms: clean alarms 23.31 per IMU-hour = 3.2x S0",
      "offset 200 ms: clean alarms 40.50 per IMU-hour = 5.6x S0", "every smaller offset too): 50 ms"]),
    ("detection 0.474 / 0.432 / 0.390 / 0.333 (non-increasing); clean alarms \u00f7 bound **0.1 / 0.4 / 2.6 / 18.6**",
     ["accuracy identical True; detection [0.474, 0.432, 0.39, 0.333] (non-increasing: True); clean alarms / bound [0.1, 0.4, 2.6, 18.6]"]),
    ("S2, S4 (both), S5 (both), S6 move \u2264 2.1 points (refit noise floor 1.3); **S7 moves 24.7**",
     ["S2_T_off yes (1.5), S4_gap10s yes (2.1), S4_gap120s yes (1.2), S5_w32 yes (1.1), S5_w64 yes (1.0), S6_noise10 yes (1.8), S7_win512 NO (24.7); noise floor S0r 1.3"]),
    ("clean-stable 0.871 (\u22120.8 vs S0), corrupted-stable 0.827 (\u22121.3), corrupted-changing **0.485 (+5.2)**", []),
    ("S0 36 events; lag 50 ms 80 (**2.2\u00d7**); 100 ms 401 (11.1\u00d7); 200 ms 810 (22.5\u00d7)", []),
    ("clean alarms fall only 3.5\u00d7 (18.19 \u2192 5.24 per IMU-h) while the bound falls 500\u00d7",
     ["S1_log20                   0.879               0.840               0.433           0.0     1.3   0.474   0.694               18.19",
      "S1_log1e4                  0.879               0.840               0.433           0.0     1.3   0.333   0.718                5.24"]),
]
for c, s in zip(CELLS, ("-0.8", "-1.3", "+5.2")):
    check(f"d vs S0 {s}" in P.split(c)[1].split("\n")[0], f"post-hoc file: {c} d vs S0 {s}")
for txt, srcs in CASES:
    check(txt.replace("\u2212", "-") in plan, f"plan quotes: {txt[:70]}")
    for s in srcs:
        check(s in S, f"   summary has: {s[:70]}")
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
