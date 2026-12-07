"""X13-R1 self-check: recompute cells, detection, isolation, clean alarms (per subject and per IMU) and the three
verdicts from caf/results/x13/r1/*.json independently of x13_r1.summarize; check the summary and the plan's quotes.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x13_r1.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
R = Path(r"D:\ijcai\caf\results\x13")
S = (R / "r1" / "summary.txt").read_text(encoding="utf-8")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
SET = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (R / "r1").glob("R1_*.json")}
for n in ("S0r", "S3_50ms", "S3_100ms", "S3_200ms"):
    SET[n] = json.loads((R / "settings" / f"{n}.json").read_text(encoding="utf-8"))
CELLS = ("clean-stable acc", "corrupted-stable acc", "corrupted-changing acc")
fails = 0


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


def faulted(res, key):
    return [[st[key] for k, st in r["streams"].items() if k != "clean"] for r in res]


def cell(name, c):
    return float(np.mean([np.nanmean(x) for x in faulted(SET[name], c)]))


def det(name):
    return float(np.mean([np.nanmean(x) for x in faulted(SET[name], "detect")]))


def iso(name):
    return sum(map(sum, faulted(SET[name], "isolated_episodes"))) / max(sum(map(sum, faulted(SET[name], "alarmed_episodes"))), 1)


def events(name, drop108=False):
    return sum(r["streams"]["clean"]["alarm_events"] for r in SET[name] if not (drop108 and r["subject"] == 108))


def rate_ratio(name):
    hrs = sum(r["streams"]["clean"]["hours"] for r in SET[name]) * 3
    return events(name) / hrs / (3600 / 1.28 * math.exp(-math.log(1000)))


check(len([k for k in SET if k.startswith("R1_")]) == 4 and all(len(SET[k]) == 8 for k in SET), "4 R1 settings x 8 folds")
check(all(r["jitter_imu"] == q["jitter_imu"] for n in ("R1_50ms", "R1_100ms", "R1_200ms") for r, q in zip(SET[n], SET["S3_50ms"])),
      "R1 lags the same IMU per subject as S3")
for n in ("S0r", "S3_50ms", "S3_100ms", "S3_200ms", "R1_0ms", "R1_50ms", "R1_100ms", "R1_200ms"):
    line = f"{n:<12}" + "".join(f"{cell(n, c):>20.3f}" for c in CELLS) + f"{det(n):>8.3f}{iso(n):>8.3f}"
    check(line in S, f"{n}: cells/detect/isolate {line[12:].split()}")
    check(f"{rate_ratio(n):>8.1f}{events(n):>8d}{events(n, True):>9d}" in S, f"{n}: {events(n)} events ({events(n, True)} w/o 108), {rate_ratio(n):.1f}x bound")
share = {n: sum(r["streams"]["clean"]["alarm_events_by_imu"][r["jitter_imu"]] for r in SET[n])
         / sum(sum(r["streams"]["clean"]["alarm_events_by_imu"]) for r in SET[n]) for n in ("R1_0ms", "R1_50ms", "R1_100ms", "R1_200ms")}
check([f"{v:.2f}" for v in share.values()] == ["0.38", "0.38", "0.38", "0.37"], f"lagged IMU share {share}")
check(all(sum(r["streams"]["clean"]["alarm_events_by_imu"]) == r["streams"]["clean"]["alarm_events"] for n in share for r in SET[n]),
      "per-IMU counts add up to the totals")
check(events("R1_100ms") <= 2 * events("R1_0ms") and events("R1_50ms", True) <= 2 * events("R1_0ms", True), "X13R-1 met")
d = [100 * np.mean([np.nanmean(a) - np.nanmean(b) for a, b in zip(faulted(SET["R1_0ms"], c), faulted(SET["S0r"], c))]) for c in CELLS]
check([f"{x:+.1f}" for x in d] == ["+0.1", "+0.5", "+0.8"] and f"{det('R1_0ms') - det('S0r'):+.3f}" == "-0.017", f"X13R-2 cells {d}, detection")
check(f"{iso('R1_200ms'):.3f}" == "0.679" and iso("R1_200ms") >= 0.60, "X13R-3 isolation at 200 ms 0.679")
sub = lambda n: {r["subject"]: r["streams"]["clean"]["alarm_events"] for r in SET[n]}  # noqa: E731
check(sub("S0r")[102] == 9 and sub("R1_0ms")[102] == 35 and sub("S0r")[108] == 133 and sub("R1_0ms")[108] == 92, "subject 102: 9 -> 35; 108: 133 -> 92")
check(f"{events('R1_200ms') / events('R1_0ms'):.2f}" == "1.26", "R1 200 ms vs 0 ms: +26%")
for txt in ("| **R1, 0 ms** | 0.868 | 0.850 | 0.441 | 0.360 | 0.689 | 149 (57) | 2.2 | 0.38 |",
            "| **R1, 200 ms** | 0.868 | 0.846 | 0.424 | 0.356 | 0.679 | 188 (85) | 2.8 | 0.37 |",
            "| S0r (no augmentation) | 0.867 | 0.845 | 0.433 | 0.377 | 0.754 | 170 (37) | 2.5 | — |",
            "| S3 lag 50 / 100 / 200 ms | 0.870 / 0.859 / 0.861 | 0.842 / 0.832 / 0.827 | 0.431 / 0.424 / 0.408 | 0.410 / 0.382 / 0.392 | 0.712 / 0.525 / 0.438 | 229 / 556 / 966 (80 / 401 / 810) | 3.4 / 8.3 / 14.4 | not recorded |",
            "| X13R-1 | Clean alarm events: 100 ms 165 vs 0 ms 149 (1.1×); 50 ms without subject 108: 58 vs 57 (1.0×) | **Met** |",
            "| X13R-2 | At 0 ms vs S0r: cells +0.1 / +0.5 / +0.8 points; detection -0.017 | **Met** |",
            "| X13R-3 | Isolation at 200 ms 0.679 (S3: 0.438) | **Met** |"):
    check(txt.replace("\u2212", "-") in plan, f"plan quotes: {txt[:60]}")
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
