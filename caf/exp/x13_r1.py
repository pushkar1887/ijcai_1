"""X13-R1 (plan, "X13-R1: per-sensor shift augmentation", registered 2026-12-07 before any run).

The critic is retrained with each sensor shifted by its own lag in [-20, +20] samples (edge-padded); everything else
as X13's S0r (same seeds and folds). Scored at inter-IMU lags 0 / 50 / 100 / 200 ms on X3's seed-0 streams (clean +
first 3 schedules), with the same lagged IMU per subject as X13's S3. One refit per fold, cached as
data/proc/models/x13_R1_fold<test>.pt.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x13_r1.py [--summary]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))

import numpy as np  # noqa: E402

import x03_pamap2 as x3  # noqa: E402
import x13_sensitivity as x13  # noqa: E402
from caf.data.splits import load_json  # noqa: E402

OUT = x13.OUT / "r1"
LAGS = (0, 50, 100, 200)
NAMES = [f"R1_{ms}ms" for ms in LAGS]
for ms, n in zip(LAGS, NAMES):
    x13.SETTINGS[n] = dict(refit={"critic_shift": 20}, jitter_ms=ms, cache="R1")


def det(res):
    return float(np.mean([np.nanmean([st["detect"] for k, st in r["streams"].items() if k != "clean"]) for r in res]))


def iso(res):
    ia = sum(st["isolated_episodes"] for r in res for k, st in r["streams"].items() if k != "clean")
    al = sum(st["alarmed_episodes"] for r in res for k, st in r["streams"].items() if k != "clean")
    return ia / max(al, 1)


def summarize(R, S):
    L = ["X13-R1 PAMAP2: critic retrained with per-sensor shifts up to +-20 samples (+-200 ms), otherwise as S0r. "
         "ERASE v3.1 (critic), c = 1, h = log 1000, 8 LOSO folds, clean + X3's first 3 schedules; lagged IMU as in S3.",
         f"{'setting':<12}" + "".join(f"{c.replace(' acc', ''):>20}" for c in x13.CELLS)
         + f"{'detect':>8}{'isolate':>8}{'clean alarms/IMU-h':>20}{'/bound':>8}{'events':>8}{'w/o 108':>9}{'on lagged IMU':>15}"]
    ev = {}
    for name in ["S0r", "S3_50ms", "S3_100ms", "S3_200ms"] + NAMES:
        res = R[name] if name in R else S[name]
        cells = [np.mean(list(x13.subj_cell(res, c).values())) for c in x13.CELLS]
        rate, bound = x13.clean_rate(res, name)
        e = {r["subject"]: r["streams"]["clean"]["alarm_events"] for r in res}
        ev[name] = e
        by = [r["streams"]["clean"].get("alarm_events_by_imu") for r in res]
        lagged = (sum(b[r["jitter_imu"]] for b, r in zip(by, res)) / max(sum(sum(b) for b in by), 1)) if all(b is not None for b in by) else float("nan")
        L.append(f"{name:<12}" + "".join(f"{v:>20.3f}" for v in cells) + f"{det(res):>8.3f}{iso(res):>8.3f}{rate:>20.2f}"
                 f"{rate / bound:>8.1f}{sum(e.values()):>8d}{sum(v for s, v in e.items() if s != 108):>9d}"
                 + (f"{lagged:>15.2f}" if lagged == lagged else f"{'-':>15}"))
    L.append("")
    r0, r50, r100 = (sum(ev[n].values()) for n in ("R1_0ms", "R1_50ms", "R1_100ms"))
    n0, n50 = (sum(v for s, v in ev[n].items() if s != 108) for n in ("R1_0ms", "R1_50ms"))
    ok1 = r100 <= 2 * r0 and n50 <= 2 * max(n0, 1)
    L.append(f"X13R-1 clean alarm events: 100 ms {r100} vs 0 ms {r0} ({r100 / max(r0, 1):.1f}x, all subjects); "
             f"50 ms without 108 {n50} vs {n0} ({n50 / max(n0, 1):.1f}x) -> {'met' if ok1 else 'not met'}")
    base = {c: x13.subj_cell(S["S0r"], c) for c in x13.CELLS}
    cur = {c: x13.subj_cell(R["R1_0ms"], c) for c in x13.CELLS}
    d = [100 * np.mean([cur[c][s] - base[c][s] for s in sorted(base[c])]) for c in x13.CELLS]
    dd = det(R["R1_0ms"]) - det(S["S0r"])
    ok2 = max(abs(x) for x in d) < 3 and dd >= -0.05
    L.append(f"X13R-2 at 0 ms vs S0r: cells {', '.join(f'{x:+.1f}' for x in d)} points; detection {dd:+.3f} -> {'met' if ok2 else 'not met'}")
    i200 = iso(R["R1_200ms"])
    L.append(f"X13R-3 isolation at 200 ms {i200:.3f} (S3: {iso(S['S3_200ms']):.3f}) -> {'met' if i200 >= 0.60 else 'not met'}")
    L.append("Per-subject clean alarm events (subject: " + ", ".join(str(s) for s in sorted(ev['R1_0ms'])) + "):")
    for name in ["S0r", "S3_50ms", "S3_100ms", "S3_200ms"] + NAMES:
        L.append(f"   {name:<10} " + " ".join(f"{ev[name][s]:>4d}" for s in sorted(ev[name])))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x13_r1_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    if not args.summary:
        splits = load_json(x3.PROC / "splits.json")
        raw = x3.load_streams(splits["all_ids"])
        for name in NAMES:
            path = OUT / f"{name}.json"
            if path.exists():
                continue
            t0 = time.time()
            log(f"{name} start")
            path.write_text(json.dumps(x13.run_setting(raw, splits, name, log), default=float), encoding="utf-8")
            log(f"{name} done ({time.time() - t0:.0f} s)")
    R = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("R1_*.json")}
    S = {n: json.loads((x13.OUT / "settings" / f"{n}.json").read_text(encoding="utf-8")) for n in ("S0r", "S3_50ms", "S3_100ms", "S3_200ms")}
    txt = summarize(R, S)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
