"""X12a post hoc (descriptive, NOT a selection rule): the operating curve of the critic over the fixed grid of c,
from the stored X12a fold files. Shows what the registered nested rule gave up, and how much of that is driven by
subject 108. Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x12a_tradeoff.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))

import numpy as np  # noqa: E402

import x12a_calib as x12  # noqa: E402

R = [json.loads(p.read_text()) for p in sorted((ROOT / "caf" / "results" / "x12a").glob("fold*.json"))]
V = x12.CRIT
L = [f"X12a post hoc operating curve for {V} (fixed c, all 8 subjects; descriptive only)",
     f"{'c':>5} {'rate all':>9} {'rate w/o 108':>13} {'rate 108':>9} | {'X3 cs-flags':>11} {'X3 detect':>9} {'X3 isol':>8} |"
     f" {'X5 301-HMM':>10} {'X5 310-HMM':>10} {'310 det':>8} {'311 D-INCO':>10}"]
for i, c in enumerate(x12.GRID):
    ev = {r["subject"]: r["x3"]["clean_alarms"][V][i] for r in R}
    hr = {r["subject"]: x12.clean_rate(r, V, i)[1] for r in R}
    rate_all = sum(ev.values()) / sum(hr.values())
    rate_wo = sum(v for s, v in ev.items() if s != 108) / sum(v for s, v in hr.items() if s != 108)
    cs = np.mean([np.mean([sc[V][i]["corrupted-stable acc"] - sc["Flags-only HMM (per sensor)"]["corrupted-stable acc"]
                           for sc in r["x3"]["sched"]]) for r in R])
    det = np.nanmean([np.nanmean([sc[V][i]["detect"] for sc in r["x3"]["sched"]]) for r in R])
    iso = np.nanmean([np.nanmean([sc[V][i]["isolate"] for sc in r["x3"]["sched"]]) for r in R])

    def x5(key, f):
        return np.nanmean([f(c_) for r in R for c_ in r["x5"] if (c_["M"], c_["e"], c_["s"]) == key])
    a301 = x5((3, 0, 1), lambda c_: c_[V][i]["acc"] - c_["acc"]["HMM fused"])
    a310 = x5((3, 1, 0), lambda c_: c_[V][i]["acc"] - c_["acc"]["HMM fused"])
    d310 = x5((3, 1, 0), lambda c_: c_[V][i]["detect"])
    i311 = x5((3, 1, 1), lambda c_: c_[V][i]["D-INCO"])
    L.append(f"{c:>5.2f} {rate_all:>9.2f} {rate_wo:>13.2f} {ev[108] / hr[108]:>9.1f} | {100 * cs:>+11.1f} {det:>9.2f} "
             f"{iso:>8.2f} | {100 * a301:>+10.1f} {100 * a310:>+10.1f} {d310:>8.2f} {i311:>10.2f}")
txt = "\n".join(L)
print(txt)
(ROOT / "caf" / "results" / "x12a" / "tradeoff_posthoc.txt").write_text(txt, encoding="utf-8")
