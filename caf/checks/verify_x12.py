"""X12 self-check: recompute the Mondrian/pooled rates and the LTT split statistics from the result JSONs, compare
with the summaries, and check the quotes in the plan's X12 status block.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x12.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\ijcai")
sys.path.insert(0, r"D:\ijcai\caf\exp")
R = Path(r"D:\ijcai\caf\results\x12")
S = (R / "summary.txt").read_text(encoding="utf-8")
D = (R / "ltt_diagnostic_posthoc.txt").read_text(encoding="utf-8")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
fails = 0


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


data = {n: json.loads((R / f"{k}.json").read_text(encoding="utf-8")) for k, n in (("pamap2", "PAMAP2"), ("tep", "TEP"), ("sleep", "Sleep-EDF"))}
for ds, d in data.items():
    m = d["mondrian"]
    hrs = sum(v["hours"] * v["M"] for v in m.values())
    mo, po = sum(v["mondrian"] for v in m.values()) / hrs, sum(v["pooled"] for v in m.values()) / hrs
    check(f"{ds:<10} Mondrian {mo:.4f}" in S and f"pooled {po:.4f}" in S, f"X12-2 {ds}: Mondrian {mo:.4f}, pooled {po:.4f}")
check(len(data["PAMAP2"]["mondrian"]) == 8 and len(data["Sleep-EDF"]["mondrian"]) == 5, "X12-2: 8 PAMAP2 folds, 5 Sleep-EDF folds")
check(len({r[0] for r in data["TEP"]["ltt"]}) == 250 and len({r[0] for r in data["Sleep-EDF"]["ltt"]}) == 20
      and len({r[0] for r in data["PAMAP2"]["ltt"]}) == 8, "X12-3 units: 8 / 250 / 20")
# LTT split statistics recomputed through the module (same seed) must reproduce the summary
import x12_guarantees as x12  # noqa: E402
for ds, d in data.items():
    s = x12.ltt_splits(d["ltt"], True, seed=12)
    check(f"{ds:<10} unit splits                 violations {s['viol']:>3}/200" in S, f"X12-3 {ds} unit violations {s['viol']}")
# saturation numbers
for ds, d in data.items():
    b = np.array([r[1] for r in d["ltt"]])
    c = np.array([r[2] for r in d["ltt"]], bool)
    e = b >= 0.99
    check(f"{ds:<10} max belief >= 0.99: share {e.mean():.3f}, error among them {1 - c[e].mean():.3f}" in D,
          f"saturation {ds}: {e.mean():.3f} / {1 - c[e].mean():.3f}")

CASES = [
    ("PAMAP2 8.09 vs **7.25**; TEP 0.0008 vs **0.0000** (process runs 0.0010 vs 0.0001, 58 vs 3 events); Sleep-EDF 0.0652 vs 0.0794",
     [(S, "Mondrian 7.2528 (2.6x)   pooled 8.0913"), (S, "TEP        Mondrian 0.0000 (0.0x)   pooled 0.0008"),
      (S, "process      Mondrian 0.0001 (0.0x)  pooled 0.0010"), (S, "Sleep-EDF  Mondrian 0.0794 (0.7x)   pooled 0.0652")]),
    ("**2.6×** (X12-2; 7 of 8 subjects ≤ 0.8×, subject 108 at 14.3×)", [(S, "108          Mondrian 40.3131 (14.3x)"), (S, "102          Mondrian 2.1484 (0.8x)")]),
    ("PAMAP2 **84** (116 abstentions), TEP **0** (200 abstentions), Sleep-EDF **84** (coverage 0.817). Window splits: 0 / 0 / **15**",
     [(S, "abstain 116"), (S, "Sleep-EDF  unit splits                 violations  84/200"), (S, "coverage median 0.817"),
      (S, "Sleep-EDF  window splits (diagnostic)  violations  15/200")]),
    ("86.6% of windows at max belief ≥ 0.99, with **10.3%**", [(D, "PAMAP2     max belief >= 0.99: share 0.866, error among them 0.103")]),
    ("71.2% at ≥ 0.99 with **18.4%** wrong", [(D, "TEP        max belief >= 0.99: share 0.712, error among them 0.184")]),
    ("70.8% at ≥ 0.99 with 6.1% wrong", [(D, "Sleep-EDF  max belief >= 0.99: share 0.708, error among them 0.061")]),
    ("unit splits: PAMAP2 **84**, TEP **28**, Sleep-EDF **84** violations of 200 (coverage 0.83 / 0.59 / 0.82)",
     [(D, "TEP        unit splits    violations  28/200"), (D, "coverage median 0.831"), (D, "coverage median 0.592")]),
]
for txt, srcs in CASES:
    check(txt.replace("\u2212", "-") in plan, f"plan quotes: {txt[:70]}")
    for src, s in srcs:
        check(s in src, f"   source has: {s[:70]}")
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
