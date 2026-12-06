"""X12a self-check: which IMU raises the critic's false alarms on each clean test subject (c = 1)?
Hypothesis: subject 108's alarms sit on the hand IMU (mirrored placement), not spread over all three.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x12a_subject108.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))

import numpy as np  # noqa: E402

import x03_pamap2 as x3  # noqa: E402
import x04_unseen as x4  # noqa: E402
import x12a_calib as x12  # noqa: E402
from caf.data.splits import load_json  # noqa: E402

splits = load_json(x3.PROC / "splits.json")
raw = x3.load_streams(splits["all_ids"])
lines = ["Critic alarm events on the clean test stream per IMU (hand, chest, ankle), c = 1, and the share of "
         "steps where each IMU's pairwise-min log e-value is > 0"]
for fd in splits["folds"]:
    fold, streams = x4.get_fold(raw, fd, print)
    s = fd["test"][0]
    d = x12.score_stream(fold, streams[s]["X"], streams[s]["y"], [])
    o = x12.decode_grid(fold, d, x12.CRIT)
    al = (o["Gamma"][0] >= x12.H).sum(0)
    cr = d["crit"]
    pm = np.where(np.isnan(cr).all(-1), np.nan, np.nanmin(np.where(np.isnan(cr).all(-1, keepdims=True), 0, cr), -1))
    pos = np.nanmean(pm > 0, 0)
    # pairwise view: mean conformal log e of each ordered pair (target m vs partner j)
    pair = np.nanmean(cr, 0)
    lines.append(f"  {s}: alarms {al.tolist()}  share pmin>0 {np.round(pos, 2).tolist()}  "
                 f"mean pair log e [h-c {pair[0, 1]:+.2f}, h-a {pair[0, 2]:+.2f}, c-a {pair[1, 2]:+.2f}]")
txt = "\n".join(lines)
print(txt)
(ROOT / "caf" / "results" / "x12a" / "subject108_check.txt").write_text(txt, encoding="utf-8")
