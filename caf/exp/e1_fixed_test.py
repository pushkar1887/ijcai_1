"""E1 after the SD-floor fix (round 2, plan 15 row 22): the registered E1 test and the outcome table of caf/exp/e1_test.py and
caf/exp/e1_outcomes.py, unchanged, on the per-fold files redone with the frozen method after the fix. The first E1 files are kept in
data/proc/e1/bad_sd_floor/ and its tables in caf/results/e1/e1.txt and outcomes.txt; these go to e1_fixed.txt and outcomes_fixed.txt.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e1_fixed_test.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import e1_outcomes as o  # noqa: E402
import e1_test as t  # noqa: E402

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t.OUT = ROOT / "caf" / "results" / "e1" / "e1_fixed.txt"
    t.main()
    o.OUT = ROOT / "caf" / "results" / "e1" / "outcomes_fixed.txt"
    o.main()
