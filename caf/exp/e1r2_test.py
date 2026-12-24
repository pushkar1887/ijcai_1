"""E1R-2 test (plan 10, written down before the run): the E1R test unchanged (caf/exp/e1r_test.py, through it caf/exp/e1_test.py) on
data/proc/e1r2/, where VOUCH is VOUCH-3 and the baselines are E1R's own outcome files. Promise 0.10; a field passes if the 95% interval is above
0; E1R-2 passes in at least two of three fields.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e1r2_test.py      -> caf/results/e1r2/e1r2.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import e1r_test  # noqa: E402,F401  (sets the round-2 sets, promise and split)
import e1_test as t  # noqa: E402

t.KEEP, t.OUT = ROOT / "data" / "proc" / "e1r2", ROOT / "caf" / "results" / "e1r2" / "e1r2.txt"
t.__doc__ = __doc__

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t.main()
