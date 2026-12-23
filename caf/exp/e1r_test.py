"""E1R test (plan 7.5, 10, written down before the run): exactly the E1 test of caf/exp/e1_test.py, on the round-2 test sets. Per field, VOUCH-2
against the best of B1 to B7 at equal measured false blame = the promise (0.10 everywhere), paired, 95% interval from 10,000 resamples of
worlds; a field passes if the interval is above 0; E1R needs two of three fields. Reads data/proc/e1r/ only.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e1r_test.py      -> caf/results/e1r/e1r.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import e1_test as t  # noqa: E402

t.KEEP, t.OUT = ROOT / "data" / "proc" / "e1r", ROOT / "caf" / "results" / "e1r" / "e1r.txt"
t.ALPHA = {"hydraulic": 0.10, "luo": 0.10, "vitaldb": 0.10}
t.FIELD = {"plant": ("hydraulic",), "wearables": ("luo",), "icu": ("vitaldb",)}
t.SPLIT = {"vitaldb"}
t.__doc__ = __doc__                                                         # the table says which test it is

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t.main()
