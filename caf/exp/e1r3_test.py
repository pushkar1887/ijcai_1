"""E1R-3 test (plan 10, written down on 2026-12-29 before the run): the E1R test unchanged (caf/exp/e1r_test.py, through it
caf/exp/e1_test.py), where VOUCH is the combination of caf/exp/e1r3.py (VOUCH-3 + R5C, and R5J in the ICU) and the baselines are E1R's own
outcome files. Promise 0.10, equal measured false blame, 10,000 resamples of worlds.
Level 1 (plan 9.5) decides: a field passes if the combination minus the best of B1 to B7 is at least 0; E1R-3 passes in at least two of three.
Level 3, shown: the line written before E1R (the 95% interval above 0). Also shown, as written down before the run: the combination minus
VOUCH-3 on the same cases and the same machine (arm "V3 check"), and whether "V3 check" repeats E1R-2's outcome files.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e1r3_test.py      -> caf/results/e1r3/e1r3.txt
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import e1r  # noqa: E402
import e1r_test  # noqa: E402,F401  (sets the round-2 sets, promise and split)
import e1_test as t  # noqa: E402
from e1r3 import same_cases  # noqa: E402

NEW, OLD, E1R2 = (ROOT / "data" / "proc" / x for x in ("e1r3", "e1r", "e1r2"))
t.OUT = ROOT / "caf" / "results" / "e1r3" / "e1r3.txt"
t.__doc__ = __doc__


def load(data, what):
    """VOUCH (the combination and "V3 check") from this run; the baselines from E1R, as E1R-2 used them."""
    fs = sorted((NEW if what == "vouch" else OLD).glob(f"{data}_{what}_*_*.pkl"))
    return bench.stack([pickle.loads(p.read_bytes()) for p in fs]) if fs else None


t.load = load


def check_files():
    """Every fold is there, and its cases are E1R's (both baseline files), before anything is scored."""
    L = []
    for data, n in e1r.FOLDS.items():
        for k in range(n):
            p = NEW / f"{data}_vouch_0_{k}.pkl"
            if not p.exists():
                raise SystemExit(f"{p.name} is missing; nothing is scored")
            r = pickle.loads(p.read_bytes())
            for what in ("classic", "learned"):
                if not same_cases(pickle.loads((OLD / f"{data}_{what}_0_{k}.pkl").read_bytes()), r):
                    raise SystemExit(f"{data} fold {k}: the cases differ from E1R's ({what}); stop")
        L.append(f"  {data}: {n} folds, every fold's cases equal E1R's classic and learned files")
    return L


def repeat_e1r2():
    """Does "V3 check" repeat E1R-2's VOUCH-3, fold by fold? The outcome tables (code, null, delay, false) of the versions the test reads
    ("all"; VitalDB "one") must be equal; the cut values are compared to the largest relative difference (a CPU's last digits)."""
    L = []
    for data, n in e1r.FOLDS.items():
        use = "one" if data in t.SPLIT else "all"
        same, rel, plus = 0, 0.0, [0, 0]
        for k in range(n):
            a = pickle.loads((NEW / f"{data}_vouch_0_{k}.pkl").read_bytes())
            b = pickle.loads((E1R2 / f"{data}_vouch_0_{k}.pkl").read_bytes())
            qa, qb = ("V3 check", use), ("VOUCH", use)
            same += all(np.array_equal(a[x][qa], b[x][qb]) for x in ("code", "null", "delay", "false"))
            ca, cb = np.asarray(a["cuts"][qa], float), np.asarray(b["cuts"][qb], float)
            rel = max(rel, float(np.max(np.abs(ca - cb) / np.maximum(np.abs(cb), 1e-12))))
            if ("V3 check", "plus") in a["code"]:                           # a version the test does not read
                plus[0] += int((a["code"][("V3 check", "plus")] != b["code"][("VOUCH", "plus")]).sum())
                plus[1] += a["code"][("V3 check", "plus")].size
        L.append(f"  {data}: outcomes of '{use}' equal to E1R-2's VOUCH-3 on {same} of {n} folds; cut values: largest relative difference {rel:.1e}"
                 + (f"; version 'plus' (not read by the test): {plus[0]} of {plus[1]} outcome codes differ" if plus[1] else ""))
    return L


def compare(arm):
    """Per field: arm minus "V3 check", each at equal measured false blame = the promise on its own curve, paired over worlds."""
    g, L = np.random.default_rng(0), []
    for field, (d,) in t.FIELD.items():
        o = load(d, "vouch")
        s, use = bench.select(o), "one" if d in t.SPLIT else "all"
        W = {a: [t.per_world(o, (a, use), s)] for a in (arm, "V3 check")}
        n, al = len(np.unique(o["world"])), t.ALPHA[d]
        v = {a: t.value(W[a], np.arange(n), al) for a in W}
        boot = []
        for _ in range(t.B):
            i = g.integers(0, n, n)
            boot.append(t.value(W[arm], i, al) - t.value(W["V3 check"], i, al))
        lo, hi = np.quantile(boot, [.025, .975])
        p = float((np.sum(np.array(boot) <= 0) + 1) / (t.B + 1))
        a = bench.ALPHAS.index(0.10)
        fb = {x: bench.by_world(o["false"][(x, use)][a].astype(float), o["world"])[1].mean() for x in W}
        L.append(f"  {field} ({d}): combination {v[arm]:.3f}, VOUCH-3 {v['V3 check']:.3f}, difference {v[arm] - v['V3 check']:+.3f} "
                 f"[{lo:+.3f}, {hi:+.3f}], one-sided p {p:.4f}; false blame at the promised limit {fb[arm]:.3f} against {fb['V3 check']:.3f}")
    return L


def decide(rows):
    """Level 1 of plan 9.5: {field: VOUCH minus the best baseline, unrounded} -> lines; a field passes at 0 or above (a tie passes)."""
    n = sum(x >= 0 for x in rows.values())
    L = [f"  {f}: {x:+.4f} -> {'pass' if x >= 0 else 'no pass (a loss: close or fail, never a pass)'}" for f, x in rows.items()]
    L.append(f"E1R-3, level 1: {n} of {len(rows)} fields -> {'PASS' if n >= 2 else 'NO PASS'} (needs 2 of 3)")
    return L


def level1():
    """The unrounded difference of each field, exactly as the E1 test computes it (one data set per field here)."""
    rows = {}
    for field, (d,) in t.FIELD.items():
        M, W, n = t.curve_stats(d)
        v = {k: t.value(W[k], np.arange(n), t.ALPHA[d]) for k in W}
        rows[field] = v["VOUCH"] - v[max((k for k in v if k != "VOUCH"), key=v.get)]
    return decide(rows)


def main():
    head = ["Cases:"] + check_files()
    t.main()                                                                # level 3 and every number of the E1 test, into t.OUT
    body = t.OUT.read_text(encoding="utf-8")
    extra = (["", "Level 1 (plan 9.5, decides): the combination minus the best of B1 to B7 at equal measured false blame = the promise"]
             + level1()
             + ["The line 'E1 main test' above is level 3: the line written before E1R (the 95% interval above 0), shown, not deciding.", "",
                "Shown, written down before the run: the combination minus VOUCH-3 on the same cases and machine (arm V3 check), 10,000 resamples"]
             + compare("VOUCH")
             + ["", "Does V3 check repeat E1R-2 (outcome tables equal; cut values to their last digits)?"] + repeat_e1r2())
    out = "\n".join(head) + "\n\n" + body + "\n".join(extra) + "\n"
    t.OUT.write_text(out, encoding="utf-8")
    print("\n".join(head + [""] + extra))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
