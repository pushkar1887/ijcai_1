"""E8R's new code paths against E8's, on development data only (plan 10, E8R). Two checks:
    dsads  wearables_folds() with 8 folds of one person (caf.bench_fresh.fold_imu_bench) against wearables("dsads", 0): equal outputs
    cinc   icu_task() with the alarm truth as its label against vtac(dev=True) (CinC 2015 in E8's random split): equal outputs
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\e8r_equiv.py <dsads|cinc>   -> caf/results/e8/e8r_equiv_<what>.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

import e8  # noqa: E402


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    if isinstance(a, float):
        return a == b or (np.isnan(a) and np.isnan(b))
    return a == b


def main(what):
    if what == "dsads":
        from caf.bench_fresh import fold_imu_bench
        from caf.data import fresh
        from caf.fields import imu
        ref = e8.wearables("dsads", 0)
        I = imu.fresh("dsads")
        new = e8.wearables_folds(I, fold_imu_bench(I, 8, reps=4), {q: fresh.dsads(q)[1] - 1 for q in fresh.DSADS["people"]}, 19, 0, e8.ALPHA["dsads"])
    else:
        ref = e8.vtac(dev=True)
        R = e8.cinc_as_vtac()
        new = e8.icu_task([r for r in R if r["true"]], R, lambda e: int(e["true"]), e8.ALPHA["cinc"], lost_on=lambda e: e["true"])
        ref.pop("lost_false_alarms", None), new.pop("lost_false_alarms", None)
    ok = same(ref, new)
    lines = [f"{what}: E8R's code path {'gives' if ok else 'does NOT give'} E8's outputs ({len(ref['items'])} items, trust limit {ref['lim']:.6g}, "
             f"trust lost {ref['lost']:.6f})"]
    out = ROOT / "caf" / "results" / "e8" / f"e8r_equiv_{what}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
