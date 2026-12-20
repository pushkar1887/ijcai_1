"""The stop rule of plan 10 (E0) and 13, computed from the saved E0 outcomes. Development data.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e0_stop.py plant=_r2:"shape, 1,4,8" wearables=:"joint + parts, 1,4,8 old ratio" icu=:"joint + parts"
Each argument: field=tag:recipe, or field=tag/tag of the baseline run:recipe. Exact promise = every left-out fit must agree (use "all"); in the ICU the split limit (use "one").
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402

KEEP, ALPHA, AT, B = ROOT / "data" / "proc" / "e0", 0.125, 0.10, 4000


def load(f, what, tag):
    return bench.stack([pickle.loads(p.read_bytes()) for p in sorted(KEEP.glob(f"{f}_{what}{tag}_[0-9].pkl"))])


def per_world(o, q, s):
    """False blame and net right per cut and world, worlds in one common order; NaN where a world has no such case."""
    u = np.unique(o["world"])
    F = np.array([bench.by_world(f.astype(float), o["world"])[1] for f in o["false"][q]])
    N = np.full((len(F), len(u)), np.nan)
    for i in range(len(F)):
        w, v = bench.net(o, q, i, s)
        N[i, np.searchsorted(u, w)] = v
    return F, N


def at_equal(F, N, i):
    """Net right at measured false blame AT over the worlds i, as bench.curve does."""
    fb, nt = F[:, i].mean(1), np.nanmean(N[:, i], 1)
    k = np.argsort(fb, kind="stable")
    fb, nt = np.r_[0.0, fb[k]], np.maximum.accumulate(np.r_[0.0, nt[k]])
    x = np.unique(fb)
    return float(np.interp(AT, x, [nt[fb == v].max() for v in x]))


def field(f, tag, name):
    tag, ctag = tag.split("/") if "/" in tag else (tag, tag)
    c = load(f, "classic", ctag)
    use, g = "one" if f == "icu" else "all", np.random.default_rng(0)
    q, a = (name, use), bench.ALPHAS.index(ALPHA)
    v = load(f, "variants", tag) if list(KEEP.glob(f"{f}_variants{tag}_[0-9].pkl")) else None
    if v is None or q not in v["code"]:                                     # second round of E0
        v = load(f, "upgrade", tag)
    if q not in v["code"]:
        raise SystemExit(f"{f}: no recipe {q}; there are {sorted({k[0] for k in v['code']})}")
    main, every = bench.select(v), bench.select(v, drop=())
    fa = bench.by_world(v["false"][q][a].astype(float), v["world"])[1]
    m, lo, hi = bench.ci(fa)
    n_all, n_main = bench.ci(bench.net(v, q, a, every)[1]), bench.ci(bench.net(v, q, a, main)[1])
    one = lo <= ALPHA
    two = n_all[0] >= 0.30 and n_main[0] >= 0.25
    print(f"\n{f}: {name} ({use}), {len(fa)} unseen worlds, promise {ALPHA}")
    print(f"  1 false blame {m:.3f} [{lo:.3f}, {hi:.3f}] -> {'ok' if one else 'FAILS'}")
    print(f"  2 net right {n_all[0]:.3f} [{n_all[1]:.3f}, {n_all[2]:.3f}] (needs 0.30), without stuck {n_main[0]:.3f} [{n_main[1]:.3f}, {n_main[2]:.3f}] (needs 0.25) -> {'ok' if two else 'FAILS'}")
    sc = bench.select(c)
    assert (v["meta"] == c["meta"]).all() and (v["fam"] == c["fam"]).all(), "different cases"
    M = {k[0]: per_world(c, k, sc) for k in c["code"]}
    every_w = np.arange(len(np.unique(v["world"])))
    base = {k: at_equal(*x, every_w) for k, x in M.items()}
    best = max(base, key=base.get)
    ok3 = False
    for u in ("all", "one") if use == "all" else ("one",):
        X = per_world(v, (name, u), main)
        d0 = at_equal(*X, every_w) - base[best]
        b = [g.integers(0, len(every_w), len(every_w)) for _ in range(B)]
        d = [at_equal(*X, i) - at_equal(*M[best], i) for i in b]
        l, h = np.quantile(d, [.025, .975])
        ok = d0 > 0
        ok3 = ok if u == use else ok3
        print(f"  3 at {AT:.0%} measured false blame ({u}): {d0 + base[best]:.3f} against {base[best]:.3f} ({best}), difference {d0:+.3f} [{l:+.3f}, {h:+.3f}]"
              f" -> {'ok' if ok else 'FAILS'}{'' if l > 0 or not ok else ', but the interval includes 0'}")
    return one and two and ok3


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = {}
    for a in sys.argv[1:]:
        f, x = a.split("=", 1)
        tag, name = x.split(":", 1)
        r[f] = field(f, tag, name)
    print(f"\npassed: {[k for k, v in r.items() if v]}, failed: {[k for k, v in r.items() if not v]} -> freeze {'allowed' if sum(r.values()) >= 2 else 'NOT allowed'} (needs 2 of 3 fields)")
