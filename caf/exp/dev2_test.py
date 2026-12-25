"""Round 2 development table (plan 7.5, 15): every VOUCH-2 variant against the best baseline, per development dataset, with the numbers of the
E1 test (net right at equal measured false blame = the promise; one broken sensor, medium and large faults, stuck left out) and at the
promised limit. Paired 95% interval from 2,000 resamples of worlds. Development only: nothing here may enter the paper as a result.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\dev2_test.py [data ...]      -> caf/results/dev2/dev2.txt
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import e1_test as t  # noqa: E402

DEV, E1, OUT = ROOT / "data" / "proc" / "dev2", ROOT / "data" / "proc" / "e1", ROOT / "caf" / "results" / "dev2" / "dev2.txt"
ALPHA = {"pamap2": .125, "tep": .125, "cinc": .125, "dsads": .125, "realdisp": .10, "vtac": .10, "plant": .10}
SETS, NB = ("s1", "s2", "s3", "joint", "s4", "s5", "r3a", "r3b", "r3c", "r4a"), 2000


def stack(folder, data, what):
    fs = sorted(folder.glob(f"{data}_{what}_*_*.pkl"))
    return bench.stack([pickle.loads(p.read_bytes()) for p in fs]) if fs else None


def methods(data):
    """{name: [(outcomes, key)]}: VOUCH variants first, then baselines (learned ones as a list of seeds)."""
    out, ref = {}, None
    n = {s: len(list(DEV.glob(f"{data}_{s}_*_*.pkl"))) for s in SETS}
    for s in SETS:
        if n[s] < max(n.values()):                                          # a set still running is not scored
            continue
        o = stack(DEV, data, s)
        if o is None:
            continue
        ref = o if ref is None else ref
        assert len(o["meta"]) == len(ref["meta"]) and (o["fam"] == ref["fam"]).all(), f"{data} {s}: different cases"
        for q in o["code"]:
            out[f"V2 {q[0]}"] = [(o, q)]
    base = [stack(DEV, data, "classic")] if data in ("pamap2", "tep", "cinc") else [stack(E1, data, "classic"), stack(E1, data, "learned")]
    for o in base:
        if o is None or ref is None:
            continue
        assert len(o["meta"]) == len(ref["meta"]) and (o["fam"] == ref["fam"]).all(), f"{data}: baselines on different cases"
        for q in o["code"]:
            out.setdefault(q[0].rsplit(" s", 1)[0] if q[0][-3:-1] == " s" else q[0], []).append((o, q))
    return out, ref


def main(only):
    L = [__doc__.splitlines()[0], ""]
    g = np.random.default_rng(0)
    for data in [d for d in ALPHA if not only or d in only]:
        M, ref = methods(data)
        if ref is None:
            continue
        s, al = bench.select(ref), ALPHA[data]
        W = {k: [t.per_world(o, q, s) for o, q in v] for k, v in M.items()}
        n = W[next(iter(W))][0][0].shape[1]
        every = np.arange(n)
        v = {k: t.value(W[k], every, al) for k in W}
        base = [k for k in v if not k.startswith("V2")]
        if not base:
            L.append(f"{data}: no baselines yet")
            continue
        b = max(base, key=v.get)
        a = bench.ALPHAS.index(0.125) if al == 0.125 else bench.ALPHAS.index(0.10)
        L.append(f"== {data}: {n} unseen worlds, promise {al}; best baseline {b} {v[b]:.3f} at equal false blame")
        L.append(f"   {'variant':28s} {'equal FB':>8s} {'minus best [95%]':>26s} | at the limit: {'false':>6s} {'net':>6s}")
        idx = [g.integers(0, n, n) for _ in range(NB)]
        bb = np.array([t.value(W[b], i, al) for i in idx])
        for k in [k for k in v if k.startswith("V2")]:
            o, q = M[k][0]
            fb = bench.by_world(o["false"][q][a].astype(float), o["world"])[1].mean()
            nr = bench.net(o, q, a, s)[1].mean()
            d = np.array([t.value(W[k], i, al) for i in idx]) - bb
            lo, hi = np.quantile(d, [.025, .975])
            L.append(f"   {k[3:]:28s} {v[k]:8.3f} {v[k] - v[b]:+8.3f} [{lo:+.3f}, {hi:+.3f}] | {'':14s}{fb:6.3f} {nr:6.3f}")
        L.append("   baselines: " + "  ".join(f"{k.split()[0]} {v[k]:.3f}" for k in base))
        L.append("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
