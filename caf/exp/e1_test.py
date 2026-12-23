"""E1 test (plan 10, written down before the run): per field, VOUCH against the best of B1 to B7 at equal measured false blame = the promise,
paired, 95% interval from 10,000 resamples of worlds. Also net right and false blame at the promised limit. Reads data/proc/e1/ only.

Wearables: DSADS (promise 0.125) and REALDISP (0.10) form one field; each resample draws people within each dataset, and the field's number is
the mean of the two datasets weighted by their numbers of people. Plant: modes 2 to 6 stacked; a world is a process fault, so its net right and
false blame are pooled over the five modes and 28 worlds are resampled.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e1_test.py      -> caf/results/e1/e1.txt
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402

KEEP, OUT, B = ROOT / "data" / "proc" / "e1", ROOT / "caf" / "results" / "e1" / "e1.txt", 10000
ALPHA = {"plant": 0.10, "dsads": 0.125, "realdisp": 0.10, "vtac": 0.10}
FIELD = {"plant": ("plant",), "wearables": ("dsads", "realdisp"), "icu": ("vtac",)}
SPLIT = {"vtac"}                                                            # ICU sets: the split version of VOUCH


def load(data, what):
    fs = sorted(KEEP.glob(f"{data}_{what}_*_*.pkl"))
    return bench.stack([pickle.loads(p.read_bytes()) for p in fs]) if fs else None


def per_world(o, q, s):
    u = np.unique(o["world"])
    F = np.array([bench.by_world(f.astype(float), o["world"])[1] for f in o["false"][q]])
    N = np.full((len(F), len(u)), np.nan)
    for i in range(len(F)):
        w, v = bench.net(o, q, i, s)
        N[i, np.searchsorted(u, w)] = v
    return F, N


def at_equal(F, N, i, at):
    fb, nt = F[:, i].mean(1), np.nanmean(N[:, i], 1)
    k = np.argsort(fb, kind="stable")
    fb, nt = np.r_[0.0, fb[k]], np.maximum.accumulate(np.r_[0.0, np.nan_to_num(nt[k])])
    x = np.unique(fb)
    return float(np.interp(at, x, [nt[fb == v].max() for v in x]))


def methods(data):
    """{name: [(stacked outcomes, key), ...]} for VOUCH (exact; VTaC split) and every baseline; learned ones as a list of their seeds."""
    v, c, l = load(data, "vouch"), load(data, "classic"), load(data, "learned")
    out = {"VOUCH": [(v, ("VOUCH", "one" if data in SPLIT else "all"))]}
    for o in (c, l):
        if o is None:
            continue
        assert (o["meta"] == v["meta"]).all() and (o["fam"] == v["fam"]).all(), f"{data}: different cases"
        for q in o["code"]:
            out.setdefault(q[0].rsplit(" s", 1)[0] if q[0][-3:-1] == " s" else q[0], []).append((o, q))
    return out


def curve_stats(data):
    M = methods(data)
    o0 = M["VOUCH"][0][0]
    s = bench.select(o0)
    W = {n: [per_world(o, q, s) for o, q in L] for n, L in M.items()}
    return M, W, len(np.unique(o0["world"]))


def value(Wn, idx, at):
    return float(np.mean([at_equal(F, N, idx, at) for F, N in Wn]))


def main():
    L = [__doc__.splitlines()[0], __doc__.splitlines()[1], ""]
    g, verdict = np.random.default_rng(0), {}
    S = {d: curve_stats(d) for f in FIELD.values() for d in f if load(d, "vouch") is not None}
    for field, ds in FIELD.items():
        ds = [d for d in ds if d in S]
        if not ds:
            L.append(f"{field}: no runs yet")
            continue
        L.append(f"== {field} ==")
        best, diffs, wts = {}, [], []
        for d in ds:
            M, W, n = S[d]
            al, every = ALPHA[d], np.arange(n)
            v = {k: value(W[k], every, al) for k in W}
            b = max((k for k in v if k != "VOUCH"), key=v.get)
            best[d] = b
            L.append(f"  {d}: {n} unseen worlds, promise {al}. Net right at {al} measured false blame (one broken, medium/large, no stuck):")
            L.append("    " + "  ".join(f"{k.split()[0]} {x:.3f}" for k, x in v.items()) + f"   best baseline {b.split()[0]}")
            o, q = M["VOUCH"][0]
            a = bench.ALPHAS.index(0.125) if al == 0.125 else bench.ALPHAS.index(0.10)
            fb = bench.by_world(o["false"][q][a].astype(float), o["world"])[1]
            nr = bench.net(o, q, a, bench.select(o))[1]
            na = bench.net(o, q, a, bench.select(o, drop=()))[1]
            L.append(f"    VOUCH at its promised limit: false blame {fb.mean():.3f} {bench.ci(fb)[1:]}, net right without stuck {nr.mean():.3f}, with stuck {na.mean():.3f}")
            for k in W:
                if k == "VOUCH":
                    continue
                ob, qb = M[k][0]
                fbb = bench.by_world(ob["false"][qb][a].astype(float), ob["world"])[1].mean()
                nb = np.mean([bench.net(o2, q2, a, bench.select(o2))[1].mean() for o2, q2 in M[k]])
                L.append(f"      {k:36s} at its promised limit: false blame {fbb:.3f}, net right without stuck {nb:.3f}")
            diffs.append(v["VOUCH"] - v[b]), wts.append(n)
        d0 = float(np.average(diffs, weights=wts))
        boot = []
        for _ in range(B):
            dd = []
            for d in ds:
                M, W, n = S[d]
                i = g.integers(0, n, n)
                dd.append(value(W["VOUCH"], i, ALPHA[d]) - value(W[best[d]], i, ALPHA[d]))
            boot.append(np.average(dd, weights=wts))
        lo, hi = np.quantile(boot, [.025, .975])
        p = float((np.sum(np.array(boot) <= 0) + 1) / (B + 1))
        verdict[field] = lo > 0
        L.append(f"  FIELD {field}: VOUCH minus best baseline {d0:+.3f} [{lo:+.3f}, {hi:+.3f}], one-sided p {p:.4f} -> {'PASS' if lo > 0 else 'no pass'}")
        L.append("")
    n = sum(verdict.values())
    L.append(f"E1 main test: passes in {n} of {len(verdict)} fields with runs ({', '.join(k for k, x in verdict.items() if x) or 'none'}) -> "
             f"{'PASS (needs 2 of 3)' if n >= 2 else 'no pass yet' if len(verdict) < 3 else 'NO PASS'}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
