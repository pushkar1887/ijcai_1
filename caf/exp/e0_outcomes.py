"""How VOUCH fails, from the saved E0 outcomes (development data): at the promised limit, the share of cases where it named nobody, only part of
the broken sensors, exactly the broken ones, or a healthy one, per fault kind; the same for the best classic baseline at its own promised limit.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e0_outcomes.py plant=_u1:recipe wearables=_u1:recipe icu=_u1:recipe
Each argument: field=tag:name of the VOUCH entry (searched in the 'upgrade' runs, then in the 'variants' runs of that tag).
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402

KEEP, OUT, ALPHA = ROOT / "data" / "proc" / "e0", ROOT / "caf" / "results" / "e0" / "outcomes.txt", 0.125


def load(f, what, tag):
    fs = sorted(KEEP.glob(f"{f}_{what}{tag}_[0-9].pkl"))
    return bench.stack([pickle.loads(p.read_bytes()) for p in fs]) if fs else None


def rows(o, q, i, title):
    out = [f"  {title}"]
    fam = np.array([x.split("+")[0] for x in o["fam"]])
    for nb in (1, 2):
        s0 = (o["meta"][:, 2] == 1) & (o["meta"][:, 3] == nb)
        if not s0.any():
            continue
        for k in ["all"] + sorted(set(fam[s0])):
            s = s0 if k == "all" else s0 & (fam == k)
            c, z = o["code"][q][i, s], o["null"][q][i, s]
            sh = [np.mean(c == v) for v in range(4)]
            out.append(f"    {'one' if nb == 1 else 'two'} broken  {k:17s} {s.sum():6d}   {sh[0]:5.2f} {sh[1]:5.2f} {sh[2]:5.2f} {sh[3]:5.2f}    {np.mean((z == 1) | (z == 2)):5.2f} {np.mean(z == 3):5.2f}")
    return out


def main(args):
    L = [f"E0 outcomes at the promised limit alpha = {ALPHA}, medium and large faults, development data.",
         "Columns: cases, then shares named nobody / only some of the broken / exactly the broken / a healthy sensor among them,",
         "then the same run without the fault (placebo): shares with a broken sensor named / with a healthy one named."]
    for a in args:
        f, x = a.split("=", 1)
        tag, name = x.split(":", 1)
        use, i = ("one" if f == "icu" else "all"), bench.ALPHAS.index(ALPHA)
        v = load(f, "upgrade", tag)
        if v is None or (name, use) not in v["code"]:
            v = load(f, "variants", tag)
        c = load(f, "classic", tag)
        fb = bench.by_world(v["false"][name, use][i].astype(float), v["world"])[1].mean()
        L += ["", f"{f}: VOUCH '{name}' ({use}), {len(np.unique(v['world']))} unseen worlds, false blame {fb:.3f}"]
        L += rows(v, (name, use), i, "VOUCH")
        if c is not None:
            best = max(c["code"], key=lambda q: bench.net(c, q, i, bench.select(c))[1].mean())
            fb = bench.by_world(c["false"][best][i].astype(float), c["world"])[1].mean()
            L += rows(c, best, i, f"{best[0]} (best classic baseline at its promised limit), false blame {fb:.3f}")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
