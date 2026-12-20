"""E0: VOUCH (frozen recipe) against every baseline, learned ones averaged over three seeds, per fault. Reads saved outcomes only.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e0_learned.py      -> caf/results/e0/summary.txt
Net right at 10% MEASURED false blame, medium and large faults, one broken sensor. * = fault kinds that B7 was trained on.
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402

KEEP, NAME, SEEN = ROOT / "data" / "proc" / "e0", "R old ratio, clear .5", ("bias", "drift", "noise", "stuck")
TAG = {"plant": ("", ""), "wearables": ("_r3", ""), "icu": ("_r3", "_r3")}                                   # tags of the variant and classic runs


def load(f, w, tag):
    return bench.stack([pickle.loads(p.read_bytes()) for p in sorted(KEEP.glob(f"{f}_{w}{tag}_[0-9].pkl"))])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    L = [__doc__.splitlines()[0], __doc__.splitlines()[3]]
    for f, (a, b) in TAG.items():
        v, c, l = load(f, "variants", a), load(f, "classic", b), load(f, "learned", "")
        assert all((v["meta"] == o["meta"]).all() and (v["fam"] == o["fam"]).all() for o in (c, l)), "different cases"
        use = "one" if f == "icu" else "all"
        cols = {"VOUCH": [(v, (NAME, use))]} | {q[0].split()[0]: [(c, q)] for q in c["code"]}
        for q in l["code"]:
            cols.setdefault(q[0].split()[0], []).append((l, q))
        rows = [("all but stuck", dict(drop=("stuck",))), ("with stuck", dict(drop=())), ("small sizes", dict(size=0)), ("kinds new to B7", dict(drop=SEEN))]
        rows += [(x + ("*" if x in SEEN else ""), dict(drop=(), only=(x,))) for x in sorted(set(v["fam"][v["meta"][:, 3] == 1]))]
        L += ["", f"{f}, {len(np.unique(v['world']))} unseen worlds, {len(v['meta'])} cases, exact version of VOUCH", f"{'':18s}" + "".join(f"{k:>8s}" for k in cols)]
        for n, kw in rows:
            s = bench.select(v, **kw)
            L.append(f"{n:18s}" + "".join(f"{np.mean([bench.curve(o, q, s, (.1,))[0] for o, q in m]):8.3f}" for m in cols.values()))
    txt = "\n".join(L)
    (ROOT / "caf" / "results" / "e0" / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
