"""Direction A checks, self-check: recompute the peer contrast, matched thresholds, ID, null credit and paired
differences without local_shared.py's own functions; check design counts and refit agreement with Stage K.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_local_shared.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
R, C = ROOT / "caf" / "results" / "local_shared", ROOT / "data" / "proc" / "local_shared"
SJ = json.loads((R / "summary.json").read_text(encoding="utf-8"))
HG = np.exp(np.linspace(math.log(0.5), math.log(2000), 120))
fails = 0


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


def h_star(fb, f):
    i = len(fb)
    while i > 0 and fb[i - 1] <= f:
        i -= 1
    assert i < len(fb)
    return i


# the peer contrast, one window at a time, on one PAMAP2 and one TEP dump
sys.path[:0] = [str(ROOT / "caf" / "exp"), str(ROOT)]
import local_shared as ls  # noqa: E402

for p in (C / "pamap2" / "s101_A.npz", C / "tep" / "seed0.npz"):
    z = np.load(p)
    x = z["raw"][1].reshape(-1, 3, z["cal"].shape[-1])[:3000, 2].astype(float)
    c = z["cal"][:, 2].astype(float)
    got, _ = ls.peer(x, c)
    want = np.full(x.shape, np.nan)
    med = [np.nanmedian(c[:, m]) for m in range(c.shape[1])]
    iqr = [max(np.subtract(*np.nanpercentile(c[:, m], [75, 25])), 1e-6) for m in range(c.shape[1])]
    for t in range(len(x)):
        v = [(x[t, m] - med[m]) / iqr[m] for m in range(len(med))]
        for m in range(len(med)):
            o = [v[j] for j in range(len(med)) if j != m and math.isfinite(v[j])]
            if o and math.isfinite(v[m]):
                want[t, m] = v[m] - float(np.median(o))
    check(np.allclose(got, want, equal_nan=True), f"{p.parent.name}: peer contrast matches a per-window recomputation")

for ds, nf, ne, M, step, post in (("pamap2", 24, None, 3, 1.28 / 3600, None), ("tep", 3, 500, 6, 0.2, None)):
    files = sorted((R / ds).glob("*.npz"))
    rs = [dict(np.load(p)) for p in files]
    check(len(files) == nf, f"{ds}: {nf} fits")
    if ne:
        check(all(len(r["fam"]) == ne for r in rs), f"{ds}: {ne} episodes per fit")
    ag = np.array([np.load(C / ds / p.name)["agree"] for p in files])
    check(ag[:, 0].min() > 0.95, f"{ds}: refits agree with Stage K on >= {ag[:, 0].min():.3f} of isolation entries "
                                 f"(median {np.median(ag[:, 0]):.3f})")
    b = 1e-3 / step
    meth = [str(m) for m in rs[0]["methods"]]
    fb = sum(r["fbu"].astype(float) for r in rs) / (sum(int(r["nu"]) for r in rs) * step * M)
    if ds == "pamap2":
        unit = np.concatenate([[int(p.stem[1:4])] * len(r["fam"]) for p, r in zip(files, rs)])
    else:
        unit = np.concatenate([[int(u.split("_")[1]) for u in np.load(C / ds / p.name)["unit"]] * 2 for p in files])
    per = {}
    for k, m in enumerate(meth):
        idx = [h_star(fb[k], b * 10 ** (i / 4)) for i in range(9)]
        e = np.concatenate([r["iso"][:, k][:, idx].mean(1) for r in rs])
        n = np.concatenate([r["null"][:, k][:, idx].mean(1) for r in rs])
        j = SJ[ds]["methods"][m]
        check(abs(e.mean() - j["ID"]) < 1e-9 and abs(n.mean() - j["null"]) < 1e-9, f"{ds} {m}: ID {e.mean():.4f}, null {n.mean():.4f}")
        hn = int(np.argmin(np.abs(HG - math.log(1000))))
        check(abs(fb[k, hn] / b - j["fb_unseen_x"]) < 1e-9, f"{ds} {m}: unseen false blame {fb[k, hn] / b:.1f}x the bound")
        per[m] = {u: (e[unit == u].mean(), n[unit == u].mean()) for u in sorted(set(unit.tolist()))}
    for name, j in SJ[ds]["contrasts"].items():
        a, c = name.split(" - ")
        w = np.array([(unit == u).sum() for u in per[a]], float)
        d = [per[a][u][0] - per[c][u][0] for u in per[a]]
        dn = [per[a][u][0] - per[a][u][1] - per[c][u][0] + per[c][u][1] for u in per[a]]
        check(abs(np.average(d, weights=w) - j["ID"]) < 1e-9 and abs(np.average(dn, weights=w) - j["net"]) < 1e-9 and sum(x > 0 for x in d) == j["pos"],
              f"{ds} {name}: {np.average(d, weights=w):+.4f}, net {np.average(dn, weights=w):+.4f}")
        check(abs(j["ID"] - (SJ[ds]["methods"][a]["ID"] - SJ[ds]["methods"][c]["ID"])) < 1e-9, f"{ds} {name}: equals the pooled gap")

c1 = json.loads((R / "check1.json").read_text(encoding="utf-8"))
for name, t in [("pamap2", c1["pamap2"])] + [(f"tep {k}", c1["tep"][k]) for k in ("2 h", "8 h", "to the end")] + \
               [("cinc true", c1["cinc"]["true_alarms"]), ("cinc false", c1["cinc"]["false_alarms"])]:
    bc = t["by_count"]
    check(abs(sum(bc) - 1) < 1e-9 and abs(sum(bc[2:]) / sum(bc[1:]) - t["shared_given_any"]) < 1e-9, f"check 1 {name}: shares consistent")
check(c1["pamap2"]["by_count"][1] * c1["pamap2"]["n"] - len(c1["pamap2"]["single"]) < 1e-6, "check 1 pamap2: single-sensor list complete")
print(f"\n{fails} BAD")
sys.exit(1 if fails else 0)
