"""Check before Stage 1 (plan 10, E8): the most that sensor weights can gain, on PAMAP2 DEVELOPMENT data. One seed, not a result for the paper.

Three IMUs, one frozen classifier per IMU (cached fold models), held-out person, 2.56-s windows, no smoothing.
Fused class = argmax of sum_m w_m log p_m. The broken IMU is KNOWN here, so this is an upper bound for any method that has to find it.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\pre\\weight_gain.py      (about 3 min, GPU, 3 processes)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

HURT, MILD = ("stuck", "mimic", "rotation", "bias", "drift"), ("noise_burst", "gain", "hold", "spikes")
FAM, W8, GROUPS = HURT + MILD, (1.0, .5, .25, 0.0), [[0, 1, 2], [3, 4, 5]]


def person(who):
    warnings.simplefilter("ignore")
    import runner
    import x03_pamap2 as x3
    import x04_unseen as x4
    from caf import pipe
    from caf.data import inject
    from caf.data.splits import load_json
    from caf.models import train as tr
    sp = load_json(x3.PROC / "splits.json")
    fd = next(f for f in (sp.get("folds") or sp["loso"]) if f["test"][0] == who)
    fold, S = x4.get_fold(x3.load_streams(sp["all_ids"]), fd, print)

    def logp(X, y):
        W, nf, _, lab = runner.stream_windows(X, y, x3.WIN, x3.HOP)
        p = np.stack([pipe.softmax(tr.predict(fold["heads"][m], runner._t(W[:, m])), fold["temps"][m]) for m in range(3)], 1)
        return np.log(np.clip(p, 1e-6, 1)), (lab >= 0) & (nf <= .2).all(1), lab

    def acc(L, w):
        return float(((L * np.asarray(w)[..., None]).sum(1).argmax(-1) == lab).mean())

    def confident(L):                                                       # the usual label-free weight: sure sensors count more
        w = np.exp((np.exp(L) * L).sum(-1))
        return w / w.sum(1, keepdims=True)

    def one(w, m):
        return [w if j == m else 1.0 for j in range(3)]

    val = S[fd["val"][0]]
    Lv, kv, lv = logp(val["X"], val["y"])
    X, y, rng = S[who]["X"], S[who]["y"], np.random.default_rng(who)
    L0, k0, lab = logp(X, y)
    L0, lab = L0[k0], lab[k0]
    lab, keep = lv[kv], lab                                                 # importance from the validation person
    grid = [(a, b, 3 - a - b) for a in np.arange(0, 3.01, .25) for b in np.arange(0, 3.01 - a, .25)]
    imp = max(grid, key=lambda w: (round(acc(Lv[kv], w), 6), -np.var(w)))
    lab = keep
    r = {"clean|equal": acc(L0, (1, 1, 1)), "clean|confident": acc(L0, confident(L0)), "clean|learned importance": acc(L0, imp)}
    for w in W8[1:]:
        r[f"clean|healthy one at {w}"] = np.mean([acc(L0, one(w, m)) for m in range(3)])
    sd, seg, bad = [inject.robust_std(X[:, m]) for m in range(3)], 60 * x3.FS, {}
    for f in FAM:
        for m in range(3):
            Xf = X.astype(float)
            for a in range(0, len(X) - seg, seg):
                p = inject.draw_params(f, rng, x3.FS, a, seg, len(X), n_cols=6, groups=GROUPS)
                if p is not None:
                    Xf[:, m] = inject.apply(Xf[:, m], inject.Fault(f, m, a, a + seg, p), source=X[:, m], scale=sd[m])
            bad[f, m] = L1 = logp(Xf, y)[0][k0]
            for w in W8:
                r[f"one|{f}|{m}|w{w}"] = acc(L1, one(w, m))
            r[f"one|{f}|{m}|confident"] = acc(L1, confident(L1))
        for h in range(3):                                                  # h = the only healthy sensor
            L2 = L0.copy()
            for m in range(3):
                if m != h:
                    L2[:, m] = bad[f, m][:, m]
            r[f"two|{f}|{h}|equal"], r[f"two|{f}|{h}|only healthy"] = acc(L2, (1, 1, 1)), acc(L2, np.eye(3)[h])
    print(who, "done", flush=True)
    return r


def ci(v):
    v = 100 * np.asarray(v)
    b = v[np.random.default_rng(0).integers(0, len(v), (10000, len(v)))].mean(1)
    return f"{v.mean():+.1f} [{np.quantile(b, .025):+.1f}, {np.quantile(b, .975):+.1f}], better in {int((v > 0).sum())}/{len(v)}"


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        R = list(ex.map(person, range(101, 109)))
    avg = lambda r, kind, tail, fams=FAM: np.mean([v for k, v in r.items() if k.startswith(kind + "|") and k.endswith("|" + tail) and k.split("|")[1] in fams])  # noqa: E731
    L = ["PAMAP2 development data, 8 held-out people, 1 seed, 3 IMUs. Accuracy per window; differences in points [95% over people]."]
    for k in R[0]:
        if k.startswith("clean|"):
            L.append(f"{k:32s} {np.mean([r[k] for r in R]):.3f}   minus equal {ci([r[k] - r['clean|equal'] for r in R])}")
    for nm, fams in (("all faults", FAM), ("harmful faults", HURT), ("mild faults", MILD)):
        L.append(f"one broken, {nm}: equal weights {np.mean([avg(r, 'one', 'w1.0', fams) for r in R]):.3f}")
        for t in ("w0.5", "w0.25", "w0.0", "confident"):
            L.append(f"    {t:10s} {np.mean([avg(r, 'one', t, fams) for r in R]):.3f}   minus equal {ci([avg(r, 'one', t, fams) - avg(r, 'one', 'w1.0', fams) for r in R])}")
        L.append(f"    w0.25 minus removal {ci([avg(r, 'one', 'w0.25', fams) - avg(r, 'one', 'w0.0', fams) for r in R])}")
        L.append(f"two broken, {nm}: equal {np.mean([avg(r, 'two', 'equal', fams) for r in R]):.3f}, only the healthy one {np.mean([avg(r, 'two', 'only healthy', fams) for r in R]):.3f}   "
                 f"difference {ci([avg(r, 'two', 'only healthy', fams) - avg(r, 'two', 'equal', fams) for r in R])}")
    txt = "\n".join(L)
    (ROOT / "caf" / "results" / "pre" / "weight_gain.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
