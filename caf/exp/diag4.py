"""Round 4, step 1 (plan 5.12): stage-by-stage failure diagnosis of VOUCH-2 on the seven DEVELOPMENT sets of plan 5.11 only. The locked
sets of plan 7.5 (Hydraulic, Luo 2020, VitalDB) are not read. Nothing here changes the method; see caf/diag.py for every stage and rule.

Per fold: VOUCH-2 (recipe.V2) rebuilt with every left-out fit kept apart, and a split version (half fits, half sets the limit). Its outcomes
under rule "all" (ICU: "split") must equal those of dev2 sweep s1 ("I2+I3"); caf/exp/diag4_test.py checks that.
--v3 (plan 5.13, report 4): the same diagnosis of VOUCH-3 (recipe.V3 = VOUCH-2 plus the copy kind) on benches that compute the copy numbers
(dev2.get(..., copy=True)), into <data>_v3_<part>_<k>.pkl; its outcomes must equal those of "R4A copy" in dev2 sweep r4a. The VOUCH-2 files
keep their names.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\diag4.py <data> [--v3] [--procs 2] [--folds 0,1]   -> data/proc/diag4/ (not in git)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import diag, recipe  # noqa: E402
import dev2  # noqa: E402

KEEP = ROOT / "data" / "proc" / "diag4"
SETS = ("pamap2", "dsads", "realdisp", "tep", "plant", "cinc", "vtac")


def jobs(data):
    return [(data, p, k) for _, _, p, k in dev2.jobs(data, "s1")]


def path(data, part, k, v3=False):
    """Outcome file of one fold: VOUCH-2 <data>_<part>_<k>.pkl, VOUCH-3 (--v3) <data>_v3_<part>_<k>.pkl."""
    return KEEP / (f"{data}_v3_{part}_{k}.pkl" if v3 else f"{data}_{part}_{k}.pkl")


def score_all(v, h, icu, batch, H, truth=None):
    """Every rule's score, and the alarms, point, gate and why under the method's own rule: the smallest over the left-out fits, per sensor
    (ICU: the split fit). Returns S, (score of the method's single fit, alarm, alarm_contrast, alarm_norm[, point, gate, why])."""
    if icu:
        r = diag.look(h.one, batch, truth)
        S = diag.rules(v, batch, H)
        S["split"] = r[0]
        meth, A, Ac, An = r[0], r[1], r[2], r[3]
    else:
        r = diag.look(v.one, batch, truth)
        per = [diag.look(f, batch) for f in v.fits]
        S = diag.rules(v, batch, H, one=r[0], S=[x[0] for x in per])
        S["split"] = h.one.score(batch)
        meth = S["all"]
        A, Ac, An = (np.min([x[i] for x in per], 0) for i in (1, 2, 3))
    out = (r[0], A.max(-1), Ac.max(-1), An)
    if truth is None:
        return S, out
    tc, n = np.where(truth >= 0, truth, 0), np.arange(len(truth))
    point = (Ac.argmax(-1) == tc[:, None]) & (Ac.max(-1) > 0) & (truth >= 0)[:, None]
    gate = meth[n, :, tc] > 0
    return S, out + (point, gate, r[6])


def job(a, v3=False):
    data, part, k = a
    p = path(data, part, k, v3)
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), dev2.get(data, part, copy=v3)                    # v3: the bench also computes the copy numbers, as in sweep r4a
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    icu, H = dev2.FIELD[data] == "icu", B.horizon
    opt = (recipe.V3 if v3 else recipe.V2)[dev2.FIELD[data]][0]
    v = diag.Diag(fd, tr, opt)
    h = diag.Diag(fd, tr, opt, split=True)
    if icu:                                                                 # alarm peaks of healthy worlds the alarm's fit never saw
        L = [diag.look(h.one, fd.data[w]) for w in h.worlds[len(h.worlds) // 2:]]
    else:
        L = [diag.look(f, fd.data[w]) for f, w in zip(v.fits, v.worlds)]
    L = [(x[0], x[1].max(-1), x[2].max(-1), x[3]) for x in L]
    cuts = {r: diag.grid(v.peaks) for r in diag.RULES if r != "plus"} | {"plus": diag.plus_grid(), "split": diag.grid(h.peaks),
                                                                        "alarm": diag.grid([x[1].max(1) for x in L]),
                                                                        "alarm_contrast": diag.grid([x[2].max(1) for x in L]),
                                                                        "alarm_norm": diag.grid([x[3].max(1) for x in L])}
    names = [r for r in cuts if not r.startswith("alarm")]
    cb, world = B.clean(k)
    clean, cr = score_all(v, h, icu, cb, H)
    out = dict(world=world, meta=[], fam=[], cuts=cuts, K=len(v.fits), Ksplit=len(h.peaks), code={r: [] for r in names},
               null={r: [] for r in names}, delay={r: [] for r in names}, hz={})
    out["false"] = {r: clean[r].max((1, 2))[None] > cuts[r][:, None] for r in names} | {
        a: x.max(1)[None] > cuts[a][:, None] for a, x in (("alarm", cr[1]), ("alarm_contrast", cr[2]), ("alarm_norm", cr[3]))}
    hz = {x: [] for x in ("alarm", "alarm_contrast", "alarm_norm", "point", "gate", "why", "ok", "det")} | {f"s_{r}": [] for r in names}
    for c in B.cases(k):
        br, st, N = c["broken"], c["start"], len(c["broken"])
        truth = np.where(br.sum(1) == 1, br.argmax(1), -1)
        S, (Sd, A, Ac, An, point, gate, why) = score_all(v, h, icu, c["batch"], H, truth)
        out["meta"].append(np.stack([world[c["run"]], c["run"], np.full(N, c["size"] == "large"), br.sum(1), np.asarray(c.get("when", np.zeros(N)))], 1).astype(np.int32))
        out["fam"] += list(c["names"])
        for r in names:
            code, delay = diag.outcomes(S[r], cuts[r], br, st, H)
            out["code"][r].append(code), out["delay"][r].append(delay)
            out["null"][r].append(diag.outcomes(clean[r][c["run"]], cuts[r], br, st, H)[0])
        tc, n = np.where(truth >= 0, truth, 0), np.arange(N)
        g, ok = diag.gather(A, st, H)
        hz["alarm"].append(g.astype(np.float32)), hz["ok"].append(ok)
        hz["alarm_contrast"].append(diag.gather(Ac, st, H)[0].astype(np.float32))
        hz["alarm_norm"].append(diag.gather(An, st, H)[0].astype(np.float32))
        for x, y in (("point", point), ("gate", gate), ("why", why)):
            hz[x].append(diag.gather(y, st, H)[0])
        hz["det"].append(diag.gather(Sd[n, :, tc], st, H)[0].astype(np.float32))
        for r in names:
            hz[f"s_{r}"].append(diag.gather(S[r][n, :, tc], st, H)[0].astype(np.float32))
    out["meta"], out["fam"] = np.concatenate(out["meta"]), np.array(out["fam"])
    for x in ("code", "null", "delay"):
        out[x] = {r: np.concatenate(v_, 1) for r, v_ in out[x].items()}
    out["hz"] = {x: np.concatenate(v_) for x, v_ in hz.items()}
    p.write_bytes(pickle.dumps(out))
    return f"{p.name}: {len(out['meta'])} cases, K {out['K']}, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=SETS)
    ap.add_argument("--v3", action="store_true", help="VOUCH-3 (recipe.V3) with the copy numbers, files <data>_v3_<part>_<k>.pkl")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", default="", help="comma-separated job numbers in the order of jobs() (default: all)")
    ar = ap.parse_args()
    KEEP.mkdir(parents=True, exist_ok=True)
    J = jobs(ar.data)
    if ar.folds.strip():
        ks = [int(x) for x in ar.folds.split(",") if x.strip()]
        if not set(ks) <= set(range(len(J))):
            raise SystemExit(f"{ar.data} has jobs 0 to {len(J) - 1}, not {ks}")
        J = [J[k] for k in ks]
    print(f"== {ar.data} diag4{' v3' if ar.v3 else ''} {time.strftime('%H:%M:%S')}", flush=True)
    run = partial(job, v3=ar.v3)
    if ar.procs == 1:
        for j in J:
            print(run(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(run, J):
                print(x, flush=True)
