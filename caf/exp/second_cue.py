"""Deciding check: can a cue from inside the blamed sensor tell a real local change from a sensor fault?
(plan §U, "Deciding check"; definitions committed in 7a27f0a before any output.) EXPLORATORY, development data.

  run      PAMAP2 (one process per subject) and TEP -> caf/results/second_cue/{pamap2,tep}.json (one row per item)
  summary  win rates, cluster bootstrap, reading -> caf/results/second_cue/summary.{json,txt}
Run from D:\\ijcai: .venv\\Scripts\\python -I caf\\exp\\second_cue.py {run,summary}
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                     # one thread per process; the subjects run in parallel
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "caf" / "exp"), str(ROOT)]
import numpy as np  # noqa: E402

from caf import pipe  # noqa: E402
from caf.data import inject  # noqa: E402
from caf.data.pamap2 import ACT_IDS, ACTIVITIES  # noqa: E402

OUT = ROOT / "caf" / "results" / "second_cue"
PROC = ROOT / "data" / "proc" / "pamap2"
SUBJECTS = list(range(101, 109))
FS, WIN, HOP, M = 100, 256, 128, 3
FAM_P = ("mimic", "stuck", "drift", "gain", "rotation", "saturation", "spikes")       # Stage K's families
FAM_T = ("bias", "drift", "stuck", "precision")
NAMES = [ACTIVITIES[a] for a in ACT_IDS]
IMU = ["hand", "chest", "ankle"]
DRAWS, KNN, G0 = 10, 5, 9.81
CUES = ("C0", "C1", "C2", "C3")


# ---------------------------------------------------------------------------------------- features (one IMU)
def move_features(W):
    """Check 1's features: mean and log mean absolute first difference of every signal (last axis = time)."""
    return np.concatenate([W.mean(-1), np.log(1e-3 + np.abs(np.diff(W, axis=-1)).mean(-1))], -1)


def physics(W):
    """Five checks inside one IMU. W (n, 6, L): acc (m/s^2) then gyro (rad/s). Larger = less plausible.
    gravity: the mean acceleration should have length g; gyro: gravity seen in the sensor frame must turn as
    dg/dt = -w x g; floor: the quietest signal's noise; clip: samples sitting at the window's extremes; spike."""
    a, w = W[:, :3], W[:, 3:]
    norm = np.sqrt((a ** 2).sum(1))
    grav = np.abs(np.sqrt((a.mean(-1) ** 2).sum(1)) - G0) / (0.1 * G0 + norm.std(-1))
    k = 25

    def smooth(x):
        c = np.cumsum(np.concatenate([np.zeros(x.shape[:-1] + (1,)), x], -1), -1)
        return (c[..., k:] - c[..., :-k]) / k
    al, wl = smooth(a), smooth(w)
    d = 10
    da = (al[..., d:] - al[..., :-d]) * FS / d
    turn = np.cross(wl[..., d // 2:-d // 2], al[..., d // 2:-d // 2], axis=1)

    def rms(x):
        return np.sqrt((x ** 2).sum(1).mean(-1))
    gyro = rms(da + turn) / (rms(da) + rms(turn) + 0.5)
    d2 = np.diff(W, 2, axis=-1)
    floor = -np.log10(d2.std(-1).min(1) + 1e-9)
    clip = np.maximum((W == W.max(-1, keepdims=True)).mean(-1), (W == W.min(-1, keepdims=True)).mean(-1)).max(1)
    ad = np.abs(d2)
    spike = (ad.max(-1) / (np.median(ad, -1) + 1e-2)).max(1)
    return np.stack([grav, gyro, floor, clip, spike], -1)


def fill(x):
    """Linear interpolation over missing samples (missingness is known to the receiver), per signal."""
    x = x.copy()
    t = np.arange(len(x))
    for c in range(x.shape[1]):
        bad = ~np.isfinite(x[:, c])
        if bad.any():
            x[bad, c] = np.interp(t[bad], t[~bad], x[~bad, c])
    return x


def segment(x, win0, n):
    """Samples covering windows win0 .. win0+n-1 -> windows (n, C, WIN). x (T, C)."""
    s = np.arange(win0, win0 + n) * HOP
    return x[s[:, None] + np.arange(WIN)].transpose(0, 2, 1)


# ------------------------------------------------------------------------------------------------- scaling
def knn(q, L, owner=None, qowner=None):
    """Mean distance of each row of q to its KNN nearest rows of L (never rows of the same owner)."""
    D = np.sqrt(np.maximum((q ** 2).sum(1)[:, None] + (L ** 2).sum(1)[None] - 2 * q @ L.T, 0))
    if owner is not None:
        D[qowner[:, None] == owner[None]] = np.inf
    return np.sort(D, 1)[:, :KNN].mean(1)


class Scale:
    """C1 and C2 for one sensor from a clean library. 1 = the 99% point of clean blocks."""

    def __init__(self, pat, phy, owner):
        self.sd = pat.std(0) + 1e-9
        self.L = pat / self.sd
        self.q1 = np.quantile(knn(self.L, self.L, owner, owner), 0.99)
        self.med = np.median(phy, 0)
        self.q2 = np.maximum(np.quantile(phy, 0.99, 0) - self.med, 1e-9)

    def __call__(self, pat, phy):
        c1 = float(knn((pat / self.sd)[None], self.L)[0] / self.q1)
        z = (phy - self.med) / self.q2
        return c1, float(z.max()), int(z.argmax())


# -------------------------------------------------------------------------------------------------- PAMAP2
def load_subject(s):
    d = np.load(PROC / f"subject{s}.npz")
    X, y = d["X"].astype(np.float32), d["y"].astype(np.int16)
    W, nf, st = pipe.make_windows(X, WIN, HOP)
    lab = pipe.window_labels(y, st, WIN)
    F = move_features(W)
    F[nf > 0.2] = np.nan
    ok = lab >= 0
    idx = np.flatnonzero(ok)
    cut = np.flatnonzero((np.diff(lab[idx]) != 0) | (np.diff(idx) > 1)) + 1
    Xf = np.stack([fill(X[:, m].astype(float)) for m in range(M)], 1)
    return dict(X=X, Xf=Xf, nf=nf, lab=lab, F=F, sd=np.nanstd(F[ok], 0), bouts=np.split(idx, cut))


def cue_block(x, b0, nf=None):
    """Pattern (12) and physics (5) of one sensor over 16 windows from window b0: medians over the block."""
    W = segment(x, b0, 16)
    pat, phy = move_features(W), physics(W)
    if nf is not None:
        bad = nf[b0:b0 + 16] > 0.2
        if bad.all():
            return None
        pat, phy = pat[~bad], phy[~bad]
    return np.median(pat, 0), np.median(phy, 0)


def library():
    rows = []
    for s in SUBJECTS:
        D = load_subject(s)
        for b in D["bouts"]:
            for a in range(0, len(b) - 15, 8):
                for m in range(M):
                    r = cue_block(D["Xf"][:, m], b[a], D["nf"][:, m])
                    if r is not None:
                        rows.append((s, int(D["lab"][b[a]]), m, *r))
    s, act, m = (np.array([r[k] for r in rows]) for k in range(3))
    return dict(s=s, act=act, m=m, pat=np.stack([r[3] for r in rows]), phy=np.stack([r[4] for r in rows]))


def subject_job(args):
    s, lib, thr = args
    D = load_subject(s)
    X, Xf, F, sd, lab, nf = D["X"], D["Xf"], D["F"], D["sd"], D["lab"], D["nf"]
    T = len(X)
    scales, rob = {}, [inject.robust_std(X[:, m].astype(float)) for m in range(M)]

    def scale(m, B):
        if (m, B) not in scales:
            k = (lib["s"] != s) & (lib["m"] == m) & (lib["act"] != B)
            scales[m, B] = Scale(lib["pat"][k], lib["phy"][k], lib["s"][k])
        return scales[m, B]

    def moved(pre, post):
        with np.errstate(all="ignore"):
            return np.nanmax(np.abs(np.nanmedian(post / sd, 0) - np.nanmedian(pre / sd, 0)), -1) / thr

    def cues(x, b0, m, B, q):
        pat, phy = cue_block(x, b0, nf[:, m])
        c1, c2, which = scale(m, B)(pat, phy)
        s1, s2, _ = scale(m, -9)(pat, phy)                                     # "seen": nothing removed
        return dict(C0=float(q[m]), C1=c1, C2=c2, C3=max(c1, c2), C1s=s1, C2s=s2, C3s=max(s1, s2), check=which)

    def faulted(fam, m, w0, w1, rng):
        """Sensor m's stream with one fault covering windows w0 .. w1 (samples start of w0 to end of w1)."""
        a, b = w0 * HOP, min(w1 * HOP + WIN, T)
        p = inject.draw_params(fam, rng, FS, a, b - a, T, n_cols=6, groups=[[0, 1, 2], [3, 4, 5]])
        x0 = X[:, m].astype(float)
        f = inject.Fault(fam, m, a, b, p)
        x = inject.apply(x0, f, source=x0, scale=rob[m])
        lo, hi = max(0, a - 4096), min(T, b + 4096)
        xf = Xf[:, m].copy()
        xf[lo:hi] = fill(x[lo:hi])
        return x, xf, p

    def move_of(x, m, w0):
        W = segment(np.nan_to_num(x[w0 * HOP:(w0 + 15) * HOP + WIN], nan=0.0), 0, 16).astype(np.float32)
        f = move_features(W)
        f[nf[w0:w0 + 16, m] > 0.2] = np.nan
        return f

    rows = []
    for ci, (b0, b1) in enumerate(zip(D["bouts"][:-1], D["bouts"][1:])):
        A, B = int(lab[b0[0]]), int(lab[b1[0]])
        if A == B or len(b0) < 16 or len(b1) < 24:
            continue
        q = moved(F[b0[-16:]], F[b1[8:24]])
        mv = q > 1
        base = dict(subject=s, case=f"{s}-{ci}", change=f"{NAMES[A]} -> {NAMES[B]}", n_moved=int(mv.sum()))
        if mv.sum() == 1:
            m = int(mv.argmax())
            rows.append(dict(base, set="A", kind="real", m=m, **cues(Xf[:, m], b1[8], m, B, q)))
            if len(b0) < 40:
                rows.append(dict(base, set="A", kind="unmatched", m=m))
                continue
            pre, w0, p0 = F[b0[-40:-24]], int(b0[-24]), int(b0[-16])
            qc = moved(pre, F[b0[-16:]])
            rows.append(dict(base, set="A", kind="clean", m=m, kept=True, **cues(Xf[:, m], p0, m, B, qc)))
            for fi, fam in enumerate(FAM_P):
                for r in range(DRAWS):
                    x, xf, p = faulted(fam, m, w0, int(b0[-1]), np.random.default_rng([11, s, ci, m, fi, r]))
                    post = F[b0[-16:]].copy()
                    post[:, m] = move_of(x, m, p0)
                    qf = moved(pre, post)
                    keep = bool((qf > 1).sum() == 1 and qf[m] > 1)
                    rows.append(dict(base, set="A", kind=fam, m=m, draw=r, kept=keep,
                                     **(cues(xf, p0, m, B, qf) if keep else {})))
        elif mv.sum() == 2:
            m = int((~mv).argmax())
            con = [abs(q[j] - np.median(np.delete(q, j))) for j in range(M)]
            rows.append(dict(base, set="B", kind="real", m=m, odd_blamed=bool(np.argmax(con) == m),
                             **cues(Xf[:, m], b1[8], m, B, q)))
        elif mv.sum() == 3:
            for m in range(M):
                for fi, fam in enumerate(FAM_P):
                    for r in range(DRAWS):
                        x, xf, p = faulted(fam, m, int(b0[-1]) + 1, int(b1[23]),
                                           np.random.default_rng([12, s, ci, m, fi, r]))
                        post = F[b1[8:24]].copy()
                        post[:, m] = move_of(x, m, int(b1[8]))
                        qf = moved(F[b0[-16:]], post)
                        keep = bool((qf > 1).sum() == 2 and qf[m] <= 1)
                        rows.append(dict(base, set="B", kind=fam, m=m, draw=r, kept=keep,
                                         **(cues(xf, int(b1[8]), m, B, qf) if keep else {})))
    return rows


def run_pamap():
    thr = np.array(json.loads((ROOT / "caf/results/local_shared/check1.json").read_text())["pamap2"]["thr"])
    lib = library()
    print(f"PAMAP2 clean library: {len(lib['s'])} blocks", flush=True)
    with ProcessPoolExecutor(len(SUBJECTS)) as ex:
        return [r for rows in ex.map(subject_job, [(s, lib, thr) for s in SUBJECTS]) for r in rows]


# ----------------------------------------------------------------------------------------------------- TEP
def run_tep():
    import local_shared as ls
    import x08_tep as x8
    Xt, ft, rt, _ = x8.load("train")
    fit = Xt[(ft == 0) & (rt <= 40)]
    mu, sd = fit.reshape(-1, 52).mean(0), fit.reshape(-1, 52).std(0) + 1e-6          # as check 1
    W, _ = x8.windows(x8.to_groups((fit - mu) / sd))
    norm = ls.marg_fit(W.reshape(-1, *W.shape[2:]))
    mask = np.zeros((x8.M, x8.CMAX), bool)
    for m, g in enumerate(x8.GI):
        mask[m, :len(g)] = True
    H = 10                                                                          # windows in the 2 h horizon

    def lm(Wb):
        """Level and motion per channel averaged over a block: (..., H, M, C, L) -> 2 x (..., M, C)."""
        return Wb.mean(-1).mean(-3), np.log(1e-3 + np.abs(np.diff(Wb, axis=-1)).mean(-1)).mean(-3)
    nb = W.shape[1] // H
    lev0, mot0 = lm(W[:, :nb * H].reshape(len(W), nb, H, *W.shape[2:]))
    own0 = np.repeat(np.arange(len(W)), nb)
    lev0, mot0 = lev0.reshape(-1, x8.M, x8.CMAX), mot0.reshape(-1, x8.M, x8.CMAX)

    X, f, r, onset = x8.load("test")
    sel = ((f == 0) & (r <= 50)) | ((f > 0) & (r <= 10))
    G, f, r = x8.to_groups((X[sel] - mu) / sd), f[sel], r[sel]
    starts = np.arange(0, G.shape[1] - x8.WIN + 1, x8.HOP)
    post = np.flatnonzero(starts >= onset)[:H]
    a0, a1 = int(starts[post[0]]), int(starts[post[-1]] + x8.WIN)

    def horizon(Gi):
        return np.stack([Gi[a:a + x8.WIN] for a in starts[post]]).transpose(0, 2, 3, 1)          # (H, M, C, L)
    WH = np.stack([horizon(g) for g in G])

    def stat(Wh):
        return ls.marg_score(Wh, norm, mask).mean(0)
    S = np.stack([stat(w) for w in WH])
    thr = np.quantile(S[f == 0], 0.95, 0)
    levH, motH = lm(WH)

    def group_cue(m):
        """Returns cue(lev, mot, excluded process fault). Library for C1: fault-free blocks + other process faults."""
        c = len(x8.GI[m])
        L0, M0 = lev0[:, m, :c], mot0[:, m, :c]
        lm_, ls_ = np.median(L0, 0), np.quantile(np.abs(L0 - np.median(L0, 0)), 0.99, 0) + 1e-9
        mm_ = np.median(M0, 0)
        lo, hi = np.quantile(mm_ - M0, 0.99, 0) + 1e-9, np.quantile(M0 - mm_, 0.99, 0) + 1e-9

        def selfc(lev, mot):
            z = np.sort(np.abs(lev - lm_) / ls_, -1)
            return np.stack([((mm_ - mot) / lo).max(-1), ((mot - mm_) / hi).max(-1), z[..., -1] - z[..., -2]], -1)
        q2 = np.quantile(selfc(L0, M0), 0.99, 0)
        P0 = np.concatenate([L0, M0], -1)
        Pf = np.concatenate([levH[f > 0][:, m, :c], motH[f > 0][:, m, :c]], -1)
        psd = P0.std(0) + 1e-9
        q1 = np.quantile(knn(P0 / psd, P0 / psd, own0, own0), 0.99)                 # scaled on fault-free blocks

        def cue(lev, mot, skip, skip_run=None):
            p = np.concatenate([lev, mot])[None] / psd
            z = selfc(lev, mot) / q2
            ids, runs = f[f > 0], r[f > 0]
            un, se = ids != skip, ~((ids == skip) & (runs == skip_run))
            c1, s1 = (float(knn(p, np.concatenate([P0, Pf[k]]) / psd)[0] / q1) for k in (un, se))
            c2 = float(z.max())
            return dict(C1=c1, C2=c2, C3=max(c1, c2), C1s=s1, C2s=c2, C3s=max(s1, c2), check=int(z.argmax()))
        return cue
    cue = [group_cue(m) for m in range(x8.M)]
    rows, clean = [], np.flatnonzero(f == 0)
    for i in np.flatnonzero(f > 0):
        mv = S[i] > thr
        if mv.sum() != 1:
            continue
        m, pf = int(mv.argmax()), int(f[i])
        c = len(x8.GI[m])
        base = dict(subject=pf, case=f"f{pf}-r{r[i]}", change=f"process fault {pf}", n_moved=1, set="A", m=m)
        rows.append(dict(base, kind="real", C0=float(S[i, m] / thr[m]),
                         **cue[m](levH[i, m, :c], motH[i, m, :c], pf, r[i])))
        rng = np.random.default_rng([13, pf, int(r[i])])
        j = int(rng.choice(clean))
        rows.append(dict(base, kind="clean", kept=True, C0=float(S[j, m] / thr[m]),
                         **cue[m](levH[j, m, :c], motH[j, m, :c], pf, r[i])))
        for fam in FAM_T:
            for d in range(DRAWS):
                j, dur = int(rng.choice(clean)), int(rng.integers(80, 241))          # Stage K's 4-12 h duration
                k = float(rng.uniform(2, 4)) if fam in ("bias", "drift") else float(rng.uniform(1, 2))
                fl = dict(family=fam, group=m, channel=int(rng.choice(x8.MEAS[m])), start=a0, end=a0 + dur, k=k,
                          sign=float(rng.choice([-1.0, 1.0])), seed=int(rng.integers(2 ** 31)))
                assert a0 + dur >= a1
                Wh = horizon(x8.apply_fault(G[j], fl)[0])
                s = stat(Wh)
                keep = bool((s > thr).sum() == 1 and s[m] > thr[m])
                lev, mot = lm(Wh)
                rows.append(dict(base, kind=fam, draw=d, kept=keep, **(dict(C0=float(s[m] / thr[m]),
                                 **cue[m](lev[m, :c], mot[m, :c], pf, r[i])) if keep else {})))
    return rows


# ------------------------------------------------------------------------------------------------- summary
def win_table(rows, fams, cue):
    """Case x family matrix of P(fault > its matched real change); ties count half. NaN where nothing was kept."""
    real = {x["case"]: x for x in rows if x["set"] == "A" and x["kind"] == "real"}
    cases = sorted({x["case"] for x in rows if x["set"] == "A" and x["kind"] == "clean"})
    acc = {}
    for x in rows:
        if x["set"] == "A" and x["kind"] in fams and x["kept"]:
            v, t = x[cue], real[x["case"]][cue]
            acc.setdefault((x["case"], x["kind"]), []).append((v > t) + 0.5 * (v == t))
    Wn = np.array([[np.mean(acc.get((c, f), [np.nan])) for f in fams] for c in cases])
    return cases, np.array([real[c]["subject"] for c in cases]), Wn


def macro(W):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmean(np.nanmean(W, 0))


def boot(cl, mats, B=5000, seed=0, alpha=0.05 / 3):
    """Cluster bootstrap of the macro win rate for each matrix (same resamples). Returns draws (B, len(mats))."""
    rng = np.random.default_rng(seed)
    u = np.unique(cl)
    idx = [np.flatnonzero(cl == c) for c in u]
    out = np.empty((B, len(mats)))
    for b in range(B):
        i = np.concatenate([idx[k] for k in rng.integers(len(u), size=len(u))])
        out[b] = [macro(W[i]) for W in mats]
    return out


def summarize(rows, fams, need):
    out = {}
    keys = ["C0", "C1", "C2", "C3", "C1s", "C2s", "C3s"]
    tabs = {k: win_table(rows, fams, k) for k in keys}
    cases, cl, _ = tabs["C0"]
    B = boot(cl, [tabs[k][2] for k in keys])
    lo, hi = 100 * 0.05 / 6, 100 * (1 - 0.05 / 6)
    real = {x["case"]: x for x in rows if x["set"] == "A" and x["kind"] == "real"}
    cont = {x["case"]: x for x in rows if x["set"] == "A" and x["kind"] == "clean"}
    for j, k in enumerate(keys):
        W = tabs[k][2]
        with np.errstate(all="ignore"):
            fam = {f: None if np.isnan(W[:, i]).all() else float(np.nanmean(W[:, i])) for i, f in enumerate(fams)}
        caught = {f: [x[k] > 1 for x in rows if x["set"] == "A" and x["kind"] == f and x["kept"]] for f in fams}
        d = np.percentile(B[:, j] - B[:, 0], [lo, hi])
        out[k] = dict(win=float(macro(W)), ci=np.nanpercentile(B[:, j], [lo, hi]).tolist(), by_family=fam,
                      minus_C0=float(macro(W) - macro(tabs["C0"][2])), minus_C0_ci=d.tolist(),
                      placebo=float(np.mean([(cont[c][k] > real[c][k]) + 0.5 * (cont[c][k] == real[c][k])
                                             for c in cases])),
                      real_blamed=float(np.mean([real[c][k] > 1 for c in real])),
                      clean_blamed=float(np.mean([cont[c][k] > 1 for c in cont])),
                      caught={f: float(np.mean(v)) if v else None for f, v in caught.items()})
        v = [x for x in fam.values() if x is not None]
        r = out[k]
        r["verdict"] = ("works" if r["win"] >= .8 and r["ci"][0] > .7 and sum(x >= .7 for x in v) >= need and d[0] > 0
                        else "partly" if r["ci"][0] > .5 and sum(x >= .8 for x in v) >= 2 else "no")
    n = {f: [x["kept"] for x in rows if x["set"] == "A" and x["kind"] == f] for f in fams}
    res = dict(n_real=len(real), n_matched=len(cases), n_clusters=int(len(np.unique(cl))),
               kept={f: float(np.mean(v)) for f, v in n.items()}, cues=out)
    Br = [x for x in rows if x["set"] == "B" and x["kind"] == "real"]
    if Br:
        Bf = [x for x in rows if x["set"] == "B" and x["kind"] != "real"]
        kp = [x for x in Bf if x["kept"]]
        res["setB"] = dict(n_real=len(Br), odd_blamed=float(np.mean([x["odd_blamed"] for x in Br])), n_faults=len(Bf),
                           n_kept=len(kp), kept_by_family={f: sum(x["kind"] == f for x in kp) for f in fams},
                           win={k: float(np.mean([[(x[k] > y[k]) + .5 * (x[k] == y[k]) for y in Br] for x in kp]))
                                for k in keys} if len(kp) >= 10 else None,
                           real_blamed={k: float(np.mean([x[k] > 1 for x in Br])) for k in keys})
    return res


def text(name, r, fams):
    L = [f"{name}: {r['n_real']} one-sensor real changes, {r['n_matched']} matched, {r['n_clusters']} clusters",
         "  kept (confusable) share: " + ", ".join(f"{f} {v:.2f}" for f, v in r["kept"].items()),
         f"  {'cue':5s}{'win':>6s}  {'98.3% interval':16s}{'vs C0':>7s}  {'interval':17s}{'placebo':>8s}{'real>1':>8s}"
         f"{'clean>1':>8s}  verdict   by family (win | caught at >1)"]
    for k, c in r["cues"].items():
        fm = " ".join(f"{f[:6]} " + ("-" if c["by_family"][f] is None else
                                      f"{c['by_family'][f]:.2f}|{c['caught'][f]:.2f}") for f in fams)
        L.append(f"  {k:5s}{c['win']:6.3f}  [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]  {c['minus_C0']:+.3f}  "
                 f"[{c['minus_C0_ci'][0]:+.3f}, {c['minus_C0_ci'][1]:+.3f}]{c['placebo']:8.2f}{c['real_blamed']:8.2f}"
                 f"{c['clean_blamed']:8.2f}  {c['verdict']:8s}  {fm}")
    if "setB" in r:
        L.append("  set B: " + json.dumps(r["setB"]))
    return "\n".join(L)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "run":
        for name, fn in (("pamap2", run_pamap), ("tep", run_tep)):
            t0 = time.time()
            rows = fn()
            (OUT / f"{name}.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]", encoding="utf-8")
            print(f"{name}: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    else:
        res, tx = {}, []
        for name, fams, need in (("pamap2", FAM_P, 5), ("tep", FAM_T, 3)):
            res[name] = summarize(json.loads((OUT / f"{name}.json").read_text(encoding="utf-8")), fams, need)
            tx.append(text(name, res[name], fams))
        (OUT / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        (OUT / "summary.txt").write_text("\n\n".join(tx) + "\n", encoding="utf-8")
        print("\n\n".join(tx))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
