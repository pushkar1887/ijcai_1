"""VOUCH failure study, ICU half (plan "VOUCH failure study", definitions fixed before any output). PhysioNet/CinC 2015, already used in X6.

World = a patient record with a true alarm. Relation errors are read on 16-s windows against the patient's own calm stretch (30-200 s).

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\study_icu.py extract [--limit 10]     (windows + injected faults -> data/proc)
                    .venv\\Scripts\\python -I caf\\exp\\study_icu.py score
(-I: the CinC and NSTDB files are untrusted downloads.)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import pickle
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))

import numpy as np  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

import x04_cinc as x4  # noqa: E402
import x06_cinc as x6  # noqa: E402
from caf import vouch  # noqa: E402
from caf.data import nstdb  # noqa: E402

OUT, CACHE = ROOT / "caf" / "results" / "study" / "icu", ROOT / "data" / "proc" / "cinc2015" / "study_icu.pkl"
FS, CH = 250, ("ecg0", "ecg1", "ABP", "PLETH")
CALM = (30.0, 200.0)                                                    # the patient's own reference stretch
CALM_WIN = [(a, a + 16.0) for a in (32.0, 56.0, 80.0, 104.0, 128.0, 152.0, 176.0)]
EVAL = {"alarm": (284.0, 300.0), "calm": (208.0, 224.0)}                # decision windows
FAULT = {"alarm": (276.0, 300.0), "calm": (200.0, 224.0)}               # fault on, 8 s before the window
FAM_E = ("em", "ma", "bw", "lead-off", "stuck", "clipping", "spikes", "replay", "swap")
FAM_P = FAM_E[3:]
X4NAME = {"clipping": "saturation", "replay": "mimic"}
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))                # (a, b): b follows a, except the two ECG leads
LAG = {(0, 1): (-0.15, 0.15), (0, 2): (0.05, 0.6), (1, 2): (0.05, 0.6), (0, 3): (0.10, 0.90), (1, 3): (0.10, 0.90), (2, 3): (-0.05, 0.70)}
TOL, AGREE = 0.12, 0.20
IN = ("amplitude", "fast", "slow", "flat", "rail")
HI = {"e": butter(4, 40.0, btype="high", fs=FS, output="sos"), "p": butter(4, 8.0, btype="high", fs=FS, output="sos")}
LO = butter(2, 0.5, btype="low", fs=FS, output="sos")
ALPHAS = (0.05, 0.10, 0.20)


# ------------------------------------------------------------------------------------------------ one channel
def channel(x, c, ref_to):
    """Beats and slow/fast parts of one raw channel. ref_to: end of the stretch that sets the pulse amplitude reference."""
    y, nan = x6._filt(x, x6.SOS_E if c < 2 else x6.SOS_P)
    z = np.where(nan, np.nanmedian(x) if not nan.all() else 0.0, x).astype(float)
    b = x6._ecg_beats(y) if c < 2 else x6._pulse_beats(y, x6._ref(y, ref_to))
    return dict(x=z, y=y, nan=nan, beats=b, fast=sosfiltfilt(HI["e" if c < 2 else "p"], z - z.mean()), slow=sosfiltfilt(LO, z - z.mean()))


def inside(d, win):
    """Five numbers about one channel alone (NaN if more than 20% is missing)."""
    a, b = int(win[0] * FS), min(int(win[1] * FS), len(d["x"]))
    if b - a < 8 * FS or d["nan"][a:b].mean() > 0.2:
        return np.full(len(IN), np.nan)
    x, y = d["x"][a:b], d["y"][a:b]
    lo, hi = x.min(), x.max()
    m = 0.01 * (hi - lo)
    tot = np.var(d["fast"][a:b]) + np.var(y)
    return np.array([np.log(np.subtract(*np.percentile(y, [95, 5])) + 1e-6), np.log(np.var(d["fast"][a:b]) / (tot + 1e-12) + 1e-6),
                     np.log(np.std(d["slow"][a:b]) + 1e-6), np.mean(np.abs(np.diff(x)) < 1e-9), np.mean((x <= lo + m) | (x >= hi - m))])


def unmatched(a, b, d, win):
    """(beats of a without a partner in b at delay d, beats of a) in win; beats whose partner would fall after the alarm are left out."""
    t = a[(a >= win[0]) & (a < win[1]) & (a + d + TOL < 300.0)]
    if not len(t):
        return 0, 0
    if not len(b):
        return len(t), len(t)
    i = np.searchsorted(b, t + d)
    near = np.minimum(np.abs(b[np.clip(i, 0, len(b) - 1)] - t - d), np.abs(b[np.clip(i - 1, 0, len(b) - 1)] - t - d))
    return int((near > TOL).sum()), len(t)


def delay(a, b, lag):
    q = [t for _, t in x6._delays(a, b, *lag, *CALM)]
    return float(np.median(q)) if len(q) >= 10 else np.nan


def relations(B, delays, win):
    """(6, 5): per pair unmatched a->b, beats a, unmatched b->a, beats b, |log rate ratio|."""
    R = np.full((6, 5), np.nan)
    for p, (i, j) in enumerate(PAIRS):
        if B[i] is None or B[j] is None:
            continue
        na, nb = (np.sum((q >= win[0]) & (q < win[1])) for q in (B[i], B[j]))
        R[p, 4] = abs(np.log((na + 0.5) / (nb + 0.5)))
        if np.isfinite(delays[p]):
            R[p, :2] = unmatched(B[i], B[j], delays[p], win)
            R[p, 2:4] = unmatched(B[j], B[i], -delays[p], win)
    return R


# ------------------------------------------------------------------------------------------------ one record
def raw4(name):
    r = x6.load_raw(name)
    e = r["ecg"][:2] + [None] * (2 - len(r["ecg"][:2]))
    return [None if x is None or np.isnan(x).all() else np.asarray(x, float) for x in e + [r["ABP"], r["PLETH"]]]


def broken(x, c, fam, when, g, bank, donor):
    """Raw channel with the fault on during FAULT[when]."""
    x4.FA, x4.FB = FAULT[when]
    a, b = int(x4.FA * FS), min(int(x4.FB * FS), len(x))
    if fam == "swap":
        y, s = x.copy(), donor[a:b][: b - a]
        p, q = (np.nanpercentile(v, [5, 50, 95]) for v in (s, x[int(30 * FS): a]))
        y[a: a + len(s)] = (s - p[1]) * (q[2] - q[0]) / max(p[2] - p[0], 1e-9) + q[1]
        return y
    full = x if len(x) >= int(x4.FB * FS) else np.r_[x, np.full(int(x4.FB * FS) - len(x), x[-1])]
    return x4.fault_one(full, X4NAME.get(fam, fam), g, x6.SOS_E if c < 2 else x6.SOS_P, None if bank is None else bank.get(fam))[: len(x)]


def donate(names, c, when):
    """First candidate donor whose channel c has at least 95% real samples while the fault is on."""
    a, b = (int(t * FS) for t in FAULT[when])
    for n in names:
        x = raw4(n)[c]
        if x is not None and len(x) >= b - 10 and np.isnan(x[a:b]).mean() < 0.05:
            return np.where(np.isnan(x), np.nanmedian(x), x)
    raise ValueError(f"no usable donor for channel {CH[c]}")


def record(a):
    name, true, donors = a
    g = np.random.default_rng(zlib.crc32(name.encode()))
    X = raw4(name)
    D = [None if x is None else channel(x, c, 240.0) for c, x in enumerate(X)]
    B = [None if d is None else d["beats"] for d in D]
    dl = np.array([np.nan if B[i] is None or B[j] is None else delay(B[i], B[j], LAG[i, j]) for i, j in PAIRS])
    blank = np.full(len(IN), np.nan)
    out = dict(record=name, true=bool(true), delays=dl, have=[d is not None for d in D],
               calm_rel=np.array([relations(B, dl, w) for w in CALM_WIN]),
               calm_in=np.array([[blank if d is None else inside(d, w) for d in D] for w in CALM_WIN]),
               rel={k: relations(B, dl, w) for k, w in EVAL.items()},
               ins={k: np.array([blank if d is None else inside(d, w) for d in D]) for k, w in EVAL.items()}, faults=[])
    if not true:
        return out
    for when in ("alarm", "calm"):
        for c in range(4):
            if D[c] is None:
                continue
            for fam in FAM_E if c < 2 else FAM_P:
                z = broken(X[c], c, fam, when, g, BANK, None if fam != "swap" else donate(donors[c], c, when))
                d = channel(z, c, FAULT[when][0])
                B2 = [d["beats"] if k == c else B[k] for k in range(4)]
                I2 = out["ins"][when].copy()
                I2[c] = inside(d, EVAL[when])
                out["faults"].append((when, c, fam, relations(B2, dl, EVAL[when]), I2))
    return out


BANK = None


def _init():
    global BANK
    BANK = nstdb.load_noise(x6.NRAW, FS)


def extract(limit, workers):
    idx = json.loads((x6.PROC / "index.json").read_text())
    if limit:
        idx = idx[:limit]
    g = np.random.default_rng(15)
    has = [[r["record"] for r in idx if (len([s for s in r["signals"] if s not in ("ABP", "PLETH", "RESP")]) > c if c < 2 else CH[c] in r["signals"])]
           for c in range(4)]
    jobs = [(r["record"], r["true_alarm"], [[str(n) for n in g.permutation([n for n in h if n != r["record"]])[:12]] for h in has]) for r in idx]
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        R = list(ex.map(record, jobs, chunksize=2))
    p = CACHE.with_name("study_icu_smoke.pkl") if limit else CACHE
    p.write_bytes(pickle.dumps(R))
    print(f"{len(R)} records, {sum(len(r['faults']) for r in R)} injected windows, {time.time() - t0:.0f} s -> {p.name}")


# ------------------------------------------------------------------------------------------------ errors per step
PAIR_IN = np.zeros((6, 4), bool)
for _p, (_i, _j) in enumerate(PAIRS):
    PAIR_IN[_p, [_i, _j]] = True
# each step = channels of relation types; several channels are scored apart and the larger (after its own scale g) counts
STEPS = {"I0": [("rate",)], "I1": [("both",)], "I2": [("each",)], "I3": [("each", "in")], "I4": [("in",)], "I5": [("each",), ("in",)]}


def errors(rel, ins, cal, kinds, floor):
    """Relation errors and which channels each involves. cal: the record (its own calm stretch). NaN = not available."""
    e, who = [], []
    calm = cal["calm_rel"]
    with np.errstate(invalid="ignore", divide="ignore"):
        tot = np.nansum(calm, 0)
        fa, fb = tot[:, 0] / tot[:, 1], tot[:, 2] / tot[:, 3]
        use = (fa <= AGREE) & (fb <= AGREE)
        ok_rate = np.nanmedian(np.where(np.isfinite(calm[:, :, 4]), calm[:, :, 4], np.inf), 0) <= np.log(1.2)
        a, b = rel[:, 0] / np.maximum(rel[:, 1], 1), rel[:, 2] / np.maximum(rel[:, 3], 1)
        both = (rel[:, 0] + rel[:, 2]) / np.maximum(rel[:, 1] + rel[:, 3], 1)
    if "rate" in kinds:
        e.append(np.where(ok_rate, rel[:, 4], np.nan)); who.append(PAIR_IN)
    if "both" in kinds:
        e.append(np.where(use, both, np.nan)); who.append(PAIR_IN)
    if "each" in kinds:
        e += [np.where(use, a, np.nan), np.where(use, b, np.nan)]; who += [PAIR_IN, PAIR_IN]
    if "in" in kinds:
        med, mad = calm_stats(cal)
        e.append((np.abs(ins - med) / (mad + floor)).reshape(-1)); who.append(np.repeat(np.eye(4, dtype=bool), len(IN), 0))
    return np.concatenate(e), np.concatenate(who)


def calm_stats(cal):
    v = cal["calm_in"]
    ok = np.isfinite(v).sum(0) >= 4
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = np.nanmedian(v, 0)
        s = np.nanmedian(np.abs(v - m), 0)
    return np.where(ok, m, np.nan), np.where(ok, s, np.nan)


def names_of(kinds):
    p = [f"{CH[i]}-{CH[j]}" for i, j in PAIRS]
    n = []
    if "rate" in kinds:
        n += [f"rate {x}" for x in p]
    if "both" in kinds:
        n += [f"beats {x}" for x in p]
    if "each" in kinds:
        n += [f"{CH[i]} beat needs {CH[j]}" for i, j in PAIRS] + [f"{CH[j]} beat needs {CH[i]}" for i, j in PAIRS]
    if "in" in kinds:
        n += [f"{c} {k}" for c in CH for k in IN]
    return n


# ------------------------------------------------------------------------------------------------ scoring
class Channel:
    """One group of relation types: its errors, their scales s and its own scale g, all from the first half of the training worlds."""

    def __init__(self, R, half, floor, kinds):
        self.R, self.floor, self.kinds = R, floor, kinds
        E, who = self.err(half, [(R[i]["rel"]["alarm"], R[i]["ins"]["alarm"]) for i in half])
        n = np.isfinite(E).sum(0)
        self.s = np.array([np.nanquantile(E[:, j], 0.95) if n[j] >= 20 else np.inf for j in range(E.shape[1])]) + 0.05
        self.U = np.stack([np.diag(who[:, m].astype(float)) for m in range(4)])
        self.g = max(float(np.quantile(self.raw(E).max(-1), 0.95)), 1e-6)

    def err(self, rec, obs):
        z = [errors(rel, ins, self.R[i], self.kinds, self.floor) for i, (rel, ins) in zip(rec, obs)]
        return np.array([e for e, _ in z]), z[0][1]

    def raw(self, E):
        return vouch.scores(np.nan_to_num(E / self.s, nan=0.0, posinf=0.0), self.U)

    def __call__(self, rec, obs):
        return self.raw(self.err(rec, obs)[0]) / self.g


def score_step(step, reps=4):
    R = pickle.loads(CACHE.read_bytes())                                          # our own cache
    T, F = (np.flatnonzero([r["true"] == v for r in R]) for v in (True, False))
    meta = [(i, when, c, fam) for i in T for when, c, fam, _, _ in R[i]["faults"]]
    obs = [(rel, ins) for i in T for _, _, _, rel, ins in R[i]["faults"]]
    mrec, when, ch, fam = (np.array(q) for q in zip(*meta))
    ftype = {r["record"]: r["alarm"] for r in json.loads((x6.PROC / "index.json").read_text())}
    acc = {al: dict(T=np.zeros((len(R), reps)), C=np.zeros((len(R), reps)), lim=[], **{k: np.zeros((len(meta), reps)) for k in ("hit", "wrong", "null")}) for al in ALPHAS}
    scales, res = [], {}
    for rep in range(reps):
        fold = np.random.default_rng(100 + rep).permutation(len(R)) % 5
        for k in range(5):
            tr = np.random.default_rng(1000 * rep + k).permutation(T[fold[T] != k])
            half, other = tr[: len(tr) // 2], tr[len(tr) // 2:]
            with np.errstate(invalid="ignore"):
                floor = np.nanmedian([calm_stats(R[i])[1] for i in tr], 0) + 1e-3
            cs = [Channel(R, half, floor, kinds) for kinds in STEPS[step]]
            scales.append(np.concatenate([c.s for c in cs]))
            S = lambda rec, ob: np.max([c(rec, ob) for c in cs], 0)                        # noqa: E731
            peak = S(other, [(R[i]["rel"]["alarm"], R[i]["ins"]["alarm"]) for i in other]).max(-1)
            te = np.flatnonzero(fold == k)
            now = {w: S(te, [(R[i]["rel"][w], R[i]["ins"][w]) for i in te]) for w in EVAL}
            pos = np.full(len(R), -1)
            pos[te] = np.arange(len(te))
            mi = np.flatnonzero(pos[mrec] >= 0)
            H = S(mrec[mi], [obs[x] for x in mi])
            z = np.where((when[mi] == "alarm")[:, None], now["alarm"][pos[mrec[mi]]], now["calm"][pos[mrec[mi]]])
            for al in ALPHAS:
                c, A = vouch.limit([[p] for p in peak], al), acc[al]
                A["lim"].append(c)
                A["T"][te, rep], A["C"][te, rep] = now["alarm"].max(-1) > c, now["calm"].max(-1) > c
                bl, nm = H.max(-1) > c, H.argmax(-1)
                A["hit"][mi, rep], A["wrong"][mi, rep] = bl & (nm == ch[mi]), bl & (nm != ch[mi])
                A["null"][mi, rep] = (z.max(-1) > c) & (z.argmax(-1) == ch[mi])
    per = {}
    for al in ALPHAS:
        A = acc[al]
        net = (A["hit"] - A["null"]).mean(1)
        cell = {(w, n, q): net[(when == w) & (fam == n) & ((ch < 2) == (q == "ECG"))].mean() for w in EVAL for q, fs in (("ECG", FAM_E), ("pulse", FAM_P)) for n in fs}
        fams = {w: {n: float(np.mean([cell[w, n, q] for q in (("ECG", "pulse") if n in FAM_P else ("ECG",))])) for n in FAM_E} for w in EVAL}
        g = np.random.default_rng(0)
        # per record: mean over families, ECG and pulse weighted equally, as in the table
        one = {w: np.array([[np.nanmean([net[(mrec == i) & (when == w) & (fam == n) & e].mean() if ((mrec == i) & (when == w) & (fam == n) & e).any() else np.nan
                                         for e in ((ch < 2, ch >= 2) if n in FAM_P else (ch < 2,))]) for n in FAM_E] for i in T]).mean(1) for w in EVAL}
        ci = {w: np.quantile(one[w][g.integers(0, len(T), (2000, len(T)))].mean(1), [.025, .975]).tolist() for w in EVAL}
        fb = A["T"][T].mean(1)
        res[f"{step}|{al:.2f}"] = dict(
            false_true_alarm=float(fb.mean()), false_ci=np.quantile(fb[g.integers(0, len(T), (2000, len(T)))].mean(1), [.025, .975]).tolist(),
            false_calm=float(A["C"].mean()), blamed_false_alarm=float(A["T"][F].mean()), net={w: float(np.mean(list(fams[w].values()))) for w in EVAL},
            net_ci=ci, family=fams, cell={f"{w}|{q}|{n}": float(v) for (w, n, q), v in cell.items()}, wrong={w: float(A["wrong"][when == w].mean()) for w in EVAL},
            limit=float(np.median(A["lim"])),
            by_type={t: [float(A["T"][[i for i in T if ftype[R[i]["record"]] == t]].mean()), float(A["T"][[i for i in F if ftype[R[i]["record"]] == t]].mean()),
                         sum(ftype[R[i]["record"]] == t for i in T)] for t in x6.TYPES})
        per[al] = one
    res[f"{step}|scale"] = dict(zip([n for kinds in STEPS[step] for n in names_of(kinds)], np.median(scales, 0).round(3).tolist()))
    np.savez_compressed(CACHE.with_name(f"study_icu_{step}.npz"), rec=mrec, when=when, ch=ch, fam=fam, true=np.array([r["true"] for r in R]),
                        **{f"{k}_{al:.2f}": acc[al][k] for al in ALPHAS for k in ("T", "C", "hit", "wrong", "null")})
    return res, per, (len(T), len(F), reps)


def score():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(STEPS)) as ex:
        z = dict(zip(STEPS, ex.map(score_step, STEPS)))
    res, L = {k: v for r, _, _ in z.values() for k, v in r.items()}, []
    T, F, reps = z["I0"][2]
    L.append(f"ICU. {T} true alarms (worlds), {F} false alarms; 5 folds x {reps} repeats. Promise = share of NEW patients with a real heart event where any channel is falsely blamed.")
    L.append(f"{'step':4s} {'promise':>7s} | {'false blame, true alarm':>24s} {'calm':>6s} | {'blamed on real false alarms':>27s} | NET RIGHT at alarm {'':8s} in calm {'':14s} wrong a/c   | by family (alarm): " + " ".join(f"{n:>8s}" for n in FAM_E))
    for step in STEPS:
        for al in ALPHAS:
            r = res[f"{step}|{al:.2f}"]
            L.append(f"{step:4s} {al:7.2f} | {r['false_true_alarm']:7.3f} [{r['false_ci'][0]:.3f}, {r['false_ci'][1]:.3f}] {r['false_calm']:6.3f} | {r['blamed_false_alarm']:27.3f} | "
                     + " ".join(f"{r['net'][w]:6.3f} [{r['net_ci'][w][0]:.3f}, {r['net_ci'][w][1]:.3f}]" for w in EVAL) + f"  {r['wrong']['alarm']:.3f}/{r['wrong']['calm']:.3f} | {'':18s} "
                     + " ".join(f"{r['family']['alarm'][n]:8.3f}" for n in FAM_E))
        L.append("")
    L.append("Scale of each I3 relation (95% worst real heart event; large = the world can break it, so it has little say):")
    L += [f"  {n:24s} {v:8.2f}" for n, v in res["I3|scale"].items()]
    for st in ("I3", "I5"):
        L.append(f"{st} at 0.10, false blame on true alarms / blamed on false alarms (number of true alarms): "
                 + "; ".join(f"{t} {v[0]:.2f}/{v[1]:.2f} ({v[2]})" for t, v in res[f"{st}|0.10"]["by_type"].items()))
        L.append(f"{st} at 0.10, net right at alarm by sensor type: " + "; ".join(f"{k.split('|', 1)[1]} {v:.2f}" for k, v in res[f"{st}|0.10"]["cell"].items() if k.startswith("alarm")))
    g = np.random.default_rng(1).integers(0, T, (4000, T))
    L.append("Paired differences in net right at 0.10 (same records, 95% interval over records):")
    for a, b in (("I5", "I3"), ("I5", "I2"), ("I5", "I0"), ("I3", "I0"), ("I2", "I1")):
        d = {w: z[a][1][0.10][w] - z[b][1][0.10][w] for w in EVAL}
        res[f"{a}-{b}"] = {w: [float(v.mean()), *np.quantile(v[g].mean(1), [.025, .975]).tolist()] for w, v in d.items()}
        L.append(f"  {a} - {b}: " + "; ".join(f"{w} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for w, v in res[f"{a}-{b}"].items()))
    txt = "\n".join(L)
    (OUT / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    (OUT / "table.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("extract", "score"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ar = ap.parse_args()
    extract(ar.limit, ar.workers) if ar.mode == "extract" else score()
