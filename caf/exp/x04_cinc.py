"""X4, CinC half (plan §10, "X4 CinC half: lean design", registered 2026-12-07 before any run).

Set A = {mimic, stuck, spikes} (the supervised model trains on these, injected into VALIDATION records);
set B = {NSTDB em, ma, bw on ECG at 0 dB; lead-off; saturation; gain} (never seen).
Per fold, X6-v1's model (heads, temperatures, PTT variances, conformal tables) and c* for ERASE v3.1 (PTT) are rebuilt
with X6's own code. Each test record gets one injected 30-90 s stream per family (fault at 70-90 s on one role);
the record is re-processed end to end (filters, beats, windows, PTT) as in X6's isolation test.
Scores per window-role: label-free = ERASE v3.1 posterior pi; supervised = logistic regression on 7 features;
flags = the hard flag. Positive = the faulted role's windows ending >= 72 s; negative = every other non-erased
window-role of the same stream; windows of the faulted role ending in (70, 72) are excluded.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x04_cinc.py [--folds 0] [--limit 5 --scratch DIR] [--summary]
(-I: the CinC and NSTDB files are untrusted downloads.)
Per-window scores go to data/proc/x04_cinc/ (gitignored); per-stream results and the summary to caf/results/x04/cinc/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))

import numpy as np  # noqa: E402
from scipy.signal import sosfiltfilt  # noqa: E402

import x06_cinc as x6  # noqa: E402
from caf.data import nstdb  # noqa: E402

OUT = ROOT / "caf" / "results" / "x04" / "cinc"
SCORES = ROOT / "data" / "proc" / "x04_cinc"
V31 = "ERASE v3.1 (PTT)"
SET_A = ("mimic", "stuck", "spikes")
SET_B = ("em", "ma", "bw", "lead-off", "saturation", "gain")
NSTDB_FAMS = ("em", "ma", "bw")
FA, FB = 70.0, 90.0                                     # fault interval within the 30-90 s segment
POS_FROM, EXCL = 72.0, (70.0, 72.0)
METHODS = ("supervised (trained on A)", "ERASE v3.1 (PTT), label-free", "flags only")
FEATS = ("Gamma", "ptt_min", "z", "flag", "log_amp", "log_sd", "log_mad")


# ------------------------------------------------------------------------------------------------ faults
def _raw_ref(x):
    seg = x[int(30 * x6.FS): int(FA * x6.FS)]
    seg = seg[~np.isnan(seg)]
    if not len(seg):
        return 0.0, 0.0
    return float(np.percentile(seg, 95) - np.percentile(seg, 5)), float(np.median(seg))


def _filt_ref(x, sos):
    y, _ = x6._filt(x, sos)
    return x6._ref(y, x6.DEC[0])


def fault_one(x, fam, rng, sos, noise=None):
    """Return a copy of the 1-D raw signal x with family `fam` applied at FA-FB s."""
    x = np.array(x, dtype=float, copy=True)
    a, b = int(FA * x6.FS), int(FB * x6.FS)
    ref, med = _raw_ref(x)
    if fam == "mimic":
        x[a:b] = x[0: b - a]
    elif fam == "stuck":
        x[a:b] = x[a]
    elif fam == "spikes":
        for s in range(int(FB - FA)):
            p = a + s * x6.FS + int(rng.integers(0, x6.FS - 10))
            x[p: p + 10] += 3.0 * ref
    elif fam in NSTDB_FAMS:
        st = int(rng.integers(0, len(noise) - (b - a)))
        nz = noise[st: st + (b - a)]
        ps = np.nanvar(x[int(30 * x6.FS): a])
        x[a:b] = x[a:b] + nz * math.sqrt(ps / max(float(nz.var()), 1e-12))
    elif fam == "lead-off":
        n = rng.normal(size=b - a)
        k = 0.05 * _filt_ref(x, sos) / max(float(sosfiltfilt(sos, n).std()), 1e-12)
        x[a:b] = med + k * n
    elif fam == "saturation":
        x[a:b] = np.clip(x[a:b], med - 0.3 * ref, med + 0.3 * ref)
    elif fam == "gain":
        x[a:b] = med + 3.0 * (x[a:b] - med)
    else:
        raise ValueError(fam)
    return x


def inject(raw, role, fam, rng, bank):
    rr = {"ecg": [x.copy() for x in raw["ecg"]], "ABP": None if raw["ABP"] is None else raw["ABP"].copy(),
          "PLETH": None if raw["PLETH"] is None else raw["PLETH"].copy()}
    noise = bank.get(fam)
    if role == 0:
        rr["ecg"] = [fault_one(x, fam, rng, x6.SOS_E, noise) for x in rr["ecg"]]
    else:
        rr[x6.ROLES[role]] = fault_one(rr[x6.ROLES[role]], fam, rng, x6.SOS_P, noise)
    return rr


def pick_role(raw, fam, rng):
    if fam in NSTDB_FAMS:
        return 0
    avail = [0] + [j for j in (1, 2) if raw[x6.ROLES[j]] is not None]
    return int(avail[int(rng.integers(len(avail)))])


# ------------------------------------------------------------------------------------------------ one stream
def endo(ch, ends):
    """(T, 3, 3): log amp ratio, log SD / ref, log mean |diff| / ref per window and role (NaN where missing)."""
    out = np.full((len(ends), 3, 3), np.nan)
    keys = {0: [k for k in ("ecg0", "ecg1") if k in ch], 1: ["ABP"] if "ABP" in ch else [], 2: ["PLETH"] if "PLETH" in ch else []}
    for role, ks in keys.items():
        for i, t in enumerate(ends):
            a, b = int((t - x6.WIN) * x6.FS), int(t * x6.FS)
            v = []
            for k in ks:
                y, ref = ch[k]["y"][a:b], max(ch[k]["ref"], 1e-9)
                v.append([(np.percentile(y, 95) - np.percentile(y, 5)) / ref, y.std() / ref, np.abs(np.diff(y)).mean() / ref])
            if v:
                out[i, role] = np.log(np.mean(v, 0) + 1e-4)
    return out


def stream(raw, role, fam, rng, bank, model, c, tc):
    chi = x6.prepare(inject(raw, role, fam, rng, bank))
    w = x6.windows(chi, x6.CAL)
    w["ptt"] = x6.ptt_pairs(x6.role_beats({n: q["beats"] for n, q in chi.items()}, x6.CAL), x6.CAL, model, w["erased"])
    o = x6.decode(model, w, tc, V31, c)
    P = c * w["ptt"]
    allnan = np.isnan(P).all(-1)
    pmin = np.where(allnan, 0.0, np.nanmin(np.where(allnan[..., None], 0.0, P), -1))
    z = x6.z_loge(model, w, tc, c=1.0)
    F = np.concatenate([np.stack([o["Gamma"], pmin, z, w["flagged"].astype(float)], -1),
                        np.nan_to_num(endo(chi, w["ends"]), nan=0.0)], -1)          # (T, 3, 7)
    ends = w["ends"]
    pos = np.zeros((len(ends), 3), bool)
    pos[ends >= POS_FROM, role] = True
    keep = ~w["erased"]
    keep[(ends > EXCL[0]) & (ends < EXCL[1]), role] = False
    avail = ~w["erased"][-1]
    sus = [m for m in range(3) if avail[m] and o["pi"][-1, m] >= 0.5]
    return dict(F=F, pi=o["pi"], flag=w["flagged"].astype(float), pos=pos, keep=keep,
                M=int(avail.sum()), isolated=sus == [role], suspects=[x6.ROLES[m] for m in sus])


# ------------------------------------------------------------------------------------------------ the fold
def run_fold(k, fd, W, meta, BEATS, bank, log, limit=None):
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    model = x6.fit_model(fd["train"], fd["val"], W, meta, log)
    model["v_ptt"] = x6.fit_ptt_v(fd["train"], BEATS)
    val, test = list(fd["val"]), list(fd["test"])
    if limit:
        val, test = val[:limit], test[:limit]
    for r in val:
        for seg in (x6.CAL, x6.DEC):
            w = W[r]["cal" if seg == x6.CAL else "dec"]
            w["ptt"] = x6.ptt_pairs(x6.role_beats(BEATS[r], seg), seg, model, w["erased"])
    c = x6.choose_c(model, W, meta, val, V31)
    log(f"  fold {k}: c* {c} ({time.time() - t0:.0f} s)")
    rng = np.random.default_rng(4400 + k)
    # supervised model: set-A streams in the validation records
    Ftr, ytr = [], []
    for r in val:
        raw = x6.load_raw(r)
        for fam in SET_A:
            d = stream(raw, pick_role(raw, fam, rng), fam, rng, bank, model, c, meta[r][0])
            Ftr.append(d["F"][d["keep"]])
            ytr.append(d["pos"][d["keep"]])
    Ftr, ytr = np.concatenate(Ftr), np.concatenate(ytr)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit((Ftr - mu) / sd, ytr)
    log(f"  fold {k}: supervised trained on {len(ytr)} window-roles ({int(ytr.sum())} faulty); "
        f"coef {np.round(clf.coef_[0], 2).tolist()} ({time.time() - t0:.0f} s)")
    rows, arrs = [], {m: [] for m in ("y", "sup", "lf", "flag", "sid")}
    for i, r in enumerate(test):
        raw = x6.load_raw(r)
        for fam in SET_A + SET_B:
            role = pick_role(raw, fam, rng)
            d = stream(raw, role, fam, rng, bank, model, c, meta[r][0])
            kp = d["keep"]
            ps = clf.predict_proba(((d["F"] - mu) / sd).reshape(-1, len(FEATS)))[:, 1].reshape(d["pos"].shape)
            sid = len(rows)
            rows.append(dict(record=r, family=fam, set="A" if fam in SET_A else "B", role=x6.ROLES[role], M=d["M"],
                             isolated=d["isolated"], suspects=d["suspects"], n_pos=int(d["pos"][kp].sum()),
                             n_neg=int((~d["pos"])[kp].sum())))
            arrs["y"].append(d["pos"][kp])
            arrs["sup"].append(ps[kp])
            arrs["lf"].append(d["pi"][kp])
            arrs["flag"].append(d["flag"][kp])
            arrs["sid"].append(np.full(int(kp.sum()), sid))
        if i % 25 == 0:
            log(f"  fold {k}: test record {i + 1}/{len(test)} ({time.time() - t0:.0f} s)")
    res = dict(fold=k, c=c, coef=clf.coef_[0].tolist(), mu=mu.tolist(), sd=sd.tolist(), n_train=int(len(ytr)),
               n_train_pos=int(ytr.sum()), streams=rows)
    npz = {m: np.concatenate(v) for m, v in arrs.items()}
    npz["y"] = npz["y"].astype(bool)
    npz["sid"] = npz["sid"].astype(np.int32)
    for m in ("sup", "lf", "flag"):
        npz[m] = npz[m].astype(np.float32)
    log(f"  fold {k} done ({time.time() - t0:.0f} s)")
    return res, npz


# ------------------------------------------------------------------------------------------------ summary
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def load_all(out=OUT, scores=SCORES):
    """Concatenate folds: per-stream table and per-window arrays with a global stream id."""
    rows, arr, off = [], {m: [] for m in ("y", "sup", "lf", "flag", "sid")}, 0
    res = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("fold*.json"))]
    for r in res:
        z = np.load(scores / f"fold{r['fold']}.npz")
        for m in arr:
            arr[m].append(z[m] + (off if m == "sid" else 0))
        rows += [dict(s, fold=r["fold"]) for s in r["streams"]]
        off += len(r["streams"])
    return res, rows, {m: np.concatenate(v) for m, v in arr.items()}


def summarize(res, rows, A, B=1000):
    fam = np.array([s["family"] for s in rows])[A["sid"]]
    rec = np.array([s["record"] for s in rows])[A["sid"]]
    key = {"supervised (trained on A)": "sup", "ERASE v3.1 (PTT), label-free": "lf", "flags only": "flag"}
    L = [f"X4 CinC half: {len({s['record'] for s in rows})} test records over {len(res)} folds; one stream per family per record "
         f"(fault at 70-90 s of the 30-90 s segment). c* per fold {[r['c'] for r in res]}. Supervised trained on set A "
         f"in the validation records ({sum(r['n_train'] for r in res)} window-roles, {sum(r['n_train_pos'] for r in res)} faulty).",
         "Attribution AUROC at the window-role level, pooled over records; CI = record bootstrap (1000).", ""]
    out = {}
    urec = np.unique(rec)
    idx = {u: np.flatnonzero(rec == u) for u in urec}
    for st, fams in (("A", SET_A), ("B", SET_B)):
        m = np.isin(fam, fams)
        vals = {k: auroc(A["y"][m], A[v][m]) for k, v in key.items()}
        out[st] = vals
        L.append(f"Set {st}: " + "  ".join(f"{k} {v:.3f}" for k, v in vals.items()))
        brng = np.random.default_rng(0)
        recs_in = np.unique(rec[m])
        diffs = []
        for _ in range(B):
            pick = np.concatenate([idx[u] for u in brng.choice(recs_in, len(recs_in))])
            pick = pick[np.isin(fam[pick], fams)]
            diffs.append(auroc(A["y"][pick], A["lf"][pick]) - auroc(A["y"][pick], A["sup"][pick]))
        lo, hi = np.nanquantile(diffs, [0.025, 0.975])
        d = vals["ERASE v3.1 (PTT), label-free"] - vals["supervised (trained on A)"]
        out[st + "_diff"] = (d, float(lo), float(hi))
        L.append(f"Set {st}: label-free - supervised {100 * d:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    L.append("")
    L.append("Per family (AUROC: supervised / label-free / flags; label-free isolation at the last step, n streams, M=3 / M=2):")
    for st, fams in (("A", SET_A), ("B", SET_B)):
        for f in fams:
            m = fam == f
            a = [auroc(A["y"][m], A[key[k]][m]) for k in METHODS]
            g = [s for s in rows if s["family"] == f]
            iso = lambda M: np.mean([s["isolated"] for s in g if s["M"] == M]) if any(s["M"] == M for s in g) else float("nan")  # noqa: E731
            L.append(f"    {st} {f:<11} {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f}   isolation {np.mean([s['isolated'] for s in g]):.2f} "
                     f"(n={len(g)}; M=3 {iso(3):.2f}, M=2 {iso(2):.2f})")
    dA, dB = out["A_diff"], out["B_diff"]
    L.append("")
    L.append(f"X4C-1 supervised >= label-free on A by 0-5 points: {-100 * dA[0]:+.1f} -> {'met' if 0 <= -100 * dA[0] <= 5 else 'not met'}")
    L.append(f"X4C-2 label-free - supervised on B >= +5 points: {100 * dB[0]:+.1f} [{100 * dB[1]:+.1f}, {100 * dB[2]:+.1f}] -> "
             f"{'met' if 100 * dB[0] >= 5 else 'not met'}")
    lf = {f: auroc(A["y"][fam == f], A["lf"][fam == f]) for f in SET_A + SET_B}
    L.append(f"X4C-3 ordering: label-free mimic {lf['mimic']:.3f}, spikes {lf['spikes']:.3f}; best set-B family "
             f"{max(SET_B, key=lambda f: lf[f])} {max(lf[f] for f in SET_B):.3f} -> "
             f"{'holds' if min(lf['mimic'], lf['spikes']) > max(lf[f] for f in SET_B) else 'does not hold'}")
    coef = np.array([r["coef"] for r in res]).mean(0)
    L.append(f"supervised coefficients (standardised; {', '.join(FEATS)}): {np.round(coef, 2).tolist()}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scratch", default="")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(args.scratch) if args.scratch else OUT
    scores = Path(args.scratch) if args.scratch else SCORES
    out.mkdir(parents=True, exist_ok=True)
    scores.mkdir(parents=True, exist_ok=True)
    logf = open(out / "x04_cinc_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    if not args.summary:
        index = json.loads((x6.PROC / "index.json").read_text())
        meta = {r["record"]: (x6.TYPES.index(r["alarm"]), int(r["true_alarm"])) for r in index}
        splits = json.loads((x6.PROC / "splits.json").read_text())
        W = x6.extract_all(index, log)
        BEATS = x6.extract_beats(index, log)
        bank = nstdb.load_noise(x6.NRAW)
        want = [int(x) for x in args.folds.split(",") if x] or None
        for k, fd in enumerate(splits["folds"]):
            if want is not None and k not in want:
                continue
            path = out / f"fold{k}.json"
            if path.exists():
                log(f"skip {path.name}")
                continue
            log(f"fold {k}: train {len(fd['train'])} val {len(fd['val'])} test {len(fd['test'])}")
            res, npz = run_fold(k, fd, W, meta, BEATS, bank, log, limit=args.limit or None)
            np.savez_compressed(scores / f"fold{k}.npz", **npz)
            path.write_text(json.dumps(res, default=float), encoding="utf-8")
    res, rows, A = load_all(out, scores)
    if res and (not args.folds or args.scratch):
        txt = summarize(res, rows, A)
        (out / "summary.txt").write_text(txt, encoding="utf-8")
        log(txt)


if __name__ == "__main__":
    main()
