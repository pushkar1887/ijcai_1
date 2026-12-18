"""Three cheap checks for direction A, the local-versus-shared change test (plan §U, "Direction A checks").

EXPLORATORY, on development data that earlier stages already used. Definitions were fixed before any output.
  dump-pamap / dump-tep  refit Stage K's models with its own code and keep the per-window scores (Stage K saved
                         only alarm counts), and compare the refit's alarm counts with the saved ones
  check1                 how many sensors does a real change move? (PAMAP2, TEP, CinC)
  score / summary        checks 2 and 3: peer-relative scores, and dependence + marginal combination
Run from D:\\ijcai: .venv\\Scripts\\python -I caf\\exp\\local_shared.py <command> [--part i/n]
Per-window scores: data/proc/local_shared/ (gitignored). Results: caf/results/local_shared/.
"""
import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "caf" / "exp"), str(ROOT)]
import numpy as np  # noqa: E402

import kill_test as kt  # noqa: E402
import runner  # noqa: E402
import x08_tep as x8  # noqa: E402
from caf import pipe  # noqa: E402
from caf.data.splits import load_json  # noqa: E402

CACHE = ROOT / "data" / "proc" / "local_shared"
OUT = ROOT / "caf" / "results" / "local_shared"
RAW = ("critic", "reg_hetero", "marg")                 # scores kept besides the critic's pair matrix
LOG2 = math.log(2.0)


# ------------------------------------------------------------------------------------- marginal (per-sensor) score
def marg_features(W):
    """Per signal: mean absolute standardised value (level), log mean absolute first difference (motion)."""
    return np.abs(W).mean(-1), np.log(1e-3 + np.abs(np.diff(W, axis=-1)).mean(-1))


def marg_fit(W):
    out = []
    for f in marg_features(W):
        q1, med, q3 = np.percentile(f, [25, 50, 75], axis=0)
        out.append((med, np.maximum(q3 - q1, 0.01)))
    return out


def marg_score(W, norm, chmask=None):
    """Largest standardised departure over a sensor's signals: high level, or motion too high or too low."""
    (lm, ls), (mm, ms) = norm
    lev, mot = marg_features(W)
    s = np.maximum((lev - lm) / ls, np.abs(mot - mm) / ms)                 # (n, M, C)
    if chmask is not None:
        s = np.where(chmask[None], s, -np.inf)
    return s.max(-1)


def peer(score, cal):
    """Score minus the median of the OTHER available sensors' scores at the same time, after scaling each
    sensor by its calibration median and IQR. Returns (score, calibration) contrasts."""
    med = np.nanmedian(cal, 0)
    iqr = np.maximum(np.nanpercentile(cal, 75, 0) - np.nanpercentile(cal, 25, 0), 1e-6)

    def contrast(a):
        z = (a - med) / iqr
        out = np.full(z.shape, np.nan)
        for m in range(z.shape[-1]):
            o = np.delete(z, m, -1)
            ok = np.isfinite(o).any(-1)
            out[ok, m] = z[ok, m] - np.nanmedian(o[ok], -1)
        return out
    return contrast(score), contrast(cal)


# ------------------------------------------------------------------------------------------------- dumps
class Tap:
    """Records what Stage K's own functions compute, without changing them."""

    def __init__(self):
        self.calls, self.eps = [], []
        self.fit, self.stats, self.net = kt.fit_models, kt.episode_stats, kt.net_scores

        def fit(Wc, *a, **k):
            mod = self.fit(Wc, *a, **k)
            mod["marg"] = marg_fit(Wc)
            return mod

        def net(mod, W, erased):
            raw, pair = self.net(mod, W, erased)
            mg = marg_score(W, mod["marg"], mod["chmask"])
            mg[erased] = np.nan
            self.calls.append((np.stack([raw["critic"], raw["reg_hetero"], mg], 1).astype(np.float32),
                               pair.astype(np.float32)))
            return raw, pair

        def stats(ev, a, b, m):
            self.eps.append((a, b, m))
            return self.stats(ev, a, b, m)
        kt.fit_models, kt.net_scores, kt.episode_stats = fit, net, stats

    def restore(self):
        kt.fit_models, kt.net_scores, kt.episode_stats = self.fit, self.net, self.stats


def agree(new, old):
    """Share of per-episode isolation entries identical to the saved Stage K run, and the largest relative
    difference in its unseen-regime alarm counts at h = log 1000."""
    h = int(np.argmin(np.abs(kt.HGRID - kt.H_NOMINAL)))
    a, b = new["fb_unseen"][:, h].astype(float), old["fb_unseen"][:, h].astype(float)
    return float((new["iso"] == old["iso"]).mean()), float(np.max(np.abs(a - b) / np.maximum(b, 1)))


def dump_pamap(part, log):
    i0, n = part
    splits = load_json(kt.PROC_P / "splits.json")
    raw = {}
    for i in splits["all_ids"]:
        d = np.load(kt.PROC_P / f"subject{i}.npz")
        raw[i] = {"X": d["X"].astype(np.float32), "y": d["y"].astype(np.int16)}
    jobs = [(fd, f) for fd in splits["folds"] for f in kt.ACT_FOLDS][i0::n]
    for fd, fold in jobs:
        s = fd["test"][0]
        path = CACHE / "pamap2" / f"s{s}_{fold}.npz"
        if path.exists():
            continue
        tap = Tap()
        try:
            res, meta = kt.pamap_run(raw, fd, fold, 0, kt.EPOCHS, kt.N_SCHED_P, log)
        finally:
            tap.restore()
        assert len(tap.calls) == 2 + kt.N_SCHED_P and len(tap.eps) == len(res["fam"])
        with np.load(kt.OUT / "pamap2" / f"s{s}_{fold}_seed0.npz") as old:
            ag = agree(res, old)
        # schedule index of each episode: rebuild the schedules (identical generator)
        sched = []
        ch = pipe.sample_changes(raw[s]["y"])
        for k in range(kt.N_SCHED_P):
            fl = pipe.schedule_faults(len(raw[s]["X"]), 3, kt.FS, kt.FAMILIES_P, np.random.default_rng([77, s, k]), ch, 6)
            sched += [(k, f.family, f.sensor) for f in fl]
        assert [x[1] for x in sched] == res["fam"].tolist() and [x[2] for x in sched] == [e[2] for e in tap.eps]
        lab = pipe.window_labels(raw[s]["y"], np.arange(0, len(raw[s]["y"]) - kt.WIN + 1, kt.HOP), kt.WIN)
        unseen = np.isin(lab, meta["held"])
        np.savez_compressed(path, cal=tap.calls[0][0], calpair=tap.calls[0][1],
                            raw=np.stack([c[0] for c in tap.calls[1:]]), pair=np.stack([c[1] for c in tap.calls[1:]]),
                            eps=np.array(tap.eps), sched=np.array([x[0] for x in sched]), fam=res["fam"],
                            unseen=unseen, seen=(lab >= 0) & ~unseen, agree=np.array(ag))
        log(f"pamap2 s{s} {fold}: identical isolation entries {ag[0]:.4f}, max rel FB diff {ag[1]:.3f}")


def dump_tep(log):
    out = CACHE / "tep_rerun"
    for seed in range(3):
        path = CACHE / "tep" / f"seed{seed}.npz"
        if path.exists():
            continue
        (out / "tep" / f"seed{seed}.npz").unlink(missing_ok=True)
        tap = Tap()
        try:
            kt.tep_main(argparse.Namespace(seeds=str(seed), smoke=False), out, log)
        finally:
            tap.restore()
        N, n = 250, 236
        new, old = (np.load(p / "tep" / f"seed{seed}.npz") for p in (out, kt.OUT))
        ag = agree(new, old)
        K = len(kt.METHODS_T)
        eps = [tap.eps[s * K * N + i] for s in range(2) for i in range(N)]      # first method of each schedule
        assert len(tap.eps) == 2 * K * N and len(tap.calls) == 4
        unit = new["unit"][:N]
        np.savez_compressed(path, cal=tap.calls[0][0], calpair=tap.calls[0][1],
                            raw=np.stack([c[0].reshape(N, n, 3, 6) for c in tap.calls[1:]]),
                            pair=np.stack([c[1].reshape(N, n, 6, 6) for c in tap.calls[1:]]),
                            eps=np.array(eps), fam=new["fam"], unit=unit, agree=np.array(ag))
        log(f"tep seed {seed}: identical isolation entries {ag[0]:.4f}, max rel FB diff {ag[1]:.3f}")


# ------------------------------------------------------------------------------------------------- check 1
def count_table(moved, avail=None):
    k = moved.sum(-1)
    M = moved.shape[-1]
    return dict(n=int(len(k)), by_count=[float((k == j).mean()) for j in range(M + 1)],
                shared_given_any=float((k >= 2).sum() / max((k >= 1).sum(), 1)), n_any=int((k >= 1).sum()),
                per_sensor=moved.mean(0).tolist())


def check1_pamap():
    """Pre: last 16 windows of the old activity. Post: windows 9-24 of the new one (the first 8 are skipped:
    annotation lag). Null: same layout inside one activity bout. A sensor moved if its distance is above the
    95% quantile of its null."""
    from caf.data.pamap2 import ACT_IDS, ACTIVITIES
    names = [ACTIVITIES[a] for a in ACT_IDS]
    real, null, info = [], [], []
    for s in range(101, 109):
        d = np.load(kt.PROC_P / f"subject{s}.npz")
        W, nf, st, lab = runner.stream_windows(d["X"].astype(np.float32), d["y"].astype(np.int16), kt.WIN, kt.HOP)
        F = np.concatenate([W.mean(-1), np.log(1e-3 + np.abs(np.diff(W, axis=-1)).mean(-1))], -1)   # (n, 3, 12)
        F[nf > 0.2] = np.nan
        ok = lab >= 0
        F = F / np.nanstd(F[ok], 0)
        idx = np.flatnonzero(ok)
        cut = np.flatnonzero((np.diff(lab[idx]) != 0) | (np.diff(idx) > 1)) + 1
        bouts = [b for b in np.split(idx, cut)]

        def dist(p, q):
            return np.nanmax(np.abs(np.nanmedian(F[q], 0) - np.nanmedian(F[p], 0)), -1)
        for b in bouts:
            for a in range(0, len(b) - 39, 20):
                null.append(dist(b[a:a + 16], b[a + 24:a + 40]))
        for b0, b1 in zip(bouts[:-1], bouts[1:]):
            if lab[b0[0]] != lab[b1[0]] and len(b0) >= 16 and len(b1) >= 24:
                real.append(dist(b0[-16:], b1[8:24]))
                info.append((s, names[lab[b0[0]]], names[lab[b1[0]]]))
    real, null = np.array(real), np.array(null)
    thr = np.nanquantile(null, 0.95, 0)
    out = count_table(real > thr)
    out.update(null=count_table(null > thr), thr=thr.tolist(), sensors=["hand", "chest", "ankle"],
               single=[dict(subject=i[0], change=f"{i[1]} -> {i[2]}", sensor=["hand", "chest", "ankle"][int(m.argmax())])
                       for i, m in zip(info, real > thr) if m.sum() == 1])
    return out


def check1_tep():
    """Group statistic = mean over the horizon after onset of the marginal score; moved = above the 95% quantile
    of the same statistic on the 50 fault-free test runs. Process-fault test runs 1-10 only."""
    X, f, r, _ = x8.load("train")
    fit = X[(f == 0) & (r <= 40)]
    mu, sd = fit.reshape(-1, 52).mean(0), fit.reshape(-1, 52).std(0) + 1e-6
    W, _ = x8.windows(x8.to_groups((fit - mu) / sd))
    norm = marg_fit(W.reshape(-1, *W.shape[2:]))
    mask = np.zeros((x8.M, x8.CMAX), bool)
    for m, g in enumerate(x8.GI):
        mask[m, :len(g)] = True
    X, f, r, onset = x8.load("test")
    sel = ((f == 0) & (r <= 50)) | ((f > 0) & (r <= 10))
    W, st = x8.windows(x8.to_groups((X[sel] - mu) / sd))
    f = f[sel]
    S = marg_score(W.reshape(-1, *W.shape[2:]), norm, mask).reshape(len(f), len(st), x8.M)
    post = np.flatnonzero(st >= onset)
    out = {}
    for name, L in (("2 h", 10), ("8 h", 40), ("to the end", len(post))):
        stat = S[:, post[:L]].mean(1)
        mv = stat > np.quantile(stat[f == 0], 0.95, 0)
        out[name] = dict(count_table(mv[f > 0]), null=count_table(mv[f == 0]),
                         mean_groups_by_fault={int(c): float(mv[f == c].sum(-1).mean()) for c in range(1, 21)})
    out["groups"] = x8.GROUPS
    return out


def check1_cinc():
    """Pre: windows ending 244-284 s; post: windows ending 288-300 s (the alarm is at 300 s). Null: 34-74 s vs
    78-90 s of the same record. Features per role: beats per window, heart rate, amplitude. Own derived cache."""
    import x06_cinc as x6
    index = json.loads((x6.PROC / "index.json").read_text())
    Wd = pickle.loads((x6.PROC / "x06_windows.pkl").read_bytes())

    def feats(w):
        out = np.full((len(w["ends"]), 3, 3), np.nan)
        fe = w["fe"].reshape(len(w["ends"]), 2, 5)
        with np.errstate(all="ignore"):
            out[:, 0] = np.nanmean(fe[:, :, [0, 1, 4]], 1)
        for j, role in ((1, "ABP"), (2, "PLETH")):
            out[:, j] = w["fp"][role][:, [0, 1, 4]]
        out[w["erased"]] = np.nan
        return out

    def diff(w, a, b):
        F, e = feats(w), w["ends"]
        p, q = F[(e >= a[0]) & (e <= a[1])], F[(e >= b[0]) & (e <= b[1])]
        with np.errstate(all="ignore"):
            return np.nanmedian(q, 0) - np.nanmedian(p, 0)
    nul = np.array([diff(Wd[r["record"]]["cal"], (34, 74), (78, 90)) for r in index])
    rea = np.array([diff(Wd[r["record"]]["dec"], (244, 284), (288, 300)) for r in index])
    iqr = np.nanpercentile(nul, 75, 0) - np.nanpercentile(nul, 25, 0)
    iqr = np.maximum(iqr, np.nanstd(nul, 0) * 0.1)
    dn, dr = (np.nanmax(np.abs(d) / iqr, -1) for d in (nul, rea))
    thr = np.nanquantile(dn, 0.95, 0)
    av = np.isfinite(dr)
    use = (av.sum(1) >= 2) & av[:, 0]                                       # ECG plus at least one pulse signal
    truth = np.array([r["true_alarm"] for r in index]).astype(bool)
    mv = np.where(av, dr, -1) > thr
    nu = (np.isfinite(dn).sum(1) >= 2) & np.isfinite(dn[:, 0])
    return dict(roles=list(x6.ROLES), usable=int(use.sum()), true_alarms=count_table(mv[use & truth]),
                false_alarms=count_table(mv[use & ~truth]), null=count_table((np.where(np.isfinite(dn), dn, -1) > thr)[nu]),
                by_type={t: dict(count_table(mv[use & truth & np.array([r["alarm"] == t for r in index])]))
                         for t in x6.TYPES})


def check1(log):
    res = dict(pamap2=check1_pamap(), tep=check1_tep(), cinc=check1_cinc())
    (OUT / "check1.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(json.dumps({k: v for k, v in res.items()}, indent=1)[:200])


# --------------------------------------------------------------------------------------------- checks 2 and 3
METHODS = ("critic", "critic_peer", "pairmin", "reg_hetero", "reg_hetero_peer", "marg", "marg_peer",
           "pairmin+marg", "pairmin+marg_peer",
           "critic_peer+marg_peer")                    # last one post hoc, added after the first summary


def method_le(raw, pair, cal, calpair):
    """raw (n, 3, M), pair (n, M, M) -> {method: log e-values (n, M)}. Combination = mean of the two e-values."""
    le = {"pairmin": kt.cle_pairmin(pair.astype(float), calpair.astype(float), seed=100)}
    for k, name in enumerate(RAW):
        s, c = raw[:, k].astype(float), cal[:, k].astype(float)
        le[name] = kt.cle(s, c, seed=10 * (k + 1))
        le[name + "_peer"] = kt.cle(*peer(s, c), seed=10 * (k + 1))
    for m in ("marg", "marg_peer"):
        le["pairmin+" + m] = np.logaddexp(le["pairmin"], le[m]) - LOG2
    le["critic_peer+marg_peer"] = np.logaddexp(le["critic_peer"], le["marg_peer"]) - LOG2
    return np.stack([le[m] for m in METHODS])


def score_pamap(path):
    z = dict(np.load(path))
    S, n = z["raw"].shape[:2]
    ev0, iso, null, det = None, [], [], []
    for s in range(S):
        ev = kt.cusum_events(method_le(z["raw"][s], z["pair"][s], z["cal"], z["calpair"]))          # (K, n, H, M)
        if s == 0:
            ev0 = ev
            fbu, fbs = ev[:, z["unseen"]].sum((1, 3)), ev[:, z["seen"]].sum((1, 3))
            continue
        for a, b, m in z["eps"][z["sched"] == s - 1]:
            d, i = kt.episode_stats(ev, a, b, m)
            det.append(d)
            iso.append(i)
            null.append(kt.episode_stats(ev0, a, b, m)[1])
    return dict(fbu=fbu, fbs=fbs, nu=z["unseen"].sum(), ns=z["seen"].sum(), det=np.array(det), iso=np.array(iso),
                null=np.array(null), fam=z["fam"])


def score_tep(path):
    z = dict(np.load(path))
    _, N, n = z["raw"].shape[:3]
    proc = np.array([not u.startswith("0_") for u in z["unit"]])
    post = np.arange(n) * x8.HOP >= 160
    iso, null, det = [np.zeros((2 * N, len(METHODS), len(kt.HGRID)), bool) for _ in range(3)]
    fbu, fbs = np.zeros((len(METHODS), len(kt.HGRID))), np.zeros((len(METHODS), len(kt.HGRID)))
    les = [method_le(z["raw"][s].reshape(N * n, 3, 6), z["pair"][s].reshape(N * n, 6, 6), z["cal"], z["calpair"])
           .reshape(len(METHODS), N, n, 6) for s in range(3)]
    for k in range(len(METHODS)):
        ev0 = kt.cusum_events(les[0][k])
        fbu[k], fbs[k] = ev0[proc][:, post].sum((0, 1, 3)), ev0[~proc].sum((0, 1, 3))
        for s in (0, 1):
            ev = kt.cusum_events(les[s + 1][k])
            for i in range(N):
                a, b, m = z["eps"][s * N + i]
                det[s * N + i, k], iso[s * N + i, k] = kt.episode_stats(ev[i], a, b, m)
                null[s * N + i, k] = kt.episode_stats(ev0[i], a, b, m)[1]
    return dict(fbu=fbu, fbs=fbs, nu=proc.sum() * post.sum(), ns=(~proc).sum() * n, det=det, iso=iso, null=null,
                fam=z["fam"])


def score_cmd(part, log):
    i0, n = part
    files = sorted((CACHE / "tep").glob("*.npz")) + sorted((CACHE / "pamap2").glob("*.npz"))
    for p in files[i0::n]:
        ds = p.parent.name
        dest = OUT / ds / p.name
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        np.savez_compressed(dest, methods=np.array(METHODS), **(score_pamap if ds == "pamap2" else score_tep)(p))
        log(f"scored {ds} {p.stem} ({time.time() - t:.0f} s)")


CONTRASTS = (("critic_peer", "critic"), ("reg_hetero_peer", "reg_hetero"), ("marg_peer", "marg"),            # check 2
             ("pairmin+marg_peer", "pairmin"), ("pairmin+marg_peer", "marg_peer"),                           # check 3
             ("pairmin+marg_peer", "pairmin+marg"), ("pairmin+marg_peer", "reg_hetero"),
             ("critic_peer+marg_peer", "critic_peer"), ("critic_peer+marg_peer", "marg_peer"),               # post hoc
             ("critic_peer+marg_peer", "reg_hetero"))


def summary(log):
    L, js = [], {}
    h = int(np.argmin(np.abs(kt.HGRID - kt.H_NOMINAL)))
    for ds, b, hrs in (("pamap2", kt.B_PAMAP2, kt.STEP_H_P * 3), ("tep", kt.B_TEP, kt.STEP_H_T * 6)):
        files = sorted((OUT / ds).glob("*.npz"))
        rs = [dict(np.load(p)) for p in files]
        FB = sum(r["fbu"] for r in rs) / (sum(int(r["nu"]) for r in rs) * hrs)
        FS = sum(r["fbs"] for r in rs) / (sum(int(r["ns"]) for r in rs) * hrs)
        iso, null, fam = (np.concatenate([r[k] for r in rs]) for k in ("iso", "null", "fam"))
        if ds == "pamap2":
            unit = np.concatenate([np.full(len(r["fam"]), int(p.stem[1:4])) for p, r in zip(files, rs)])
        else:                                                       # simulation index shared across conditions
            u = np.load(CACHE / "tep" / "seed0.npz")["unit"]
            unit = np.tile([int(x.split("_")[1]) for x in u], 2 * len(rs))
        U = np.unique(unit)
        levels = b * kt.FB_MULT
        L.append(f"== {ds}: {len(files)} fits, {len(iso)} episodes, {len(U)} clusters; bound {b:.4f} false blames per sensor-hour")
        L.append(f"{'method':<20}{'ID':>7}{'null':>7}{'net':>7}{'ID@1x':>7}{'ID@10x':>8}{'FBunseen/b':>12}{'FBseen/b':>10}   net ID by family")
        per, js[ds] = {}, {"methods": {}, "contrasts": {}}
        for k, m in enumerate(METHODS):
            idx = [kt.matched_h(FB[k], f) for f in levels]
            assert all(ok for _, ok in idx), (ds, m)
            idx = [i for i, _ in idx]
            e, e0 = iso[:, k][:, idx].mean(1), null[:, k][:, idx].mean(1)
            per[m] = np.array([(e[unit == u].mean(), e0[unit == u].mean()) for u in U])
            fm = {f: float((e - e0)[fam == f].mean()) for f in np.unique(fam)}
            r = dict(ID=float(e.mean()), null=float(e0.mean()), net=float((e - e0).mean()), ID_1x=float(iso[:, k, idx[0]].mean()),
                     ID_10x=float(iso[:, k, idx[4]].mean()), fb_unseen_x=float(FB[k, h] / b), fb_seen_x=float(FS[k, h] / b), fam=fm)
            js[ds]["methods"][m] = r
            L.append(f"{m:<20}{r['ID']:>7.3f}{r['null']:>7.3f}{r['net']:>7.3f}{r['ID_1x']:>7.3f}{r['ID_10x']:>8.3f}"
                     f"{r['fb_unseen_x']:>12.1f}{r['fb_seen_x']:>10.1f}   " + " ".join(f"{f} {v:.2f}" for f, v in fm.items()))
        rng = np.random.default_rng(731)
        boot = rng.integers(0, len(U), (20000, len(U)))
        w = np.array([(unit == u).sum() for u in U], float)              # clusters weighted by their episodes: on TEP
        wb = w[boot] / w[boot].sum(1, keepdims=True)                    # indices 11-50 hold fault-free runs only
        L.append("Paired differences in ID [95% cluster bootstrap, episode-weighted]; then the same for net ID; clusters above zero:")
        for a, c in CONTRASTS:
            d, dn = per[a][:, 0] - per[c][:, 0], (per[a][:, 0] - per[a][:, 1]) - (per[c][:, 0] - per[c][:, 1])
            q, qn = (np.quantile((x[boot] * wb).sum(1), (0.025, 0.975)) for x in (d, dn))
            m, mn = float((d * w).sum() / w.sum()), float((dn * w).sum() / w.sum())
            js[ds]["contrasts"][f"{a} - {c}"] = dict(ID=m, ci=q.tolist(), pos=int((d > 0).sum()), n=len(U),
                                                    net=mn, net_ci=qn.tolist(), net_pos=int((dn > 0).sum()))
            L.append(f"  {a + ' - ' + c:<38} {m:+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]   "
                     f"net {mn:+.3f} [{qn[0]:+.3f}, {qn[1]:+.3f}] {(dn > 0).sum()}/{len(U)}")
        L.append("")
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    log("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("dump-pamap", "dump-tep", "check1", "score", "summary"))
    ap.add_argument("--part", default="0/1")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for d in (CACHE / "pamap2", CACHE / "tep", OUT):
        d.mkdir(parents=True, exist_ok=True)
    part = tuple(int(x) for x in args.part.split("/"))

    def log(msg):
        print(msg, flush=True)
    {"dump-pamap": lambda: dump_pamap(part, log), "dump-tep": lambda: dump_tep(log), "check1": lambda: check1(log),
     "score": lambda: score_cmd(part, log), "summary": lambda: summary(log)}[args.what]()


if __name__ == "__main__":
    main()
