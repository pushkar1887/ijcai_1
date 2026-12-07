"""Stage K (plan §U): the kill test. Does the learned density-ratio critic beat a regression consistency test
built on the same encoder (homoscedastic = Kullaa-style; heteroscedastic) at blaming the right sensor while
staying silent through real changes never seen in training?

Every score goes through the same downstream: a plain conformal log e-value against clean calibration windows
from seen regimes, a per-sensor CUSUM with reset, and the threshold h swept over HGRID (no tempering, no flags,
no heads, no HMM). Metrics: FB = alarm events per sensor-hour on clean streams in unseen-regime windows; ID =
share of injected episodes whose first alarm inside the episode is on the faulty sensor alone. Methods are
compared at matched FB: for each budget f in FB_MULT x the nominal bound, each method's h*(f) = smallest grid h
with pooled FB <= f there and at every larger h; the primary statistic is the mean ID over the nine budgets.

Run from D:\\ijcai (results in caf/results/kill/; resumable per fit):
  .venv\\Scripts\\python -I caf\\exp\\kill_test.py pamap2 [--seeds 0,1,2] [--subjects 101,102] [--folds A,B,C]
  .venv\\Scripts\\python -I caf\\exp\\kill_test.py tep [--seeds 0,1,2]
  .venv\\Scripts\\python -I caf\\exp\\kill_test.py summary
  add --smoke for a 2-epoch end-to-end check written to caf/results/kill/smoke/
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

import runner  # noqa: E402
import x08_tep as x8  # noqa: E402
from caf import pipe  # noqa: E402
from caf.data.pamap2 import ACT_INDEX, ACTIVITIES  # noqa: E402
from caf.data.splits import Normalizer, load_json  # noqa: E402
from caf.models import train as tr  # noqa: E402

OUT = ROOT / "caf" / "results" / "kill"
HGRID = np.exp(np.linspace(np.log(0.5), np.log(2000.0), 120))
FB_MULT = 10.0 ** (np.arange(9) / 4.0)                    # matched budgets: 1x to 100x the nominal bound
H_NOMINAL = math.log(1000)
METHODS_P = ("critic", "critic_pairmin", "reg_homo", "reg_hetero", "recon_fd", "pca_rbc")
METHODS_T = METHODS_P + ("gos_arx",)
EPOCHS = 20

# PAMAP2
PROC_P = ROOT / "data" / "proc" / "pamap2"
FS, WIN, HOP, M_P, C_P = 100, 256, 128, 3, 6
FAMILIES_P = ("mimic", "stuck", "drift", "gain", "rotation", "saturation", "spikes")
ACT_FOLDS = {"A": ("lying", "walking", "cycling", "vacuum_cleaning"),
             "B": ("sitting", "running", "ascending_stairs", "ironing"),
             "C": ("standing", "nordic_walking", "descending_stairs", "rope_jumping")}
N_SCHED_P = 10
STEP_H_P = HOP / FS / 3600.0
B_PAMAP2 = math.exp(-H_NOMINAL) / STEP_H_P                 # 2.8125 alarm events per IMU-hour
MIN_GAP_P = int(math.ceil(30.0 / (HOP / FS)))              # critic negatives >= 30 s away

# TEP
N_SCHED_T = 2
STEP_H_T = 1.0 / x8.PER_H
B_TEP = math.exp(-H_NOMINAL) / STEP_H_T                    # 0.005 alarm events per group-hour


# ----------------------------------------------------------------------------------------- shared pieces
def cle(score, cal, seed=0):
    """Plain conformal log e-values of finite scores (..., M) against finite calibration scores (n, M);
    0 (no evidence) where the score is NaN."""
    score = np.asarray(score, float)
    out = np.zeros(score.shape)
    for m in range(score.shape[-1]):
        c = cal[:, m][np.isfinite(cal[:, m])]
        s = score[..., m]
        ok = np.isfinite(s)
        if ok.any() and len(c):
            view = out[..., m]
            view[ok] = pipe.conformal_loge(s[ok][:, None], c[:, None], seed=seed + m)[:, 0]
    return out


def cle_pairmin(pair, calpair, seed=0):
    """pair (n, M, M) raw scores, NaN for missing pairs and the diagonal. Minimum over partners of the
    conformal log e-value; 0 where a sensor has no partner."""
    n, M = pair.shape[:2]
    le = np.full((n, M, M), np.nan)
    for m in range(M):
        for j in range(M):
            if m == j:
                continue
            c = calpair[:, m, j][np.isfinite(calpair[:, m, j])]
            s = pair[:, m, j]
            ok = np.isfinite(s)
            if ok.any() and len(c):
                le[ok, m, j] = pipe.conformal_loge(s[ok][:, None], c[:, None], seed=seed + m * M + j)[:, 0]
    allnan = np.isnan(le).all(-1)
    return np.where(allnan, 0.0, np.nanmin(np.where(allnan[..., None], 0.0, le), -1))


def cusum_events(le, hgrid=HGRID):
    """le (..., T, M) per-step log e-values -> alarm events (..., T, H, M): per-sensor CUSUM
    G = max(0, G + le), an event when G >= h, then G is reset to 0."""
    le = np.nan_to_num(np.asarray(le, float))
    T, M = le.shape[-2:]
    G = np.zeros(le.shape[:-2] + (len(hgrid), M))
    h = np.asarray(hgrid)[:, None]
    ev = np.zeros(le.shape[:-2] + (T, len(hgrid), M), bool)
    for t in range(T):
        G = np.maximum(0.0, G + le[..., t, None, :])
        e = G >= h
        G[e] = 0.0
        ev[..., t, :, :] = e
    return ev


def episode_stats(ev, a, b, m):
    """ev (..., T, H, M); an episode = windows [a, b) on sensor m. Returns (detected, isolated), each (..., H):
    detected = some event on m inside the episode; isolated = the first event inside the episode (any sensor)
    is on m alone."""
    seg = ev[..., a:b, :, :]
    det = seg[..., m].any(-2)
    anyal = seg.any(-1)
    has = anyal.any(-2)
    t1 = anyal.argmax(-2)
    first = np.take_along_axis(seg, t1[..., None, :, None], axis=-3)[..., 0, :, :]
    iso = has & first[..., m] & (first.sum(-1) == 1)
    return det, iso


def fit_models(Wc, sub, pos, min_gap, seed, epochs, chmask=None, val=None, log=print):
    """Critic, the two regressions and Recon-FD on clean windows Wc (n, M, C, L), all sensors present.
    val = (Wva, subj_va, pos_va) for the critic's validation AUROC (logged only)."""
    t0 = time.time()
    n, M = Wc.shape[:2]
    av = np.ones((n, M), bool)
    kw = {}
    if val is not None:
        Wva, sv, pv = val
        kw = dict(Wva=Wva, ava=np.ones(Wva.shape[:2], bool), subj_va=sv, pos_va=pv)
    critic, cinfo = tr.train_critic(Wc, av, sub, pos, min_gap, seed=seed, epochs=epochs, **kw)
    log(f"    critic {cinfo.get('val_auroc')} ({time.time() - t0:.0f} s)")
    homo = tr.train_regressor(Wc, av, seed=seed, epochs=epochs, hetero=False, chmask=chmask)
    het = tr.train_regressor(Wc, av, seed=seed, epochs=epochs, hetero=True, chmask=chmask)
    s2 = tr.reg_resid_var(homo, Wc, av, chmask)
    recon, rnorm = tr.train_recon(tr.window_features(Wc), seed=seed, epochs=max(2, 2 * epochs))
    log(f"    regressions and Recon-FD ({time.time() - t0:.0f} s)")
    return dict(critic=critic, critic_info=cinfo, homo=homo, het=het, s2=s2, recon=recon, rnorm=rnorm,
                chmask=chmask)


def net_scores(mod, W, erased):
    """Raw scores of the learned methods (larger = more suspicious). W (n, M, C, L). Returns ({name: (n, M)},
    pair (n, M, M)). NaN = no evidence (erased target, no partner; Recon-FD: any sensor erased)."""
    av = ~erased
    nopart = erased | ((av.sum(1, keepdims=True) - av) < 1)
    out = {"critic": -tr.critic_logits(mod["critic"], W, av).astype(float)}
    out["critic"][nopart] = np.nan
    pair = -tr.critic_pair_logits(mod["critic"], W, av).astype(float)
    out["reg_homo"] = tr.reg_scores(mod["homo"], W, av, mod["chmask"], mod["s2"])
    out["reg_hetero"] = tr.reg_scores(mod["het"], W, av, mod["chmask"])
    out["recon_fd"] = tr.recon_residual(mod["recon"], mod["rnorm"], tr.window_features(W)).astype(float)
    out["recon_fd"][erased.any(1)] = np.nan
    return out, pair


def to_le(raw, pair, cal, calpair, methods):
    """Stack every method's log e-values: (K, n, M)."""
    out = []
    for k, name in enumerate(methods):
        if name == "critic_pairmin":
            out.append(cle_pairmin(pair, calpair, seed=100))
        else:
            out.append(cle(raw[name], cal[name], seed=10 * (k + 1)))
    return np.stack(out)


# -------------------------------------------------------------------------------------------------- PAMAP2
def pamap_streams(raw, train_ids, held):
    """Normalise with statistics of the training subjects' samples from SEEN activities only."""
    rows = np.concatenate([raw[i]["X"][(raw[i]["y"] >= 0) & ~np.isin(raw[i]["y"], held)].reshape(-1, M_P * C_P)
                           for i in train_ids])
    norm = Normalizer().fit(rows)
    return {i: {"X": norm.transform(r["X"].reshape(len(r["X"]), -1)).reshape(r["X"].shape).astype(np.float32),
                "y": r["y"]} for i, r in raw.items()}


def seen_windows(X, y, held):
    W, nf, st, lab = runner.stream_windows(X, y, WIN, HOP)
    keep = (nf <= 0.2).all(1) & (lab >= 0) & ~np.isin(lab, held)
    return W, nf, st, lab, keep


PCA_GROUPS_P = [list(range(4 * C_P * m, 4 * C_P * (m + 1))) for m in range(M_P)]


def pamap_scores(mod, W, erased):
    raw, pair = net_scores(mod, W, erased)
    rbc = x8.pca_stats(mod["pca"], tr.window_features(W).reshape(len(W), -1))[2].astype(float)
    rbc[erased.any(1)] = np.nan
    raw["pca_rbc"] = rbc
    return raw, pair


def pamap_run(raw, fd, fold, seed, epochs, n_sched, log):
    test, val, train = fd["test"][0], fd["val"][0], fd["train"]
    held = [ACT_INDEX[a] for a, nm in ACTIVITIES.items() if nm in ACT_FOLDS[fold]]
    t0 = time.time()
    streams = pamap_streams(raw, train, held)
    Wc, sub, pos = [], [], []
    for k, i in enumerate(train):
        W, nf, st, lab, keep = seen_windows(streams[i]["X"], streams[i]["y"], held)
        Wc.append(W[keep])
        sub.append(np.full(keep.sum(), k))
        pos.append(np.flatnonzero(keep))
    Wc, sub, pos = np.concatenate(Wc), np.concatenate(sub), np.concatenate(pos)
    Wv, nfv, _, labv, keepv = seen_windows(streams[val]["X"], streams[val]["y"], held)
    log(f"  subject {test} fold {fold} seed {seed}: {len(Wc)} training windows, {keepv.sum()} calibration")
    mod = fit_models(Wc, sub, pos, MIN_GAP_P, seed, epochs,
                     val=(Wv[keepv], np.zeros(keepv.sum(), int), np.flatnonzero(keepv)), log=log)
    mod["pca"] = x8.fit_pca(tr.window_features(Wc).reshape(len(Wc), -1), var=0.9, groups=PCA_GROUPS_P)
    cal, calpair = pamap_scores(mod, Wv[keepv], np.zeros((keepv.sum(), M_P), bool))
    # clean test stream: false blame
    X, y = streams[test]["X"], streams[test]["y"]
    W, nf, st, lab = runner.stream_windows(X, y, WIN, HOP)
    er = nf > 0.2
    sc, pr = pamap_scores(mod, W, er)
    ev = cusum_events(to_le(sc, pr, cal, calpair, METHODS_P))            # (K, n, H, M)
    unseen = np.isin(lab, held)
    seen = (lab >= 0) & ~unseen
    res = dict(fb_unseen=ev[:, unseen].sum((1, 3)), fb_seen=ev[:, seen].sum((1, 3)), fb_all=ev.sum((1, 3)),
               steps_unseen=int(unseen.sum()), steps_seen=int(seen.sum()), steps_all=len(lab))
    # faulted copies: isolated detection per episode
    ch = pipe.sample_changes(y)
    det, iso, fam, held_ep, sens = [], [], [], [], []
    for k in range(n_sched):
        faults = pipe.schedule_faults(len(X), M_P, FS, FAMILIES_P, np.random.default_rng([77, test, k]), ch, C_P)
        Xf, _ = pipe.inject.inject(X, faults)
        Wf, nff, _, _ = runner.stream_windows(Xf.astype(np.float32), y, WIN, HOP)
        erf = nff > 0.2
        scf, prf = pamap_scores(mod, Wf, erf)
        evf = cusum_events(to_le(scf, prf, cal, calpair, METHODS_P))
        for f in faults:
            mk = np.zeros((len(X), M_P), bool)
            mk[f.start:f.end, f.sensor] = True
            idx = np.flatnonzero(pipe.window_mask(mk, st, WIN)[:, f.sensor])
            if not idx.size:
                continue
            a, b = int(idx[0]), int(idx[-1]) + 1
            d_, i_ = episode_stats(evf, a, b, f.sensor)
            det.append(d_)
            iso.append(i_)
            fam.append(f.family)
            held_ep.append(bool(np.isin(lab[a:b], held).mean() >= 0.5))
            sens.append(f.sensor)
    res.update(det=np.array(det), iso=np.array(iso), fam=np.array(fam), held_ep=np.array(held_ep),
               sensor=np.array(sens))
    meta = dict(subject=test, val=val, fold=fold, seed=seed, held=held, epochs=epochs, n_train=len(Wc),
                n_cal=int(keepv.sum()), critic_val_auroc=mod["critic_info"].get("val_auroc"),
                pca_k=int(mod["pca"]["k"]), seconds=round(time.time() - t0, 1))
    log(f"  done subject {test} fold {fold} seed {seed}: {len(det)} episodes ({meta['seconds']} s)")
    return res, meta


def pamap_main(args, out, log):
    splits = load_json(PROC_P / "splits.json")
    raw = {}
    for i in splits["all_ids"]:
        d = np.load(PROC_P / f"subject{i}.npz")
        raw[i] = {"X": d["X"].astype(np.float32), "y": d["y"].astype(np.int16)}
    subs = [int(s) for s in args.subjects.split(",") if s] or splits["all_ids"]
    folds = [f for f in args.folds.split(",") if f] or list(ACT_FOLDS)
    seeds = [int(s) for s in args.seeds.split(",") if s]
    epochs, n_sched = (2, 2) if args.smoke else (EPOCHS, N_SCHED_P)
    (out / "pamap2").mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for fd in splits["folds"]:
            if fd["test"][0] not in subs:
                continue
            for fold in folds:
                path = out / "pamap2" / f"s{fd['test'][0]}_{fold}_seed{seed}.npz"
                if path.exists():
                    log(f"skip {path.name}")
                    continue
                res, meta = pamap_run(raw, fd, fold, seed, epochs, n_sched, log)
                np.savez_compressed(path, methods=np.array(METHODS_P), hgrid=HGRID, meta=json.dumps(meta), **res)


# ----------------------------------------------------------------------------------------------------- TEP
def tep_scores(mod, W5):
    """W5 (N, n, M, C, L) -> raw scores {name: (N, n, M)} and pair (N, n, M, M)."""
    N, n = W5.shape[:2]
    F = W5.reshape(N * n, x8.M, x8.CMAX, x8.WIN)
    raw, pair = net_scores(mod, F, np.zeros((N * n, x8.M), bool))
    raw = {k: v.reshape(N, n, x8.M) for k, v in raw.items()}
    raw["pca_rbc"] = x8.pca_stats(mod["pca"], x8.feats104(W5))[2].astype(float)
    raw["gos_arx"] = x8.gos_score(mod["gos"], x8.means52(W5)).astype(float)
    return raw, pair.reshape(N, n, x8.M, x8.M)


def tep_le(mod, W5):
    N, n = W5.shape[:2]
    raw, pair = tep_scores(mod, W5)
    flat = {k: v.reshape(N * n, x8.M) for k, v in raw.items()}
    le = to_le(flat, pair.reshape(N * n, x8.M, x8.M), mod["cal"], mod["calpair"], METHODS_T)
    return le.reshape(len(METHODS_T), N, n, x8.M)


def tep_main(args, out, log):
    t0 = time.time()
    X, fault, run, onset = x8.load("train")
    ff = (fault == 0) & (run <= 40)
    mu = X[ff].reshape(-1, X.shape[-1]).mean(0)
    sd = X[ff].reshape(-1, X.shape[-1]).std(0) + 1e-6
    keep = fault == 0                                        # fault-free runs only: every process fault unseen
    G = x8.to_groups((X[keep] - mu) / sd)
    W, st_tr = x8.windows(G)
    del X, G
    r0 = run[keep]
    Wtr5, Wcal5 = W[r0 <= 40], W[r0 >= 41]
    n = Wtr5.shape[1]
    Wtr = Wtr5.reshape(-1, x8.M, x8.CMAX, x8.WIN)
    sub, pos = np.repeat(np.arange(len(Wtr5)), n), np.tile(np.arange(n), len(Wtr5))
    chmask = np.zeros((x8.M, x8.CMAX), bool)
    for m, idx in enumerate(x8.GI):
        chmask[m, :len(idx)] = True
    X, tfault, trun, tonset = x8.load("test")
    per_fault = 2 if args.smoke else 10
    sel = ((tfault == 0) & (trun <= (4 if args.smoke else 50))) | ((tfault > 0) & (trun <= per_fault))
    Gt = x8.to_groups((X[sel] - mu) / sd)
    tfault, trun = tfault[sel], trun[sel]
    del X
    Wt5, st = x8.windows(Gt)
    T = Gt.shape[1]
    log(f"TEP: {len(Wtr)} training windows from {len(Wtr5)} fault-free runs; {Wcal5.shape[0] * n} calibration; "
        f"{len(Gt)} test runs ({time.time() - t0:.0f} s)")
    seeds = [int(s) for s in args.seeds.split(",") if s]
    epochs = 2 if args.smoke else EPOCHS
    (out / "tep").mkdir(parents=True, exist_ok=True)
    proc, post = tfault > 0, st >= tonset
    for seed in seeds:
        path = out / "tep" / f"seed{seed}.npz"
        if path.exists():
            log(f"skip {path.name}")
            continue
        t1 = time.time()
        val = (Wcal5[:5].reshape(-1, x8.M, x8.CMAX, x8.WIN), np.repeat(np.arange(5), n), np.tile(np.arange(n), 5))
        mod = fit_models(Wtr, sub, pos, x8.MIN_GAP, seed, epochs, chmask=chmask, val=val, log=log)
        mod["pca"] = x8.fit_pca(x8.feats104(Wtr5), groups=x8.GI104)
        mod["gos"] = x8.fit_gos(x8.means52(Wtr5))
        craw, cpair = tep_scores(mod, Wcal5)
        nc = Wcal5.shape[0] * n
        mod["cal"] = {k: v.reshape(nc, x8.M) for k, v in craw.items()}
        mod["calpair"] = cpair.reshape(nc, x8.M, x8.M)
        le = tep_le(mod, Wt5)                                    # (K, N, n, M)
        fb_un, fb_seen = [], []
        for k in range(len(METHODS_T)):
            ev = cusum_events(le[k])                             # (N, n, H, M)
            fb_un.append(ev[proc][:, post].sum((0, 1, 3)))
            fb_seen.append(ev[~proc].sum((0, 1, 3)))
        res = dict(fb_unseen=np.array(fb_un), fb_seen=np.array(fb_seen),
                   steps_unseen=int(proc.sum() * post.sum()), steps_seen=int((~proc).sum() * len(st)))
        det, iso, fam, unit, near = [], [], [], [], []
        for s in range(N_SCHED_T):
            Gf, fw_list = np.empty_like(Gt), []
            for i in range(len(Gt)):
                f = x8.draw_fault(np.random.default_rng([8000, int(tfault[i]), int(trun[i]), s]), T, tonset)
                Gf[i], mk = x8.apply_fault(Gt[i], f)
                fw_list.append((f, pipe.window_mask(mk, st, x8.WIN)))
            Wf5, _ = x8.windows(Gf)
            del Gf
            lef = tep_le(mod, Wf5)
            del Wf5
            d_all = np.zeros((len(Gt), len(METHODS_T), len(HGRID)), bool)
            i_all = np.zeros_like(d_all)
            for k in range(len(METHODS_T)):
                ev = cusum_events(lef[k])
                for i, (f, fw) in enumerate(fw_list):
                    idx = np.flatnonzero(fw[:, f["group"]])
                    a, b = int(idx[0]), int(idx[-1]) + 1
                    d_all[i, k], i_all[i, k] = episode_stats(ev[i], a, b, f["group"])
            det.append(d_all)
            iso.append(i_all)
            fam += [f["family"] for f, _ in fw_list]
            near += [f["near_onset"] for f, _ in fw_list]
            unit += [f"{int(a)}_{int(b)}" for a, b in zip(tfault, trun)]
            log(f"  seed {seed} schedule {s} ({time.time() - t1:.0f} s)")
        res.update(det=np.concatenate(det), iso=np.concatenate(iso), fam=np.array(fam), unit=np.array(unit),
                   near=np.array(near))
        meta = dict(seed=seed, epochs=epochs, n_train=len(Wtr), n_cal=int(Wcal5.shape[0] * n),
                    critic_val_auroc=mod["critic_info"].get("val_auroc"), pca_k=int(mod["pca"]["k"]),
                    n_test_runs=int(len(Gt)), seconds=round(time.time() - t1, 1))
        np.savez_compressed(path, methods=np.array(METHODS_T), hgrid=HGRID, meta=json.dumps(meta), **res)
        log(f"  TEP seed {seed} done ({meta['seconds']} s)")


# ------------------------------------------------------------------------------------------------- summary
def signflip(d, n_mc=100000, seed=0):
    """One-sided sign-flip p-value for mean(d) > 0: exact for n <= 16, Monte Carlo otherwise."""
    d = np.asarray(d, float)
    n, obs = len(d), float(np.mean(d))
    if n <= 16:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        return float(((signs * d).mean(1) >= obs - 1e-12).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], (n_mc, n))
    return float((1 + ((signs * d).mean(1) >= obs - 1e-12).sum()) / (n_mc + 1))


def matched_h(fb, budget):
    """Index of the smallest grid h whose FB, and the FB at every larger h, is <= budget (last index if none)."""
    ok = fb <= budget
    tail = np.flip(np.cumprod(np.flip(ok)))           # ok at this index and every larger one
    idx = np.flatnonzero(tail)
    return (int(idx[0]), True) if idx.size else (len(fb) - 1, False)


def load_ds(out, ds):
    files = sorted((out / ds).glob("*.npz"))
    return [dict(np.load(p, allow_pickle=False)) | {"_meta": json.loads(str(np.load(p)["meta"]))} for p in files]


def analyse(rs, ds):
    methods = [str(x) for x in rs[0]["methods"]]
    step_h, M, budget = (STEP_H_P, M_P, B_PAMAP2) if ds == "pamap2" else (STEP_H_T, x8.M, B_TEP)
    hours_un = sum(r["steps_unseen"] for r in rs) * step_h * M
    hours_seen = sum(r["steps_seen"] for r in rs) * step_h * M
    FB = sum(r["fb_unseen"] for r in rs) / hours_un                     # (K, H)
    FBs = sum(r["fb_seen"] for r in rs) / hours_seen
    det = np.concatenate([r["det"] for r in rs])                        # (E, K, H)
    iso = np.concatenate([r["iso"] for r in rs])
    fam = np.concatenate([r["fam"] for r in rs])
    if ds == "pamap2":
        unit = np.concatenate([np.full(len(r["det"]), r["_meta"]["subject"]) for r in rs])
        held = np.concatenate([r["held_ep"] for r in rs])
    else:
        unit = np.concatenate([r["unit"] for r in rs])
        held = None
    out = dict(methods=methods, budget=budget, FB=FB, FBs=FBs, units=sorted(set(unit.tolist())), per={},
               levels=(budget * FB_MULT).tolist())
    hn = int(np.argmin(np.abs(HGRID - H_NOMINAL)))
    U = out["units"]
    fams = sorted(set(fam.tolist()))
    for k, mth in enumerate(methods):
        his = [matched_h(FB[k], f) for f in out["levels"]]
        idx = [hi for hi, _ in his]
        # per unit: mean over the nine budgets of the ID at that budget's h*
        idu = np.array([np.mean([iso[unit == u, k, hi].mean() for hi in idx]) for u in U])
        ddu = np.array([np.mean([det[unit == u, k, hi].mean() for hi in idx]) for u in U])
        famid = {f: float(np.mean([iso[fam == f, k, hi].mean() for hi in idx])) for f in fams}
        mid = idx[len(idx) // 2]                                 # the 10x budget
        p = dict(ID=float(idu.mean()), DET=float(ddu.mean()), ID_units=idu, fam=famid,
                 levels=[dict(budget=f, h=float(HGRID[hi]), met=met, FB=float(FB[k, hi]), FB_seen=float(FBs[k, hi]),
                              ID=float(iso[:, k, hi].mean()), DET=float(det[:, k, hi].mean()))
                         for f, (hi, met) in zip(out["levels"], his)],
                 h10=float(HGRID[mid]), FB10=float(FB[k, mid]), FBseen10=float(FBs[k, mid]),
                 nominal=dict(FB=float(FB[k, hn]), FB_seen=float(FBs[k, hn]), ID=float(iso[:, k, hn].mean()),
                              DET=float(det[:, k, hn].mean())))
        if held is not None:
            p["ID_held"] = float(np.mean([iso[held, k, hi].mean() for hi in idx]))
            p["ID_seen_ep"] = float(np.mean([iso[~held, k, hi].mean() for hi in idx]))
        out["per"][mth] = p
    out["curve"] = dict(FB=FB, ID=iso.mean(0))
    out["n_episodes"] = int(len(iso))
    return out


def summarize(out_dir, log):
    L = ["Stage K (plan §U): kill test. Learned density ratio (critic) vs same-encoder regression.",
         f"Every score -> plain conformal log e-value -> per-sensor CUSUM with reset; h swept over {len(HGRID)} "
         f"values in [{HGRID[0]:.2f}, {HGRID[-1]:.1f}].",
         "FB = alarm events per sensor-hour on CLEAN streams in unseen-regime windows; ID = share of injected "
         "episodes whose first alarm is on the faulty sensor alone. For each budget f in {1, 1.8, ..., 100} x the "
         "nominal bound b, h*(f) = smallest h with pooled FB <= f there and above; primary = mean ID over the nine.", ""]
    res, tests = {}, {}
    curves = ["dataset,method,h,FB_unseen,ID"]
    for ds in ("pamap2", "tep"):
        rs = load_ds(out_dir, ds)
        if not rs:
            continue
        A = analyse(rs, ds)
        res[ds] = A
        unit_name = "subjects" if ds == "pamap2" else "test runs"
        L.append(f"== {ds.upper()}: {len(rs)} fits, {A['n_episodes']} episodes, {len(A['units'])} {unit_name}; "
                 f"budget b = {A['budget']:.4f} events per sensor-hour")
        L.append("Mean over the nine matched budgets (1x to 100x b) of ID and plain detection; then the pooled ID at "
                 "budgets 1x, 3.2x, 10x, 32x, 100x (h* in brackets; '!' = budget not reachable on the grid); then "
                 "the fixed nominal h = log 1000 (FB unseen, FB seen, ID):")
        for mth, p in A["per"].items():
            lv = p["levels"]
            cells = "  ".join(f"{lv[i]['ID']:.3f}[{lv[i]['h']:.0f}]{'' if lv[i]['met'] else '!'}" for i in (0, 2, 4, 6, 8))
            nm = p["nominal"]
            L.append(f"    {mth:<16} ID {p['ID']:.3f}  DET {p['DET']:.3f} | {cells} | nominal FB {nm['FB']:.3f} "
                     f"FBseen {nm['FB_seen']:.3f} ID {nm['ID']:.3f}")
        L.append("ID by fault family (mean over the nine budgets):")
        for mth, p in A["per"].items():
            L.append(f"    {mth:<16} " + "  ".join(f"{f} {v:.3f}" for f, v in p["fam"].items()))
        if ds == "pamap2":
            L.append("ID for episodes mostly inside held-out vs seen activities (mean over budgets); at the 10x budget's "
                     "h*: FB unseen / FB seen (K-3):")
            for mth, p in A["per"].items():
                ratio = p["FB10"] / p["FBseen10"] if p["FBseen10"] > 0 else float("inf")
                L.append(f"    {mth:<16} held {p['ID_held']:.3f}  seen {p['ID_seen_ep']:.3f}  h* {p['h10']:.1f}  "
                         f"FB {p['FB10']:.3f} / {p['FBseen10']:.3f} = {ratio:.2f}")
        d = A["per"]["critic"]["ID_units"] - A["per"]["reg_hetero"]["ID_units"]
        pv = signflip(d)
        tests[ds] = dict(diff=float(d.mean()), p=pv, n=len(d),
                         crit_ge_homo=A["per"]["critic"]["ID"] >= A["per"]["reg_homo"]["ID"])
        L.append(f"Primary: mean-over-budgets ID(critic) - ID(reg_hetero): {d.mean():+.4f} over {len(d)} {unit_name}; "
                 f"one-sided sign-flip p = {pv:.4g}")
        for mth in A["methods"]:
            for hi in range(len(HGRID)):
                k = A["methods"].index(mth)
                curves.append(f"{ds},{mth},{HGRID[hi]:.4f},{A['curve']['FB'][k, hi]:.6f},{A['curve']['ID'][k, hi]:.6f}")
        L.append("")
    if tests:
        L.append("== Primary tests (Holm over K-1 PAMAP2 and K-2 TEP, alpha = 0.05)")
        order = sorted(tests, key=lambda k: tests[k]["p"])
        rej, alive = {}, True
        for r_, ds in enumerate(order):
            thr = 0.05 / (len(order) - r_)
            rej[ds] = alive and tests[ds]["p"] <= thr
            alive = rej[ds]
        for ds in tests:
            t = tests[ds]
            L.append(f"    {'K-1' if ds == 'pamap2' else 'K-2'} {ds}: diff {t['diff']:+.4f}, p {t['p']:.4g}, "
                     f"rejects after Holm: {rej[ds]}; critic ID >= homoscedastic regression ID: {t['crit_ge_homo']}")
        survive = any(rej[ds] and tests[ds]["crit_ge_homo"] for ds in tests)
        complete = set(tests) == {"pamap2", "tep"}
        L.append(f"Decision rule: 'a learned density ratio beats regression' "
                 f"{'SURVIVES' if survive else 'DOES NOT SURVIVE'}"
                 f"{'' if complete else ' (INCOMPLETE: only ' + ', '.join(tests) + ')'}")
    txt = "\n".join(L)
    (out_dir / "summary.txt").write_text(txt, encoding="utf-8")
    (out_dir / "curves.csv").write_text("\n".join(curves), encoding="utf-8")
    js = {ds: {"budget": A["budget"], "n_episodes": A["n_episodes"], "units": len(A["units"]),
               "per": {m: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
                       for m, p in A["per"].items()}} for ds, A in res.items()}
    js["tests"] = tests
    (out_dir / "summary.json").write_text(json.dumps(js, indent=1, default=float), encoding="utf-8")
    log(txt)
    return js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("pamap2", "tep", "summary"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--subjects", default="")
    ap.add_argument("--folds", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = OUT / "smoke" if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "kill_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    if args.what == "pamap2":
        pamap_main(args, out, log)
    elif args.what == "tep":
        tep_main(args, out, log)
    summarize(out, log)


if __name__ == "__main__":
    main()
