"""X9: the codeword limit and a sleep case study on Sleep-EDF-20 (plan §10, X9; lean design registered
2026-12-07 before any run).

Channels Fpz-Cz, Pz-Oz, EOG; one decoder step per 30-s epoch; 5 subject folds from splits.json. In each fold
12 subjects train, validation subjects 1-2 (val A) calibrate, validation subjects 3-4 (val B) choose c, and 4
subjects test. Corruptions are offline copies of every test night: channel-local injected faults, paired
transplants (exact codeword / mimic / natural movement, common-mode vs one channel) and a long Fpz-Cz failure.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x09_sleep.py [--smoke] [--summary]
Models are cached in data/proc/models/x09_f*.pt; results in caf/results/x09/.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from caf import pipe  # noqa: E402
from caf.decode import hmm  # noqa: E402
from caf.decode.erase import erase_v3  # noqa: E402
from caf.models import train as tr  # noqa: E402

PROC = ROOT / "data" / "proc" / "sleepedf"
OUT = ROOT / "caf" / "results" / "x09"
CACHE = ROOT / "data" / "proc" / "models"
CH = ("Fpz-Cz", "Pz-Oz", "EOG")
STAGES = ("W", "N1", "N2", "N3", "REM")
M, K, L, FS = 3, 5, 3000, 100
PER_H = 120.0                               # decoder steps (30-s epochs) per hour
H = math.log(1000)
BOUND_H = math.exp(-H) * PER_H              # alarm events per channel-hour allowed by the CUSUM bound (0.12)
GRID = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)
FAMILIES = ("pop", "flatline", "sweat", "emg")
TRANSPLANTS = ("codeword-common", "codeword-local", "movement-common", "movement-local")
VARIANTS = ("ERASE v3.1 (critic)", "ERASE v3 (z)", "Recon-FD")
MAIN = VARIANTS[0]
MIN_GAP = 10                                # critic negatives and transplant spacing: >= 5 min
HF_BIN = np.fft.rfftfreq(L, 1.0 / FS) > 30.0


# ------------------------------------------------------------------------------------------------ data
def load_nights():
    out = []
    for p in sorted(PROC.glob("SC4*.npz")):
        d = np.load(p)
        emg = np.maximum(d["emg"].astype(np.float64), 1e-3)
        out.append(dict(name=p.stem, X=d["X"], y=d["y"].astype(int), subject=int(d["subject"]),
                        night=int(d["night"]), emg_rel=np.log(emg / np.median(emg)).astype(np.float32)))
    return out


def norm_stats(nights):
    """Per-channel mean and SD (uV) over the labelled epochs of the given nights."""
    s1, s2, n = np.zeros(M), np.zeros(M), 0
    for nt in nights:
        X = nt["X"][nt["y"] >= 0].astype(np.float64)
        s1 += X.sum((0, 2))
        s2 += (X ** 2).sum((0, 2))
        n += X.shape[0] * L
    mu = s1 / n
    return mu.astype(np.float32), np.sqrt(s2 / n - mu ** 2).astype(np.float32)


def std_X(X, mu, sd):
    """(n, M, L) uV -> (n, M, 1, L) standardised (sigma = 1 per channel on training data)."""
    return ((X - mu[:, None]) / sd[:, None])[:, :, None, :].astype(np.float32)


def pad(a, lens, fill):
    """Flat (sum(lens), ...) -> (len(lens), max(lens), ...), filled AFTER each night's end. The decoders are
    causal, so the padding never affects a real step."""
    out = np.full((len(lens), max(lens)) + a.shape[1:], fill, dtype=a.dtype)
    o = 0
    for i, n in enumerate(lens):
        out[i, :n] = a[o:o + n]
        o += n
    return out


def unpad(a, lens):
    return np.concatenate([a[i, :n] for i, n in enumerate(lens)])


# ------------------------------------------------------------------------------------- exogenous quality
def exo_feats(W, emg_rel, chunk=2000):
    """Label-free quality features from the raw (standardised) input: log SD, log power above 30 Hz, and the
    night-relative log chin EMG. W (n, M, 1, L) -> (n, M, 3)."""
    out = []
    for i in range(0, len(W), chunk):
        x = W[i:i + chunk, :, 0]
        P = np.abs(np.fft.rfft(x - x.mean(-1, keepdims=True), axis=-1)) ** 2
        lsd = np.log(x.std(-1) + 1e-6)
        lhf = np.log(P[..., HF_BIN].sum(-1) + 1e-6)
        out.append(np.stack([lsd, lhf, np.broadcast_to(emg_rel[i:i + chunk, None], lsd.shape)], -1))
    return np.concatenate(out).astype(np.float32)


def exo_q(F, ref):
    """Most extreme rank against clean reference epochs: two-sided for amplitude, upper for HF power and EMG.
    F (n, M, 3), ref (nr, M, 3) -> q (n, M) in [0, 1]."""
    q = np.zeros(F.shape[:2])
    for m in range(M):
        for f in range(3):
            c = np.sort(ref[:, m, f])
            r = np.searchsorted(c, F[:, m, f], "right") / len(c)
            if f == 0:
                r = np.maximum(r, 1.0 - np.searchsorted(c, F[:, m, f], "left") / len(c))
            q[:, m] = np.maximum(q[:, m], r)
    return q


# -------------------------------------------------------------------------------------------- injection
def draw_local(rng, T):
    """Three channel-local episodes, one per channel in random order, one per third of the night."""
    third = T // 3
    eps = []
    for k, m in enumerate(rng.permutation(M)):
        dur = int(rng.integers(20, 121))
        lo, hi = k * third + 20, (k + 1) * third - dur - 20
        a = int(rng.integers(lo, max(lo, hi) + 1))
        eps.append(dict(family=FAMILIES[int(rng.integers(len(FAMILIES)))], channel=int(m), start=a, end=a + dur,
                        seed=int(rng.integers(2 ** 31))))
    return eps


def fault_signal(fam, n, rng):
    """Corruption of n samples in sigma units. Returns ('add' | 'replace', array)."""
    t = np.arange(n) / FS
    if fam == "pop":                                         # electrode pops: steps with exponential decay
        x, pos = np.zeros(n), 0.0
        while True:
            pos += rng.uniform(5.0, 15.0)
            i = int(pos * FS)
            if i >= n:
                break
            amp, tau = rng.uniform(5.0, 10.0) * rng.choice([-1.0, 1.0]), rng.uniform(0.3, 1.0)
            j = min(n, i + int(10 * tau * FS))
            x[i:j] += amp * np.exp(-(t[i:j] - t[i]) / tau)
        return "add", x
    if fam == "flatline":
        return "replace", rng.normal(0.0, 0.02, n)
    if fam == "sweat":                                       # slow baseline wander
        return "add", rng.uniform(2.0, 4.0) * np.sin(2 * np.pi * rng.uniform(0.1, 0.5) * t + rng.uniform(0, 2 * np.pi))
    if fam == "emg":                                         # muscle: noise above 20 Hz
        Z = np.fft.rfft(rng.normal(0.0, 1.0, n))
        Z[np.fft.rfftfreq(n, 1.0 / FS) < 20.0] = 0.0
        e = np.fft.irfft(Z, n)
        return "add", rng.uniform(1.0, 2.0) * e / (e.std() + 1e-12)
    raise ValueError(fam)


def apply_local(W, off, ep):
    """In place on W (N, M, 1, L): channel ep['channel'] of epochs off+start .. off+end."""
    a, b, m = off + ep["start"], off + ep["end"], ep["channel"]
    kind, x = fault_signal(ep["family"], (b - a) * L, np.random.default_rng(ep["seed"]))
    x = x.reshape(b - a, L).astype(np.float32)
    if kind == "add":
        W[a:b, m, 0] += x
    else:
        W[a:b, m, 0] = x


def draw_events(rng, y, n_ev, n_pool):
    """n_ev labelled positions >= MIN_GAP apart; per event a codeword source (same night, >= MIN_GAP away,
    different stage), a movement-pool index and the channel used by the one-channel versions."""
    cand = np.flatnonzero(y >= 0)
    rng.shuffle(cand)
    pos = []
    for c in cand:
        if all(abs(int(c) - p) >= MIN_GAP for p in pos):
            pos.append(int(c))
        if len(pos) == n_ev:
            break
    idx = np.arange(len(y))
    ev = []
    for p in sorted(pos):
        src = np.flatnonzero((y >= 0) & (y != y[p]) & (np.abs(idx - p) >= MIN_GAP))
        ev.append(dict(pos=p, cw_src=int(rng.choice(src)), mv_src=int(rng.integers(n_pool)), channel=int(rng.integers(M))))
    return ev


def transplant(W, er, W0, er0, off, ev, kind, pool):
    """In place on W (N, M, 1, L) and er (N,) for one night at offset off; codeword sources come from the clean
    copy (W0, er0), so an earlier event can never be a later event's source."""
    for e in ev:
        p = off + e["pos"]
        if kind.startswith("codeword"):
            sw, se = W0[off + e["cw_src"]], er0[off + e["cw_src"]]
        else:
            sw, se = pool["W"][e["mv_src"]], pool["emg_rel"][e["mv_src"]]
        if kind.endswith("common"):
            W[p], er[p] = sw, se
        else:
            W[p, e["channel"]] = sw[e["channel"]]


# ------------------------------------------------------------------------------------------- the model
def _t(x):
    import torch
    return torch.tensor(x, device="cuda" if torch.cuda.is_available() else "cpu")


def wfeat(W, chunk=2000):
    """tr.window_features in chunks: the full np.diff of 26k x 3 x 3000 epochs needs ~1 GB at once (OOM, 1st run)."""
    return np.concatenate([tr.window_features(W[i:i + chunk]) for i in range(0, len(W), chunk)])


def score(model, W):
    """Heads, critic and Recon-FD on epochs W (N, M, 1, L); flat arrays."""
    N = len(W)
    logits = np.stack([tr.predict(model["heads"][m], _t(np.ascontiguousarray(W[:, m]))) for m in range(M)], 1)
    noer = np.zeros((N, M), bool)
    s = pipe.scaled_lik(logits, model["temps"], model["nu"], noer)
    return dict(s=s, critic_pair=tr.critic_pair_logits(model["critic"], W, ~noer),
                recon=tr.recon_residual(model["recon"], model["rnorm"], wfeat(W)),
                groups=pipe.others_state(s, noer))


def crit_loge(model, sc, S=None):
    """Tempered Mondrian-conformal pairwise critic log e-values (N, |S|, |S|); groups from S only (X5 leak fix)."""
    S = list(range(M)) if S is None else list(S)
    N = len(sc["s"])
    g = pipe.others_state(sc["s"][:, S], np.zeros((N, len(S)), bool))
    cg = pipe.others_state(model["cal_s"][:, S], np.zeros((len(model["cal_s"]), len(S)), bool))
    raw = -sc["critic_pair"]
    out = np.full((N, len(S), len(S)), np.nan)
    for a, b in itertools.permutations(range(len(S)), 2):
        out[:, a, b] = pipe.conformal_loge(raw[:, S[a], S[b]][:, None], model["cal_critic"][:, S[a], S[b]][:, None],
                                           seed=1 + S[a] * M + S[b], groups=g[:, a][:, None],
                                           cal_groups=cg[:, a][:, None])[:, 0]
    return out * model["temper"]["critic"]


def recon_loge(model, sc, temper=True):
    le = pipe.conformal_loge(sc["recon"], model["cal_recon"], seed=2, groups=sc["groups"], cal_groups=model["cal_groups"])
    return le * (model["temper"]["recon"] if temper else 1.0)


def dets(model, sc):
    return {"critic": crit_loge(model, sc), "recon": recon_loge(model, sc)}


def decode(model, sc, det, lens, variant, c, S=None):
    """ERASE decode of every night (padded batch); returns flat belief, Gamma, pi, loge."""
    S = list(range(M)) if S is None else list(S)
    s = pad(sc["s"][:, S], lens, 1.0)
    kw = {}
    if variant == "ERASE v3 (z)":
        g, tz = pad(sc["groups"], lens, 0), model["temper"]["z"]
        kw["z_loge_fn"] = lambda le, t: c * tz * pipe.conformal_loge(           # noqa: E731
            le, model["cal_z"], seed=t, groups=g[:, t], cal_groups=model["cal_groups"])
    elif variant == MAIN:
        kw.update(use_z=False, pair_loge=c * pad(det["critic"] if S == list(range(M)) else crit_loge(model, sc, S),
                                                 lens, np.nan), explain_away=True)
    elif variant == "Recon-FD":
        kw.update(use_z=False, extra_loge=c * pad(det["recon"], lens, 0.0))
    else:
        raise ValueError(variant)
    o = erase_v3(s, model["A"], H, prior=model["nu"], alpha=pipe.ALPHA, beta=pipe.BETA, **kw)
    return {k: unpad(v, lens) for k, v in o.items()}


def hmm_fused(model, sc, lens, m=None):
    e = np.prod(sc["s"], 1) if m is None else sc["s"][:, m]
    return unpad(hmm.forward(pad(e, lens, 1.0), model["A"], model["nu"]), lens)


def raw_z(model, s, lens):
    return unpad(erase_v3(pad(s, lens, 1.0), model["A"], 1e9, prior=model["nu"], alpha=1e-9, beta=0.5)["loge"], lens)


def fit(fold, nights, smoke, log):
    t0 = time.time()
    by = lambda ids: [n for n in nights if n["subject"] in ids]            # noqa: E731
    trn, va, vb = by(fold["train"]), by(fold["val"][:2]), by(fold["val"][2:])
    mu, sd = norm_stats(trn)
    Wt = np.concatenate([std_X(n["X"][n["y"] >= 0], mu, sd) for n in trn])
    yt = np.concatenate([n["y"][n["y"] >= 0] for n in trn])
    Wa = np.concatenate([std_X(n["X"][n["y"] >= 0], mu, sd) for n in va])
    ya = np.concatenate([n["y"][n["y"] >= 0] for n in va])
    nu = np.bincount(yt, minlength=K).astype(float) + 1.0
    nu /= nu.sum()
    A = hmm.transition_from_labels([n["y"] for n in trn], K, alpha=1.0)
    heads, temps, hinfo = [], [], []
    for m in range(M):
        mod, T, info = tr.train_head(np.ascontiguousarray(Wt[:, m]), yt, np.ascontiguousarray(Wa[:, m]), ya, K,
                                     seed=m, epochs=2 if smoke else 30)
        heads.append(mod)
        temps.append(T)
        hinfo.append(info)
        log(f"  head {CH[m]}: val acc {info['val_acc']:.3f}, T {T:.2f}, epochs {info['epochs']} ({time.time() - t0:.0f} s)")
    subj = np.concatenate([np.full((n["y"] >= 0).sum(), i) for i, n in enumerate(trn)])
    pos = np.concatenate([np.flatnonzero(n["y"] >= 0) for n in trn])
    subj_a = np.concatenate([np.full((n["y"] >= 0).sum(), i) for i, n in enumerate(va)])
    pos_a = np.concatenate([np.flatnonzero(n["y"] >= 0) for n in va])
    critic, cinfo = tr.train_critic(Wt, np.ones((len(Wt), M), bool), subj, pos, MIN_GAP, seed=0,
                                    epochs=1 if smoke else 20, Wva=Wa, ava=np.ones((len(Wa), M), bool),
                                    subj_va=subj_a, pos_va=pos_a)
    log(f"  critic val AUROC aligned vs >= 5 min misaligned {[round(x, 3) for x in cinfo['val_auroc']]} ({time.time() - t0:.0f} s)")
    recon, rnorm = tr.train_recon(wfeat(Wt), seed=0, epochs=3 if smoke else 40)
    del Wt, Wa
    model = dict(heads=heads, temps=temps, nu=nu, A=A, critic=critic, recon=recon, rnorm=rnorm, mu=mu, sd=sd,
                 head_info=hinfo, critic_info=cinfo, temper={"critic": 1.0, "recon": 1.0, "z": 1.0})
    # conformal tables, tempering and the exogenous reference on val A (labelled epochs; nights decoded whole)
    lens_a = [len(n["y"]) for n in va]
    sa = score(model, np.concatenate([std_X(n["X"], mu, sd) for n in va]))
    la = np.concatenate([n["y"] for n in va]) >= 0
    zr = raw_z(model, sa["s"], lens_a)
    sub = {k: v[la] for k, v in sa.items()}
    model.update(cal_s=sub["s"], cal_groups=sub["groups"], cal_critic=-sub["critic_pair"], cal_recon=sub["recon"],
                 cal_z=zr[la])
    crit = crit_loge(model, sub).reshape(-1, M * M)[:, [a * M + b for a in range(M) for b in range(M) if a != b]]
    zv = pipe.conformal_loge(model["cal_z"], model["cal_z"], groups=model["cal_groups"], cal_groups=model["cal_groups"])
    model["temper"] = {"critic": pipe.temper_factor(crit)[0], "recon": pipe.temper_factor(recon_loge(model, sub, False))[0],
                       "z": pipe.temper_factor(zv)[0]}
    Wa_full = np.concatenate([std_X(n["X"][n["y"] >= 0], mu, sd) for n in va])
    model["exo_ref"] = exo_feats(Wa_full, np.concatenate([n["emg_rel"][n["y"] >= 0] for n in va]))
    del Wa_full
    log(f"  tempering {({k: round(v, 3) for k, v in model['temper'].items()})}")
    # c* on val B: largest c whose clean alarm rate at labelled steps is <= e^-h per channel-step
    lens_b = [len(n["y"]) for n in vb]
    sb = score(model, np.concatenate([std_X(n["X"], mu, sd) for n in vb]))
    lb = np.concatenate([n["y"] for n in vb]) >= 0
    detb = dets(model, sb)
    model["c"], model["c_rate"] = {}, {}
    for v in VARIANTS:
        for c in GRID:
            rate = float((decode(model, sb, detb, lens_b, v, c)["Gamma"][lb] >= H).mean())
            if rate <= math.exp(-H):
                break
        model["c"][v], model["c_rate"][v] = c, rate
        log(f"  c* {v}: {c} (val B alarm rate {rate:.5f} per channel-step; bound {math.exp(-H):.5f})")
    log(f"  fold fitted ({time.time() - t0:.0f} s)")
    return model


def cached_fit(tag, *args):
    import torch
    path = CACHE / f"x09_{tag}.pt"
    if path.exists():
        return torch.load(path, map_location="cuda" if torch.cuda.is_available() else "cpu", weights_only=False)
    model = fit(*args)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)
    return model


# ------------------------------------------------------------------------------------------- evaluation
def r4(a):
    return np.round(np.asarray(a, float), 4).tolist()


def episode(alarm, a, b, m):
    """alarm (T, M) bool for one night; episode [a, b) on channel m."""
    hit = np.flatnonzero(alarm[a:b, m])
    anyal = np.flatnonzero(alarm[a:b].any(-1))
    iso = None
    if anyal.size:
        t1 = a + anyal[0]
        iso = bool(alarm[t1, m] and alarm[t1].sum() == 1)
    return dict(detected=bool(hit.size), delay_min=float(hit[0] / 2.0) if hit.size else None,
                alarmed=bool(anyal.size), isolated=iso)


def evaluate_fold(model, k, test, pool, n_sched, n_ev, log):
    t0 = time.time()
    mu, sd = model["mu"], model["sd"]
    lens = [len(n["y"]) for n in test]
    offs = np.r_[0, np.cumsum(lens)[:-1]].astype(int)
    y = np.concatenate([n["y"] for n in test])
    subj = np.concatenate([np.full(len(n["y"]), n["subject"]) for n in test])
    lab, mov = y >= 0, y == -2
    W0 = np.concatenate([std_X(n["X"], mu, sd) for n in test])
    er0 = np.concatenate([n["emg_rel"] for n in test])
    pool = dict(W=std_X(pool["X"], mu, sd), emg_rel=pool["emg_rel"])
    res = dict(fold=k, nights=[n["name"] for n in test], c=model["c"], c_rate=model["c_rate"], temper=model["temper"],
               head_val_acc=[h["val_acc"] for h in model["head_info"]], critic_val_auroc=model["critic_info"]["val_auroc"])
    # ---- clean copies
    sc = score(model, W0)
    det = dets(model, sc)
    d0 = {v: decode(model, sc, det, lens, v, model["c"][v]) for v in VARIANTS}
    hf = hmm_fused(model, sc, lens)
    q0 = exo_q(exo_feats(W0, er0), model["exo_ref"])
    res["clean"] = dict(y=y[lab].tolist(), subj=subj[lab].tolist(), hf=hf.argmax(-1)[lab].tolist(),
                        main=d0[MAIN]["belief"].argmax(-1)[lab].tolist(),
                        single=[hmm_fused(model, sc, lens, m).argmax(-1)[lab].tolist() for m in range(M)],
                        le={v: r4(d0[v]["loge"][lab]) for v in VARIANTS}, q=r4(q0[lab]),
                        alarms={v: int((d0[v]["Gamma"][lab] >= H).sum()) for v in VARIANTS},
                        alarms_by_subj={v: {int(s): int((d0[v]["Gamma"][lab & (subj == s)] >= H).sum()) for s in np.unique(subj)}
                                        for v in VARIANTS},
                        steps_by_subj={int(s): int((lab & (subj == s)).sum()) for s in np.unique(subj)},
                        mov=dict(subj=subj[mov].tolist(), le={v: r4(d0[v]["loge"][mov]) for v in VARIANTS}, q=r4(q0[mov])))
    log(f"  fold {k}: clean copies ({time.time() - t0:.0f} s)")
    # ---- channel-local injected faults
    eps = {v: [] for v in VARIANTS}
    epinfo = []
    for r in range(n_sched):
        Wf = W0.copy()
        drawn = []
        for i, n in enumerate(test):
            for ep in draw_local(np.random.default_rng([9000, n["subject"], n["night"], r]), lens[i]):
                apply_local(Wf, offs[i], ep)
                drawn.append((i, ep))
        sf = score(model, Wf)
        qf = exo_q(exo_feats(Wf, er0), model["exo_ref"])
        del Wf
        detf = dets(model, sf)
        df = {v: decode(model, sf, detf, lens, v, model["c"][v]) for v in VARIANTS}
        hff = hmm_fused(model, sf, lens).argmax(-1)
        for i, ep in drawn:
            o, T = offs[i], lens[i]
            a, b, m = ep["start"], ep["end"], ep["channel"]
            for v in VARIANTS:
                e = episode(df[v]["Gamma"][o:o + T] >= H, a, b, m)
                e["le"] = r4(df[v]["loge"][o + a:o + b, m])
                eps[v].append(e)
            yl = y[o + a:o + b]
            ok = yl >= 0
            epinfo.append(dict(family=ep["family"], channel=m, start=a, end=b, subject=test[i]["subject"], night=test[i]["name"],
                               sched=r, q=r4(qf[o + a:o + b, m]), n_lab=int(ok.sum()),
                               ok_main=int((df[MAIN]["belief"][o + a:o + b].argmax(-1)[ok] == yl[ok]).sum()),
                               ok_hf=int((hff[o + a:o + b][ok] == yl[ok]).sum()),
                               ok_main_clean=int((d0[MAIN]["belief"][o + a:o + b].argmax(-1)[ok] == yl[ok]).sum()),
                               ok_hf_clean=int((hf[o + a:o + b].argmax(-1)[ok] == yl[ok]).sum())))
        log(f"  fold {k}: local faults, schedule {r} ({time.time() - t0:.0f} s)")
    res["local"] = dict(eps=eps, info=epinfo)
    # ---- paired transplants
    evs = [draw_events(np.random.default_rng([9100, n["subject"], n["night"]]), n["y"], n_ev, len(pool["W"])) for n in test]
    P = np.array([offs[i] + e["pos"] for i in range(len(test)) for e in evs[i]], int)
    chan = np.array([e["channel"] for i in range(len(test)) for e in evs[i]], int)
    res["transplant"] = dict(subj=subj[P].tolist(), channel=chan.tolist(), y=y[P].tolist(),
                             cw_src_y=[int(test[i]["y"][e["cw_src"]]) for i in range(len(test)) for e in evs[i]],
                             clean_alarm={v: (d0[v]["Gamma"][np.minimum(P[:, None] + np.arange(3), len(y) - 1)] >= H).any((1, 2)).tolist()
                                          for v in VARIANTS})
    for kind in TRANSPLANTS:
        Wt, er = W0.copy(), er0.copy()
        for i in range(len(test)):
            transplant(Wt, er, W0, er0, offs[i], evs[i], kind, pool)
        st = score(model, Wt)
        qt = exo_q(exo_feats(Wt[P], er[P]), model["exo_ref"])
        del Wt
        dt = dets(model, st)
        out = dict(q=r4(qt))
        for v in VARIANTS:
            o = decode(model, st, dt, lens, v, model["c"][v])
            out[v] = dict(le=r4(o["loge"][P]),
                          alarm=(o["Gamma"][np.minimum(P[:, None] + np.arange(3), len(y) - 1)] >= H).any((1, 2)).tolist())
        if kind.endswith("local"):                         # per-step isolation at M = 2 (MAIN), every pair
            iso2 = np.full(len(P), np.nan)
            for S in itertools.combinations(range(M), 2):
                le = decode(model, st, dt, lens, MAIN, model["c"][MAIN], S=S)["loge"][P]
                for j in np.flatnonzero(np.isin(chan, S)):
                    a = S.index(chan[j])
                    x = 1.0 if le[j, a] > le[j, 1 - a] else 0.5 if le[j, a] == le[j, 1 - a] else 0.0
                    iso2[j] = x if np.isnan(iso2[j]) else (iso2[j] + x) / 2.0
            out["iso_m2"] = r4(iso2)                       # each event is in 2 of the 3 pairs: mean of the two
        res["transplant"][kind] = out
        log(f"  fold {k}: transplant {kind} ({time.time() - t0:.0f} s)")
    # ---- case study: Fpz-Cz pops from mid-night to the end
    Wc = W0.copy()
    for i, n in enumerate(test):
        a = lens[i] // 2
        apply_local(Wc, offs[i], dict(family="pop", channel=0, start=a, end=lens[i],
                                      seed=int(np.random.default_rng([9200, n["subject"], n["night"]]).integers(2 ** 31))))
    scc = score(model, Wc)
    del Wc
    dc = decode(model, scc, dets(model, scc), lens, MAIN, model["c"][MAIN])
    hfc = hmm_fused(model, scc, lens).argmax(-1)
    case = []
    for i, n in enumerate(test):
        o, T, a = offs[i], lens[i], lens[i] // 2
        al = dc["Gamma"][o:o + T] >= H
        e = episode(al, a, T, 0)
        yl = y[o + a:o + T]
        ok = yl >= 0
        pi = dc["pi"][o + a:o + T]
        sel = slice(o + a, o + T)
        case.append(dict(night=n["name"], subject=n["subject"], **e, n_lab=int(ok.sum()),
                         defer_share=float(((pi[:, 0] >= 0.5) & (pi[:, 1:] < 0.5).all(-1)).mean()),
                         other_alarms=int(al[a:, 1:].sum()), hours=float((T - a) / PER_H),
                         ok_main=int((dc["belief"][sel].argmax(-1)[ok] == yl[ok]).sum()), ok_hf=int((hfc[sel][ok] == yl[ok]).sum()),
                         ok_main_clean=int((d0[MAIN]["belief"][sel].argmax(-1)[ok] == yl[ok]).sum()),
                         ok_hf_clean=int((hf[sel].argmax(-1)[ok] == yl[ok]).sum())))
        if i == 0:
            res["case_timeline"] = dict(night=n["name"], start=a, y=y[o:o + T].tolist(),
                                        main=dc["belief"][o:o + T].argmax(-1).tolist(), hf=hfc[o:o + T].tolist(),
                                        gamma=r4(dc["Gamma"][o:o + T]), pi=r4(dc["pi"][o:o + T]))
    res["case"] = case
    log(f"  fold {k}: case study ({time.time() - t0:.0f} s)")
    return res


# ------------------------------------------------------------------------------------------------ summary
def cat(xs):
    xs = list(xs)
    return np.concatenate(xs) if xs else np.empty(0)


def auroc(pos, neg):
    from sklearn.metrics import roc_auc_score
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def boot_auroc(pos, ps, neg, ns, B=400, seed=0, n_neg=20000):
    """Subject bootstrap 95% CI of the AUROC (subjects resampled; negatives subsampled for speed)."""
    rng = np.random.default_rng(seed)
    pos, ps, neg, ns = map(np.asarray, (pos, ps, neg, ns))
    if len(neg) > n_neg:
        k = rng.choice(len(neg), n_neg, replace=False)
        neg, ns = neg[k], ns[k]
    us = np.unique(np.r_[ps, ns])
    ip = {s: np.flatnonzero(ps == s) for s in us}
    ineg = {s: np.flatnonzero(ns == s) for s in us}
    bs = []
    for _ in range(B):
        pick = rng.choice(us, len(us))
        a = np.concatenate([ip[s] for s in pick])
        b = np.concatenate([ineg[s] for s in pick])
        if len(a) and len(b):
            bs.append(auroc(pos[a], neg[b]))
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def boot_mean(x, s, B=4000, seed=0):
    """Subject bootstrap 95% CI of a mean over subjects (per-subject means first)."""
    x, s = np.asarray(x, float), np.asarray(s)
    per = np.array([x[s == u].mean() for u in np.unique(s)])
    rng = np.random.default_rng(seed)
    bs = per[rng.integers(0, len(per), (B, len(per)))].mean(1)
    return float(per.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def pool_eps(eps):
    al = [e for e in eps if e["alarmed"]]
    d = [e["delay_min"] for e in eps if e["detected"]]
    return dict(n=len(eps), detect=float(np.mean([e["detected"] for e in eps])) if eps else float("nan"),
                isolate=float(np.mean([e["isolated"] for e in al])) if al else float("nan"), n_alarmed=len(al),
                per_episode=float(np.mean([bool(e["isolated"]) for e in eps])) if eps else float("nan"),
                delay_min=float(np.median(d)) if d else float("nan"))


def summarize(folds):
    L_ = []
    cl = {key: [] for key in ("y", "subj", "hf", "main")}
    single = [[] for _ in range(M)]
    neg = {v: [] for v in VARIANTS}
    q_cl, mov_le, mov_q, mov_s = [], {v: [] for v in VARIANTS}, [], []
    alarms, steps = {v: 0 for v in VARIANTS}, 0
    for f in folds:
        c = f["clean"]
        for key in cl:
            cl[key] += c[key]
        for m in range(M):
            single[m] += c["single"][m]
        for v in VARIANTS:
            neg[v].append(np.asarray(c["le"][v]))
            alarms[v] += c["alarms"][v]
            mov_le[v] += [np.asarray(c["mov"]["le"][v]).reshape(-1, M)]
        steps += len(c["y"])
        q_cl.append(np.asarray(c["q"]))
        mov_q.append(np.asarray(c["mov"]["q"]).reshape(-1, M))
        mov_s += c["mov"]["subj"]
    cl = {key: np.asarray(v) for key, v in cl.items()}
    nsub = np.repeat(cl["subj"], M)
    neg = {v: np.concatenate(x).reshape(-1) for v, x in neg.items()}
    q_cl = np.concatenate(q_cl)
    mov_le = {v: np.concatenate(x) for v, x in mov_le.items()}
    mov_q = np.concatenate(mov_q)
    nights = sum(len(f["nights"]) for f in folds)
    L_.append(f"X9 Sleep-EDF-20, 5 subject folds, {nights} test nights, {len(cl['y'])} labelled test epochs; 30-s steps; "
              f"h = log 1000; alpha = {pipe.ALPHA}, beta = {pipe.BETA}; bound {BOUND_H:.3f} alarm events per channel-hour. 1 seed.")
    for f in folds:
        L_.append(f"  fold {f['fold']}: head val acc {[round(x, 3) for x in f['head_val_acc']]}; critic val AUROC "
                  f"{[round(x, 3) for x in f['critic_val_auroc']]}; c* {f['c']}; tempering {({k: round(x, 3) for k, x in f['temper'].items()})}")
    L_.append("")
    # X9-1
    acc = lambda p: float((p == cl["y"]).mean())                            # noqa: E731
    L_.append(f"X9-1 clean staging accuracy: HMM fused {acc(cl['hf']):.3f} (macro-F1 {pipe.macro_f1(cl['y'], cl['hf'], K):.3f}); "
              f"{MAIN} {acc(cl['main']):.3f}; single channel (HMM) " +
              ", ".join(f"{CH[m]} {acc(np.asarray(single[m])):.3f}" for m in range(M)))
    L_.append("")
    # X9-5
    hrs = steps / PER_H
    L_.append(f"X9-5 false alarms on clean test copies, events per channel-hour (bound {BOUND_H:.3f}; 2x = {2 * BOUND_H:.3f}), labelled steps:")
    for v in VARIANTS:
        per_s = []
        for f in folds:
            c = f["clean"]
            per_s += [c["alarms_by_subj"][v][s] / (c["steps_by_subj"][s] / PER_H * M) for s in c["steps_by_subj"]]
        L_.append(f"    {v:<22} {alarms[v] / (hrs * M):.4f}   (subjects: median {np.median(per_s):.4f}, max {np.max(per_s):.4f})")
    L_.append("")
    # X9-2
    eps = {v: sum((f["local"]["eps"][v] for f in folds), []) for v in VARIANTS}
    info = sum((f["local"]["info"] for f in folds), [])
    fam = np.array([e["family"] for e in info])
    esub = np.array([e["subject"] for e in info])
    L_.append(f"X9-2 channel-local faults ({len(info)} episodes): per-step AUROC, faulty channel-steps vs clean channel-steps")
    for v in VARIANTS:
        pos_ = [np.asarray(e["le"]) for e in eps[v]]
        psub = np.concatenate([np.full(len(p), s) for p, s in zip(pos_, esub)])
        allp = np.concatenate(pos_)
        a = auroc(allp, neg[v])
        lo, hi = boot_auroc(allp, psub, neg[v], nsub) if v == MAIN else (float("nan"), float("nan"))
        L_.append(f"    {v:<22} all {a:.3f}" + (f" [{lo:.3f}, {hi:.3f}]" if v == MAIN else "") + "   " + "  ".join(
            f"{fm} {auroc(cat(p for p, ff in zip(pos_, fam) if ff == fm), neg[v]):.3f}" for fm in FAMILIES))
    L_.append("  episodes: detect / isolate (of alarmed) / correct isolations per episode / median delay min")
    for v in VARIANTS:
        L_.append(f"    {v:<22} " + "   ".join(
            f"{fm} {p['detect']:.2f}/{p['isolate']:.2f}/{p['per_episode']:.2f}/{p['delay_min']:.0f}"
            for fm in FAMILIES for p in [pool_eps([e for e, ff in zip(eps[v], fam) if ff == fm])]))
    tot = pool_eps(eps[MAIN])
    L_.append(f"    {MAIN} all families: detect {tot['detect']:.3f}, isolate {tot['isolate']:.3f}, per episode {tot['per_episode']:.3f}, "
              f"median delay {tot['delay_min']:.1f} min")
    qpos = {fm: cat(np.asarray(e["q"]) for e in info if e["family"] == fm) for fm in FAMILIES}
    L_.append("  exogenous q AUROC per family: " + "  ".join(f"{fm} {auroc(qpos[fm], q_cl.reshape(-1)):.3f}" for fm in FAMILIES))
    nl = np.array([e["n_lab"] for e in info])
    for key, name in (("main", MAIN), ("hf", "HMM fused")):
        okc = np.array([e["ok_" + key] for e in info])
        ok0 = np.array([e["ok_" + key + "_clean"] for e in info])
        L_.append(f"  staging accuracy on corrupted epochs, {name}: {okc.sum() / nl.sum():.3f} (clean copy, same epochs: {ok0.sum() / nl.sum():.3f})")
    dm = np.array([(e["ok_main"] - e["ok_hf"]) / max(e["n_lab"], 1) for e in info])
    m_, lo_, hi_ = boot_mean(dm[nl > 0], esub[nl > 0])
    L_.append(f"  {MAIN} - HMM fused accuracy on corrupted epochs (episode means, subject bootstrap): {m_:+.3f} [{lo_:+.3f}, {hi_:+.3f}]")
    L_.append("")
    # transplants
    tp = {kind: {v: [] for v in VARIANTS} for kind in TRANSPLANTS}
    tq = {kind: [] for kind in TRANSPLANTS}
    tal = {kind: {v: [] for v in VARIANTS} for kind in TRANSPLANTS}
    iso2 = {kind: [] for kind in TRANSPLANTS if kind.endswith("local")}
    tsub, tch, clean_al = [], [], {v: [] for v in VARIANTS}
    for f in folds:
        t = f["transplant"]
        tsub += t["subj"]
        tch += t["channel"]
        for v in VARIANTS:
            clean_al[v] += t["clean_alarm"][v]
        for kind in TRANSPLANTS:
            tq[kind].append(np.asarray(t[kind]["q"]).reshape(-1, M))
            for v in VARIANTS:
                tp[kind][v].append(np.asarray(t[kind][v]["le"]).reshape(-1, M))
                tal[kind][v] += t[kind][v]["alarm"]
            if kind in iso2:
                iso2[kind] += t[kind]["iso_m2"]
    tsub, tch = np.asarray(tsub), np.asarray(tch)
    n_ev = len(tsub)
    auc_t = {}
    L_.append(f"X9-3 / X9-4 paired transplants ({n_ev} events): per-step AUROC vs clean channel-steps "
              "(common: all 3 channel-steps; local: the replaced channel) [subject bootstrap 95% CI]")
    for kind in TRANSPLANTS:
        for v in VARIANTS:
            le = np.concatenate(tp[kind][v])
            if kind.endswith("common"):
                p, ps = le.reshape(-1), np.repeat(tsub, M)
            else:
                p, ps = le[np.arange(n_ev), tch], tsub
            a = auroc(p, neg[v])
            ci = boot_auroc(p, ps, neg[v], nsub) if v in (MAIN, "ERASE v3 (z)") else None
            auc_t[(kind, v)] = (a, ci)
            L_.append(f"    {kind:<17}{v:<22} {a:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
                      + f"   alarm within 3 steps {np.mean(tal[kind][v]):.3f} (clean copy {np.mean(clean_al[v]):.3f})")
    L_.append(f"  natural movement epochs in place (n = {len(mov_s)}), AUROC vs clean channel-steps: " + "  ".join(
        f"{v} {auroc(mov_le[v].reshape(-1), neg[v]):.3f}" for v in VARIANTS))
    qmax_cl = q_cl.max(1)
    L_.append("  exogenous q AUROC (epoch level, max over channels, vs clean epochs): " + "  ".join(
        f"{kind} {auroc(np.concatenate(tq[kind]).max(1), qmax_cl):.3f}" for kind in TRANSPLANTS)
              + f"  natural movement {auroc(mov_q.max(1), qmax_cl):.3f}")
    mv_all = np.r_[np.concatenate(tq["movement-common"]).max(1), mov_q.max(1)]
    L_.append(f"  exogenous q AUROC, movement epochs pooled (transplanted + natural, n = {len(mv_all)}): {auroc(mv_all, qmax_cl):.3f}")
    wake = cl["y"] == 0
    L_.append(f"  A2 check: exogenous q AUROC for clean Wake vs clean sleep epochs: {auroc(qmax_cl[wake], qmax_cl[~wake]):.3f} "
              f"(0.5 = quality independent of the stage)")
    L_.append("")
    # X9-6
    case = sum((f["case"] for f in folds), [])
    cs = np.array([c["subject"] for c in case])
    nl = np.array([c["n_lab"] for c in case])
    am = np.array([c["ok_main"] / c["n_lab"] for c in case])
    ah = np.array([c["ok_hf"] / c["n_lab"] for c in case])
    am0 = np.array([c["ok_main_clean"] / c["n_lab"] for c in case])
    ah0 = np.array([c["ok_hf_clean"] / c["n_lab"] for c in case])
    d, lo, hi = boot_mean(am - ah, cs)
    d0, lo0, hi0 = boot_mean(am - am0, cs)
    pe = pool_eps([dict(detected=c["detected"], delay_min=c["delay_min"], alarmed=c["alarmed"], isolated=c["isolated"]) for c in case])
    L_.append(f"X9-6 DEFER-SENSOR case: Fpz-Cz pops for the second half of each of {len(case)} nights")
    L_.append(f"    alarm on Fpz-Cz {pe['detect']:.3f} of nights, median delay {pe['delay_min']:.1f} min; first alarm isolated to Fpz-Cz "
              f"{pe['isolate']:.3f}; share of failure steps with DEFER-SENSOR(Fpz-Cz) {np.mean([c['defer_share'] for c in case]):.3f}; "
              f"alarms on the other channels {sum(c['other_alarms'] for c in case) / (sum(c['hours'] for c in case) * 2):.4f} per channel-hour")
    L_.append(f"    staging accuracy on the failure halves: {MAIN} {(am * nl).sum() / nl.sum():.3f}, HMM fused {(ah * nl).sum() / nl.sum():.3f}; "
              f"clean copy, same epochs: {MAIN} {(am0 * nl).sum() / nl.sum():.3f}, HMM fused {(ah0 * nl).sum() / nl.sum():.3f}")
    L_.append(f"    {MAIN} - HMM fused: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]; {MAIN} faulted - clean: {d0:+.3f} [{lo0:+.3f}, {hi0:+.3f}] "
              "(subject means, subject bootstrap)")
    L_.append("")
    # X9-7
    L_.append("X9-7 per-step isolation of the replaced channel (its log e strictly largest in the subset), ERASE v3.1:")
    for kind in ("codeword-local", "movement-local"):
        le = np.concatenate(tp[kind][MAIN])
        m3 = le[np.arange(n_ev), tch] > np.max(np.where(np.eye(M, dtype=bool)[tch], -np.inf, le), 1)
        L_.append(f"    {kind:<17} M = 3: {m3.mean():.3f}   M = 2: {np.nanmean(iso2[kind]):.3f}   (n = {n_ev})")
    return "\n".join(L_)


# --------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = OUT / ("smoke" if args.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "x09_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    if not args.summary:
        t0 = time.time()
        nights = load_nights()
        splits = json.loads((PROC / "splits.json").read_text())
        mv = [(n, i) for n in nights for i in np.flatnonzero(n["y"] == -2)]
        pool = dict(X=np.stack([n["X"][i] for n, i in mv]), emg_rel=np.array([n["emg_rel"][i] for n, i in mv], np.float32))
        log(f"X9 start ({'smoke' if args.smoke else 'full'}); {len(nights)} nights, movement pool {len(pool['X'])}")
        folds = []
        for k, fold in enumerate(splits["folds"][:1] if args.smoke else splits["folds"]):
            log(f"fold {k}: train {fold['train']}, val A {fold['val'][:2]}, val B {fold['val'][2:]}, test {fold['test']}")
            model = cached_fit(f"f{k}" + ("_smoke" if args.smoke else ""), fold, nights, args.smoke, log)
            test = [n for n in nights if n["subject"] in fold["test"]]
            if args.smoke:
                test = test[:2]
            folds.append(evaluate_fold(model, k, test, pool, 1 if args.smoke else 3, 5 if args.smoke else 20, log))
            del model
            (out / "results.json").write_text(json.dumps(folds, default=float), encoding="utf-8")
            log(f"fold {k} done ({time.time() - t0:.0f} s)")
        log(f"done ({time.time() - t0:.0f} s)")
    folds = json.loads((out / "results.json").read_text(encoding="utf-8"))
    txt = summarize(folds)
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
