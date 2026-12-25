"""Round 4, step 1 (plan 5.12): where VOUCH loses a fault, stage by stage. A diagnosis only: nothing here changes the method.

`Diag` is core.Vouch with two additions that do not touch its scores (its "all", "plus" and "one" scores are those of core.Vouch, bit for
bit): every left-out fit is kept apart, so other agreement rules can be scored on the same fits, and alarms that name no sensor are learned
from the same healthy windows as the parts, calibrated per sensor as VOUCH-2's own evidence is. Every kind is a part like any other, so
VOUCH-3's copy kind (plan 5.13) needs nothing here; Options.context (R4-B, not in VOUCH-3) is refused.

Per window of a case, under one fit (`look`); every alarm is -log of a healthy tail per sensor (as VOUCH-2's evidence), added over parts and
held for `wait` windows per sensor like the score. caf/exp/diag4.py then applies the method's own rule (the smallest over the left-out fits,
per sensor; ICU: the split fit) and takes the largest over sensors, so an alarm does not say which sensor:
  alarm           does one sensor explain a part of the errors beyond healthy variation? Per sensor the length of a part's scaled errors that
                  its pattern explains, sqrt(|z|^2 - e_m^2) (the matched-subspace statistic, Scharf & Friedlander 1994)
  alarm_contrast  does one sensor stand out? VOUCH-2's own score with the gate open everywhere: the best single sensor's ratio of the second
                  smallest to (1 + its) leftover. Healthy world changes move many sensors, so no single sensor stands out, while they can
                  still leave a large explained length. Detection = either alarm, one cut for both (caf/exp/diag4_test.py)
  alarm_norm      the whole length |z| of each part, one tail for all sensors (the first alarm of 2026-12-24; blind to a fault that moves only
                  the few relations of one sensor among many: reported, not used)
  point           the sensor that stands out most (largest stand-out alarm under the method's rule) is the broken one
  why             for the part where a sensor stands out most: 0 the broken sensor leaves the least, 1 it fits (leftover <= tau) but another
                  sensor fits better (the patterns overlap), 2 it does not fit (leftover > tau: its pattern does not describe what the fault
                  did), 3 the part may not blame it (boundary rule)
  gate            the gate lets the broken sensor score (its score under the method's rule is above 0)

Agreement rules over the K left-out fits (`rules`); each blames sensor m at time t when its value passes the cut:
  all    every fit at the same moment (VOUCH; T1, proved at alpha)
  peak   every fit at some moment of the last H windows: the smallest over fits of each fit's largest score over the last H windows. A healthy
         run blamed this way has every fit's peak above c, which is the event T1 bounds, so it is proved at alpha too
  but1   all fits but one (second smallest)                              no proof
  med    half of the fits (median)                                       no proof
  one    one fit on all worlds, limit from the left-out peaks            no proof; Barber et al. (2021) show it can fail
  plus   jackknife+ share                                                proved at 2 alpha; at alpha / 2 it keeps alpha
  split  one fit on half the worlds, limit from the other half           proved at alpha (standard split conformal)
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from caf import bench, core

RULES = ("all", "peak", "but1", "med", "one", "plus")


def ev1(cal, x):
    """-log healthy tail of one column, exactly as core.Part.evidence."""
    return core.Part.evidence(SimpleNamespace(cal=[cal]), np.asarray(x, float)[:, None])[:, 0]


def evm(cals, x):
    """-log healthy tail per column (rows, M), exactly as core.Part.evidence."""
    return core.Part.evidence(SimpleNamespace(cal=cals), x)


class Diag(core.Vouch):
    def _fit(self, W):
        if self.opt.context:                                                # R4-B: its factors are not rebuilt here, so the scores would differ
            raise NotImplementedError("Diag gives core.Vouch's scores only without Options.context (R4-B)")
        fd, model, E = self.fd, self.fd.fit(W), []
        pair = self.__dict__.setdefault("_pair", {})                        # core.Vouch makes it only without a split
        for w in W:
            if not fd.refit:
                E.append(fd.errors(model, fd.data[w]))
                continue
            key = frozenset(x for x in W if x != w)
            if key not in pair:
                pair[key] = fd.fit(sorted(key))
            E.append(fd.errors(pair[key], fd.data[w]))
        f = core.Fit(fd, model, core.learn(fd, model, E, self.opt), self.opt)
        f.cal_ex, f.cal_ug, f.cal_norm = [], [], []
        for p in f.parts:                                                   # the alarms' healthy tails, from the windows the parts learn from
            X = [core.prepare(e[p.kind], p.n, p.kind in fd.onesided) for e in E]
            ok = [np.isfinite(x).any(-1).ravel() for x in X]
            A = [alarm_inputs(p, core.scaled(x, p.s), self.opt) for x in X]
            f.cal_ex.append([core.healthy_tail([a[1][o, m] for a, o in zip(A, ok)]) for m in range(fd.M)])
            f.cal_ug.append([core.healthy_tail([a[2][o, m] for a, o in zip(A, ok)]) for m in range(fd.M)])
            f.cal_norm.append(core.healthy_tail([a[0][o] for a, o in zip(A, ok)]))
        return f


def lengths(p, z):
    """Per window: the length of the scaled errors z (rows, P) and every single sensor's leftover (rows, M); a sensor the part may not
    blame leaves everything (inf)."""
    mem, U = p.sets[0]
    e = np.full((len(z), len(mem)), np.inf)
    for a in range(0, len(z), 4096):
        e[a:a + 4096] = np.where(p.may[None], core.leftovers(z[a:a + 4096], U, len(mem)), np.inf)
    return np.sqrt((z ** 2).sum(1)), e


def alarm_inputs(p, z, opt):
    """Whole length (rows,), explained length per sensor (rows, M), VOUCH's raw score with the gate open (rows, M), leftovers (rows, M)."""
    n, e = lengths(p, z)
    ex = np.sqrt(np.maximum(n[:, None] ** 2 - e ** 2, 0.0))
    return n, ex, p.raw(z, replace(opt, gate=False))[0], e


def look(f, batch, truth=None):
    """Score (N, T, M) of one fit, as Fit.score, and the alarms per sensor: explained (N, T, M), contrast (N, T, M), norm (N, T); with truth
    ((N,) broken sensor, -1 none) also point, gate, why (N, T) under this fit."""
    fd, opt = f.fd, f.opt
    R, raws, shape = fd.errors(f.model, batch), [], None
    ex = ug = norm = gate = top = why = None
    for p, cx, cu, cn in zip(f.parts, f.cal_ex, f.cal_ug, f.cal_norm):
        x = core.prepare(R[p.kind], p.n, p.kind in fd.onesided)
        z = core.scaled(x, p.s)
        shape = x.shape[:2]
        raw = p.raw(z, opt)[0]
        raws.append(raw)
        n, exl, u, e = alarm_inputs(p, z, opt)
        a, b, c = evm(cx, exl), evm(cu, u), ev1(cn, n)
        ex, ug, norm = (a, b, c) if ex is None else (ex + a, ug + b, norm + c)
        if truth is None:
            continue
        rows = len(z)
        if gate is None:
            tr = np.repeat(np.asarray(truth), shape[1])
            tc, r = np.where(tr >= 0, tr, 0), np.arange(rows)
            gate, top, why = np.zeros(rows, bool), np.full(rows, -np.inf), np.full(rows, -1, np.int8)
        best = e.argmin(1)
        gate |= raw[r, tc] > 0
        w = np.where(best == tc, 0, np.where(~p.may[tc], 3, np.where(e[r, tc] <= p.tau, 1, 2))).astype(np.int8)
        bm = b.max(1)
        up = bm > top
        top, why = np.where(up, bm, top), np.where(up, w, why)
    S = core.combine(f.parts, raws, opt).reshape(*shape, -1)
    S = core.cusum(S, f.parts[0].k) if opt.cusum else core.hold(S, opt.wait)
    A = core.hold(ex.reshape(*shape, -1), opt.wait)
    Ac = core.hold(ug.reshape(*shape, -1), opt.wait)
    An = core.hold(norm.reshape(*shape, 1), opt.wait)[..., 0]
    if truth is None:
        return S, A, Ac, An
    point = (ug.argmax(1) == tc) & (ug.max(1) > 0) & (tr >= 0)
    return S, A, Ac, An, point.reshape(shape), gate.reshape(shape), why.reshape(shape)


def running_max(X, H):
    """Largest value of the last H windows, along axis -2 of X (..., T, M)."""
    if H <= 1:
        return X
    pad = np.zeros(X.shape[:-2] + (H - 1, X.shape[-1]))
    return np.lib.stride_tricks.sliding_window_view(np.concatenate([pad, X], -2), H, axis=-2).max(-1)


def rules(v, batch, H, one=None, S=None):
    """{rule: (N, T, M)} for a non-split Diag; plus is the jackknife+ value to compare with -alpha (as core.Vouch.scores).
    one, S: v.one's score and every left-out fit's score, if already computed."""
    S = [f.score(batch) for f in v.fits] if S is None else S
    X = np.stack(S)
    n = 0
    for p, x in zip(v.peaks, S):
        n = n + (1 - np.searchsorted(np.sort(p), x, side="left") / len(p))
    return dict(all=X.min(0), peak=running_max(X, H).min(0), but1=np.partition(X, 1, 0)[1] if len(S) > 1 else X[0],
                med=np.median(X, 0), one=v.one.score(batch) if one is None else one, plus=-(1 + n) / (len(S) + 1))


def outcomes(S, cuts, broken, start, H):
    """bench.outcome for every cut at once. S (N, T, M), cuts (C,). Returns codes (C, N) int8 and delays (C, N) int16 (-1: no blame)."""
    N, T, _ = S.shape
    t = start[:, None] + np.arange(H)[None]
    Sh = np.take_along_axis(S, np.minimum(t, T - 1)[..., None], 1)
    Sh = np.where((t < T)[..., None], Sh, -np.inf)
    cm = np.maximum.accumulate(Sh.max(-1), 1)                               # first window over c = number of windows whose running max <= c
    i = (cm[None] <= cuts[:, None, None]).sum(-1)
    hit = i < H
    nm = (Sh[np.arange(N)[None], np.minimum(i, H - 1)] > cuts[:, None, None]) & hit[..., None]
    bad, good = (nm & ~broken).any(-1), (nm & broken).any(-1)
    code = np.where(~hit, 0, np.where(bad, 3, np.where(good & (nm == broken).all(-1), 2, 1)))
    return code.astype(np.int8), np.where(hit, i, -1).astype(np.int16)


def grid(peaks):
    """Cuts: those of bench.cut_grid first (so VOUCH's outcomes can be compared with the sweeps), then a finer grid of healthy peaks."""
    p = np.concatenate(peaks)
    g = [core.limit(peaks, a) for a in bench.ALPHAS] + list(np.quantile(p, np.linspace(.2, 1, 18))) + [p.max() * x for x in (1.1, 1.25, 1.5, 2, 3, 5)]
    return np.array(g + list(np.quantile(p, np.linspace(.5, 1, 51))))


def plus_grid():
    return np.array([-a - 1e-9 for a in bench.ALPHAS] + list(-np.linspace(.02, .6, 24)) + [-a / 2 - 1e-9 for a in bench.ALPHAS]
                    + list(-np.linspace(.005, .3, 60)))


def gather(X, start, H):
    """(N, H) values of X (N, T) in the fault's horizon [start, start + H), and which of them exist."""
    t = start[:, None] + np.arange(H)[None]
    ok = t < X.shape[1]
    return np.take_along_axis(X, np.minimum(t, X.shape[1] - 1), 1), ok
