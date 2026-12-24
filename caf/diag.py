"""Round 4, step 1 (plan 5.12): where VOUCH loses a fault, stage by stage. A diagnosis only: nothing here changes the method.

`Diag` is core.Vouch with two additions that do not touch its scores (its "all", "plus" and "one" scores are those of core.Vouch, bit for
bit): every left-out fit is kept apart, so other agreement rules can be scored on the same fits, and an attribution-free alarm is learned
from the same healthy windows as the parts.

Per window of a case, under one fit (`look`):
  alarm  does anything look wrong? Each part's scaled errors as one length, -log of its healthy tail (as the parts' evidence in VOUCH-2),
         added over parts and held for `wait` windows like the score. No sensor is named.
  point  do the abnormal relations point at the broken sensor? Each part votes, with its alarm evidence, for the single sensor that leaves
         the least of its errors; the broken sensor must get the most votes.
  why    for the part with the largest alarm: 0 the broken sensor leaves the least, 1 it fits (leftover <= tau) but another sensor fits
         better (the patterns overlap), 2 it does not fit (leftover > tau: its pattern does not describe what the fault did), 3 the part may
         not blame it (boundary rule) or has no pattern for it.
  gate   the gate lets the broken sensor score in at least one part.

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

from types import SimpleNamespace

import numpy as np

from caf import bench, core

RULES = ("all", "peak", "but1", "med", "one", "plus")


def ev1(cal, x):
    """-log healthy tail of one column, exactly as core.Part.evidence."""
    return core.Part.evidence(SimpleNamespace(cal=[cal]), np.asarray(x, float)[:, None])[:, 0]


class Diag(core.Vouch):
    def _fit(self, W):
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
        f.alarm = []
        for p in f.parts:                                                   # the alarm's healthy tail, from the windows the parts learn from
            X = [core.prepare(e[p.kind], p.n, p.kind in fd.onesided) for e in E]
            ok = [np.isfinite(x).any(-1).ravel() for x in X]
            nz = [np.sqrt((core.scaled(x, p.s) ** 2).sum(1)) for x in X]
            f.alarm.append(core.healthy_tail([v[o] for v, o in zip(nz, ok)]))
        return f


def look(f, batch, truth=None):
    """Score (N, T, M) of one fit, as Fit.score, and the alarm (N, T); with truth ((N,) broken sensor, -1 none) also point, gate, why (N, T)."""
    fd, opt = f.fd, f.opt
    R, raws, shape = fd.errors(f.model, batch), [], None
    alarm = vote = gate = top = why = None
    for p, cal in zip(f.parts, f.alarm):
        x = core.prepare(R[p.kind], p.n, p.kind in fd.onesided)
        z = core.scaled(x, p.s)
        shape = x.shape[:2]
        raw = p.raw(z, opt)[0]
        raws.append(raw)
        a = ev1(cal, np.sqrt((z ** 2).sum(1)))
        alarm = a if alarm is None else alarm + a
        if truth is None:
            continue
        n, M = len(z), raw.shape[1]
        if vote is None:
            tr = np.repeat(np.asarray(truth), shape[1])
            tc, r = np.where(tr >= 0, tr, 0), np.arange(n)
            vote, gate, top, why = np.zeros((n, M)), np.zeros(n, bool), np.full(n, -np.inf), np.full(n, -1, np.int8)
        mem, U = p.sets[0]
        e = np.where(p.may[None], core.leftovers(z, U, len(mem)), np.inf)
        best = e.argmin(1)
        vote[r, best] += a
        gate |= raw[r, tc] > 0
        w = np.where(best == tc, 0, np.where(~p.may[tc], 3, np.where(e[r, tc] <= p.tau, 1, 2))).astype(np.int8)
        up = a > top
        top, why = np.where(up, a, top), np.where(up, w, why)
    S = core.combine(f.parts, raws, opt).reshape(*shape, -1)
    S = core.cusum(S, f.parts[0].k) if opt.cusum else core.hold(S, opt.wait)
    A = core.hold(alarm.reshape(*shape, 1), opt.wait)[..., 0]
    if truth is None:
        return S, A
    point = (vote.argmax(1) == tc) & (tr >= 0)
    return S, A, point.reshape(shape), gate.reshape(shape), why.reshape(shape)


def running_max(X, H):
    """Largest value of the last H windows, along axis -2 of X (..., T, M)."""
    if H <= 1:
        return X
    pad = np.zeros(X.shape[:-2] + (H - 1, X.shape[-1]))
    return np.lib.stride_tricks.sliding_window_view(np.concatenate([pad, X], -2), H, axis=-2).max(-1)


def rules(v, batch, H, one=None):
    """{rule: (N, T, M)} for a non-split Diag; plus is the jackknife+ value to compare with -alpha (as core.Vouch.scores).
    one: v.one's score if already computed."""
    S = [f.score(batch) for f in v.fits]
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
