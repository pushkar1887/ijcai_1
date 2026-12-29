"""E3 (plan 5.8 and 10): a detector in place of step 1. A field object as caf/core.py asks for (kind "det"): the detector's errors and, for
every sensor, what that sensor alone can do to them (its patterns). Steps 2 to 5 of VOUCH then run unchanged on top.

    pca, reg   B3 / B4 (caf/baselines/classic.Reconstruct, fitted exactly as there): r = R z, z the features standardized as in
               classic.pooled; R = Phi for B3 (its residual projector) and Phi^(1/2) for B4 (Phi the inverse covariance). Sensor m's patterns
               are the columns of R for m's features, so the distance of r to their span is the detector's own index after removing m
               (Dunia & Qin 1998; Kullaa 2011). Symmetric R: r = z R.
    ae, gdn    B5 / B6 (caf/baselines/learned): their own error per signal before each sensor's largest is taken (mean per base window, as
               learned.to_windows), one-sided; every signal belongs to its sensor (fd.raw_owner), so the patterns are those of an inside kind.
               For GDN a fault also moves the forecasts of the neighbours; only its own signals count, as GDN itself names the sensor whose
               signal has the largest error.
group (learned detectors only): {world: group}. A fit asked for "every world but w" gets "every world but w's group", one fit per group,
so that one fit per left-out world (VOUCH's rule) costs a fit per group (E3: E1's 4 groups of the learned baselines). Such a fit never saw w.
"""
from __future__ import annotations

import numpy as np

from caf import core

LINEAR, LEARNED = ("pca", "reg"), ("ae", "gdn")


class _FlatCache:
    """The base field, with flat() kept for its training batches: classic.pooled recomputes them for every fit (E3 needs one fit per world
    left out and per pair). Everything else is the base field's."""

    def __init__(self, base):
        self._b, self._c = base, {}

    def __getattr__(self, a):
        return getattr(self._b, a)

    def flat(self, b):
        if any(b is d for d in self._b.data.values()):
            if id(b) not in self._c:
                self._c[id(b)] = self._b.flat(b)
            return self._c[id(b)]
        return self._b.flat(b)


class DetectorField:
    kinds = ("det",)

    def __init__(self, base, det, seed=0, group=None):
        if det not in LINEAR + LEARNED:
            raise ValueError(det)
        self.base, self.det, self.M, self.data = base, det, base.M, base.data
        self.learned = det in LEARNED
        self.onesided = ("det",) if self.learned else ()
        self.floor = {"det": 0.02 if self.learned else 1e-6}               # as the wearable field: inside 0.02, between 1e-6
        may = getattr(base, "may", {}) or {}
        # The boundary rule of the between relations fits B3 and B4, whose errors relate sensors. B5's and B6's errors are each signal's own
        # (an inside kind), which VOUCH's boundary rule never restricts (plan 5.14, step 0a; plan 15, row 31: before, on the plant the 7
        # boundary sensors could never be named by VOUCH around B5 or B6).
        self.may = {"det": np.asarray(may["between"], bool)} if "between" in may and not self.learned else {}
        self.refit = not self.learned                                       # learned: scales from the errors of each fit's own worlds
        self.group = dict(group or {})
        if self.group and not self.learned:
            raise ValueError("groups are for the learned detectors only")
        self.cache, self._mb, self._memo = {}, None, {}
        if self.learned:
            from caf.baselines import learned as ln
            self.ln = ln
            self.model_cls = ln.UnivarAE if det == "ae" else ln.GDN
            self.seed = seed
            self.cols = np.flatnonzero(np.asarray(base.raw_owner) >= 0)
            self.owner = np.asarray(base.raw_owner)[self.cols]
        else:
            from caf.baselines.classic import Reconstruct
            self.rec, self._fc = Reconstruct(det), _FlatCache(base)
            self.owner = np.asarray(base.owner)

    # ---- fits
    def key(self, W):
        key = tuple(sorted(W))
        if self.group:
            full = set(self.group)
            miss = full - set(key)
            if set(key) <= full and len(miss) == 1:
                g = self.group[next(iter(miss))]
                key = tuple(sorted(w for w in full if self.group[w] != g))
        return key

    def fit(self, W):
        key = self.key(W)
        if key not in self.cache:
            self.cache[key] = self._fit(list(key))
        return self.cache[key]

    def _fit(self, W):
        if self.learned:
            net = self.model_cls(self.seed)
            return dict(net=net, m=net.fit(self.base, W))
        m = self.rec.fit(self._fc, W)
        Phi = (m["Phi"] + m["Phi"].T) / 2
        if self.det == "pca":
            R = Phi
        else:
            d, V = np.linalg.eigh(Phi)
            R = (V * np.sqrt(np.maximum(d, 0.0))) @ V.T
        return dict(m=m, R=R)

    # ---- errors and patterns
    def per_signal(self, model, b):
        """Learned detectors: (N, T, C) the detector's own per-signal score per base window, before each sensor's largest."""
        ln, net, m = self.ln, model["net"], model["m"]
        import torch
        r = torch.tensor(np.nan_to_num(b["raw"]), dtype=torch.float32, device=ln.DEV)
        if self.det == "ae":
            e = np.maximum((ln.moving(net._err(m[0], r), 10) - m[1]) / m[2], 0)
        else:
            e = np.maximum(ln.moving((net._err(m[0], r) - m[1]) / m[2], 4), 0)
        fd = self.base
        N, S, C = e.shape
        return e[:, : S // fd.spw * fd.spw].reshape(N, -1, fd.spw, C).mean(2)[:, fd.skip:]

    def score(self, model, b):
        """The detector's own score per sensor (N, T, M), exactly as its class gives it (for the detector alone, E3 arms 1 and 2)."""
        if self.learned:
            return model["net"].score(self.base, model["m"], b)
        return self.rec.score(self.base, model["m"], b)

    def _errors(self, model, b):
        if self.learned:
            x = self.per_signal(model, b)[..., self.cols]
        else:
            m = model["m"]
            x = np.nan_to_num((self.base.flat(b) - m["mu"]) / m["sd"]) @ model["R"]       # missing readings 0, as the detector itself
        return np.where(b["ok"][..., None], x, np.nan) if "ok" in b else x            # ICU batches judge every alarm window

    def errors(self, model, b):
        if self._mb is not b:                                               # the same batch under the fits of one model: compute once
            self._mb, self._memo = b, {}
        k = id(model)
        if k not in self._memo:
            self._memo[k] = (model, {"det": self._errors(model, b)})
        return self._memo[k][1]

    def patterns(self, model):
        r = int(np.bincount(self.owner[self.owner >= 0], minlength=self.M).max())
        P = len(self.owner)
        S = np.zeros((self.M, P, r))
        for a in range(self.M):
            i = np.flatnonzero(self.owner == a)
            if self.learned:
                S[a, i, np.arange(len(i))] = 1.0
            else:
                S[a, :, : len(i)] = model["R"][:, i]
        return {"det": S}


class RawDetector:
    """The detector alone (E3 arms 1 and 2), on the same fits as VOUCH around it: its own score per sensor as bench.Method gives it (windows
    nobody may judge 0, then the wait). Use "own": its own threshold (B3, B4: their 99% control limit, score > 1; B5, B6: the 99% quantile of
    the score's largest sensor over the healthy windows of the fit's worlds, pooled, every world the same weight). Use "lim": the limit from
    left-out peaks (non-split: each world's peak under the fit without it, as E1 gave every baseline; split: the second half's peaks under the
    first half's fit, as VOUCH's split version)."""

    def __init__(self, fdD, worlds, wait, split=False):
        self.fd, self.wait, W = fdD, wait, list(worlds)
        if split:
            a, b = W[: len(W) // 2], W[len(W) // 2:]
            self.one, W_own = fdD.fit(a), a
            self.peaks = [self._s(self.one, fdD.data[w]).max((1, 2)) for w in b]
        else:
            self.one, W_own = fdD.fit(W), W
            self.peaks = [self._s(fdD.fit([x for x in W if x != w]), fdD.data[w]).max((1, 2)) for w in W]
        if fdD.learned:
            S = [self._s(self.one, fdD.data[w]) for w in W_own]
            self.own = core.pooled_quantile([s.max(-1)[fdD.data[w]["ok"]] for s, w in zip(S, W_own)], 0.99)
        else:
            self.own = 1.0
        self.uses = ("own", "lim")

    def _s(self, model, b):
        s = self.fd.score(model, b)
        if "ok" in b:
            s = np.where(b["ok"][..., None], s, 0.0)
        return core.hold(s, self.wait)

    def scores(self, b):
        s = self._s(self.one, b)
        return {"own": s, "lim": s}

    def cut(self, alpha, use):
        return self.own if use == "own" else core.limit(self.peaks, alpha)


class Vouch(core.Vouch):
    """core.Vouch unchanged; only the split version may now refit (core's split version never needed it: its ICU field has refit False)."""

    def __init__(self, *a, **k):
        self._pair = {}
        super().__init__(*a, **k)


class VouchAround:
    """E3 arm 3: steps 2 to 5 of VOUCH on a detector field; rule "all" (every fit must agree), ICU: the split version ("one")."""

    def __init__(self, fdD, worlds, opt, split=False):
        self.v = Vouch(fdD, worlds, opt, split)
        self.uses = ("one",) if split else ("all",)
        self.peaks = self.v.peaks

    def scores(self, b):
        return self.v.scores(b, self.uses)

    def cut(self, alpha, use):
        return self.v.cut(alpha, use)


# ---------------------------------------------------------------------------------------------- round 5 (plan 5.14), E3 line
class FitCache:
    """The base field with its fits kept by their worlds, so every arm of one fold (the wrapper with checks around each detector, and the
    controls without a detector) uses the same base fits. Everything else is the base field's."""

    def __init__(self, base):
        self._b, self._c = base, {}

    def __getattr__(self, a):
        return getattr(self._b, a)

    def fit(self, W):
        key = tuple(sorted(W))
        if key not in self._c:
            self._c[key] = self._b.fit(list(key))
        return self._c[key]


class WithChecks:
    """VOUCH around a detector with some of the base field's own kinds as further parts (round 5, plan 5.14): VOUCH's inside checks
    (wearables "inside", ICU "inside", plant "floor" and "shape") and, if asked, the copy kind. They enter the same evidence sum, explaining
    set and limit as the detector's kind "det". A model is the pair (detector model, base model). Refits follow the detector (fdD.refit):
    the learned detectors take every part's scales from the errors of each fit's own worlds, as E3 did for "det"."""

    def __init__(self, fdD, own, base=None):
        b = fdD.base if base is None else base
        miss = [k for k in own if k not in b.kinds]
        if miss:
            raise ValueError(f"the base field has no kinds {miss} (copy: does the bench compute the copy numbers?)")
        self.det, self.base, self.own = fdD, b, tuple(own)
        self.kinds = ("det",) + self.own
        self.M, self.data, self.refit, self.learned = fdD.M, fdD.data, fdD.refit, fdD.learned
        self.onesided = tuple(fdD.onesided) + tuple(k for k in self.own if k in b.onesided)
        self.floor = {**{k: v for k, v in b.floor.items() if k in self.own}, **fdD.floor}
        bm = getattr(b, "may", {}) or {}
        self.may = {**{k: np.asarray(bm[k], bool) for k in self.own if k in bm}, **fdD.may}
        self.common = tuple(k for k in getattr(b, "common", ()) if k in self.own)

    def fit(self, W):
        return self.det.fit(W), self.base.fit(W)

    def errors(self, model, b):
        out = dict(self.det.errors(model[0], b))
        e = self.base.errors(model[1], b)
        out.update({k: e[k] for k in self.own})
        return out

    def patterns(self, model):
        out = dict(self.det.patterns(model[0]))
        p = self.base.patterns(model[1])
        out.update({k: p[k] for k in self.own})
        return out
