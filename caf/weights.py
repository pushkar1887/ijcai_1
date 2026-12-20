"""Fusing one classifier per sensor (plan 5.6 use A, baselines W1 to W9 of plan 8.2).

logits (R, T, M, K) from frozen classifiers, one per sensor; every rule returns the fused class (R, T).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def logp(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def fuse(z, w):
    """Product of experts with weights w (R, T, M), divided by their sum."""
    w = w / np.maximum(w.sum(-1, keepdims=True), 1e-9)
    return (logp(z) * w[..., None]).sum(-2).argmax(-1)


def equal(z):
    return np.ones(z.shape[:-1])


def certainty(z):
    """W2: exp(-entropy)."""
    p = logp(z)
    return np.exp((np.exp(p) * p).sum(-1))


def energy(z):
    """W3, weight rule of QMF (Zhang et al. 2023): log-sum-exp of the logits / 10; the ranking loss acts in training (`RankHeads`)."""
    return np.maximum(np.logaddexp.reduce(z, -1) / 10, 1e-3)


def from_trust(r, w_min=0.25):
    """W8: trust as weight, never below w_min."""
    return np.maximum(r, w_min)


def removal(r):
    """W7: a sensor with less than half of its trust is out; if all are out, equal weights."""
    k = (r >= 0.5).astype(float)
    return np.where(k.sum(-1, keepdims=True) > 0, k, 1.0)


def known(broken):
    """W9: perfect knowledge, broken sensors out."""
    return removal((~broken).astype(float))


class Sagha:
    """W5 (Sagha et al. 2013): Mahalanobis distance between a sensor's class probabilities and the fused ones, per decided class,
    averaged over a short window; the worst sensor above its 99% training distance is dropped, then the rest is fused again."""

    def fit(self, z):
        p, f = np.exp(logp(z)), self._fused(z, np.ones(z.shape[:-1]))
        c, K = f.argmax(-1), z.shape[-1]
        d = (p - f[..., None, :]).reshape(-1, z.shape[-2], K)
        self.P = [np.linalg.pinv(np.cov(d[:, m].T) + 1e-3 * np.eye(K)) for m in range(z.shape[-2])]
        e = self._dist(p, f)
        self.lim = np.array([[np.quantile(e[c == k][:, m], .99) if (c == k).sum() > 20 else np.quantile(e[..., m], .99) for k in range(K)] for m in range(z.shape[-2])])
        return self

    @staticmethod
    def _fused(z, w):
        s = (logp(z) * (w / np.maximum(w.sum(-1, keepdims=True), 1e-9))[..., None]).sum(-2)
        return np.exp(logp(s))

    def _dist(self, p, f):
        d = p - f[..., None, :]
        return np.stack([np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", d[..., m, :], P, d[..., m, :]), 0)) for m, P in enumerate(self.P)], -1)

    def __call__(self, z):
        p, w = np.exp(logp(z)), np.ones(z.shape[:-1])
        for _ in range(z.shape[-2] - 1):
            f = self._fused(z, w)
            c = f.argmax(-1)
            e = self._dist(p, f)
            q = np.stack([e[..., m] / self.lim[m][c] for m in range(z.shape[-2])], -1) * w
            k = q.argmax(-1)
            out = (np.take_along_axis(q, k[..., None], -1)[..., 0] > 1) & (w.sum(-1) > 1)
            if not out.any():
                break
            w[out, k[out]] = 0.0
        return w


# ------------------------------------------------------------------------------------------------ small heads on window features
class Heads(nn.Module):
    """One small classifier per sensor on that sensor's window features, plus the confidence net of PDF."""

    def __init__(self, M, P, K, h=64):
        super().__init__()
        self.f = nn.ModuleList([nn.Sequential(nn.Linear(P, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU()) for _ in range(M)])
        self.c = nn.ModuleList([nn.Linear(h, K) for _ in range(M)])
        self.u = nn.ModuleList([nn.Sequential(nn.Linear(h, 2 * h), nn.Linear(2 * h, h), nn.Linear(h, 1), nn.Sigmoid()) for _ in range(M)])

    def forward(self, x):                                                   # (B, M, P)
        h = [f(x[:, m]) for m, f in enumerate(self.f)]
        return torch.stack([c(a) for c, a in zip(self.c, h)], 1), torch.cat([u(a.detach()) for u, a in zip(self.u, h)], 1)


def train_heads(X, y, w, K, mode="plain", seed=0, epochs=40, bad=None):
    """X (n, M, P) standardised features, y labels, w sample weights.
    mode: 'plain' each sensor alone; 'qmf' fused loss with energy weights and the ranking loss; 'pdf' fused loss and confidence nets;
    'broken' plain, but every batch has some sensors replaced by the broken copies in `bad` (same shape as X; W6)."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, y, w = (torch.tensor(np.asarray(a), device=dev) for a in (X.astype(np.float32), y.astype(np.int64), w.astype(np.float32)))
    B = None if bad is None else torch.tensor(bad.astype(np.float32), device=dev)
    net, n = Heads(X.shape[1], X.shape[2], K).to(dev), len(X)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    hist = torch.zeros(n, X.shape[1], device=dev)                           # QMF: accumulated loss of every sample per sensor
    for _ in range(epochs):
        o = torch.randperm(n, device=dev)
        for i in o.split(256):
            x = X[i]
            if mode == "broken":
                k = torch.rand(len(i), X.shape[1], device=dev) < 0.2
                x = torch.where(k[..., None], B[i], x)
            z, u = net(x)
            M = z.shape[1]
            ce = F.cross_entropy(z.reshape(-1, K), y[i].repeat_interleave(M), reduction="none").reshape(-1, M)
            loss = (ce.sum(1) * w[i]).mean()
            if mode == "qmf":
                e = torch.logsumexp(z, -1) / 10
                loss = loss + (F.cross_entropy((z * e[..., None].detach()).sum(1), y[i], reduction="none") * w[i]).mean()
                h = hist[i]
                t = torch.sign(h - h.roll(-1, 0))                           # higher accumulated loss must not get higher confidence
                g = (h - h.roll(-1, 0)).abs() / (h.max() + 1e-9)
                loss = loss + 0.1 * F.relu(t * (e - e.roll(-1, 0)) + g * (t != 0)).mean()
                hist[i] += ce.detach()
            if mode == "pdf":
                p = z.softmax(-1).gather(-1, y[i][:, None, None].expand(-1, M, 1))[..., 0].detach()      # true-class probability
                loss = loss + (u - p).abs().mean() + (F.cross_entropy((z * pdf_weights(u.detach(), z.detach())[..., None]).sum(1), y[i], reduction="none") * w[i]).mean()
            opt.zero_grad(), loss.backward(), opt.step()
    net.eval()

    def run(x):
        with torch.no_grad():
            q = [net(a) for a in torch.tensor(x.reshape(-1, *x.shape[-2:]).astype(np.float32), device=dev).split(8192)]
        return (torch.cat([a for a, _ in q]).cpu().numpy().astype(float).reshape(*x.shape[:-1], K),
                torch.cat([b for _, b in q]).cpu().numpy().astype(float).reshape(x.shape[:-1]))
    return run


def pdf_weights(u, z):
    """W4, weight rule of PDF (Cao et al. 2024): predicted true-class probability, plus the share the others leave, times the relative
    calibration by how far the prediction is from uniform; softmax over sensors."""
    if not isinstance(u, torch.Tensor):
        return pdf_weights(torch.tensor(u), torch.tensor(z)).numpy()
    lu = torch.log(u.clamp(1e-6, 1 - 1e-6))
    holo = (lu.sum(-1, keepdim=True) - lu) / (lu.sum(-1, keepdim=True) * (u.shape[-1] - 1))
    du = (z.softmax(-1) - 1 / z.shape[-1]).abs().mean(-1)
    rc = torch.clamp(du / (du.sum(-1, keepdim=True) - du).clamp_min(1e-9) * (u.shape[-1] - 1), max=1.0)
    return ((u + holo) * rc).softmax(-1)
