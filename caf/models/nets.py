"""Networks (plan §5.2). Encoder: 4 conv blocks (kernel 7; 32-64-64-128 channels; stride 2; GroupNorm;
GELU), global average pooling, 128-d. Head = encoder + linear softmax (E1). Critic (E2): one encoder per
sensor; channel m is scored against the mean of the other sensors' embeddings with a bilinear form,
T_m = f_m(x^m)^T W_m mean_{j != m} f_j(x^j) + b_m, trained as a binary logistic classifier of aligned vs
misaligned windows (not InfoNCE). With one negative per positive, logit = estimated PMI."""
from __future__ import annotations

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """pool="gap": global average pooling (shift-invariant; right for classification heads).
    pool="flat": flatten the last feature map and project to 128-d, which keeps timing and phase. The
    critic needs it: X2 found that a GAP critic cannot tell aligned from misaligned windows of the same
    class (AUROC 0.44-0.56), i.e. it ignores the physical latent the sensors share."""

    def __init__(self, in_ch, widths=(32, 64, 64, 128), k=7, pool="gap", L=256):
        super().__init__()
        layers, c = [], in_ch
        for w in widths:
            layers += [nn.Conv1d(c, w, k, stride=2, padding=k // 2), nn.GroupNorm(8, w), nn.GELU()]
            c = w
        self.net = nn.Sequential(*layers)
        self.pool = pool
        self.dim = c
        if pool == "flat":
            Lo = L
            for _ in widths:                   # conv (k = 7, stride 2, pad 3) gives ceil(L / 2)
                Lo = (Lo + 1) // 2
            self.proj = nn.Linear(c * Lo, c)   # = L // 16 when L is a multiple of 16 (X3-X7 models)

    def forward(self, x):                      # x (B, C, L) -> (B, 128)
        f = self.net(x)
        return f.mean(-1) if self.pool == "gap" else self.proj(f.flatten(1))


class Head(nn.Module):
    def __init__(self, in_ch, K):
        super().__init__()
        self.enc = Encoder(in_ch)
        self.fc = nn.Linear(self.enc.dim, K)

    def forward(self, x):
        return self.fc(self.enc(x))


class Critic(nn.Module):
    def __init__(self, in_chs, L=256, widths=(32, 64, 64, 128)):
        super().__init__()
        self.encs = nn.ModuleList([Encoder(c, widths=widths, pool="flat", L=L) for c in in_chs])
        d = self.encs[0].dim
        self.M = len(in_chs)
        self.W = nn.Parameter(torch.randn(self.M, d, d) * 0.01)
        self.b = nn.Parameter(torch.zeros(self.M))

    def embed(self, xs):                       # list of (B, C_m, L) -> (B, M, d)
        return torch.stack([e(x) for e, x in zip(self.encs, xs)], 1)

    def score(self, E_target, E_all, avail):
        """E_target (B, M, d): embedding used for channel m; E_all (B, M, d): aligned embeddings of all
        sensors; avail (B, M) float, 1 if the sensor is present. Returns logits (B, M)."""
        others = (E_all * avail[..., None]).sum(1, keepdim=True) - E_all * avail[..., None]
        n_o = (avail.sum(1, keepdim=True) - avail).clamp(min=1.0)
        others = others / n_o[..., None]
        return torch.einsum("bmd,mde,bme->bm", E_target, self.W, others) + self.b


class RegNet(nn.Module):
    """Same-encoder regression baseline (plan §U, Stage K): predict sensor m's window from the others'.
    One encoder per sensor (flatten pooling, as in the critic); the partners' embeddings are averaged over
    the available partners; a per-target MLP gives the mean of x^m (C_m, L), and with hetero=True also its
    log-variance. hetero=False is the Kullaa-style residual test; hetero=True its heteroscedastic version."""

    def __init__(self, in_chs, L=256, widths=(32, 64, 64, 128), hetero=False, hidden=256):
        super().__init__()
        self.encs = nn.ModuleList([Encoder(c, widths=widths, pool="flat", L=L) for c in in_chs])
        d = self.encs[0].dim
        self.M, self.L, self.in_chs, self.hetero = len(in_chs), L, list(in_chs), hetero
        self.trunk = nn.ModuleList([nn.Sequential(nn.Linear(d, hidden), nn.GELU()) for _ in in_chs])
        self.mu = nn.ModuleList([nn.Linear(hidden, c * L) for c in in_chs])
        self.lv = nn.ModuleList([nn.Linear(hidden, c * L) for c in in_chs]) if hetero else None

    def forward(self, xs, avail):
        """xs: list of (B, C_m, L); avail (B, M) float. Returns lists of (B, C_m, L): means, log-variances
        (None if not hetero). Target m's prediction never sees x^m."""
        E = torch.stack([e(x) for e, x in zip(self.encs, xs)], 1)
        w = avail[:, None, :] * (1.0 - torch.eye(self.M, device=E.device))[None]   # (B, target, partner)
        others = torch.einsum("bmj,bjd->bmd", w, E) / w.sum(-1, keepdim=True).clamp(min=1.0)
        mus, lvs = [], []
        for m in range(self.M):
            h = self.trunk[m](others[:, m])
            mus.append(self.mu[m](h).view(-1, self.in_chs[m], self.L))
            if self.hetero:
                lvs.append(self.lv[m](h).view(-1, self.in_chs[m], self.L).clamp(-8.0, 8.0))
        return mus, (lvs if self.hetero else None)


class ReconMLP(nn.Module):
    """Cross-modal reconstruction baseline: predict sensor m's feature vector from the other sensors'."""

    def __init__(self, n_feat, M, hidden=128):
        super().__init__()
        self.M = M
        self.nets = nn.ModuleList([nn.Sequential(nn.Linear(n_feat * (M - 1), hidden), nn.GELU(),
                                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_feat))
                                   for _ in range(M)])

    def forward(self, F):                      # F (B, M, n_feat) -> predictions (B, M, n_feat)
        outs = []
        for m in range(self.M):
            idx = [j for j in range(self.M) if j != m]
            outs.append(self.nets[m](F[:, idx].reshape(len(F), -1)))
        return torch.stack(outs, 1)
