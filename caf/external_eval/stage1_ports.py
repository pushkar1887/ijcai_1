"""Stage 1 (plan 8.3 point 5 and 7.3 rule 7): our ports against the ORIGINAL public code, on GitHub runners only.

python -I caf/external_eval/stage1_ports.py faults <SensorFault-Bench dir>
python -I caf/external_eval/stage1_ports.py uae <mvts-ano-eval dir>
python -I caf/external_eval/stage1_ports.py gdn <GDN dir>
Prints one line per check and exits with 1 if any differs.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
bad = 0


def check(name, a, b, tol=1e-5):
    global bad
    d = float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())
    ok = d <= tol
    bad += not ok
    print(f"{'ok  ' if ok else 'BAD '} {name}: largest difference {d:.2e}", flush=True)


def faults(src):
    sys.path.insert(0, src)
    from data import perturbations as P

    from caf.data import faults as F
    X = torch.randn((200, 4), generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    y, cont = torch.zeros(1), [0, 1, 2, 3]

    def theirs(op, sev, X=X):
        g = torch.Generator().manual_seed(7)
        out, _, ch = op(X, y, sev, g, cont, [], channel_count_mode="severity", channel_count_value=None)
        return out.numpy(), ch

    def ours(ch, **f):
        out = X.numpy().copy()
        out[f["a"]:f["b"], ch] = F.segment(X.numpy()[:, ch], dict(dict(seed=0, size="large", fs=1.0), **f))
        return out

    for s in (.25, .5, 1.0):
        z, c = theirs(P.Drift(0.1), s)
        check(f"F1 bias, severity {s}", z, ours(c, name="bias", a=0, b=200, d=.75 * s))
        z, c = theirs(P.Attenuation(0.1), s)
        check(f"F3 gain below 1, severity {s}", z, ours(c, name="gain", a=0, b=200, k=1 - .75 * s))
        z, c = theirs(P.Scaling(0.1), s)
        check(f"F3 gain above 1, severity {s}", z, ours(c, name="gain", a=0, b=200, k=1 + s))
        z, c = theirs(P.TrimmingConstant(0.5), s)
        q = [k for k in range(4) if not np.allclose(z[:, k], X[:, k])]
        check(f"F7 clipping, severity {s}", z, ours(q, name="clip", a=0, b=200, k=3 - 2 * s) if q else X.numpy())
        z, c = theirs(P.LinearDrift(0.1), s)
        d = z - X.numpy()
        check(f"F2 drift is a line to the same end value, severity {s}", d[-1, c], ours(c, name="drift", a=0, b=200, d=s, ramp=200)[-1, c] - X.numpy()[-1, c], 1e-2)
        z, c = theirs(P.Spike(0.1), s)
        d = z - X.numpy()
        e = ours(c, name="spike", a=0, b=200, h=7.5 * s, win=200) - X.numpy()
        check(f"F6 spike: one sample, same height, severity {s}", [np.count_nonzero(d[:, c]), np.abs(d).max()], [np.count_nonzero(e[:, c]), np.abs(e).max()])
        z, c = theirs(P.StuckSensor(0.1), s)
        k = c[0]
        t = np.flatnonzero(z[:, k] != X.numpy()[:, k])
        if len(t):
            a, b = int(t[0]), int(t[-1]) + 1
            check(f"F5 stuck at the last good value, severity {s}", z[:, [k]], ours([k], name="stuck", a=a, b=b)[:, [k]])
        z, c = theirs(P.Noise(0.1), s, X.float())
        sd = (z - X.numpy())[:, c].std()
        e = (ours(c, name="noise", a=0, b=200, k=s) - X.numpy())[:, c].std()
        check(f"F4 noise: same spread within 25%, severity {s}", sd / s, e / s, .25)


def uae(src):
    import types
    from unittest.mock import MagicMock
    sys.path.insert(0, src)
    for n in ("GPUtil", "tensorflow", "tensorflow.python", "tensorflow.python.client"):           # imported by the file, not used by the class
        sys.modules[n] = MagicMock()
    for n in ("src", "src.algorithms"):                                     # skip the package's __init__, which loads every other model
        m = types.ModuleType(n)
        m.__path__ = [str(Path(src) / n.replace(".", "/"))]
        sys.modules[n] = m
    from src.algorithms.autoencoder import AutoEncoderModule

    from caf.baselines.learned import PerChannel
    net, x = PerChannel(3), torch.randn(3, 8, 30)
    for c in range(3):
        m = AutoEncoderModule(1, 30, 5, seed=c, gpu=None)
        lin = [l for l in list(m._encoder) + list(m._decoder) if isinstance(l, torch.nn.Linear)]
        assert [l.weight.shape[::-1] for l in lin] == [w.shape[1:] for w in net.w], "layer sizes"
        with torch.no_grad():
            for i, l in enumerate(lin):
                net.w[i][c], net.b[i][c, 0] = l.weight.T, l.bias
            check(f"B5 autoencoder, signal {c}", m(x[c][..., None]).reshape(8, 30).numpy(), net(x)[c].numpy())


def gdn(src):
    sys.path.insert(0, src)
    from models.GDN import GDN as Theirs

    from caf.baselines.learned import GDNnet
    N, k = 12, 5
    full = torch.tensor([[i for i in range(N) for j in range(N) if i != j], [j for i in range(N) for j in range(N) if i != j]])
    torch.manual_seed(0)
    a, b = Theirs([full], N, dim=64, input_dim=5, out_layer_num=1, topk=k), GDNnet(N, 5, 64, k)
    g = a.gnn_layers[0]
    with torch.no_grad():
        for p in (g.gnn.att_em_i, g.gnn.att_em_j, g.gnn.bias):
            p.normal_(0, .3)
        b.emb.weight.copy_(a.embedding.weight), b.lin.weight.copy_(g.gnn.lin.weight)
        for mine, t in ((b.ai, g.gnn.att_i), (b.aj, g.gnn.att_j), (b.ei, g.gnn.att_em_i), (b.ej, g.gnn.att_em_j), (b.bias, g.gnn.bias)):
            mine.copy_(t.reshape(1, -1))
        b.out.weight.copy_(a.out_layer.mlp[0].weight), b.out.bias.copy_(a.out_layer.mlp[0].bias)
    x = torch.randn(32, N, 5)
    a.train(), b.train()
    a.dp.p = 0.0
    import torch.nn.functional as F
    drop, F.dropout = F.dropout, lambda z, p=.5, training=True, inplace=False: z
    ya, yb = a(x, full), b(x)
    check("B6 GDN, training mode (batch statistics)", ya.detach().numpy(), yb.detach().numpy(), 1e-4)
    a.eval(), b.eval()
    check("B6 GDN, test mode", a(x, full).detach().numpy(), b(x).detach().numpy(), 1e-4)
    F.dropout = drop


{"faults": faults, "uae": uae, "gdn": gdn}[sys.argv[1]](sys.argv[2])
sys.exit(bool(bad))
