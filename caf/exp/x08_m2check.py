"""X8 post-hoc diagnostic for X8-7 (M = 2 isolation above chance). Same cached model, same fault seeds.

T3c: with M = 2 a *symmetric* agreement statistic cannot say which channel is faulty. The critic is not symmetric:
T(x^m, x^j) uses target m's bilinear form and its own conformal table, so a gauge that is atypical in itself
(level out of range, stuck, noisy) can raise its own direction more than its partner's. This script measures,
on the M = 2 subsets: (1) isolation by fault family; (2) the mean pairwise log e-value with the faulty group as the
TARGET vs as the PARTNER, over the faulty windows.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x08_m2check.py  -> caf/results/x08/m2_check.txt
"""
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import x08_tep as x8  # noqa: E402
from caf import pipe  # noqa: E402


def main():
    X, fault, run, onset = x8.load("train")
    ff = (fault == 0) & (run <= 40)
    mu = X[ff].reshape(-1, X.shape[-1]).mean(0)
    sd = X[ff].reshape(-1, X.shape[-1]).std(0) + 1e-6
    del X
    model = torch.load(x8.CACHE / "x08_main.pt", map_location="cuda", weights_only=False)
    X, fault, run, onset = x8.load("test")
    sel = ((fault == 0) & (run <= 50)) | ((fault > 0) & (run <= 10))
    G, fault, run = x8.to_groups((X[sel] - mu) / sd), fault[sel], run[sel]
    del X
    N, T = G.shape[:2]
    c = model["c"][x8.MAIN]
    iso = {f: [0, 0] for f in x8.FAMILIES}               # isolated, alarmed
    as_target, as_partner = [], []
    for k in range(x8.N_SCHED):
        Gf, masks, fams, grps = np.empty_like(G), np.empty((N, T, x8.M), bool), [], []
        for i in range(N):
            f = x8.draw_fault(np.random.default_rng([8000, int(fault[i]), int(run[i]), k]), T, onset)
            Gf[i], masks[i] = x8.apply_fault(G[i], f)
            fams.append(f["family"])
            grps.append(f["group"])
        Wf, starts = x8.windows(Gf)
        del Gf
        fw = np.stack([pipe.window_mask(masks[i], starts, x8.WIN) for i in range(N)])
        sf = x8.score(model, Wf)
        del Wf
        for S in itertools.combinations(range(x8.M), 2):
            sel_ = np.array([g in S for g in grps])
            sub = {key: sf[key][sel_] for key in ("s", "critic_pair", "groups")}
            d = {"critic": x8.crit_loge(model, sub, S)}
            a = x8.decode(model, sub, d, x8.MAIN, c, S=S)["Gamma"] >= x8.H
            for j, i in enumerate(np.flatnonzero(sel_)):
                m = S.index(grps[i])
                e = x8.episode(a[j], fw[i][:, list(S)])
                if e["alarmed"]:
                    iso[fams[i]][1] += 1
                    iso[fams[i]][0] += int(e["isolated"])
                on = fw[i][:, grps[i]]
                as_target.append(np.nanmean(d["critic"][j, on, m, 1 - m]))
                as_partner.append(np.nanmean(d["critic"][j, on, 1 - m, m]))
    L = ["X8 post-hoc M = 2 check (ERASE v3.1 critic, every pair containing the faulty group, both schedules)",
         "isolation by family (isolated / alarmed): " + "  ".join(
             f"{f} {v[0] / max(v[1], 1):.3f} ({v[0]}/{v[1]})" for f, v in iso.items()),
         f"mean tempered pairwise log e over faulty windows: faulty group as TARGET {np.nanmean(as_target):+.3f}, "
         f"as PARTNER {np.nanmean(as_partner):+.3f}  (n = {len(as_target)} pair-episodes)",
         f"share of pair-episodes where the target direction is larger: "
         f"{np.mean(np.array(as_target) > np.array(as_partner)):.3f}"]
    txt = "\n".join(L)
    (x8.OUT / "m2_check.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
