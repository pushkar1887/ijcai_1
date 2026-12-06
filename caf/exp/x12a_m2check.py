"""X12a criterion-2 check: M = 2 isolation came out 0.57 at the calibrated scale (> 0.55 = chance + 0.05).
Candidate cause, identified before this run: the critic's Mondrian group ('the others' state') at M = 2 is computed
from all three IMUs, i.e. it uses the IMU outside the pair. This re-runs the X5 M = 2 rows (same models, same
replayed episodes) with groups computed inside the subset only, at c = 1 and at each fold's nested c*.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x12a_m2check.py
"""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))

import numpy as np  # noqa: E402

import x03_pamap2 as x3  # noqa: E402
import x04_unseen as x4  # noqa: E402
import x05_ladder as x5  # noqa: E402
import x12a_calib as x12  # noqa: E402
from caf import pipe  # noqa: E402
from caf.data.splits import load_json  # noqa: E402
from caf.decode.erase import erase_v3  # noqa: E402


def crit_subset(fold, sc, cal, S):
    """runner.detector_loge restricted to subset S, Mondrian groups from S only (same seeds per pair)."""
    M = fold["M"]
    g = pipe.others_state(sc["s"][:, S], sc["erased"][:, S])
    cg = pipe.others_state(cal["s"][:, S], cal["erased"][:, S])
    raw = -sc["critic_pair"]
    calp = fold["cal_critic"].reshape(-1, M, M)
    n, m = len(raw), len(S)
    out = np.full((n, m, m), np.nan)
    for a, b in itertools.permutations(range(m), 2):
        ca = calp[:, S[a], S[b]]
        ok_c, ok_t = ~np.isnan(ca), ~np.isnan(raw[:, S[a], S[b]])
        out[ok_t, a, b] = pipe.conformal_loge(raw[ok_t, S[a], S[b]][:, None], ca[ok_c][:, None], seed=1 + S[a] * M + S[b],
                                              groups=g[ok_t, a][:, None], cal_groups=cg[ok_c, a][:, None])[:, 0]
    out *= fold["temper"]["critic"][0]
    er = sc["erased"][:, S]
    blind = er | ((~er).sum(1, keepdims=True) - (~er) < 1)
    out[blind] = np.nan
    return out


def isolation(G, faults, starts, S):
    det = iso = n_al = n = 0
    for f in faults:
        if f.family != "mimic":
            continue
        n += 1
        j = S.index(f.sensor)
        a = np.searchsorted(starts, f.start)
        b = np.searchsorted(starts, f.end - x3.WIN, side="right")
        det += int(G[a:b, j].any())
        anyal = np.flatnonzero(G[a:b].any(-1))
        if anyal.size:
            n_al += 1
            t1 = a + anyal[0]
            iso += int(G[t1, j] and G[t1].sum() == 1)
    return det, n, iso, n_al


splits = load_json(x3.PROC / "splits.json")
raw = x3.load_streams(splits["all_ids"])
results = [json.loads(p.read_text()) for p in sorted((ROOT / "caf" / "results" / "x12a").glob("fold*.json"))]
sel = x12.select_c(results, x12.CRIT)
tot = {k: np.zeros(4) for k in ("c=1 all-IMU groups", "c=1 subset groups", "c* all-IMU groups", "c* subset groups")}
for fd in splits["folds"]:
    fold, streams = x4.get_fold(raw, fd, print)
    test, val = fd["test"][0], fd["val"][0]
    cal = x12.endo_calibrate(fold, streams, val)
    X, y = streams[test]["X"], streams[test]["y"]
    rng = np.random.default_rng(5000 + test)
    ch = pipe.sample_changes(y)
    ci = sel[test]
    for Msub in (1, 2, 3):
        for e, s_ in x5.CONFIGS[Msub]:
            for S in itertools.combinations(range(3), Msub):
                S = list(S)
                faults = x5.episode_faults(len(X), rng, ch, S, e, s_)
                if (Msub, e, s_) != (2, 1, 0):
                    continue                              # rng replayed; only the (2, 1, 0) rows are re-decoded
                d = x12.score_stream(fold, X, y, faults)
                fl = d["sc"]["flagged"][:, S].astype(float)
                for gname, cr in (("all-IMU groups", d["crit"][:, S][:, :, S]), ("subset groups", crit_subset(fold, d["sc"], cal, S))):
                    for cname, c in (("c=1", 1.0), ("c*", x12.GRID[ci])):
                        o = erase_v3(d["sc"]["s"][:, S][None], fold["A"], x12.H, prior=fold["nu"], alpha=pipe.ALPHA,
                                     beta=pipe.BETA, pi_exo=fl[None], use_z=False, pair_loge=c * cr[None])
                        tot[f"{cname} {gname}"] += isolation(o["Gamma"][0] >= x12.H, faults, d["starts"], S)
    print(f"fold {test} done")
L = ["X5 (M, e, s) = (2, 1, 0), pooled over 8 folds x 3 pairs x 8 episodes: detection and isolation (ties = failure)",
     "of the silent IMU. 'all-IMU groups' = X5/X12a as run; 'subset groups' = Mondrian groups from the pair only."]
for k, (det, n, iso, n_al) in tot.items():
    L.append(f"   {k:<22} detect {det / n:.2f} (n={int(n)})  isolate {iso / n_al if n_al else float('nan'):.2f} (n={int(n_al)} alarmed)")
txt = "\n".join(L)
print(txt)
(ROOT / "caf" / "results" / "x12a" / "m2_group_check.txt").write_text(txt, encoding="utf-8")
