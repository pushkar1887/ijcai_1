"""X12a (revised; plan "X12a revised, plus revisions X3-R1 and X4-R1", registered 2026-12-06).

Cross-subject calibration of the learned detectors by nested LOSO, and the revisions it enables:
  X3-R1  the main table with every learned detector at its calibrated scale;
  X4-R1  label-free endogenous checks (log SD, log mean |diff|; two-sided Mondrian conformal e-values against
         the clean validation half; no fault labels), averaged with the critic;
  X5     the ladder cells at the calibrated scale.

Knob: one scalar c <= 1 multiplies a detector's tempered per-step log e-values. Jensen: E[e^{cL}] <= E[e^L]^c <= 1,
so it stays an e-value under the calibration law; c only removes evidence. h, alpha, beta stay fixed.
Selection (validity only, never accuracy): c*(-k) = the largest c in GRID whose clean alarm rate, pooled over the
OTHER folds' clean X3 test streams, is <= the bound e^-h per step (2.81 per IMU-hour).

Same cached fold models as X4/X5; the X3, X4 and X5 fault schedules are replayed with the same generators in the
same order, so c = 1 reproduces X4 and X5 (reproduction checks in the summary). X3 trained its own models, so
X3 at c = 1 matches only approximately.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x12a_calib.py [--folds 101] [--summary]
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
sys.path.insert(0, str(ROOT / "caf" / "exp"))

import numpy as np  # noqa: E402

import runner  # noqa: E402
import x03_pamap2 as x3  # noqa: E402
import x04_unseen as x4  # noqa: E402
import x05_ladder as x5  # noqa: E402
from caf import pipe  # noqa: E402
from caf.data import inject  # noqa: E402
from caf.data.splits import load_json  # noqa: E402
from caf.decode import hmm  # noqa: E402
from caf.decode.erase import DEFER_INCONSISTENT, decide, erase_v3  # noqa: E402

OUT = ROOT / "caf" / "results" / "x12a"
GRID = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)
H = x3.H
BOUND = 3600.0 / (x3.HOP / x3.FS) * math.exp(-H)          # alarms per IMU-hour allowed at h = log 1000 (2.81)
CRIT, ENDO, RECON = "ERASE v3 (critic)", "ERASE v3 (critic+endo)", "Recon-FD (same decoder)"
CRIT31, ENDO31 = "ERASE v3.1 (critic)", "ERASE v3.1 (critic+endo 0.8/0.2)"
SPECS = {CRIT: dict(pair=True), ENDO: dict(pair=True, extra="endo"), RECON: dict(extra="rec"),
         CRIT31: dict(pair=True, explain=True), ENDO31: dict(pair=True, extra="endo", explain=True, w=0.2)}
# --v31 (plan "ERASE v3.1", registered 2026-12-06): new output folder; every critic variant, v3 included, uses
# Mondrian groups from inside the sensor subset (X5 M = 2 bug fix), so v3.1 - v3 isolates explaining away.
MODES = {"v3": dict(out="x12a", variants=(CRIT, ENDO, RECON), subset_groups=False),
         "v31": dict(out="x12b", variants=(CRIT, CRIT31, ENDO31, RECON), subset_groups=True)}
VARIANTS = MODES["v3"]["variants"]
SUBSET_GROUPS = False
NAN = float("nan")


def pair_variants():
    return [v for v in VARIANTS if SPECS[v].get("pair")]


# --------------------------------------------------------------------------- endogenous label-free checks
def endo_stats(W):
    """Per window and sensor: log SD and log mean |diff| (averaged over the sensor's signals). (n, M, 2)"""
    sd = np.log(W.std(-1).mean(-1) + 1e-6)
    mad = np.log(np.abs(np.diff(W, axis=-1)).mean(-1).mean(-1) + 1e-6)
    return np.stack([sd, mad], -1)


def endo_calibrate(fold, streams, val):
    """Calibration table from the clean second half of the validation subject (the same windows fit_fold used)."""
    W, nanfrac, _, _ = runner.stream_windows(streams[val]["X"], streams[val]["y"], x3.WIN, x3.HOP)
    half = len(W) // 2
    W, nanfrac = W[half:], nanfrac[half:]
    ok = (nanfrac <= 0.2).all(1)
    sc = runner.score_windows(fold, W, nanfrac)
    cal = {"F": endo_stats(W)[ok], "s": sc["s"][ok], "erased": sc["erased"][ok], "temper": (1.0, 0.0)}
    cal["group_agree"] = float((sc["groups"][ok] == fold["cal_groups"]).mean())   # self-check vs fit_fold
    d = {"F": endo_stats(W)[ok], "sc": {"s": sc["s"][ok], "erased": sc["erased"][ok]}}
    cal["temper"] = pipe.temper_factor(endo_for(d, cal, range(fold["M"])))       # in-sample, as fit_fold does
    return cal


def endo_for(d, cal, S):
    """Tempered log e-values of the endogenous checks on sensor subset S. Mondrian groups come from the subset's
    own other sensors (M = 1: one pooled group), so no sensor outside S leaks in. Four one-sided e-values (two
    statistics x two sides) are averaged, which is valid without independence."""
    S = list(S)
    sc = d["sc"]
    g = pipe.others_state(sc["s"][:, S], sc["erased"][:, S])
    cg = pipe.others_state(cal["s"][:, S], cal["erased"][:, S])
    F, cF = d["F"][:, S], cal["F"][:, S]
    es = [pipe.conformal_loge(sg * F[..., j], sg * cF[..., j], seed=20 + 2 * j + k, groups=g, cal_groups=cg)
          for j in range(F.shape[-1]) for k, sg in enumerate((1.0, -1.0))]
    le = (np.logaddexp.reduce(np.stack(es), axis=0) - math.log(len(es))) * cal["temper"][0]
    le[sc["erased"][:, S]] = 0.0
    return le


# ------------------------------------------------------------------------------------- scoring / decoding
def score_stream(fold, X, y, faults):
    if faults:
        Xf, mask = inject.inject(X, faults)
    else:
        Xf, mask = X, np.zeros(X.shape[:2], bool)
    W, nanfrac, starts, lab = runner.stream_windows(Xf, y, x3.WIN, x3.HOP)
    sc = runner.score_windows(fold, W, nanfrac)
    crit, rec = runner.detector_loge(fold, sc)
    return dict(starts=starts, lab=lab, fw=pipe.window_mask(mask, starts, x3.WIN), sc=sc, crit=crit, rec=rec,
                F=endo_stats(W))


def crit_subset(fold, sc, cal, S):
    """runner.detector_loge restricted to subset S with Mondrian groups from S only (same seeds per pair)."""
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
        out[ok_t, a, b] = pipe.conformal_loge(raw[ok_t, S[a], S[b]][:, None], ca[ok_c][:, None],
                                              seed=1 + S[a] * M + S[b], groups=g[ok_t, a][:, None],
                                              cal_groups=cg[ok_c, a][:, None])[:, 0]
    out *= fold["temper"]["critic"][0]
    er = sc["erased"][:, S]
    blind = er | ((~er).sum(1, keepdims=True) - (~er) < 1)
    out[blind] = np.nan
    return out


def decode_grid(fold, d, variant, S=None, endo=None, crit=None):
    """ERASE decode of one variant for every c in GRID at once (batch axis = c)."""
    sc = d["sc"]
    S = list(range(sc["s"].shape[1])) if S is None else list(S)
    s, fl = sc["s"][:, S], sc["flagged"][:, S].astype(float)
    c = np.asarray(GRID)
    spec = SPECS[variant]
    kw = {}
    if spec.get("pair"):
        cr = d["crit"][:, S][:, :, S] if crit is None else crit
        kw["pair_loge"] = c[:, None, None, None] * cr[None]
        kw["explain_away"] = spec.get("explain", False)
    if spec.get("extra") == "endo":
        kw["extra_loge"] = c[:, None, None] * endo[None]
        kw["extra_weight"] = spec.get("w", 0.5)
    if spec.get("extra") == "rec":
        kw["extra_loge"] = c[:, None, None] * d["rec"][:, S][None]
    n = len(c)
    return erase_v3(np.broadcast_to(s, (n,) + s.shape), fold["A"], H, prior=fold["nu"], alpha=pipe.ALPHA,
                    beta=pipe.BETA, pi_exo=np.broadcast_to(fl, (n,) + fl.shape), use_z=False, **kw)


def variant_out(fold, d, cal, variant, S=None, crit=None):
    endo = endo_for(d, cal, range(fold["M"]) if S is None else S) if SPECS[variant].get("extra") == "endo" else None
    return decode_grid(fold, d, variant, S, endo, crit)


# ------------------------------------------------------------------------------------------- X3 part
def x3_part(fold, cal, X, y, test, log):
    rng = np.random.default_rng(test)                    # X3: default_rng(1000 * seed + test), seed 0
    ch = pipe.sample_changes(y)
    d = score_stream(fold, X, y, [])
    out = {"clean_steps": len(d["lab"]), "clean_alarms": {}, "sched": []}
    for v in VARIANTS:
        o = variant_out(fold, d, cal, v)
        out["clean_alarms"][v] = [int((o["Gamma"][i] >= H).sum()) for i in range(len(GRID))]
    for k in range(x3.N_SCHED):
        faults = pipe.schedule_faults(len(X), x3.M, x3.FS, x3.FAMILIES, rng, ch, x3.C)
        d = score_stream(fold, X, y, faults)
        base = pipe.run_decoders(d["sc"]["s"], fold["A"], fold["nu"], d["sc"]["flagged"], H, which={"-"})
        r = {m: pipe.eval_beliefs(d["lab"], o["belief"], d["fw"], x3.K) for m, o in base.items()}
        aux = {"starts": d["starts"], "fw": d["fw"], "sc": d["sc"]}
        for v in VARIANTS:
            o = variant_out(fold, d, cal, v)
            per_c = []
            for i in range(len(GRID)):
                oi = {"pi": o["pi"][i], "Gamma": o["Gamma"][i]}
                ri = pipe.eval_beliefs(d["lab"], o["belief"][i], d["fw"], x3.K)
                ri.update(pipe.eval_alarms(oi, d["fw"], H, erased=d["sc"]["erased"]))
                ri["families"] = x3.family_auroc(faults, aux, oi["pi"])
                per_c.append(ri)
            r[v] = per_c
        out["sched"].append(r)
    log(f"    X3 part done")
    return out


# ------------------------------------------------------------------------------------------- X4 part
def x4_part(fold, cal, streams, test, val, log):
    rng = np.random.default_rng(4000 + test)
    Xv, yv = streams[val]["X"], streams[val]["y"]
    chv = pipe.sample_changes(yv)
    for _ in range(3):                                  # replay: the supervised model's set-A training faults
        pipe.schedule_faults(len(Xv), x3.M, x3.FS, x4.SET_A, rng, chv, x3.C)
    X, y = streams[test]["X"], streams[test]["y"]
    ch = pipe.sample_changes(y)
    V = tuple(pair_variants())
    res = {}
    for set_name, fams in (("A", x4.SET_A), ("B", x4.SET_B)):
        ys = []
        allpi = {v: [[] for _ in GRID] for v in V}
        neg = {v: [[] for _ in GRID] for v in V}
        pos = {fam: {v: [[] for _ in GRID] for v in V} for fam in fams}
        for _ in range(x4.N_SCHED):
            faults = pipe.schedule_faults(len(X), x3.M, x3.FS, fams, rng, ch, x3.C)
            d = score_stream(fold, X, y, faults)
            keep = ~d["sc"]["erased"]
            clean = ~d["fw"] & keep
            fm = x4.fam_masks({"fw": d["fw"], "starts": d["starts"], "erased": d["sc"]["erased"], "faults": faults},
                              fams)
            ys.append(d["fw"][keep])
            for v in V:
                o = variant_out(fold, d, cal, v)
                for i in range(len(GRID)):
                    pi = o["pi"][i]
                    allpi[v][i].append(pi[keep])
                    neg[v][i].append(pi[clean])
                    for fam in fams:
                        pos[fam][v][i].append(pi[fm[fam]])
        yall = np.concatenate(ys)
        fam_auc = {}
        for fam in fams:
            fam_auc[fam] = {}
            for v in V:
                vals = []
                for i in range(len(GRID)):
                    p, q = np.concatenate(pos[fam][v][i]), np.concatenate(neg[v][i])
                    vals.append(x4.auroc(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q]) if len(p) else NAN)
                fam_auc[fam][v] = vals
        res[set_name] = {"overall": {v: [x4.auroc(yall, np.concatenate(allpi[v][i])) for i in range(len(GRID))]
                                     for v in V}, "per_family": fam_auc}
    log(f"    X4 part done")
    return res


# ------------------------------------------------------------------------------------------- X5 part
def x5_metrics(o, i, faults, d, S, Msub, ep, acc):
    G = o["Gamma"][i] >= H
    starts = d["starts"]
    det = iso = n_al = n_sil = 0
    for f in faults:
        if f.family != "mimic":
            continue
        n_sil += 1
        j = S.index(f.sensor)
        a = np.searchsorted(starts, f.start)
        b = np.searchsorted(starts, f.end - x3.WIN, side="right")
        det += int(G[a:b, j].any())
        anyal = np.flatnonzero(G[a:b].any(-1))
        if anyal.size:
            n_al += 1
            t1 = a + anyal[0]
            iso += int(G[t1, j] and G[t1].sum() == 1)
    code, _ = decide(o["belief"][i], o["pi"][i] >= 0.5, x5.TAU, M=Msub)
    return {"acc": acc(o["belief"][i]), "detect": det / n_sil if n_sil else NAN,
            "isolate": iso / n_al if n_al else NAN, "n_sil": n_sil, "n_det": det, "n_al": n_al, "n_iso": iso,
            "D-INCO": float((code[ep] == DEFER_INCONSISTENT).mean()) if ep.any() else NAN}


def x5_part(fold, cal, X, y, test, log):
    rng = np.random.default_rng(5000 + test)
    ch = pipe.sample_changes(y)
    A, nu = fold["A"], fold["nu"]
    cells = []
    for Msub in (1, 2, 3):
        for e, s_ in x5.CONFIGS[Msub]:
            for S in itertools.combinations(range(3), Msub):
                S = list(S)
                faults = x5.episode_faults(len(X), rng, ch, S, e, s_)
                d = score_stream(fold, X, y, faults)
                lab = d["lab"]
                ep = d["fw"][:, S].any(-1) & (lab >= 0)

                def acc(b):
                    return float((b.argmax(-1)[ep] == lab[ep]).mean()) if ep.any() else NAN
                s, fl = d["sc"]["s"][:, S], d["sc"]["flagged"][:, S]
                f = fl.astype(float)[..., None]
                base = {"HMM fused": hmm.forward(np.prod(s, 1), A, nu),
                        "Flags-only HMM": hmm.forward(np.prod((1 - f) * s + f, 1), A, nu)}
                if Msub >= 3:
                    base["Vote L-of-M"] = pipe.vote(pipe.per_sensor_hmm(s, A, nu))
                row = {"M": Msub, "e": e, "s": s_, "subset": S, "acc": {k: acc(b) for k, b in base.items()}}
                crit = crit_subset(fold, d["sc"], cal, S) if SUBSET_GROUPS else None
                for v in pair_variants():
                    o = variant_out(fold, d, cal, v, S, crit)
                    row[v] = [x5_metrics(o, i, faults, d, S, Msub, ep, acc) for i in range(len(GRID))]
                cells.append(row)
    log(f"    X5 part done")
    return cells


def run_fold(raw, fd, log):
    t0 = time.time()
    fold, streams = x4.get_fold(raw, fd, log)
    test, val = fd["test"][0], fd["val"][0]
    cal = endo_calibrate(fold, streams, val)
    log(f"  endo calibration: {len(cal['F'])} windows, temper (factor, rho) {np.round(cal['temper'], 3).tolist()}, "
        f"group agreement with fit_fold {cal['group_agree']:.3f}")
    X, y = streams[test]["X"], streams[test]["y"]
    res = {"subject": test, "grid": list(GRID), "endo_temper": list(cal["temper"]),
           "x3": x3_part(fold, cal, X, y, test, log),
           "x4": x4_part(fold, cal, streams, test, val, log),
           "x5": x5_part(fold, cal, X, y, test, log)}
    log(f"  fold {test} done ({time.time() - t0:.0f} s)")
    return res


# ------------------------------------------------------------------------------------------- summary
def clean_rate(r, v, i):
    hours = r["x3"]["clean_steps"] * x3.HOP / x3.FS / 3600 * x3.M
    return r["x3"]["clean_alarms"][v][i] / hours, hours


def select_c(results, v):
    """Nested LOSO: for each fold k, the index of the largest c whose pooled clean rate over the others <= BOUND."""
    out = {}
    for r in results:
        others = [q for q in results if q["subject"] != r["subject"]]
        idx = len(GRID) - 1
        for i in range(len(GRID)):
            ev = sum(q["x3"]["clean_alarms"][v][i] for q in others)
            hrs = sum(clean_rate(q, v, i)[1] for q in others)
            if ev / hrs <= BOUND:
                idx = i
                break
        out[r["subject"]] = idx
    return out


def boot(d, B=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def fmt_ci(t, scale=100.0):
    return f"{t[0] * scale:+.1f} [{t[1] * scale:+.1f}, {t[2] * scale:+.1f}]"


CELLS = ("clean-stable acc", "corrupted-stable acc", "clean-changing acc", "corrupted-changing acc", "macroF1")
ALARM = ("attr_AUROC", "detect", "isolate")


def x3_subject(r, sel):
    """subject-level means over schedules: method -> metric. Variants at c = 1 and at c*(-k)."""
    out = {}
    sch = r["x3"]["sched"]
    for m in sch[0]:
        if m in VARIANTS:
            for tag, i in (("c=1", 0), ("c*", sel[m][r["subject"]])):
                out[f"{m} [{tag}]"] = {c: float(np.nanmean([s[m][i][c] for s in sch])) for c in CELLS + ALARM}
                fams = {}
                for s in sch:
                    for fam, a in s[m][i]["families"].items():
                        fams.setdefault(fam, []).append(a)
                out[f"{m} [{tag}]"]["families"] = {f: float(np.nanmean(a)) for f, a in fams.items()}
        else:
            out[m] = {c: float(np.nanmean([s[m][c] for s in sch])) for c in CELLS}
    for v in out.values():
        v["loss"] = v["clean-stable acc"] - v["corrupted-stable acc"]
    return out


def summarize(results, log=print):
    subs = [r["subject"] for r in results]
    sel = {v: select_c(results, v) for v in VARIANTS}
    L = [f"X12a (revised) PAMAP2, LOSO subjects {subs}; cached X4 fold models; grid c = {list(GRID)}; h = log 1000; "
         f"bound {BOUND:.2f} alarms per IMU-hour; c*(-k) chosen on the OTHER folds' clean streams only.", ""]
    # ---- validity
    L.append("1. Validity: held-out clean alarm rate per IMU-hour (criterion 1 fails above 2 x bound = "
             f"{2 * BOUND:.2f})")
    for v in VARIANTS:
        rows = []
        for r in results:
            i = sel[v][r["subject"]]
            rows.append((r["subject"], GRID[i], clean_rate(r, v, 0)[0], clean_rate(r, v, i)[0]))
        ok = sum(rt <= 2 * BOUND for _, _, _, rt in rows)
        ev1 = sum(r["x3"]["clean_alarms"][v][0] for r in results)
        evs = sum(r["x3"]["clean_alarms"][v][sel[v][r["subject"]]] for r in results)
        hrs = sum(clean_rate(r, v, 0)[1] for r in results)
        L.append(f"   {v:<26} pooled c=1 {ev1 / hrs:6.2f} -> c* {evs / hrs:6.2f};  folds <= 2 x bound at c*: {ok}/{len(rows)}")
        L.append("       " + "  ".join(f"{s}: c*={c:.2f} {a:.1f}->{b:.1f}" for s, c, a, b in rows))
    L.append("")
    # ---- X3-R1
    tabs = {r["subject"]: x3_subject(r, sel) for r in results}
    methods = list(tabs[subs[0]].keys())
    L.append("2. X3-R1 main table (mean over subjects; variants at c = 1 and at the nested c*); loss = clean-stable - "
             "corrupted-stable (fault-induced loss)")
    L.append(f"   {'method':<38}" + "".join(f"{c.replace(' acc', ''):>19}" for c in CELLS) +
             f"{'loss':>7}{'AUROC':>7}{'detect':>7}{'isol.':>7}")
    for m in methods:
        row = f"   {m:<38}" + "".join(f"{np.mean([tabs[s][m][c] for s in subs]):>19.3f}" for c in CELLS)
        row += f"{100 * np.mean([tabs[s][m]['loss'] for s in subs]):>7.1f}"
        if "attr_AUROC" in tabs[subs[0]][m]:
            row += "".join(f"{np.nanmean([tabs[s][m][c] for s in subs]):>7.3f}" for c in ALARM)
        L.append(row)
    L.append("")
    L.append("   Subject-bootstrap differences (points; 95% CI; n = 8):")
    for a in (f"{CRIT} [c*]", f"{ENDO} [c*]"):
        for b in ("Flags-only HMM (per sensor)", "HMM fused", "Gated HMM fused", f"{RECON} [c*]", f"{CRIT} [c*]"):
            if a == b:
                continue
            parts = []
            for c in ("corrupted-changing acc", "corrupted-stable acc", "clean-stable acc"):
                parts.append(f"{c.replace(' acc', '')} {fmt_ci(boot([tabs[s][a][c] - tabs[s][b][c] for s in subs]))}")
            parts.append(f"loss {fmt_ci(boot([tabs[s][a]['loss'] - tabs[s][b]['loss'] for s in subs]))}")
            L.append(f"   {a} - {b}: " + ";  ".join(parts))
    L.append("")
    L.append("   Attribution AUROC by fault family:")
    for m in methods:
        if "families" in tabs[subs[0]][m]:
            fams = sorted(tabs[subs[0]][m]["families"])
            L.append(f"   {m:<38} " + "  ".join(
                f"{f} {np.nanmean([tabs[s][m]['families'].get(f, np.nan) for s in subs]):.2f}" for f in fams))
    L.append("")
    # ---- X5
    L.append("3. X5 ladder at c* (accuracy on labelled episode steps; detect / isolate of the silent IMU; "
             "DEFER-INCONSISTENT share at tau = 0.9)")
    keys = sorted({(c["M"], c["e"], c["s"]) for r in results for c in r["x5"]})
    L.append(f"   {'M e s':<7}{'HMM':>7}{'flags':>7}{'vote':>7}{'crit c=1':>9}{'crit c*':>9}{'endo c*':>9}"
             f"{'det/iso crit c*':>17}{'det/iso endo c*':>17}{'D-INCO crit c*':>15}")
    for key in keys:
        cl = [(r["subject"], c) for r in results for c in r["x5"] if (c["M"], c["e"], c["s"]) == key]

        def mean(fn):
            return np.nanmean([fn(s, c) for s, c in cl])
        vote = mean(lambda s, c: c["acc"].get("Vote L-of-M", np.nan)) if key[0] == 3 else np.nan
        L.append(f"   {key[0]} {key[1]} {key[2]}  {mean(lambda s, c: c['acc']['HMM fused']):>7.3f}"
                 f"{mean(lambda s, c: c['acc']['Flags-only HMM']):>7.3f}{vote:>7.3f}"
                 f"{mean(lambda s, c: c[CRIT][0]['acc']):>9.3f}"
                 f"{mean(lambda s, c: c[CRIT][sel[CRIT][s]]['acc']):>9.3f}"
                 f"{mean(lambda s, c: c[ENDO][sel[ENDO][s]]['acc']):>9.3f}"
                 f"{mean(lambda s, c: c[CRIT][sel[CRIT][s]]['detect']):>9.2f}/"
                 f"{mean(lambda s, c: c[CRIT][sel[CRIT][s]]['isolate']):<7.2f}"
                 f"{mean(lambda s, c: c[ENDO][sel[ENDO][s]]['detect']):>9.2f}/"
                 f"{mean(lambda s, c: c[ENDO][sel[ENDO][s]]['isolate']):<7.2f}"
                 f"{mean(lambda s, c: c[CRIT][sel[CRIT][s]]['D-INCO']):>15.2f}")
    L.append("")
    # ---- X4-R1
    L.append("4. X4-R1 attribution AUROC (window-sensor level, mean over subjects). Supervised and Recon-FD from "
             "caf/results/x04 (same models, same schedules).")
    x4r = {int(p.stem[4:]): json.loads(p.read_text()) for p in (ROOT / "caf" / "results" / "x04").glob("fold*.json")}
    sup, rec, lf0 = "supervised (trained on A)", "Recon-FD", "ERASE v3 (critic), label-free"
    for st in ("A", "B"):
        def mv(v, tag):
            return [r["x4"][st]["overall"][v][0 if tag == "c=1" else sel[v][r["subject"]]] for r in results]
        line = (f"   Set {st}: supervised {np.mean([x4r[s]['sets'][st]['overall'][sup] for s in subs]):.3f}  "
                f"Recon-FD {np.mean([x4r[s]['sets'][st]['overall'][rec] for s in subs]):.3f}  "
                f"critic c=1 {np.mean(mv(CRIT, 'c=1')):.3f}  critic c* {np.mean(mv(CRIT, 'c*')):.3f}  "
                f"critic+endo c=1 {np.mean(mv(ENDO, 'c=1')):.3f}  critic+endo c* {np.mean(mv(ENDO, 'c*')):.3f}")
        L.append(line)
        for v, tag in ((ENDO, "c=1"), (ENDO, "c*"), (CRIT, "c*")):
            d = np.array(mv(v, tag)) - np.array([x4r[s]["sets"][st]["overall"][sup] for s in subs])
            L.append(f"      {v} [{tag}] - supervised: {fmt_ci(boot(d))}")
        d = np.array(mv(ENDO, "c=1")) - np.array(mv(CRIT, "c=1"))
        L.append(f"      critic+endo - critic, both c=1 (the endogenous effect): {fmt_ci(boot(d))}")
    L.append("   Per family (supervised / critic c=1 / critic+endo c=1 / critic+endo c*):")
    for st, fams in (("A", x4.SET_A), ("B", x4.SET_B)):
        for fam in fams:
            a = np.nanmean([x4r[s]["sets"][st]["per_family"][fam][sup] for s in subs])
            b = np.nanmean([r["x4"][st]["per_family"][fam][CRIT][0] for r in results])
            c = np.nanmean([r["x4"][st]["per_family"][fam][ENDO][0] for r in results])
            e = np.nanmean([r["x4"][st]["per_family"][fam][ENDO][sel[ENDO][r["subject"]]] for r in results])
            L.append(f"      {st} {fam:<12} {a:.3f} / {b:.3f} / {c:.3f} / {e:.3f}")
    L.append("")
    L.extend(repro_lines(results))
    return "\n".join(L)


def repro_lines(results):
    """Reproduction checks at c = 1 against the X4 and X5 result files (same models, same schedules), and the
    approximate X3 check (X3 trained its own models)."""
    L = ["5. Reproduction checks at c = 1"]
    d4, d5, d3 = [], [], []
    for r in results:
        s = r["subject"]
        p4 = ROOT / "caf" / "results" / "x04" / f"fold{s}.json"
        p5 = ROOT / "caf" / "results" / "x05" / f"fold{s}.json"
        p3 = ROOT / "caf" / "results" / "x03" / "folds" / f"fold{s}_seed0.json"
        if p4.exists():
            o = json.loads(p4.read_text())
            for st in ("A", "B"):
                d4.append(abs(r["x4"][st]["overall"][CRIT][0] - o["sets"][st]["overall"]["ERASE v3 (critic), label-free"]))
        if p5.exists():
            o = json.loads(p5.read_text())
            for a, b in zip(r["x5"], o["cells"]):
                assert (a["M"], a["e"], a["s"]) == (b["M"], b["e"], b["s"])
                d5.append(abs(a[CRIT][0]["acc"] - b["acc"]["ERASE v3 (critic)"]) if not np.isnan(a[CRIT][0]["acc"]) else 0.0)
                d5.append(abs(a["acc"]["HMM fused"] - b["acc"]["HMM fused"]) if not np.isnan(a["acc"]["HMM fused"]) else 0.0)
        if p3.exists():
            o = json.loads(p3.read_text())
            mine = np.mean([sc[CRIT][0]["corrupted-stable acc"] for sc in r["x3"]["sched"]])
            theirs = np.mean([o["streams"][f"sched{k}"][CRIT]["corrupted-stable acc"] for k in range(x3.N_SCHED)])
            d3.append(mine - theirs)
    L.append(f"   X4 critic overall AUROC, max |diff| over {len(d4)} (fold, set): {max(d4) if d4 else NAN:.4f} (must be ~0)")
    L.append(f"   X5 accuracies (critic, HMM fused), max |diff| over {len(d5)} values: {max(d5) if d5 else NAN:.4f} (must be ~0)")
    L.append(f"   X3 critic corrupted-stable, this run - X3 (different models), mean {np.mean(d3) if d3 else NAN:+.4f}, "
             f"max |diff| {max(abs(x) for x in d3) if d3 else NAN:.4f} (approximate by design)")
    return L


def select_c_median(results, v):
    """Robust rule registered for X6: largest c whose MEDIAN held-out clean rate over the other folds <= BOUND.
    On PAMAP2 this is a post hoc sensitivity (the rule was motivated by subject 108)."""
    out = {}
    for r in results:
        others = [q for q in results if q["subject"] != r["subject"]]
        idx = len(GRID) - 1
        for i in range(len(GRID)):
            if np.median([clean_rate(q, v, i)[0] for q in others]) <= BOUND:
                idx = i
                break
        out[r["subject"]] = idx
    return out


def summarize_v31(results):
    subs = [r["subject"] for r in results]
    sel = {v: select_c(results, v) for v in VARIANTS}
    PV = pair_variants()
    L = [f"ERASE v3.1 validation on PAMAP2 (plan 'ERASE v3.1', registered 2026-12-06). LOSO {subs}; cached X4 models; "
         f"same replayed schedules; grid c = {list(GRID)}; nested c* (pooled rule) per variant; every critic variant "
         f"uses Mondrian groups from inside the sensor subset. Isolation is POOLED (sum isolated / sum alarmed).", ""]
    L.append(f"1. Validity: held-out clean alarm rate per IMU-hour (bound {BOUND:.2f}; criterion 1 fails above {2 * BOUND:.2f})")
    for v in VARIANTS:
        rows = [(r["subject"], GRID[sel[v][r["subject"]]], clean_rate(r, v, 0)[0], clean_rate(r, v, sel[v][r["subject"]])[0])
                for r in results]
        ev1 = sum(r["x3"]["clean_alarms"][v][0] for r in results)
        evs = sum(r["x3"]["clean_alarms"][v][sel[v][r["subject"]]] for r in results)
        hrs = sum(clean_rate(r, v, 0)[1] for r in results)
        L.append(f"   {v:<34} pooled c=1 {ev1 / hrs:6.2f} -> c* {evs / hrs:6.2f}; folds <= 2 x bound at c*: "
                 f"{sum(b <= 2 * BOUND for *_, b in rows)}/8; folds with c* > 0.12: {sum(c > 0.12 for _, c, _, _ in rows)}/8")
        L.append("       " + "  ".join(f"{s}: c*={c:.2f} {a:.1f}->{b:.1f}" for s, c, a, b in rows))
    L.append("")
    tabs = {r["subject"]: x3_subject(r, sel) for r in results}
    methods = list(tabs[subs[0]].keys())
    L.append("2. X3 table (mean over subjects); loss = clean-stable - corrupted-stable; isolation pooled over alarmed episodes")
    L.append(f"   {'method':<44}" + "".join(f"{c.replace(' acc', ''):>19}" for c in CELLS) + f"{'loss':>7}{'AUROC':>7}{'detect':>7}{'isol.(pooled, n)':>20}")
    for m in methods:
        row = f"   {m:<44}" + "".join(f"{np.mean([tabs[s][m][c] for s in subs]):>19.3f}" for c in CELLS)
        row += f"{100 * np.mean([tabs[s][m]['loss'] for s in subs]):>7.1f}"
        if "attr_AUROC" in tabs[subs[0]][m]:
            v, tag = m.rsplit(" [", 1)
            ii = {r["subject"]: (0 if tag == "c=1]" else sel[v][r["subject"]]) for r in results}
            iso = sum(sc[v][ii[r["subject"]]]["isolated_episodes"] for r in results for sc in r["x3"]["sched"])
            al = sum(sc[v][ii[r["subject"]]]["alarmed_episodes"] for r in results for sc in r["x3"]["sched"])
            row += "".join(f"{np.nanmean([tabs[s][m][c] for s in subs]):>7.3f}" for c in ("attr_AUROC", "detect"))
            row += f"{iso / al if al else NAN:>12.3f} ({al:>4d})"
        L.append(row)
    L.append("")
    L.append("   Subject-bootstrap differences (points; 95% CI; n = 8):")
    pairs = [(f"{CRIT31} [c*]", b) for b in ("Flags-only HMM (per sensor)", "HMM fused", "Gated HMM fused",
                                              f"{RECON} [c*]", f"{CRIT} [c*]")]
    pairs += [(f"{ENDO31} [c*]", b) for b in (f"{CRIT31} [c*]", "Flags-only HMM (per sensor)")]
    pairs += [(f"{CRIT} [c*]", "Flags-only HMM (per sensor)")]
    for a, b in pairs:
        parts = [f"{c.replace(' acc', '')} {fmt_ci(boot([tabs[s][a][c] - tabs[s][b][c] for s in subs]))}"
                 for c in ("corrupted-changing acc", "corrupted-stable acc", "clean-stable acc")]
        parts.append(f"loss {fmt_ci(boot([tabs[s][a]['loss'] - tabs[s][b]['loss'] for s in subs]))}")
        L.append(f"   {a} - {b}: " + ";  ".join(parts))
    L.append("")
    L.append("   Attribution AUROC by fault family (c*):")
    for m in methods:
        if "families" in tabs[subs[0]][m] and m.endswith("[c*]"):
            fams = sorted(tabs[subs[0]][m]["families"])
            L.append(f"   {m:<44} " + "  ".join(f"{f} {np.nanmean([tabs[s][m]['families'].get(f, np.nan) for s in subs]):.2f}"
                                               for f in fams))
    L.append("")
    L.append("3. X5 ladder. Per variant: acc at c=1 and c*; at c*: detection and POOLED isolation (n alarmed), "
             "DEFER-INCONSISTENT share")
    keys = sorted({(c["M"], c["e"], c["s"]) for r in results for c in r["x5"]})
    for key in keys:
        cl = [(r["subject"], c) for r in results for c in r["x5"] if (c["M"], c["e"], c["s"]) == key]
        hmm_ = np.nanmean([c["acc"]["HMM fused"] for _, c in cl])
        vote = np.nanmean([c["acc"].get("Vote L-of-M", np.nan) for _, c in cl]) if key[0] == 3 else NAN
        L.append(f"   ({key[0]},{key[1]},{key[2]})  HMM {hmm_:.3f}  flags {np.nanmean([c['acc']['Flags-only HMM'] for _, c in cl]):.3f}"
                 f"  vote {vote:.3f}")
        for v in PV:
            a1 = np.nanmean([c[v][0]["acc"] for _, c in cl])
            ast = np.nanmean([c[v][sel[v][s]]["acc"] for s, c in cl])
            nd = sum(c[v][sel[v][s]]["n_det"] for s, c in cl)
            ns = sum(c[v][sel[v][s]]["n_sil"] for s, c in cl)
            ni = sum(c[v][sel[v][s]]["n_iso"] for s, c in cl)
            na = sum(c[v][sel[v][s]]["n_al"] for s, c in cl)
            di = np.nanmean([c[v][sel[v][s]]["D-INCO"] for s, c in cl])
            ni1, na1 = sum(c[v][0]["n_iso"] for _, c in cl), sum(c[v][0]["n_al"] for _, c in cl)
            L.append(f"      {v:<34} acc c=1 {a1:.3f} ({100 * (a1 - hmm_):+.1f} vs HMM)  c* {ast:.3f} ({100 * (ast - hmm_):+.1f})"
                     + (f"  | c=1 iso {ni1 / na1 if na1 else NAN:.2f} (n={na1})  c*: detect {nd / ns:.2f}  "
                        f"iso {ni / na if na else NAN:.2f} (n={na})"
                        if ns else "") + f"  D-INCO c* {di:.2f}")
    L.append("")
    L.append("4. X4 attribution AUROC (supervised and Recon-FD from caf/results/x04: same models, same schedules)")
    x4r = {int(p.stem[4:]): json.loads(p.read_text()) for p in (ROOT / "caf" / "results" / "x04").glob("fold*.json")}
    sup, rec = "supervised (trained on A)", "Recon-FD"
    for st in ("A", "B"):
        sv = np.array([x4r[s]["sets"][st]["overall"][sup] for s in subs])
        line = f"   Set {st}: supervised {sv.mean():.3f}  Recon-FD {np.mean([x4r[s]['sets'][st]['overall'][rec] for s in subs]):.3f}"
        for v in PV:
            a1 = np.array([r["x4"][st]["overall"][v][0] for r in results])
            ast = np.array([r["x4"][st]["overall"][v][sel[v][r["subject"]]] for r in results])
            line += f"  | {v}: c=1 {a1.mean():.3f}, c* {ast.mean():.3f}"
        L.append(line)
        for v in PV:
            d = np.array([r["x4"][st]["overall"][v][0] for r in results]) - sv
            L.append(f"      {v} [c=1] - supervised: {fmt_ci(boot(d))}")
    L.append("   Per family at c=1 (supervised / " + " / ".join(PV) + "):")
    for st, fams in (("A", x4.SET_A), ("B", x4.SET_B)):
        for fam in fams:
            a = np.nanmean([x4r[s]["sets"][st]["per_family"][fam][sup] for s in subs])
            vals = [np.nanmean([r["x4"][st]["per_family"][fam][v][0] for r in results]) for v in PV]
            L.append(f"      {st} {fam:<12} {a:.3f} / " + " / ".join(f"{x:.3f}" for x in vals))
    L.append("")
    L.append("5. Post hoc sensitivity: the robust MEDIAN rule registered for X6, applied to PAMAP2 (motivated by subject 108)")
    for v in VARIANTS:
        sm = select_c_median(results, v)
        rates = [clean_rate(r, v, sm[r["subject"]])[0] for r in results]
        det = np.nanmean([np.nanmean([sc[v][sm[r["subject"]]]["detect"] for sc in r["x3"]["sched"]]) for r in results])
        cs = np.mean([np.mean([sc[v][sm[r["subject"]]]["corrupted-stable acc"] - sc["Flags-only HMM (per sensor)"]["corrupted-stable acc"]
                               for sc in r["x3"]["sched"]]) for r in results])
        L.append(f"   {v:<34} c per fold {[GRID[sm[s]] for s in subs]}; folds <= 2 x bound {sum(x <= 2 * BOUND for x in rates)}/8; "
                 f"X3 detect {det:.3f}; X3 corrupted-stable - flags {100 * cs:+.1f}")
    L.append("")
    L.extend(repro_v31(results))
    return "\n".join(L)


def repro_v31(results):
    """v3 critic at c = 1 must equal the X12a run exactly on X3 and X4, and X5 on M = 1 and M = 3 rows (subset
    groups change only the M = 2 rows)."""
    L = ["6. Reproduction checks (v3 critic, c = 1)"]
    d3, d4, d5, d5m2 = [], [], [], []
    for r in results:
        p = ROOT / "caf" / "results" / "x12a" / f"fold{r['subject']}.json"
        if not p.exists():
            continue
        o = json.loads(p.read_text())
        for a, b in zip(r["x3"]["sched"], o["x3"]["sched"]):
            d3.append(abs(a[CRIT][0]["corrupted-stable acc"] - b[CRIT][0]["corrupted-stable acc"]))
        d3.append(abs(r["x3"]["clean_alarms"][CRIT][0] - o["x3"]["clean_alarms"][CRIT][0]))
        for st in ("A", "B"):
            d4.append(abs(r["x4"][st]["overall"][CRIT][0] - o["x4"][st]["overall"][CRIT][0]))
        for a, b in zip(r["x5"], o["x5"]):
            diff = abs(np.nan_to_num(a[CRIT][0]["acc"]) - np.nan_to_num(b[CRIT][0]["acc"]))
            (d5m2 if a["M"] == 2 else d5).append(diff)
    L.append(f"   X3 (cells + clean alarm counts) max |diff| vs X12a: {max(d3) if d3 else NAN:.4f} (must be 0)")
    L.append(f"   X4 overall AUROC max |diff| vs X12a: {max(d4) if d4 else NAN:.4f} (must be 0)")
    L.append(f"   X5 M = 1, 3 rows max |diff| vs X12a: {max(d5) if d5 else NAN:.4f} (must be 0); M = 2 rows max |diff| "
             f"{max(d5m2) if d5m2 else NAN:.4f} (expected > 0: subset-group fix)")
    return L


def main():
    global OUT, VARIANTS, SUBSET_GROUPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--v31", action="store_true")
    args = ap.parse_args()
    mode = MODES["v31" if args.v31 else "v3"]
    OUT, VARIANTS, SUBSET_GROUPS = ROOT / "caf" / "results" / mode["out"], mode["variants"], mode["subset_groups"]
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x12a_log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    splits = load_json(x3.PROC / "splits.json")
    want = [int(x) for x in args.folds.split(",") if x] or None
    if not args.summary:
        raw = x3.load_streams(splits["all_ids"])
        for fd in splits["folds"]:
            s = fd["test"][0]
            if want and s not in want:
                continue
            path = OUT / f"fold{s}.json"
            if path.exists():
                log(f"skip {path.name} (exists)")
                continue
            log(f"fold test={s} val={fd['val'][0]}")
            r = run_fold(raw, fd, log)
            path.write_text(json.dumps(r, default=float))
    results = [json.loads(p.read_text()) for p in sorted(OUT.glob("fold*.json"))]
    if len(results) < 2:
        log("\n".join(repro_v31(results) if args.v31 else repro_lines(results)))
        return
    txt = summarize_v31(results) if args.v31 else summarize(results, log)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
