"""X13: sensitivity and robustness on PAMAP2 (plan §10, X13; lean design registered 2026-12-07 before any run).

ERASE v3.1 (critic), c = 1, 8 LOSO folds; clean stream + X3's first 3 fault schedules per subject (seed 0).
S0 cached X4 models; S0r base refit (noise floor); S1 h sweep; S2 temperature off; S3 inter-sensor timing offset;
S4 critic negative offset; S5 critic width; S6 10% label noise; S7 window 5.12 s. Refits are cached as
data/proc/models/x13_<setting>_fold<test>.pt.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x13_sensitivity.py [--only S0,S3_50] [--summary]
"""
from __future__ import annotations

import argparse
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
from caf import pipe  # noqa: E402
from caf.data.splits import load_json  # noqa: E402
from caf.decode.erase import erase_v3  # noqa: E402

OUT = ROOT / "caf" / "results" / "x13"
CACHE = ROOT / "data" / "proc" / "models"
H0 = math.log(1000)
N_SCHED = 3
CELLS = ("clean-stable acc", "corrupted-stable acc", "corrupted-changing acc")
# name -> dict(refit kwargs or None (cached S0), win, hop, h, temps_off, jitter_ms)
BASE = dict(refit=None, win=x3.WIN, hop=x3.HOP, h=H0, temps_off=False, jitter_ms=0)
SETTINGS = {
    "S0": {},
    "S1_log20": dict(h=math.log(20)), "S1_log100": dict(h=math.log(100)), "S1_log1e4": dict(h=math.log(1e4)),
    "S2_T_off": dict(temps_off=True),
    "S3_50ms": dict(jitter_ms=50), "S3_100ms": dict(jitter_ms=100), "S3_200ms": dict(jitter_ms=200),
    "S0r": dict(refit={}),
    "S4_gap10s": dict(refit={"min_gap_s": 10.0}), "S4_gap120s": dict(refit={"min_gap_s": 120.0}),
    "S5_w32": dict(refit={"critic_widths": (8, 16, 16, 32)}), "S5_w64": dict(refit={"critic_widths": (16, 32, 32, 64)}),
    "S6_noise10": dict(refit={"label_noise": 0.10}),
    "S7_win512": dict(refit={}, win=512, hop=256),
}


def cfg(name):
    return dict(BASE, **SETTINGS[name])


def get_model(raw, fd, name, log):
    c = cfg(name)
    if c["refit"] is None:
        return x4.get_fold(raw, fd, log)
    test, val, train = fd["test"][0], fd["val"][0], fd["train"]
    streams = x3.normalise(raw, train)
    kw = {"min_gap_s": 30.0, **c["refit"]}                              # a setting may override the base gap
    fold = runner.fold_cached(CACHE / f"x13_{c.get('cache', name)}_fold{test}.pt",
                              lambda: runner.fit_fold(streams, train, val, x3.K, c["win"], c["hop"], seed=0, log=log, **kw))
    return fold, streams


def lag(X, j, d):
    """IMU j lags the others by d samples (edge-padded)."""
    if d <= 0:
        return X
    Y = X.copy()
    Y[d:, j] = X[:-d, j]
    Y[:d, j] = X[:1, j]
    return Y


def run_setting(raw, splits, name, log, win_change=8):
    c = cfg(name)
    out = []
    for fd in splits["folds"]:
        t0 = time.time()
        fold, streams = get_model(raw, fd, name, log)
        if c["temps_off"]:
            fold = dict(fold, temps=[1.0] * len(fold["temps"]))
        test = fd["test"][0]
        X, y = streams[test]["X"], streams[test]["y"]
        j = int(np.random.default_rng(13000 + test).integers(x3.M))
        X = lag(X, j, int(round(c["jitter_ms"] * x3.FS / 1000)))
        rng = np.random.default_rng(1000 * 0 + test)                        # X3's seed-0 stream
        ch = pipe.sample_changes(y)
        rec = {"subject": test, "jitter_imu": j, "streams": {}}
        for k in range(-1, N_SCHED):
            faults = [] if k < 0 else pipe.schedule_faults(len(X), x3.M, x3.FS, x3.FAMILIES, rng, ch, x3.C)
            Xf, mask = pipe.inject.inject(X, faults) if faults else (X, np.zeros(X.shape[:2], bool))
            W, nf, starts, lab = runner.stream_windows(Xf, y, c["win"], c["hop"])
            fw = pipe.window_mask(mask, starts, c["win"])
            sc = runner.score_windows(fold, W, nf)
            crit = runner.detector_loge(fold, sc)[0]
            o = erase_v3(sc["s"][None], fold["A"], c["h"], prior=fold["nu"], alpha=pipe.ALPHA, beta=pipe.BETA,
                         pi_exo=sc["flagged"].astype(float)[None], use_z=False, pair_loge=crit[None], explain_away=True)
            o = {key: v[0] for key, v in o.items()}
            r = pipe.eval_beliefs(lab, o["belief"], fw, x3.K, win_change)
            if fw.any():
                r.update({key: v for key, v in pipe.eval_alarms(o, fw, c["h"], erased=sc["erased"]).items()
                          if key in ("detect", "isolate", "alarmed_episodes", "isolated_episodes", "episodes", "delay_median")})
            r["alarm_events"] = int((o["Gamma"] >= c["h"]).sum())
            r["alarm_events_by_imu"] = (o["Gamma"] >= c["h"]).sum(0).astype(int).tolist()
            r["hours"] = len(W) * c["hop"] / x3.FS / 3600.0
            rec["streams"]["clean" if k < 0 else f"sched{k}"] = r
        out.append(rec)
        log(f"  {name} fold {test}: clean alarms {rec['streams']['clean']['alarm_events']} ({time.time() - t0:.0f} s)")
    return out


# ------------------------------------------------------------------------------------------------ summary
def subj_cell(res, cell):
    """Subject -> mean over the faulted schedules (X3's subject_table convention, clean-stable included)."""
    return {r["subject"]: float(np.nanmean([st[cell] for k, st in r["streams"].items() if k != "clean"])) for r in res}


def clean_rate(res, name):
    c = cfg(name)
    ev = sum(r["streams"]["clean"]["alarm_events"] for r in res)
    hrs = sum(r["streams"]["clean"]["hours"] for r in res) * x3.M
    bound = 3600.0 / (c["hop"] / x3.FS) * math.exp(-c["h"])
    return ev / hrs, bound


def summarize(R):
    L = ["X13 PAMAP2 sensitivity. ERASE v3.1 (critic), c = 1, 8 LOSO folds, clean + X3's first 3 schedules per subject. "
         "Cells are subject means; differences vs S0 (cached) and vs S0r (base refit = noise floor), in points."]
    hdr = f"{'setting':<12}" + "".join(f"{c.replace(' acc', ''):>20}" for c in CELLS) + f"{'max|d| vs S0':>14}{'vs S0r':>8}" \
        f"{'detect':>8}{'isolate':>8}{'clean alarms/IMU-h':>20}{'/bound':>8}"
    L.append(hdr)
    base = {c: subj_cell(R["S0"], c) for c in CELLS}
    base_r = {c: subj_cell(R["S0r"], c) for c in CELLS} if "S0r" in R else None
    verdict = {}
    for name in SETTINGS:
        if name not in R:
            continue
        res = R[name]
        cells = {c: subj_cell(res, c) for c in CELLS}
        subs = sorted(cells[CELLS[0]])
        d0 = max(abs(100 * np.mean([cells[c][s] - base[c][s] for s in subs])) for c in CELLS)
        dr = max(abs(100 * np.mean([cells[c][s] - base_r[c][s] for s in subs])) for c in CELLS) if base_r else float("nan")
        det = np.mean([np.nanmean([st["detect"] for k, st in r["streams"].items() if k != "clean"]) for r in res])
        ia = sum(st["isolated_episodes"] for r in res for k, st in r["streams"].items() if k != "clean")
        al = sum(st["alarmed_episodes"] for r in res for k, st in r["streams"].items() if k != "clean")
        rate, bound = clean_rate(res, name)
        verdict[name] = d0
        L.append(f"{name:<12}" + "".join(f"{np.mean(list(cells[c].values())):>20.3f}" for c in CELLS)
                 + f"{d0:>14.1f}{dr:>8.1f}{det:>8.3f}{ia / max(al, 1):>8.3f}{rate:>20.2f}{rate / bound:>8.1f}")
    L.append("")
    rob = [n for n in ("S2_T_off", "S4_gap10s", "S4_gap120s", "S5_w32", "S5_w64", "S6_noise10", "S7_win512") if n in verdict]
    L.append("X13-1 robust settings (each cell moves < 3 points vs S0): " + ", ".join(
        f"{n} {'yes' if verdict[n] < 3 else 'NO'} ({verdict[n]:.1f})" for n in rob)
        + (f"; noise floor S0r {verdict['S0r']:.1f}" if "S0r" in verdict else ""))
    r0, _ = clean_rate(R["S0"], "S0")
    tol, ok = 0, True
    for n, ms in (("S3_50ms", 50), ("S3_100ms", 100), ("S3_200ms", 200)):
        if n in R:
            r_, _ = clean_rate(R[n], n)
            L.append(f"X13-2 offset {ms} ms: clean alarms {r_:.2f} per IMU-hour = {r_ / r0:.1f}x S0 ({r0:.2f})")
            if ok and r_ <= 2 * r0:
                tol = ms
            else:
                ok = False
    L.append(f"X13-2 tolerance (largest offset with clean alarms <= 2x S0, every smaller offset too): {tol} ms (prediction < 50 ms)")
    accs = {n: [np.mean(list(subj_cell(R[n], c).values())) for c in CELLS] for n in ("S1_log20", "S1_log100", "S0", "S1_log1e4") if n in R}
    same = all(np.allclose(v, accs["S0"]) for v in accs.values())
    dets = [np.mean([np.nanmean([st["detect"] for k, st in r["streams"].items() if k != "clean"]) for r in R[n]]) for n in accs]
    L.append(f"X13-3 h sweep (log 20, log 100, log 1000, log 1e4): accuracy identical {same}; detection {[round(float(d), 3) for d in dets]} "
             f"(non-increasing: {all(a >= b for a, b in zip(dets, dets[1:]))}); clean alarms / bound "
             + str([round(clean_rate(R[n], n)[0] / clean_rate(R[n], n)[1], 1) for n in accs]))
    return "\n".join(L)


def posthoc_s7(raw, splits, R, log):
    """Post hoc (not registered): S7 with the 'changing' horizon matched in time. cell_masks counts the first 8
    windows after a change; at S7's 2.56 s hop that is 20.5 s instead of 10.2 s, so S7 is rescored with 4 windows."""
    path = OUT / "posthoc" / "S7_win512_wc4.json"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps(run_setting(raw, splits, "S7_win512", log, win_change=4), default=float), encoding="utf-8")
    res = json.loads(path.read_text(encoding="utf-8"))
    base = {c: subj_cell(R["S0"], c) for c in CELLS}
    base_r = {c: subj_cell(R["S0r"], c) for c in CELLS}
    L = ["X13 post hoc (not registered): S7 (window 5.12 s, hop 2.56 s) with the 'changing' horizon matched in time.",
         "cell_masks marks the first 8 windows after a label change as 'changing': 10.24 s at the base hop, 20.48 s at S7's.",
         "Here S7 is rescored with 4 windows (10.24 s) from the same cached S7 models. Subject means; d = difference in points."]
    for c in CELLS:
        s = subj_cell(res, c)
        subs = sorted(s)
        L.append(f"{c:<24} S7 matched {np.mean(list(s.values())):.3f}   S0 {np.mean(list(base[c].values())):.3f}"
                 f"   d vs S0 {100 * np.mean([s[k] - base[c][k] for k in subs]):+.1f}"
                 f"   d vs S0r {100 * np.mean([s[k] - base_r[c][k] for k in subs]):+.1f}")
    txt = "\n".join(L)
    (OUT / "s7_matched_posthoc.txt").write_text(txt, encoding="utf-8")
    log(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--posthoc", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    (OUT / "settings").mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x13_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    if args.posthoc:
        splits = load_json(x3.PROC / "splits.json")
        R = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (OUT / "settings").glob("*.json")}
        posthoc_s7(x3.load_streams(splits["all_ids"]), splits, R, log)
        return
    if not args.summary:
        splits = load_json(x3.PROC / "splits.json")
        raw = x3.load_streams(splits["all_ids"])
        for name in ([s for s in args.only.split(",") if s] or SETTINGS):
            path = OUT / "settings" / f"{name}.json"
            if path.exists():
                continue
            t0 = time.time()
            log(f"{name} start")
            path.write_text(json.dumps(run_setting(raw, splits, name, log), default=float), encoding="utf-8")
            log(f"{name} done ({time.time() - t0:.0f} s)")
    R = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (OUT / "settings").glob("*.json")}
    txt = summarize(R)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
