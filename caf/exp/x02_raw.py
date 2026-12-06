"""X2 part 2: pipeline test with known answers. Raw multichannel signals with a shared cadence (a sinusoid
whose frequency is a random walk) and class-dependent waveform shapes go through the exact real-data code
(caf/pipe.py, caf/exp/runner.py): heads, critic, reconstruction baseline, conformal calibration, fault
injection (caf/data/inject.py) and every decoder.

Registered expectations (plan X2): critic AUROC >= 0.95 aligned vs misaligned; delay ~ h / L_hat.
Called from x02_pipeline.py ("pipeline").
"""
from __future__ import annotations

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
from caf import pipe  # noqa: E402
from caf.data.splits import Normalizer  # noqa: E402
from caf.decode.erase import erase_v3  # noqa: E402

OUT = ROOT / "caf" / "results" / "x02"
FS, WIN, HOP, K, M, C = 100, 256, 128, 4, 3, 6
FAMILIES = ("mimic", "stuck", "drift", "gain", "rotation", "saturation", "spikes")
H = math.log(1000)


def gen_subject(rng, minutes=30.0):
    """One synthetic subject: Markov activities (mean 90 s), shared cadence phase, M sensors x C signals."""
    T = int(minutes * 60 * FS)
    z = np.empty(T, int)
    t = 0
    cur = int(rng.integers(K))
    while t < T:
        d = int(max(30.0, rng.exponential(90.0)) * FS)
        z[t:t + d] = cur
        t += d
        cur = int((cur + rng.integers(1, K)) % K)
    base_f = np.array([0.0, 1.3, 1.55, 1.8])           # class 0 is static (no rhythm)
    dev = np.cumsum(rng.normal(0, 0.02 / math.sqrt(FS), T))
    dev = np.clip(dev, -0.3, 0.3)
    f = np.where(z == 0, 0.0, base_f[z] + dev)
    phase = 2 * np.pi * np.cumsum(f) / FS
    harm = np.array([[0.0, 0.0, 0.0], [1.0, 0.4, 0.2], [0.9, 0.5, 0.3], [0.8, 0.4, 0.5]])   # (K, 3)
    sens_rng = np.random.default_rng(12345)                  # sensor geometry shared by all subjects
    theta = sens_rng.uniform(0, 2 * np.pi, (M, C, 3))
    offs = sens_rng.normal(0, 0.25, (K, M, C))
    gain = 1.0 + 0.2 * rng.standard_normal((M, C))          # subject-specific
    X = np.empty((T, M, C), np.float32)
    for m in range(M):
        for c in range(C):
            wave = sum(harm[z, h] * np.cos((h + 1) * phase + theta[m, c, h]) for h in range(3))
            X[:, m, c] = gain[m, c] * wave + offs[z, m, c] + 4.0 * rng.standard_normal(T)
    return {"X": X, "y": z.astype(np.int8), "fs": FS}


def delay_slope(fold, streams, test_ids, scheds, hs, method_kw):
    """Detection delay of mimic episodes vs h (same streams), and L_hat = mean per-step log e-value of
    the faulty sensor during mimic episodes. Returns dict with slope x L_hat."""
    delays = {h: [] for h in hs}
    incr = []
    for i in test_ids:
        for faults in scheds[i]:
            Xf, mask = pipe.inject.inject(streams[i]["X"], faults)
            W, nanfrac, starts, lab = runner.stream_windows(Xf, streams[i]["y"], WIN, HOP)
            fw = pipe.window_mask(mask, starts, WIN)
            sc = runner.score_windows(fold, W, nanfrac)
            crit, rec = runner.detector_loge(fold, sc)
            zfn = lambda le, t: fold["temper"]["z"][0] * pipe.conformal_loge(  # noqa: E731
                le, fold["cal_z"], seed=t, groups=sc["groups"][t][None], cal_groups=fold["cal_groups"])
            mim = np.zeros_like(fw)
            for f in faults:
                if f.family == "mimic":
                    a = np.searchsorted(starts, f.start)
                    b = np.searchsorted(starts, f.end - WIN, side="right")
                    mim[a:b, f.sensor] = True
            kw = (dict(z_loge_fn=zfn, pair_loge=crit[None]) if method_kw == "z+critic"
                  else dict(use_z=False, pair_loge=crit[None]))
            o = erase_v3(sc["s"][None], fold["A"], hs[-1], prior=fold["nu"], alpha=pipe.ALPHA, beta=pipe.BETA,
                         pi_exo=sc["flagged"].astype(float)[None], **kw)        # log e-values do not depend on h
            le_all = o["loge"][0]
            incr.extend(le_all[mim].tolist())
            for m in range(M):
                on = mim[:, m].astype(int)
                st = np.flatnonzero(np.diff(np.r_[0, on]) == 1)
                en = np.flatnonzero(np.diff(np.r_[on, 0]) == -1) + 1
                for a, b in zip(st, en):
                    # CUSUM restarted at onset (Lorden-style): W_t = P_t - min_{k <= t} P_{k-1}
                    P = np.cumsum(le_all[a:b, m])
                    Wc = P - np.minimum.accumulate(np.r_[0.0, P][:-1])
                    for h in hs:
                        hit = np.flatnonzero(Wc >= h)
                        delays[h].append(int(hit[0]) + 1 if hit.size else np.nan)
    L = float(np.mean(incr))
    mean_d = {h: float(np.nanmean(v)) for h, v in delays.items()}
    det = {h: float(np.mean(~np.isnan(v))) for h, v in delays.items()}
    hh = np.array(hs)
    dd = np.array([mean_d[h] for h in hs])
    slope = float(np.polyfit(hh, dd, 1)[0])
    return {"L_hat": L, "mean_delay": {f"{h:.2f}": d for h, d in mean_d.items()},
            "detected": {f"{h:.2f}": d for h, d in det.items()}, "slope": slope, "slope_x_L": slope * L,
            "level_ratio_at_hmax": float(dd[-1] / (hh[-1] / L)) if L > 0 else float("nan")}


def main(n_sched=3, seed=0, data_seed=2027, tag=""):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(data_seed)
    streams = {i: gen_subject(rng) for i in range(8)}
    train_ids, val_id, test_ids = [0, 1, 2, 3, 4], 5, [6, 7]
    norm = Normalizer().fit(np.concatenate([streams[i]["X"].reshape(len(streams[i]["X"]), -1) for i in train_ids]))
    for i in streams:
        X = streams[i]["X"]
        streams[i]["X"] = norm.transform(X.reshape(len(X), -1)).reshape(X.shape).astype(np.float32)
    print(f"generated 8 subjects x 30 min ({time.time() - t0:.0f} s)")
    fold = runner.fit_fold(streams, train_ids, val_id, K, WIN, HOP, min_gap_s=30.0, seed=seed)
    # test-set critic AUROC (the registered check)
    aucs = {}
    for i in test_ids:
        W, nf, st, lab = runner.stream_windows(streams[i]["X"], streams[i]["y"], WIN, HOP)
        from caf.models import train as tr
        aucs[i] = tr.critic_auroc(fold["critic"], W, np.ones(W.shape[:2], bool), np.zeros(len(W), int),
                                  np.arange(len(W)), fold["min_gap"], seed=i)
    print("test critic AUROC per sensor:", aucs)
    # fault schedules
    srng = np.random.default_rng(seed + 99)
    scheds = {}
    for i in test_ids:
        T = len(streams[i]["X"])
        ch = pipe.sample_changes(streams[i]["y"])
        scheds[i] = [pipe.schedule_faults(T, M, FS, FAMILIES, srng, ch, C) for _ in range(n_sched)]
    per = {}
    for i in test_ids:
        per[i] = {"clean": runner.eval_stream(fold, streams[i]["X"], streams[i]["y"], [], H)[0]}
        for k, faults in enumerate(scheds[i]):
            per[i][f"sched{k}"] = runner.eval_stream(fold, streams[i]["X"], streams[i]["y"], faults, H)[0]
        print(f"subject {i} done ({time.time() - t0:.0f} s)")
    ds = {v: delay_slope(fold, streams, test_ids, scheds, (math.log(20), math.log(100), math.log(1000)), v)
          for v in ("critic", "z+critic")}
    res = {"critic_val_auroc": fold["critic_info"]["val_auroc"], "critic_test_auroc": aucs,
           "head_val_acc": [h["val_acc"] for h in fold["head_info"]], "per_stream": per, "delay_law": ds}
    with open(OUT / f"pipeline{tag}.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    txt = summarize(res)
    (OUT / f"pipeline{tag}.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"runtime {time.time() - t0:.0f} s")


def summarize(res):
    L = ["X2 part 2: raw-signal pipeline test (synthetic, known answers), 8 subjects x 30 min, 3 sensors x 6 signals,",
         "4 classes, train 0-4 / val 5 / test 6-7, 3 fault schedules per test subject (7 families, 20% coverage).", ""]
    L.append(f"head val acc per sensor: {[round(a, 3) for a in res['head_val_acc']]}")
    L.append(f"critic AUROC aligned vs >= 30 s misaligned: val {[round(a, 3) for a in res['critic_val_auroc']]}, "
             f"test {[[round(a, 3) for a in v] for v in res['critic_test_auroc'].values()]}  (registered: >= 0.95)")
    methods = list(next(iter(res["per_stream"].values()))["sched0"].keys())
    cells = ["clean-stable acc", "corrupted-stable acc", "clean-changing acc", "corrupted-changing acc", "macroF1"]
    L.append("")
    L.append(f"{'method':<26}" + "".join(f"{c[:22]:>24}" for c in cells) + f"{'attr AUROC':>12}{'detect':>8}{'isolate':>8}{'delay':>7}{'clean alarms':>13}")
    for m in methods:
        vals = []
        for c in cells:
            v = [res["per_stream"][i][k][m][c] for i in res["per_stream"] for k in res["per_stream"][i] if k != "clean"]
            vals.append(np.nanmean(v))
        row = f"{m:<26}" + "".join(f"{v:>24.3f}" for v in vals)
        if "attr_AUROC" in res["per_stream"][next(iter(res["per_stream"]))]["sched0"][m]:
            ex = [np.nanmean([res["per_stream"][i][k][m][c] for i in res["per_stream"] for k in res["per_stream"][i]
                              if k != "clean"]) for c in ("attr_AUROC", "detect", "isolate", "delay_mean")]
            ca = sum(res["per_stream"][i]["clean"][m].get("alarm_events", 0) for i in res["per_stream"])
            row += f"{ex[0]:>12.3f}{ex[1]:>8.3f}{ex[2]:>8.3f}{ex[3]:>7.1f}{ca:>13d}"
        L.append(row)
    L.append("")
    for v, d in res["delay_law"].items():
        L.append(f"delay law ({v}, mimic episodes, CUSUM restarted at onset): L_hat = {d['L_hat']:.3f} nats/step; "
                 f"mean delay {d['mean_delay']} (detected {d['detected']}); slope x L_hat = {d['slope_x_L']:.2f} "
                 f"(theory 1); level ratio delay/(h/L) at h = log 1000: {d['level_ratio_at_hmax']:.2f}")
    return "\n".join(L)


if __name__ == "__main__":
    main()
