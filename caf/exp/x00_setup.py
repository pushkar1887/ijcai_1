"""X0: processed data, subject splits and the data report (plan §10, X0).

Run from D:\\ijcai with the project venv. Downloads are untrusted data, so use -I:
    .venv\\Scripts\\python -I caf\\exp\\x00_setup.py pamap2 | cinc | sleepedf | tep | report
Outputs: data/proc/<dataset>/..., data/proc/<dataset>/splits.json, caf/results/x00/*.json + data_report.txt
"""
from __future__ import annotations

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from caf.data import splits  # noqa: E402

RAW, PROC, RES = ROOT / "data" / "raw", ROOT / "data" / "proc", ROOT / "caf" / "results" / "x00"


def extract(zip_path, dest):
    """Extract a zip into dest, refusing members that would land outside dest. Recurses into
    nested zips (PAMAP2 ships a zip inside the zip). Skips work if already extracted."""
    dest = Path(dest).resolve()
    marker = dest / (Path(zip_path).name + ".extracted")
    if marker.exists():
        return
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            target = (dest / m).resolve()
            if dest not in target.parents and target != dest:
                raise RuntimeError(f"unsafe path in {zip_path}: {m}")
        z.extractall(dest)
        inner = [dest / m for m in z.namelist() if m.lower().endswith(".zip")]
    for iz in inner:
        extract(iz, iz.parent)
    marker.write_text("ok")


def save_facts(name, facts):
    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / f"{name}.json", "w") as fh:
        json.dump(facts, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def folds_from_groups(test_groups):
    """k test-group arrays -> folds with train / val / test (val = next fold's groups)."""
    k = len(test_groups)
    out = []
    for i in range(k):
        te, va = test_groups[i], test_groups[(i + 1) % k]
        tr = np.concatenate([test_groups[j] for j in range(k) if j not in (i, (i + 1) % k)])
        out.append({"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()})
    return out


# ----------------------------------------------------------------------------------- PAMAP2
def do_pamap2():
    from caf.data import pamap2 as P
    raw = RAW / "pamap2"
    extract(raw / "pamap2.zip", raw)
    out = PROC / "pamap2"
    out.mkdir(parents=True, exist_ok=True)
    facts, included, excluded = {"subjects": {}}, [], {}
    for f in P.find_protocol_files(raw):
        sid = int(f.stem.replace("subject", ""))
        d = P.load_subject(f)
        np.savez_compressed(out / f"subject{sid}.npz", **d)
        s = P.summarize(d)
        starts, labs = P.window_labels(d["y"])
        s["windows_per_activity"] = {P.ACTIVITIES[P.ACT_IDS[k]]: int(c)
                                     for k, c in zip(*np.unique(labs[labs >= 0], return_counts=True))}
        s["windows_total"] = int(len(labs))
        facts["subjects"][sid] = s
        n_acts = len(s["seconds_per_activity"])
        if n_acts >= 8:
            included.append(sid)
        else:
            excluded[sid] = f"only {n_acts} of 12 protocol activities"
        print(f"PAMAP2 subject {sid}: {s['hours']} h, {n_acts} activities, NaN/IMU {s['nan_fraction_per_imu']}")
    folds = splits.loso_folds(included)
    splits.check_folds(folds, included)
    splits.save_json({"rule": "LOSO over subjects with >= 8 of 12 protocol activities; val = next subject",
                      "all_ids": included, "excluded": excluded, "folds": folds}, out / "splits.json")
    facts.update(included=included, excluded=excluded)
    save_facts("pamap2", facts)


# ----------------------------------------------------------------------------------- CinC 2015
def do_cinc():
    import wfdb
    raw = RAW / "cinc2015"
    if (raw / "challenge-2015.zip").exists():         # zip route; otherwise files were fetched one by one
        extract(raw / "challenge-2015.zip", raw)
    rec_files = sorted(raw.rglob("training/RECORDS"))
    if not rec_files:
        raise FileNotFoundError("training/RECORDS not found in the CinC 2015 archive")
    tdir = rec_files[0].parent
    names = [r.strip() for r in rec_files[0].read_text().split() if r.strip()]
    rows, comment_keys = [], Counter()
    for n in names:
        h = wfdb.rdheader(str(tdir / n))
        com = [c.strip() for c in (h.comments or [])]
        for c in com:
            comment_keys[c.split(":")[0][:30]] += 1
        alarm = com[0] if com else "?"
        truth = None
        for c in com:
            if "true" in c.lower():
                truth = 1
            elif "false" in c.lower():
                truth = 0
        rows.append({"record": n, "alarm": alarm, "true_alarm": truth, "fs": h.fs,
                     "seconds": round(h.sig_len / h.fs, 1), "signals": list(h.sig_name), "comments": com})
    out = PROC / "cinc2015"
    out.mkdir(parents=True, exist_ok=True)
    splits.save_json(rows, out / "index.json")
    sig_sets = Counter(tuple(sorted(s for s in r["signals"])) for r in rows)
    pulse = Counter(("ABP" in r["signals"], "PLETH" in r["signals"]) for r in rows)
    by_type = Counter((r["alarm"], r["true_alarm"]) for r in rows)
    has_patient = any(any(k in c.lower() for k in ("patient", "subject", "id:", "age", "sex")) for r in rows
                      for c in r["comments"])
    alarm_types = sorted({r["alarm"] for r in rows})
    labels = np.array([alarm_types.index(r["alarm"]) * 2 + (r["true_alarm"] or 0) for r in rows])
    groups = np.array([r["record"] for r in rows])     # no patient ids -> each record is its own group
    folds = folds_from_groups(splits.grouped_stratified_kfold(groups, labels, k=5, seed=0))
    splits.check_folds(folds, groups.tolist())
    splits.save_json({"rule": "5 folds stratified by alarm type x truth; groups = records "
                              "(no patient identifiers in the headers)" if not has_patient else
                      "CHECK: headers mention patient fields; regroup by patient before use",
                      "all_ids": groups.tolist(), "folds": folds}, out / "splits.json")
    facts = {
        "records": len(rows),
        "sampling_rates": dict(Counter(r["fs"] for r in rows)),
        "lengths_s": dict(Counter(r["seconds"] for r in rows)),
        "alarm_x_truth": {f"{a} | {'true' if t else 'false' if t == 0 else '?'}": c for (a, t), c in by_type.items()},
        "true_alarm_rate": round(float(np.mean([r["true_alarm"] for r in rows if r["true_alarm"] is not None])), 3),
        "pulse_channels (ABP, PLETH)": {str(k): v for k, v in pulse.items()},
        "signal_sets_top": {" + ".join(k): v for k, v in sig_sets.most_common(8)},
        "header_comment_keys": dict(comment_keys.most_common(10)),
        "patient_identifiers_found": has_patient,
    }
    print(json.dumps(facts, indent=1)[:2500])
    save_facts("cinc2015", facts)


# ----------------------------------------------------------------------------------- Sleep-EDF
def do_sleepedf():
    import hashlib
    from caf.data import sleepedf as S
    sums = RAW / "sleepedf" / "sha1.txt"
    if sums.exists():                                  # verify every file against MNE's checksums
        folder = RAW / "sleepedf" / "physionet-sleep-data"
        bad = []
        for line in sums.read_text().split("\n"):
            if line.strip():
                sha, fname = line.strip().split()
                p = folder / fname
                if not p.exists() or hashlib.sha1(p.read_bytes()).hexdigest() != sha:
                    bad.append(fname)
        if bad:
            raise RuntimeError(f"{len(bad)} Sleep-EDF files missing or corrupt: {bad[:5]}")
        print("Sleep-EDF: all", len(sums.read_text().split()) // 2, "files match their SHA1")
    nights = S.find_nights(RAW / "sleepedf")
    out = PROC / "sleepedf"
    out.mkdir(parents=True, exist_ok=True)
    facts, subjects = {"nights": {}}, set()
    for psg, hyp, subj, night in nights:
        d = S.load_night(psg, hyp, with_signals=True)
        keep = d["keep"]
        np.savez_compressed(out / f"SC4{subj:02d}{night}.npz", X=d["X"][keep], y=d["y"][keep],
                            emg=d["emg"][keep], subject=subj, night=night)
        y_all, y = d["y"], d["y"][keep]
        facts["nights"][f"SC4{subj:02d}{night}"] = {
            "epochs_kept": int(keep.sum()),
            "stage_counts": {S.STAGES[k]: int((y == k).sum()) for k in range(5)},
            "movement_epochs_kept": int((y == -2).sum()),
            "movement_epochs_all": int((y_all == -2).sum()),
            "unknown_epochs_kept": int((y == -1).sum()),
        }
        subjects.add(subj)
        print(f"Sleep-EDF SC4{subj:02d}{night}: {int(keep.sum())} epochs, movement {int((y == -2).sum())}")
    subs = np.array(sorted(subjects))
    folds = folds_from_groups(splits.grouped_stratified_kfold(subs, np.zeros(len(subs), int), k=5, seed=0))
    splits.check_folds(folds, subs.tolist())
    splits.save_json({"rule": "5 subject-wise folds (both nights of a subject stay together); val = next fold",
                      "all_ids": subs.tolist(), "folds": folds}, out / "splits.json")
    tot = Counter()
    for v in facts["nights"].values():
        tot.update(v["stage_counts"])
        tot["movement"] += v["movement_epochs_kept"]
    facts.update(n_nights=len(nights), n_subjects=len(subs), totals=dict(tot))
    save_facts("sleepedf", facts)


# ----------------------------------------------------------------------------------- TEP
def do_tep():
    from caf.data import tep as E
    out = PROC / "tep"
    out.mkdir(parents=True, exist_ok=True)
    facts = {}
    for split in ("train", "test"):
        X, fault, run, onset = E.convert_split(RAW / "tep_rieth", split, n_runs=50)
        np.savez_compressed(out / f"{split}.npz", X=X, fault=fault, run=run, onset=onset)
        checks = {f"fault_{k}": E.onset_check(X, fault, onset, fault_id=k) for k in (1, 2, 6)}
        facts[split] = {"X_shape": list(X.shape), "faults": sorted(set(fault.tolist())),
                        "runs_per_fault": int((fault == 1).sum()), "documented_onset": onset,
                        "estimated_onset": checks}
        print(f"TEP {split}: {X.shape}, documented onset {onset}, estimated {checks}")
        del X
    ids_tr = [f"tr{r}" for r in range(1, 41)]
    ids_va = [f"tr{r}" for r in range(41, 51)]
    ids_te = [f"te{r}" for r in range(1, 51)]
    folds = [{"train": ids_tr, "val": ids_va, "test": ids_te}]
    splits.check_folds(folds)
    splits.save_json({"rule": "train = training runs 1-40, val = 41-50, test = testing runs 1-50 "
                              "(training and testing seeds do not overlap, per the dataset description)",
                      "all_ids": None, "folds": folds, "groups": E.GROUPS}, out / "splits.json")
    facts["groups"] = {g: len(v) for g, v in E.GROUPS.items()}
    save_facts("tep", facts)


# ----------------------------------------------------------------------------------- report
def do_report():
    parts = ["# X0 data report", "", "Generated by `caf/exp/x00_setup.py report`. Raw facts are in the JSON files next to this one.", ""]
    for name in ("pamap2", "cinc2015", "sleepedf", "tep"):
        p = RES / f"{name}.json"
        parts.append(f"## {name}")
        parts.append("")
        if not p.exists():
            parts += ["not processed yet", ""]
            continue
        d = json.loads(p.read_text())
        if name == "pamap2":
            parts.append(f"Included subjects (LOSO): {d['included']}; excluded: {d['excluded']}")
            parts.append("")
            parts.append("| subject | hours | activities | windows | NaN hand | NaN chest | NaN ankle | transitions |")
            parts.append("|---|---|---|---|---|---|---|---|")
            for sid, s in d["subjects"].items():
                nf = s["nan_fraction_per_imu"]
                parts.append(f"| {sid} | {s['hours']} | {len(s['seconds_per_activity'])} | {s['windows_total']} | "
                             f"{nf['hand']} | {nf['chest']} | {nf['ankle']} | {s['activity_segments']} |")
        elif name == "cinc2015":
            for k in ("records", "sampling_rates", "lengths_s", "true_alarm_rate", "pulse_channels (ABP, PLETH)",
                      "patient_identifiers_found", "header_comment_keys"):
                parts.append(f"- **{k}:** {d[k]}")
            parts.append("- **alarm x truth:**")
            for k, v in sorted(d["alarm_x_truth"].items()):
                parts.append(f"  - {k}: {v}")
            parts.append("- **most common signal sets:**")
            for k, v in d["signal_sets_top"].items():
                parts.append(f"  - {k}: {v}")
        elif name == "sleepedf":
            parts.append(f"- nights {d['n_nights']}, subjects {d['n_subjects']}")
            parts.append(f"- epoch totals (trimmed): {d['totals']}")
        elif name == "tep":
            for split in ("train", "test"):
                parts.append(f"- {split}: {d[split]}")
            parts.append(f"- channel groups (variables): {d['groups']}")
        parts.append("")
    (RES / "data_report.txt").write_text("\n".join(parts), encoding="utf-8")   # plan stays the only .md
    print("\n".join(parts))


if __name__ == "__main__":
    steps = {"pamap2": do_pamap2, "cinc": do_cinc, "sleepedf": do_sleepedf, "tep": do_tep, "report": do_report}
    for arg in sys.argv[1:] or ["report"]:
        steps[arg]()
