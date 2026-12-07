"""Stage 2 (plan §U): TranAD smoke reproduction with imperial-qore/TranAD (commit 7ffb98d) on one dataset it ships.
Runs inside a clone of that repo on a GitHub Actions CPU runner; no TranAD file is edited.

Replicates main.py's __main__ block for --model TranAD --retrain: 5 training epochs, scores on train and test,
POT threshold on the mean score (src/pot.py pot_eval, which applies point-adjust before computing F1), and the
diagnosis metrics HitRate@P% and NDCG@P%. Seeds are fixed (the repo sets none). Added, from the same scores
and the same POT threshold: precision / recall / F1 WITHOUT point-adjust.
Note: main.py loads one entity per dataset (SMD: machine-1-1; MSL: C-1), while the paper's SMD uses
machine-1-1, 2-1, 3-2 and 3-7.
Usage: python -I stage2_tranad.py <path to TranAD clone> <SMD|MSL> <output json>
"""
import json
import os
import sys

repo, ds, out = os.path.abspath(sys.argv[1]), sys.argv[2], os.path.abspath(sys.argv[3])
os.chdir(repo)
sys.path.insert(0, repo)
sys.argv = ["main.py", "--model", "TranAD", "--dataset", ds, "--retrain"]

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)

import main as T  # noqa: E402  (src.parser reads sys.argv at import)

train_loader, test_loader, labels = T.load_dataset(ds)
model, optimizer, scheduler, epoch, _ = T.load_model("TranAD", labels.shape[1])
trainD, testD = next(iter(train_loader)), next(iter(test_loader))
trainO, testO = trainD, testD
trainD, testD = T.convert_to_windows(trainD, model), T.convert_to_windows(testD, model)
for e in range(epoch + 1, epoch + 6):
    T.backprop(e, model, trainD, trainO, optimizer, scheduler)
model.eval()
loss, _ = T.backprop(0, model, testD, testO, optimizer, scheduler, training=False)
lossT, _ = T.backprop(0, model, trainD, trainO, optimizer, scheduler, training=False)
lossTfinal, lossFinal = np.mean(lossT, axis=1), np.mean(loss, axis=1)
labelsFinal = (np.sum(labels, axis=1) >= 1) + 0
res, _ = T.pot_eval(lossTfinal, lossFinal, labelsFinal)
res.update(T.hit_att(loss, labels))
res.update(T.ndcg(loss, labels))
pred = lossFinal > res["threshold"]
f1, p, r, tp, tn, fp, fn, auc = T.calc_point2point(pred, labelsFinal)
out_d = {"repo_commit": os.popen("git rev-parse HEAD").read().strip(), "dataset": ds,
         "entity": {"SMD": "machine-1-1", "MSL": "C-1"}.get(ds), "n_test": int(len(labelsFinal)),
         "anomaly_rate": float(labelsFinal.mean()), "n_features": int(labels.shape[1]),
         "as_is_point_adjusted": {k: float(v) for k, v in res.items()},
         "no_point_adjust": dict(f1=float(f1), precision=float(p), recall=float(r), TP=int(tp), FP=int(fp),
                                 FN=int(fn), threshold=float(res["threshold"]))}
with open(out, "w") as fh:
    json.dump(out_d, fh, indent=1)
print(json.dumps(out_d, indent=1))
