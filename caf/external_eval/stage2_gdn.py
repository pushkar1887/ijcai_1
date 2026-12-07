"""Stage 2 (plan §U): GDN smoke reproduction on the MSL demo shipped with d-ailin/GDN (commit 9853899).
Runs inside a clone of that repo on a GitHub Actions CPU runner; no GDN file is edited.

Trains once with run.sh's settings (seed 5, window 5, dim 64, top-k 5, 30 epochs, val ratio 0.2), then scores
the same predictions three ways:
  (a) repo default report='best': threshold searched over 400 values on the TEST labels; each sensor's errors
      normalised with the TEST set's own median and IQR (evaluate.py:52);
  (b) report='val' (the paper's rule, Sec. 3.6 and 4.3): threshold = max of the validation scores; test errors
      still normalised with test statistics, validation errors with validation statistics;
  (c) held-out: test and validation errors both normalised with the VALIDATION median and IQR; threshold = max
      of the validation scores. Nothing is fitted on test data.
Usage: python -I stage2_gdn.py <path to GDN clone> <output json>
"""
import json
import os
import random
import sys

repo, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.chdir(repo)
sys.path.insert(0, repo)
sys.argv = [sys.argv[0]]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402

SEED = 5
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
os.environ["PYTHONHASHSEED"] = str(SEED)

import main as G  # noqa: E402
from evaluate import get_best_performance_data, get_full_err_scores, get_val_performance_data  # noqa: E402
from util.data import get_err_median_and_iqr  # noqa: E402

train_config = dict(batch=32, epoch=30, slide_win=5, dim=64, slide_stride=1, comment="msl", seed=SEED,
                    out_layer_num=1, out_layer_inter_dim=128, decay=0, val_ratio=0.2, topk=5)
env_config = dict(save_path="msl", dataset="msl", report="best", device="cpu", load_model_path="")
G.train_config = train_config          # train() reads the module-level name in main.py's __main__ block
m = G.Main(train_config, env_config)
m.run()
T, V = np.array(m.test_result), np.array(m.val_result)
labels = [int(x) for x in T[2, :, 0]]
test_scores, normal_scores = get_full_err_scores(m.test_result, m.val_result)
a = get_best_performance_data(test_scores, list(labels), topk=1)
b = get_val_performance_data(test_scores, normal_scores, list(labels), topk=1)


def smooth(e):
    s = np.zeros(e.shape)
    for i in range(3, len(e)):
        s[i] = np.mean(e[i - 3:i + 1])
    return s


st, sv = [], []
for i in range(T.shape[-1]):
    mid, iqr = get_err_median_and_iqr(V[0, :, i], V[1, :, i])
    st.append(smooth((np.abs(T[0, :, i] - T[1, :, i]) - mid) / (abs(iqr) + 1e-2)))
    sv.append(smooth((np.abs(V[0, :, i] - V[1, :, i]) - mid) / (abs(iqr) + 1e-2)))
At, Av = np.max(st, 0), np.max(sv, 0)
thr = float(np.max(Av))
pred = (At > thr).astype(int)
c = (f1_score(labels, pred), precision_score(labels, pred, zero_division=0), recall_score(labels, pred),
     roc_auc_score(labels, At), thr)
names = ("f1", "precision", "recall", "auc", "threshold")
res = {"repo_commit": os.popen("git rev-parse HEAD").read().strip(), "n_test": len(labels),
       "anomaly_rate": float(np.mean(labels)), "n_features": int(T.shape[-1]),
       "a_best_test_threshold": dict(zip(names, map(float, a))),
       "b_val_threshold_test_stats": dict(zip(names, map(float, b))),
       "c_heldout_val_stats": dict(zip(names, map(float, c)))}
with open(out, "w") as fh:
    json.dump(res, fh, indent=1)
print(json.dumps(res, indent=1))
