"""Post-hoc partition of existing alarms. No refit, tuning or new test cases."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transfer_eval import groups, load, OUT, CACHE, k, x8


def diagnose(block):
    path = OUT / block
    ep = json.loads((path / 'episodes.json').read_text())
    cond = np.array([e['condition'] for e in ep[:210]])
    valid, test = load(CACHE / block, 'local')
    loge = k.cle(groups(test[0]), groups(valid[:5]).reshape(-1, 6), seed=691)
    with np.load(path / 'local.npz') as z:
        h = z['thresholds']
        a, b = z['hits'][:, z['idx']], z['placebo'][:, z['idx']]
        fb = z['fb'][z['idx']]
    events = k.cusum_events(loge, h)[:, np.arange(19, 960, 4) >= 160]
    np.testing.assert_allclose(events[cond > 0].sum((0, 1, 3))/48000, fb)
    with (path / 'overlap.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['threshold', 'alarm_rate', 'injection_hits', 'unmodified_hits', 'shared_hits',
                    'injection_only_hits', 'unmodified_only_hits'])
        w.writerows(zip(h, fb, a.sum(0), b.sum(0), (a & b).sum(0), (a & ~b).sum(0), (~a & b).sum(0)))
    with (path / 'false_alarms.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['threshold', 'condition', 'count', 'rate_per_group_hour', *x8.GROUPS])
        for j in [0, -1]:
            for i in range(1, 21):
                counts = events[cond == i, :, j].sum((0, 1))
                w.writerow([h[j], i, counts.sum(), counts.sum()/2400, *counts])
            print(block, h[j], events[cond > 0, :, j].sum((0, 1)))


if __name__ == '__main__':
    for block in ['dev', 'check']:
        diagnose(block)
