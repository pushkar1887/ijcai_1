"""Frozen candidate and controls. Call after transfer_tep.py for the same block."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transfer_eval import groups, load, score
from transfer_tep import CACHE, GAUGES, data

EXTRA = dict(naive=True, level=False, motion_high=False, motion=False, combined=False, local=False)


def features(x):
    w = np.lib.stride_tricks.sliding_window_view(x[..., :41], 20, axis=1)[:, ::4]
    return (np.abs(w).mean(-1), np.log(.001 + np.abs(np.diff(w, axis=-1)).mean(-1)))


def normalize(arrays):
    q1, med, q3 = np.percentile(arrays[0], [25, 50, 75], axis=(0, 1)).astype('f')
    return [(x - med) / np.maximum(q3-q1, .01) for x in arrays[1:]]


def discount(x):
    peaks = groups(x)
    out = np.empty_like(x)
    for m, idx in enumerate(GAUGES):
        others = np.delete(peaks, m, axis=-1)
        out[..., idx] = x[..., idx] - np.median(others, axis=-1, keepdims=True)
    return out


def build(block):
    cache = CACHE / block
    fit, valid, streams, *_ = data(block)
    lev, high = map(normalize, zip(*(features(x) for x in [fit, valid] + streams)))
    motion = [np.abs(x) for x in high]
    combined = [np.maximum(a, b) for a, b in zip(lev, motion)]
    for name, xs in [('level', lev), ('motion_high', high), ('motion', motion),
                     ('combined', combined), ('local', [discount(x) for x in combined])]:
        np.savez(cache / (name + '.npz'), valid=xs[0], test=np.stack(xs[1:]))
    for seed in range(3):
        valid, test = [np.maximum(a, b) for a, b in zip(load(cache, 'last'), load(cache, f'self_{seed}'))]
        np.savez(cache / f'naive_{seed}.npz', valid=valid, test=test)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('block', choices=['dev', 'check'])
    block = parser.parse_args().block
    build(block)
    score(block, EXTRA)
