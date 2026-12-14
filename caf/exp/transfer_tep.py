"""Run from root with .venv/Scripts/python -I caf/exp/transfer_tep.py dev (or check)."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'caf/exp'), str(ROOT)]
import kill_test as k
import x08_tep as x8
import transfer_models as tm

CACHE = ROOT / 'data/proc/transfer'
OUT = ROOT / 'caf/results/transfer'
GAUGES = [[i for i in ids if i < 41] for ids in x8.GI]


def data(block):
    x, f, r, _ = x8.load("train")
    fit = x[(f == 0) & (r <= 40)]
    mu, sd = fit.mean((0, 1)), fit.std((0, 1)) + 1e-6
    valid = (x[(f == 0) & (r > 40)] - mu) / sd
    fit = (fit - mu) / sd
    del x
    x, f, r, onset = x8.load("test")
    lo = {'dev': 1, 'check': 11}[block]
    mask = (r >= lo) & (r < lo + 10)
    base, f, r = (x[mask] - mu) / sd, f[mask], r[mask]
    assert len(base) == 210 and len(fit) == 40 and len(valid) == 10
    streams = [base]
    episodes = []
    for s in range(2):
        corrupted = base.copy()
        for i, (kind, run) in enumerate(zip(f, r)):
            rng = np.random.default_rng([8000, int(kind), int(run), s])
            fault = x8.draw_fault(rng, base.shape[1], onset)
            changed, _ = x8.apply_fault(x8.to_groups(base[i:i+1])[0], fault)
            m, c = fault['group'], fault['channel']
            corrupted[i, :, x8.GI[m][c]] = changed[:, m, c]
            episodes.append(dict(**fault, run=int(run), condition=int(kind), schedule=s))
        streams.append(corrupted)
    return fit, valid, streams, f, onset, episodes


def save_scores(cache, name, arrays):
    train = arrays[0]
    q1, med, q3 = np.percentile(train, [25, 50, 75], axis=(0, 1)).astype('f')
    def standard(a):
        return ((a - med) / np.maximum(q3 - q1, .01))[..., :41]
    std = [standard(a) for a in arrays[1:]]
    assert all(np.isfinite(a).all() for a in std)
    np.savez(cache / (name + '.npz'), valid=std[0], test=np.stack(std[1:]))


def fit_scores(block):
    cache = CACHE / block
    cache.mkdir(parents=True, exist_ok=True)
    fit, valid, streams, _, _, episodes = data(block)
    (cache / 'episodes.json').write_text(json.dumps(episodes, default=int))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(block, device, torch.__version__, flush=True)
    sets = [fit, valid] + streams
    mats = tm.classical(fit)
    def raw(x, name):
        vals = x[:, 16:]
        if name == 'last':
            vals = vals - x[:, 15:-1]
        if name in mats:
            vals = vals @ mats[name]
        if name == 'pca':
            vals = np.square(vals)
        return np.abs(vals).reshape(len(x), -1, 4, 52).mean(2)
    for name in ['magnitude', 'last', *mats]:
        save_scores(cache, name, [raw(x, name) for x in sets])
    start = time.time()
    low, high = fit.min((0, 1)), fit.max((0, 1))
    for seed in range(3):
        for model, labels in [('self', ['self']), ('graph', ['graph']), ('tran', ['pass1', 'pass2'])]:
            keys = [f'{label}_{seed}' for label in labels]
            target = CACHE / f'{model}_{seed}.pt'
            if all((cache / (key + '.npz')).exists() for key in keys):
                continue
            def transform(x):
                return (x - low) / np.maximum(high - low, 1e-6) if model == 'tran' else x
            if block == 'dev':
                net, losses = tm.train(model, seed, transform(fit), device)
                torch.save(net.state_dict(), target)
                (cache / f'{model}_{seed}.json').write_text(json.dumps(losses))
                print(model, seed, 'loss', losses[0], losses[-1], flush=True)
            else:
                net = tm.TwoPass(52) if model == 'tran' else tm.GraphForecast(52, 15 if model == 'graph' else 0)
                net.load_state_dict(torch.load(target, map_location='cpu', weights_only=True))
                net.to(device).eval()
            pred = [tm.predict(net, transform(x), device) for x in sets]
            for j, name in enumerate(keys):
                save_scores(cache, name, [a[j] for a in pred])
            print(keys, 'saved', round(time.time()-start), 's', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('block', choices=['dev', 'check'])
    torch.set_num_threads(4)
    fit_scores(parser.parse_args().block)
