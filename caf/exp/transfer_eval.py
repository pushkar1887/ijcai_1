"""Common TEP event scoring, with matched unmodified counterfactuals."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transfer_tep import CACHE, GAUGES, OUT, k, x8

BASE = ['magnitude', 'last', 'pca', 'conditional', 'self', 'graph', 'pass1', 'pass2']
NEURAL = {'self', 'graph', 'pass1', 'pass2'}
LEVELS = k.B_TEP * k.FB_MULT


def groups(scores):
    return np.stack([scores[..., ids].max(-1) for ids in GAUGES], -1)


def index_at(rate, limit):
    i, ok = k.matched_h(rate, limit)
    if not ok:
        raise ValueError('Unattainable budget on grid, do not report as a win')
    return i


def evaluate(valid, test, episodes):
    # 5 rank runs, 5 threshold runs. Equal random numbers for ties across all methods and clones.
    cal = valid[:5].reshape(-1, 6)
    def events(a):
        return k.cusum_events(k.cle(a, cal, seed=691))
    v = events(valid[5:])
    val_rates = v.sum((0, 1, 3)) / (v.shape[0] * v.shape[1] * 6 * k.STEP_H_T)
    fixed = index_at(val_rates, k.B_TEP)
    n = test.shape[1]
    times = np.arange(19, 960, 4)
    assert len(episodes) == n*2 and test.shape == (3, n, len(times), 6)
    affected = np.array([ep['condition'] > 0 for ep in episodes[:n]])
    base = events(test[0])
    post = times >= 160
    hours = affected.sum() * post.sum() * 6 * k.STEP_H_T
    fb = base[affected][:, post].sum((0, 1, 3)) / hours
    indices = [index_at(fb, b) for b in LEVELS]
    take = indices + [fixed]
    factual, counter = [], []
    for schedule in range(2):
        actual = events(test[schedule+1])
        for i, ep in enumerate(episodes[schedule*n:(schedule+1)*n]):
            a, b = np.searchsorted(times, [ep['start'], ep['end']])
            for ev, dest in [(actual, factual), (base, counter)]:
                dest.append(k.episode_stats(ev[i], a, b, ep['group'])[1])
        del actual
    hits, placebo = np.stack(factual), np.stack(counter)
    return dict(fb=fb, val_fb=val_rates, thresholds=k.HGRID[take], idx=np.array(take),
                hits=hits, placebo=placebo, levels=LEVELS, hours=float(hours))


def rows(name, records, episodes):
    def selected(key):
        return np.stack([r[key][:, r['idx']] for r in records])
    hits, null = selected('hits'), selected('placebo')
    fam = np.array([ep['family'] for ep in episodes])
    iso = hits[:, :, :-1].mean(-1)
    fb = np.array([r['fb'][r['idx'][-1]] for r in records])
    return dict(method=name, ID=iso.mean(), strict=hits[..., 0].mean(),
                null_ID=null[..., :-1].mean(), unique_ID=(hits & ~null)[..., :-1].mean(),
                net_ID=iso.mean()-null[..., :-1].mean(), fixed_ID=hits[..., -1].mean(),
                fixed_FB=fb.mean(), fixed_FB_max=fb.max(),
                **{f: iso[:, fam == f].mean() for f in x8.FAMILIES})


def load(cache, key):
    with np.load(cache / (key + '.npz')) as z:
        return z['valid'], z['test']


def score(block, extra=None):
    cache = CACHE / block
    dest = OUT / block
    dest.mkdir(parents=True, exist_ok=True)
    episodes = json.loads((cache / 'episodes.json').read_text())
    results, curves = [], []
    for name in BASE + (list(extra) if extra else []):
        recs = []
        for seed in range(3 if name in NEURAL or (extra and name in extra and extra[name]) else 1):
            key = f'{name}_{seed}' if name in NEURAL or (extra and name in extra and extra[name]) else name
            path = dest / (key + '.npz')
            source = cache / (key + '.npz')
            if path.exists() and path.stat().st_mtime_ns > source.stat().st_mtime_ns:
                with np.load(path) as z:
                    rec = dict(z)
            else:
                valid, test = load(cache, key)
                rec = evaluate(groups(valid), groups(test), episodes)
                np.savez_compressed(path, **rec)
            recs.append(rec)
            for j, index in enumerate(rec['idx']):
                curves.append(dict(method=name, seed=seed, budget=LEVELS[j] if j < 9 else 'fixed',
                                   h=k.HGRID[index], validation_FB=rec['val_fb'][index], FB=rec['fb'][index],
                                   ID=rec['hits'][:, index].mean(), null_ID=rec['placebo'][:, index].mean()))
        row = rows(name, recs, episodes)
        results.append(row)
        if len(results) == 1:
            print(*row.keys(), flush=True)
        print(name, *(round(v, 4) for v in list(row.values())[1:]), flush=True)
    for filename, table in [('summary', results), ('budgets', curves)]:
        with (dest / (filename + '.csv')).open('w', newline='') as file:
            w = csv.DictWriter(file, fieldnames=table[0])
            w.writeheader()
            w.writerows(table)
    (dest / 'episodes.json').write_text(json.dumps(episodes, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('block', choices=['dev', 'check'])
    score(parser.parse_args().block)
