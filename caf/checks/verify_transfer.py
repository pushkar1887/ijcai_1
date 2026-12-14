"""Validate the saved TEP pilot and summarize paired contrasts by run index."""
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'results/transfer'


def read(name, path):
    files = sorted(path.glob(name + '_[012].npz')) or [path / (name + '.npz')]
    assert len(files) == (3 if name in ('graph', 'self', 'pass1', 'pass2', 'naive') else 1)
    records = []
    for file in files:
        with np.load(file) as z:
            a = dict(z)
        assert a['hours'] == 48000 and a['hits'].shape == (420, 120)
        rates = np.maximum.accumulate(a['fb'][::-1])[::-1]
        selected = [np.where(rates <= b)[0][0] for b in a['levels']]
        val = np.maximum.accumulate(a['val_fb'][::-1])[::-1]
        fixed = np.where(val <= a['levels'][0])[0][0]
        np.testing.assert_array_equal(a['idx'], selected + [fixed])
        actual, placebo = (a[key][:, selected] for key in ['hits', 'placebo'])
        records.append((actual.mean(1), placebo.mean(1), (actual & ~placebo).mean(1),
                        actual[:, 0], a['hits'][:, fixed], a['fb'][fixed], fixed))
    return [np.mean(x, 0) for x in zip(*records)], [r[-1] for r in records]


def verify(block):
    path = OUT / block
    episodes = json.loads((path / 'episodes.json').read_text())
    r = np.array([e['run'] for e in episodes])
    ids = np.unique(r)
    np.testing.assert_array_equal(ids, np.arange(1, 11) + (10 if block == 'check' else 0))
    assert len({(e['condition'], e['run'], e['schedule']) for e in episodes}) == 420
    assert all((r == i).sum() == 42 for i in ids)
    families = np.array([e['family'] for e in episodes])
    with (path / 'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 14
    fixed, scores = {}, {}
    for row in rows:
        name = row['method']
        values, fixed[name] = read(name, path)
        for v, key in zip(values, ['ID', 'null_ID', 'unique_ID', 'strict', 'fixed_ID', 'fixed_FB']):
            np.testing.assert_allclose(v.mean(), float(row[key]))
        for family in np.unique(families):
            np.testing.assert_allclose(values[0][families == family].mean(), float(row[family]))
        scores[name] = np.array([values[0][r == i].mean() for i in ids])
    draws = np.random.default_rng(731).integers(0, 10, (20000, 10))
    pairs = [('local', 'self'), ('local', 'combined'), ('combined', 'self'),
             ('motion', 'motion_high'), ('graph', 'self'), ('pass2', 'pass1'), ('local', 'naive'),
             ('local', 'motion'), ('combined', 'motion')]
    with (path / 'contrasts.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['A', 'B', 'difference_pp', 'lower_pp', 'upper_pp', 'positive_of_10'])
        for a, b in pairs:
            d = 100 * (scores[a]-scores[b])
            lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
            w.writerow([a, b, d.mean(), lo, hi, (d > 0).sum()])
    print(block, 'passed', len(rows), 'methods, episodes by family', np.unique(families, return_counts=True))
    return fixed


if __name__ == '__main__':
    assert verify('dev') == verify('check'), 'frozen thresholds changed'
    print('Fixed thresholds agree across blocks.')
