"""Render the frozen evaluation block from the saved score tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1] / 'results/transfer'
with (out / 'check/budgets.csv').open() as f:
    rows = list(csv.DictReader(f))
with (out / 'check/summary.csv').open() as f:
    table = {r['method']: r for r in csv.DictReader(f)}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.7, 5.35), gridspec_kw={'width_ratios':[1.32, 1]})
fig.subplots_adjust(left=.068, right=.975, bottom=.23, top=.76, wspace=.40)
fig.text(.053, .916, 'Which changes help isolate the faulty sensor group?', fontsize=18, weight='bold')
fig.text(.053, .85, 'Tennessee Eastman  /  second block  /  420 injected episodes across 210 simulations', color='#475569', fontsize=11)
lines = [('local','Level + motion, peer discount','#00695c'), ('combined','Level + motion','#3676b2'),
         ('self','Self-only forecast','#ba6818'), ('graph','Graph forecast','#776398')]
for name, label, color in lines:
    rr = [r for r in rows if r['method'] == name and r['budget'] != 'fixed']
    x = np.unique([float(r['budget']) for r in rr])
    y = [100*np.mean([float(r['ID']) for r in rr if float(r['budget']) == b]) for b in x]
    ax.plot(x, y, marker='o', ms=4, color=color, lw=2, label=label)
    if name == 'local':
        null = [100*float(r['null_ID']) for r in rr]
        ax.plot(x, null, color='#6b7280', lw=1.6, ls='--', label='Unmodified replay of same runs')
ax.set_xscale('log')
ax.set_xticks([.005,.01,.025,.05,.1,.25,.5], ['.005','.01','.025','.05','.1','.25','.5'])
ax.set_xlabel('Allowed false alarms per group-hour  (log scale)', labelpad=8)
ax.set_ylabel('First alarm identifies correct group (%)')
ax.set_ylim(-1, 68)
ax.legend(frameon=False, fontsize=8, loc='upper left')
ax.set_title('Matched budgets on the evaluation curves', loc='left', weight='bold', fontsize=11)
labels = ['Peer discount','No discount','Motion only','Self only','Graph','Two passes']
keys = ['local','combined','motion','self','graph','pass2']
for i, key in enumerate(keys):
    v = float(table[key]['fixed_FB'])/.005
    bx.barh(i, v, height=.55, color='#00695c' if i == 0 else '#abbad0')
    bx.text(v+3, i, f'{v:.1f}×', va='center', fontsize=10)
bx.set_xlim(0, max(float(table[key]['fixed_FB'])/.005 for key in keys)*1.24)
bx.set_yticks(range(len(labels)), labels)
bx.invert_yaxis()
bx.axvline(1, ls=':', color='#a32c2c')
bx.set_title('Thresholds chosen on clean runs', loc='left', weight='bold', fontsize=11)
bx.set_xlabel('False alarms as a multiple of the 0.005 target', labelpad=8)
for a in [ax,bx]:
    a.spines[['right','top','left']].set_visible(False)
    a.set_axisbelow(True)
    a.grid(axis='y' if a == ax else 'x', color='#e4e9ef')
    a.tick_params(length=0, pad=6, labelsize=9)
fig.text(.053,.047,'Dashed line shows how often the peer-discount rule earns the same credit without an injection. Neural results average three seeds.',fontsize=9,color='#475569')
fig.savefig(out / 'comparison.png', dpi=150)
