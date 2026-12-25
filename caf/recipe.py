"""The recipe that E0 chose (plan 5.7). One place, used by every experiment after the freeze. Do not change after the tag freeze-1.

The same in every field: ratio score, gate that also opens for a clearly best explanation, pairs of sensors, 95% quantiles, and a recheck of
bigger sets when the best set was only clearly best but still leaves more than a healthy world (E0 round 2: a strong fault hid a second one).
Per field only: which relations exist, window lengths, and how many windows in a row (the ICU has one decision per alarm).
"""
from dataclasses import replace

from caf.core import Options

_SAME = dict(contrast=False, gate=True, clear=0.5, q=0.95, recheck=True)
WEARABLES = Options(kinds=("between", "inside", "joint"), windows=(1, 4, 8), wait=2, smax=2, **_SAME)
HUGADB = replace(WEARABLES, smax=3)                                         # 6 sensors; 77 of its files have three broken gyroscopes
ICU = Options(kinds=("timing", "inside", "joint"), windows=(1,), wait=0, smax=2, **_SAME)
PLANT = Options(kinds=("between", "floor", "shape"), windows=(1, 4, 8), wait=2, smax=1, **_SAME)       # 41 sensors: single sensors only
USE = {"wearables": "all", "plant": "all", "icu": "one"}                    # exact promise: every left-out fit agrees; ICU: split

# VOUCH-2 (round 2, plan 5.10; frozen at the tag freeze-2). Chosen on development data only (caf/results/dev2/dev2.txt): the same two changes
# in every field, as the score settings of freeze-1 were the same in every field. I2: scales, gate and channel scales from all healthy windows
# of the left-out worlds pooled at 0.99, every world the same weight. I3: the parts add their evidence (-log of the healthy tail) instead of
# taking the largest. Tried and left out: disjoint witnesses (I5), a price for a second sensor (I6). The limit is unchanged, so T1 holds.
# Value: (Options, relations per target).
_V2 = dict(shape="window", qw=0.99, combine="fisher")
V2 = {"wearables": (replace(WEARABLES, **_V2), 1), "icu": (replace(ICU, **_V2), 1), "plant": (replace(PLANT, **_V2), 1),
      "hugadb": (replace(HUGADB, **_V2), 1)}

# VOUCH-3 (round 4, plan 5.13; frozen at the tag freeze-3). Chosen on development data only by the rule of plan 5.11, unchanged
# (caf/results/dev2/r4_select.txt): VOUCH-2 plus R4-A, the inside kind "copy" (does a sensor play back its own past; caf/fields/copycheck.py)
# in every field, as "R4A copy" of sweep r4a. R4-B (scales by context) did not pass. The limit is unchanged, so T1 holds. A bench must also
# compute the copy numbers: wearables B.I.copy = True, plants "copy" in B.kinds, the ICU the case files of caf/exp/icu_copy.py.
V3 = {f: (replace(o, kinds=o.kinds + ("copy",)), n) for f, (o, n) in V2.items()}
TRUST = dict(kappa=0.5, down=0.8, up=0.2)                                   # scores without waiting (wait=0)
W_MIN = 0.1
