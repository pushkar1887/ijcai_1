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
TRUST = dict(kappa=0.5, down=0.8, up=0.2)                                   # scores without waiting (wait=0)
W_MIN = 0.1
