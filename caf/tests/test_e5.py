"""E5 (plan 10) on made-up data only: the two new switches keep VOUCH-3 exactly when off, and the arms of dev2's variant set e5."""
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]

from caf import core, recipe  # noqa: E402
from caf.fields import plant  # noqa: E402
from test_core import field, toy  # noqa: E402
import dev2  # noqa: E402

OPT = core.Options(windows=(1,), wait=0, smax=1, shape="window", combine="fisher")


def test_switches_are_off_in_vouch3():
    assert core.Options().insample is False and all(o.insample is False for o, _ in recipe.V3.values())
    assert plant.Plant.spread is True


def test_insample_scales_come_from_the_fit_that_saw_the_world():
    """No scale by worlds: every world's errors under the fit on all K worlds, so no pair fits; the K left-out peaks stay (T1)."""
    fd = field(toy(np.random.default_rng(3), 6))
    calls, f0 = [], fd.fit
    fd.fit = lambda W: (calls.append(tuple(W)), f0(W))[1]
    a = core.Vouch(fd, range(6), OPT)
    n_out = len(calls)
    calls.clear()
    b = core.Vouch(fd, range(6), replace(OPT, insample=True))
    assert n_out == 6 + 15 + 1 + 6 and len(calls) == 6 + 1                 # without it also the pairs and the one fit's left-out errors
    assert len(a.peaks) == len(b.peaks) == 6
    assert b.one.parts[0].s.mean() < a.one.parts[0].s.mean()               # errors on fitted data are smaller


def test_spread_off_keeps_the_level_relations_only():
    g = np.random.default_rng(0)
    world = np.repeat([0, 1, 2, 3], 3)
    P = plant.Plant(g.normal(size=(12, 24, 3)), world, np.ones((12, 5), bool), 4, 3, world == 0)
    e = lambda fd: {k: v.shape[-1] for k, v in fd.errors(fd.fit([1, 2]), fd.data[1]).items()}      # noqa: E731
    on = e(P.field([1, 2]))
    plant.Plant.spread = False
    try:
        off = e(P.field([1, 2]))
    finally:
        plant.Plant.spread = True
    assert off["between"] * 2 == on["between"] and {k: v for k, v in off.items() if k != "between"} == {k: v for k, v in on.items() if k != "between"}


ARMS = {"V3", "no gate", "no inside checks", "no between relations", "no pooled scales", "no evidence sum"}
MORE = {"wearables": {"no scale by worlds", "no longer windows", "no waiting", "no joint relation", "no pairs", "no recheck"},
        "plant": {"no scale by worlds", "no longer windows", "no waiting", "no boundary rule", "no spread relations"},
        "icu": {"no joint relation", "no pairs", "no recheck"}}
INSIDE = {"wearables": ("between", "joint", "copy"), "plant": ("between", "copy"), "icu": ("timing", "joint", "copy")}


def test_e5x_arm():
    """E5X: the between (ICU timing) and joint kinds removed together, nothing else; on the plant it is E5's "no between relations"."""
    for d, f in dev2.FIELD.items():
        arms, v3 = dev2.VARIANTS("e5x", d), recipe.V3[f][0]
        if f == "plant":
            assert arms == {} and dev2.cross(f) == dev2.E5(f)["no between relations"][0]
            continue
        (name, (o, nrel)), = arms.items()
        assert name == dev2.CROSS and nrel == 1 and o.kinds == ("inside", "copy") and replace(o, kinds=v3.kinds) == v3, d


def test_e5l_arms():
    """E5L: E5's arms of each locked set's field, the copy check as an arm (VOUCH-2's options), no boundary rule, E5X's arm where there is
    a joint relation; no locked set is read."""
    import e5l
    n = {"luo": 14, "hydraulic": 11, "vitaldb": 11}
    for d, f in e5l.FIELD.items():
        arms, v3 = e5l.arms(d), recipe.V3[f][0]
        assert len(arms) == n[d] and list(arms)[0] == "V3" and arms["V3"] == v3, d
        assert arms[e5l.COPY] == recipe.V2[f][0] and "no boundary rule" not in arms
        assert (dev2.CROSS in arms) == (f != "plant")
        assert set(arms) - {e5l.COPY, dev2.CROSS} == set(dev2.E5(f)) - {"no boundary rule"}, d
        for name, o in arms.items():
            diff = [x.name for x in fields(core.Options) if getattr(o, x.name) != getattr(v3, x.name)]
            assert len(diff) == (0 if name == "V3" or name in dev2.SPREAD_OFF else 1), (d, name, diff)


def test_e5_arms():
    for d, f in dev2.FIELD.items():
        arms = dev2.VARIANTS("e5", d)
        assert set(arms) == ARMS | MORE[f], d
        v3 = arms["V3"][0]
        assert v3 == recipe.V3[f][0] and list(arms)[0] == "V3"
        assert arms["no inside checks"][0].kinds == INSIDE[f]
        for n, (o, nrel) in arms.items():
            diff = [x.name for x in fields(core.Options) if getattr(o, x.name) != getattr(v3, x.name)]
            assert nrel == 1 and "copy" in o.kinds, (d, n)
            assert diff == ([] if n in ("V3",) or n in dev2.SPREAD_OFF else diff[:1]) and (len(diff) == 1 or n == "V3" or n in dev2.SPREAD_OFF), (d, n, diff)
