"""The recipe must be exactly what E0 evaluated: the first-round winner (caf/exp/e0.py, variant "R old ratio, clear .5") plus the recheck of round 2."""
import sys
from pathlib import Path

import pytest

from caf import recipe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))


@pytest.mark.parametrize("field", ["plant", "wearables", "icu"])
def test_recipe_is_the_variant_that_passed(field):
    from dataclasses import replace
    import e0
    first, now = e0.variants(field)["R old ratio, clear .5"], getattr(recipe, field.upper())
    assert replace(first, recheck=True) == now and e0.upgrade(field)["recipe"] == now
    assert field == "plant" or e0.upgrade(field)["first recipe"] == first


def test_three_broken_sensors_out_of_six_are_named_and_only_they():
    """Why HuGaDB gets sets of three: own checks of six sensors, three of them far out, the others at healthy size."""
    import numpy as np
    from itertools import combinations

    from caf import core
    g = np.random.default_rng(0)
    S = np.zeros((6, 12, 2))                                                # two own checks per sensor
    for m in range(6):
        S[m, 2 * m:2 * m + 2] = np.eye(2)
    sets = [(np.array(list(combinations(range(6), k))), core.basis(np.concatenate([S[np.array(list(combinations(range(6), k)))[:, i]] for i in range(k)], -1))) for k in (1, 2, 3)]
    q = np.abs(g.standard_normal((200, 12))) * 0.2
    q[:, [0, 1, 4, 5, 6, 7]] += g.uniform(8, 12, (200, 6))                  # sensors 0, 2 and 3
    for smax, exact in ((2, 0.0), (3, 1.0)):
        p = core.Part("inside", 1, np.ones(12), np.ones(6, bool), sets[:smax], tau=1.2)
        B = p.raw(q, recipe.HUGADB)[0]
        assert ((B > 1) == np.array([1, 0, 1, 1, 0, 0], bool)).all(1).mean() == exact


@pytest.mark.parametrize("field,data", [("wearables", "dsads"), ("icu", "vtac"), ("plant", "plant")])
def test_vouch2_is_the_development_variant_that_was_chosen(field, data):
    """VOUCH-2 (freeze-2) = the frozen recipe with exactly the changes of the development variant "I2+I3" (caf/exp/dev2.py), in every field."""
    import dev2
    opt, nrel = recipe.V2[field]
    assert (opt, nrel) == dev2.VARIANTS("s1", data)["I2+I3"]
    frozen = getattr(recipe, field.upper())
    assert {k for k in frozen.__dataclass_fields__ if getattr(frozen, k) != getattr(opt, k)} == {"shape", "combine"}
    assert recipe.V2["hugadb"][0].smax == 3 and recipe.V2["hugadb"][0].combine == "fisher"
