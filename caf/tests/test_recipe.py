"""The frozen recipe must be exactly what E0 evaluated (caf/exp/e0.py, variant "R old ratio, clear .5")."""
import sys
from pathlib import Path

import pytest

from caf import recipe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))


@pytest.mark.parametrize("field", ["plant", "wearables", "icu"])
def test_recipe_is_the_variant_that_passed(field):
    import e0
    assert e0.variants(field)["R old ratio, clear .5"] == getattr(recipe, field.upper())
