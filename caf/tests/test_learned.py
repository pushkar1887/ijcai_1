"""Sampling of the supervised baseline: every world has the same say, whatever its length."""
import torch

from caf.baselines.learned import PerWorld


def test_every_world_gives_the_same_number_of_rows_and_only_its_own():
    sizes = [3, 1, 50, 7]
    p = PerWorld([torch.full((n, 2), float(k)) for k, n in enumerate(sizes)])
    g = torch.Generator().manual_seed(0)
    seen = torch.zeros(sum(sizes))
    for _ in range(400):
        i = p.rows(64, g)
        assert torch.bincount(p.x[i][:, 0].long(), minlength=4).tolist() == [16] * 4
        seen += torch.bincount(i, minlength=sum(sizes))
    rate = torch.stack([seen[a:a + n].float() for a, n in ((4, 50),)]).flatten()       # inside one world all rows are equally likely
    assert (rate > 0).all() and rate.std() / rate.mean() < 0.2
    assert len(p.rows(2, g)) == 4                                           # more worlds than rows asked for: one each
