import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
import study_icu as s  # noqa: E402
from caf import vouch  # noqa: E402

WIN = (284.0, 300.0)
BEAT = np.arange(0.4, 300, 0.8)


def rec(B, d=(0.0, np.nan, 0.4, np.nan, 0.4, np.nan)):
    d = np.array(d)
    blank = np.full((7, 4, 5), np.nan)
    return dict(delays=d, calm_rel=np.array([s.relations(B, d, w) for w in s.CALM_WIN]), calm_in=blank)


def test_unmatched_counts_each_direction():
    late = BEAT + 0.4
    assert s.unmatched(BEAT, late, 0.4, WIN)[0] == 0 and s.unmatched(late, BEAT, -0.4, WIN)[0] == 0
    lost = late[(late < 290) | (late > 294)]                                          # the pulse disappears for 4 s
    assert s.unmatched(lost, BEAT, -0.4, WIN)[0] == 0 and s.unmatched(BEAT, lost, 0.4, WIN)[0] == 5
    assert s.unmatched(np.array([]), BEAT, 0.0, WIN) == (0, 0) and s.unmatched(BEAT, np.array([]), 0.0, WIN)[0] > 10


def test_lost_lead_is_named_and_lost_pulse_is_not():
    B = [BEAT, BEAT + 0.01, None, BEAT + 0.4]
    r = rec(B)
    f = np.full((4, 5), 0.1)
    U = lambda w: np.stack([np.diag(w[:, m].astype(float)) for m in range(4)])         # noqa: E731
    gone = [np.array([]), B[1], None, B[3]]
    e, w = s.errors(s.relations(gone, r["delays"], WIN), np.full((4, 5), np.nan), r, ("each",), f)
    v = vouch.scores(np.nan_to_num(e) * 5, U(w))
    assert v.argmax() == 0 and v.max() > 2                                             # lead 2 and the pulse both vouch against lead 1
    weak = [B[0], B[1], None, np.array([])]
    e, w = s.errors(s.relations(weak, r["delays"], WIN), np.full((4, 5), np.nan), r, ("each",), f)
    n = s.names_of(("each",))
    assert {n[i] for i in np.flatnonzero(np.nan_to_num(e) > 0)} == {"ecg0 beat needs PLETH", "ecg1 beat needs PLETH"}


def test_a_pair_that_never_agreed_is_not_used():
    B = [BEAT, np.arange(0.1, 300, 0.53), None, BEAT + 0.4]
    e, _ = s.errors(s.relations(B, rec(B)["delays"], WIN), np.full((4, 5), np.nan), rec(B), ("each",), np.full((4, 5), 0.1))
    assert np.isnan(e[[0, 6]]).all() and np.isfinite(e[[2, 8]]).all()
