"""Fault-injection correctness (plan X0 step 5)."""
import numpy as np
import pytest

from caf.data import inject as inj

FS = 100.0


def _stream(T=20000, C=6, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T) / FS
    base = np.sin(2 * np.pi * 1.8 * t)[:, None] * np.linspace(1, 2, C)[None]
    return base + 0.1 * rng.standard_normal((T, C))


def _fault(fam, a=1000, b=1500, C=6, T=20000, seed=1):
    rng = np.random.default_rng(seed)
    p = inj.draw_params(fam, rng, FS, a, b - a, T, n_cols=C, noise_lengths={"em": 20000})
    return inj.Fault(fam, 0, a, b, p)


NON_ECG = [f for f in inj.ALL_FAMILIES if f != "nstdb"]


@pytest.mark.parametrize("fam", NON_ECG)
def test_outside_window_untouched_and_deterministic(fam):
    x = _stream()
    f = _fault(fam)
    y1, y2 = inj.apply(x, f), inj.apply(x, f)
    assert np.array_equal(np.nan_to_num(y1, nan=-9e9), np.nan_to_num(y2, nan=-9e9))
    outside = np.ones(len(x), bool)
    outside[f.start:f.end] = False
    assert np.array_equal(y1[outside], x[outside])
    if fam not in ("hold",):
        assert not np.allclose(np.nan_to_num(y1[f.start:f.end]), x[f.start:f.end])


def test_specific_semantics():
    x = _stream()
    y = inj.apply(x, _fault("dropout"))
    assert np.isnan(y[1000:1500]).all()
    y = inj.apply(x, _fault("stuck"))
    assert np.allclose(y[1000:1500], x[999])
    f = _fault("mimic")
    y = inj.apply(x, f)
    s0 = f.params["src_start"]
    assert np.allclose(y[1000:1500], x[s0:s0 + 500])
    off = f.params["min_offset"]
    assert s0 + 500 <= 1000 - off or s0 >= 1500 + off      # source never near the fault window
    f = _fault("rotation")
    y = inj.apply(x, f)
    for g in f.params["groups"]:
        assert np.allclose(np.linalg.norm(y[1000:1500, g], axis=1), np.linalg.norm(x[1000:1500, g], axis=1))


def test_noise_burst_hits_requested_snr():
    x = _stream(T=20000)
    f = _fault("noise_burst", a=2000, b=12000, T=20000)
    y = inj.apply(x, f)
    sig_p = x[2000:12000].var(0)
    noise_p = (y[2000:12000] - x[2000:12000]).var(0)
    snr = 10 * np.log10(sig_p / noise_p)
    assert np.allclose(snr, f.params["snr_db"], atol=0.3)


def test_nstdb_uses_bank_and_snr():
    x = _stream(T=20000, C=1)
    rng = np.random.default_rng(3)
    bank = {"em": rng.standard_normal(30000)}
    p = inj.draw_params("nstdb", rng, FS, 2000, 10000, 20000, noise_lengths={"em": 30000})
    y = inj.apply(x, inj.Fault("nstdb", 0, 2000, 12000, p), noise_bank=bank)
    snr = 10 * np.log10(x[2000:12000].var() / (y[2000:12000] - x[2000:12000]).var())
    assert abs(snr - p["snr_db"]) < 0.3


def test_schedule_coverage_no_overlap_and_mask():
    rng = np.random.default_rng(5)
    T, M = 200000, 3
    changes = np.arange(5000, T, 20000)
    faults = inj.schedule(T, M, FS, [f for f in NON_ECG], rng, coverage=0.2, changes=changes, n_cols=6)
    total = sum(f.end - f.start for f in faults)
    assert 0.18 * T <= total <= 0.3 * T
    for f1, f2 in zip(faults, faults[1:]):
        assert f1.end <= f2.start                      # one faulty sensor at a time
    near = np.mean([np.min(np.abs(changes - f.start)) <= 10 * FS for f in faults])
    assert near >= 0.3
    X = np.stack([_stream(T, 6, s) for s in range(M)], 1)
    Y, mask = inj.inject(X, faults)
    assert mask.sum() == total
    assert np.array_equal(np.nan_to_num(Y[~mask]), X[~mask])


def test_log_roundtrip(tmp_path):
    rng = np.random.default_rng(6)
    faults = inj.schedule(50000, 3, FS, ["bias", "mimic", "rotation"], rng, n_cols=6)
    path = tmp_path / "log.json"
    inj.save_log(faults, path)
    back = inj.load_log(path)
    X = np.stack([_stream(50000, 6, s) for s in range(3)], 1)
    assert np.array_equal(inj.inject(X, faults)[0], inj.inject(X, back)[0])
