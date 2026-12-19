import numpy as np

from caf import vouch
from caf.exp import study_tep as s


def test_windows_and_rows_line_up():
    Z = np.random.default_rng(0).normal(size=(2, s.H * s.HOURS, s.V))
    F = s.hourly(Z); A = s.rows(F)
    assert A.shape == (2, 2, s.HOURS - 1, 2 * s.V + 1)
    assert np.allclose(A[0, 1, 3, 5], Z[1, 4 * s.H: 5 * s.H, 5].mean()) and np.allclose(A[0, 1, 3, s.V + 5], Z[1, 3 * s.H: 4 * s.H, 5].mean())


def test_few_matches_plain_greedy():
    g = np.random.default_rng(1); X = g.normal(size=(400, 105)) @ g.normal(size=(105, 105)); X[:, -1] = 1; M = X.T @ X / 400
    ban = np.zeros((s.J, s.CONST), bool); ban[np.arange(s.J), np.arange(s.J)] = ban[np.arange(s.J), s.V + np.arange(s.J)] = True
    D = s.few(M, ban)
    for j in (0, 17):
        S = [s.CONST]
        for _ in range(s.NPART):
            q = min((c for c in range(s.CONST) if not ban[j, c] and c not in S),
                    key=lambda c: M[j, j] - M[S + [c], j] @ np.linalg.solve(M[np.ix_(S + [c], S + [c])], M[S + [c], j]))
            S.append(q)
        assert set(np.flatnonzero(D[j])) == set(S) | {j}


def test_a_clean_bias_moves_errors_along_its_pattern():
    g = np.random.default_rng(2); D = np.zeros((2, s.J, 105)); D[:, np.arange(s.J), np.arange(s.J)] = 1
    D[:, :, :104] += 0.1 * g.normal(size=(2, s.J, 104)); sc = np.ones((2, s.J)); S = s.patterns(D, sc, (0, 1))
    A = np.zeros((2, 1, 1, 105)); A[0, 0, 0, 7] = A[0, 0, 0, s.V + 7] = 4.0
    q = np.stack([A[b] @ D[b].T for b in (0, 1)], -2).reshape(1, -1)
    assert np.allclose(q[0], 4 * S[7, :, 0]) and vouch.scores(q, vouch.unit(S)).argmax() == 7


def test_fault_starts_on_time_and_first_reads_the_right_window():
    z = np.random.default_rng(3).normal(size=(1, s.H * s.HOURS)); g = np.random.default_rng(0)
    for fam in s.FAMS:
        y = s.corrupt(z, fam, [8], [1.0], g); d = np.flatnonzero(y[0] != z[0])
        assert d[0] in (8 * s.H, 8 * s.H + 1)
    b = np.zeros((1, 23), bool); b[0, 6] = b[0, 7] = True; m = np.arange(23)[None]
    assert s.first(b, m, [8])[0] == 7                                              # window 7 covers hour 8 (the first faulty one)


def test_noise_floor_is_one_way():
    g = np.random.default_rng(4); Z = g.normal(size=(3, s.H * s.HOURS, 2)); N, ref = s.noise(Z); Y = Z.copy(); Y[:, 200:, 0] = Y[:, 199:200, 0]
    Y[:, :, 1] += 5 * np.sin(np.arange(Y.shape[1]) / 3)[None]                        # the world adds movement to sensor 1
    M, _ = s.noise(Y, ref); base = np.median(N, (0, 1)); drop = np.maximum(base - M, 0)
    assert (drop[:, 9:, 0] > 3).all() and drop[:, :9, 0].max() < 1 and drop[:, :, 1].max() < 0.3


def test_boundary_sensor_is_not_blamed_but_still_blocks():
    g = np.random.default_rng(5); U = vouch.unit(g.normal(size=(s.J, 2 * s.J, 2)) * np.repeat(np.eye(2), s.J, 0)[None])
    r = s.Rule.__new__(s.Rule); r.b, r.rule, r.wait, r.floor, r.edge, r.U, r.g = (0, 1), "vouch", 0, True, True, U, (1.0, 1.0)
    q = np.zeros((1, 1, 3, s.J)); q[0, 0, :2] = 9 * U[0, :, 0].reshape(2, s.J); ok = np.ones((1, 1), bool)
    assert r.read(q, ok)[0][0, 0] < 1                                               # looks like xmeas_1 alone: nobody is blamed
    q[0, 0, :2] = 9 * U[8, :, 0].reshape(2, s.J); v, m, _ = r.read(q, ok); assert v[0, 0] > 1 and m[0, 0] == 8
    q[:] = 0; q[0, 0, 2, 0] = 5; v, m, _ = r.read(q, ok); assert v[0, 0] == 5 and m[0, 0] == 0    # its own noise floor may blame it
