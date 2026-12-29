"""Plan 5.14, step 0b-2 (plan 15, row 28): every registered test has, in every fold, enough worlds for its promise. The limits of T1 and T4
are finite only if 1/(K+1) <= alpha, K = the training worlds of a fold (split versions: the worlds of the half that sets the limit).

The smallest K of each test's folds, with where it comes from. Development sets counted from the benches on 2026-12-29 (VTaC, CinC 2015,
TEP, PAMAP2, multi-mode TEP); the locked sets from their written definitions (plan 7.5), nothing of them is read here.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\k_alpha.py      (also run by caf/checks/verify_plan.py)
"""
import sys

# (test, set, smallest K over the folds, alpha, source)
TESTS = [
    ("E0, rounds 2-5", "PAMAP2", 7, 0.125, "8 people, one left out (bench)"),
    ("E0, rounds 2-5", "TEP", 16, 0.125, "16 training faults per fold (bench)"),
    ("E0, rounds 2-5", "CinC 2015 (split)", 118, 0.125, "second half of the training records (bench)"),
    ("E1, E3, E8, rounds 2-5", "DSADS", 7, 0.125, "8 people, one left out"),
    ("E1, E3, E8, rounds 2-5", "REALDISP", 16, 0.10, "17 people, one left out"),
    ("E1, E3, E8, rounds 2-5", "VTaC (split)", 353, 0.10, "second half of the training and validation records (bench)"),
    ("E1, E3, rounds 2-5", "multi-mode TEP", 21, 0.10, "21 to 23 training faults per fold (mode 4 without fault 7; bench)"),
    ("E8", "multi-mode TEP", 27, 0.10, "every fault with a usable window left out once (mode 4: 27)"),
    ("E2", "HuGaDB", 12, 0.10, "the 12 other people with healthy recordings (E2's exact test)"),
    ("E2", "REALDISP (ideal recordings)", 16, 0.10, "17 people, one left out"),
    ("E2", "LBNL", 8, 0.10, "8 training worlds per fold (E2 diagnosis, H5)"),
    ("E1R, E1R-2, E1R-3, E3R, E8R", "Luo 2020", 27, 0.10, "10 folds of 3 people, 27 learn (plan 7.5)"),
    ("E1R, E1R-2, E1R-3, E3R, E8R", "hydraulic rig", 30, 0.10, "6 folds over 36 worlds, 30 learn (plan 7.5)"),
    ("E1R, E1R-2, E1R-3, E3R, E8R", "VitalDB (split)", 150, 0.10, "half of the 300 training and validation cases (plan 7.5)"),
]
KNOWN = {("E2", "LBNL")}                                                    # found by the E2 diagnosis; E2 stays as it ran (plan 15, row 28)


def check():
    """[(test, set, K, alpha, reachable)], and whether the only unreachable ones are the known ones."""
    rows = [(t, d, K, a, 1 / (K + 1) <= a + 1e-12) for t, d, K, a, _ in TESTS]
    bad = {(t, d) for t, d, _, _, ok in rows if not ok}
    return rows, bad == KNOWN


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rows, fine = check()
    for (t, d, K, a, ok), (*_, src) in zip(rows, TESTS):
        print(f"{'ok ' if ok else 'BAD'}  {t:30s} {d:28s} K = {K:4d}  alpha {a:<6}  1/(K+1) = {1 / (K + 1):.3f}  ({src})")
    print("only the known case fails (E2, LBNL)" if fine else "a new test cannot reach its promise")
    raise SystemExit(0 if fine else 1)
