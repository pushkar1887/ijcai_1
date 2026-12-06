"""Numbers quoted in the plan's 'ERASE v3.1 status' and 'X7 status' blocks, checked against the result files.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_v31_x07.py"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
R = Path(r"D:\ijcai\caf\results")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
B = (R / "x12b/summary.txt").read_text()
X7 = (R / "x07/summary.txt").read_text()
P0 = (R / "x02/pipeline_v31.txt").read_text()
P1 = (R / "x02/pipeline_recheck_seed1_data2028_v31.txt").read_text()
fails = 0


def chk(label, in_plan, src, in_src):
    global fails
    a, b = in_plan in plan, in_src in src
    print(f"{'OK ' if a and b else 'BAD'} {label}: plan {a} | source {b}")
    fails += not (a and b)


def comp(label, in_plan, value, expect):
    global fails
    a = in_plan in plan
    ok = a and abs(value - expect) < 0.051
    print(f"{'OK ' if ok else 'BAD'} {label}: plan {a} | computed {value:.3f} vs quoted {expect}")
    fails += not ok


# V1 (X2 synthetic): v3 and v3.1 rows of the v31 files
chk("V1 seed0 v3 cc", "0.965 → **0.968**", P0, "ERASE v3 (critic)                            1.000                   0.990                   0.986                   0.965")
chk("V1 seed0 v31 cc", "0.965 → **0.968**", P0, "ERASE v3.1 (critic)                          1.000                   0.991                   0.986                   0.968")
chk("V1 seed1 v31", "0.906 → **0.916**", P1, "0.916                   0.979       0.827   0.510   0.878   12.4            2")
chk("V1 seed1 v3", "0.750 → **0.878**", P1, "0.906                   0.979       0.825   0.510   0.750    9.0            4")
chk("V1 delays", "18.9 → 20.3", P0, "18.9")
# V2-V3
chk("V2 108", "114.2 → 40.3", B, "108: c*=1.00 40.3->40.3")
chk("V2 pooled", "18.87 → 7.25", B, "pooled c=1   7.25")
chk("V3 c*", "0.18 in 7, 1.00 in fold 108", B, "folds with c* > 0.12: 8/8")
chk("V3 detect", "detection at c* 0.158", B, "0.733  0.158")
# V4
chk("V4 cs", "+1.8 [+0.9, +2.8]", B, "corrupted-stable +1.8 [+0.9, +2.8]")
chk("V4 cc", "-0.8 [-2.1, +0.3]", B, "corrupted-changing -0.8 [-2.1, +0.3]")
# V5 / V6
chk("V5 210", "(2, 1, 0) -2.4", B, "acc c=1 0.479 (-2.4 vs HMM)")
chk("V5 301", "(3, 0, 1) -5.1", B, "acc c=1 0.797 (-5.1 vs HMM)")
chk("V5 310", "(3, 1, 0) **+5.2**", B, "acc c=1 0.809 (+5.2 vs HMM)")
chk("V5 320", "(3, 2, 0) -1.4 (v3: +6.6)", B, "acc c=1 0.355 (-1.4 vs HMM)")
chk("V6", "0.49 at c = 1, 0.50 at c*", B, "c=1 iso 0.49 (n=187)  c*: detect 0.42  iso 0.50")
# V7
chk("V7 rotation", "rotation 0.693 vs 0.734 (-0.041)", B, "B rotation     0.610 / 0.735 / 0.734 / 0.693")
chk("V7 axis", "axis swap -0.008", B, "B axis_swap    0.819 / 0.848 / 0.845 / 0.837")
chk("V7 gain", "gain 0.601", B, "B gain         0.617 / 0.512 / 0.503 / 0.601")
chk("V7 setB", "-0.9 [-3.6, +2.1]", B, "(critic+endo 0.8/0.2) [c=1] - supervised: -0.9 [-3.6, +2.1]")
# self-check numbers
chk("320 c=1", "0.435 (v3) to 0.355 (v3.1); HMM fused is 0.369", B, "(3,2,0)  HMM 0.369")
chk("320 c*", "-1.2 (0.400 → 0.388)", B, "c* 0.388 (+2.0)")
comp("311 c=1", "-3.1 at c = 1 (0.487 → 0.456)", 100 * (0.456 - 0.487), -3.1)
chk("median rule", "X3 detection 0.41 (v3) and 0.37 (v3.1)", B, "X3 detect 0.367; X3 corrupted-stable - flags +1.9")
# X7
for row in ("task (z)                       0.423   0.520    0.328      0.001       0.94       0.90       0.85      11.0",
            "learned physical (critic)      0.855   0.992    0.720     -0.161       0.97       0.96       0.96       7.0",
            "Kalman physical (cadence)      4.202   4.216    4.188      2.339       0.92       0.91       0.89       5.0"):
    chk(f"X7 row {row[:12]}", row.split()[2] if row.startswith("task") else row.split()[3], X7, row)
chk("X7 ratio", "2.02×", X7, "L critic / L z = 2.02")
chk("X7 delay", "11.0 vs 7.0 steps: 1.57×", X7, "ratio 1.57")
chk("X7 FA", "0.6 / 1.8 / 11.6", X7, "78.1 ( 0.6x)     50.4 ( 1.8x)     32.6 (11.6x)")
chk("X7 FA critic", "0.3 / 1.0 / 6.7", X7, "44.2 ( 0.3x)     28.7 ( 1.0x)     18.9 ( 6.7x)")
chk("X7 FA kalman", "2.2 / 9.5 / **83.5**", X7, "302.7 ( 2.2x)    267.8 ( 9.5x)    234.8 (83.5x)")
chk("X7 plain", "0.3 / 0.8 / 5.0", X7, "37.4 ( 0.3x)     23.1 ( 0.8x)     14.0 ( 5.0x)")
chk("X7 iso", "| **0.96** | 0.3 / 1.0 / 6.7", X7, "1.18   -0.1     0.96")
chk("X7 C", "0.5 vs -0.1 steps", X7, "offset C: z 0.5 vs critic -0.1")
comp("X7 separation", "1.02 vs 0.42 = 2.4×", (0.855 + 0.161) / (0.423 - 0.001), 2.4)
print("\nFAILED:", fails)
