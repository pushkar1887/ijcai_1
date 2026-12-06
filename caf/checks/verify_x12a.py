"""Every X12a / X3-R1 / X4-R1 / X5 number quoted in the plan, checked against the X12a result files."""
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")

R = Path(r"D:\ijcai\caf\results\x12a")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
S = (R / "summary.txt").read_text()
T = (R / "tradeoff_posthoc.txt").read_text()
B = (R / "subject108_check.txt").read_text()
M2 = (R / "m2_group_check.txt").read_text()
fails = 0


def chk(label, in_plan, src, in_src):
    global fails
    a, b = in_plan in plan, in_src in src
    print(f"{'OK ' if a and b else 'BAD'} {label}: plan '{in_plan}' {a} | source '{in_src}' {b}")
    fails += not (a and b)


def chk_val(label, in_plan, value):
    global fails
    a = in_plan in plan
    print(f"{'OK ' if a else 'BAD'} {label}: plan '{in_plan}' {a} | computed {value}")
    fails += not a


# validity
chk("c* 0.70 fold 108", "0.70 in fold 108", S, "108: c*=0.70 114.2->80.6")
chk("108 at 80.6", "80.6", S, "114.2->80.6")
chk("7/8 folds", "7 of 8 folds", S, "folds <= 2 x bound at c*: 7/8")
chk("pooled 11.6", "rate stays 11.6", S, "c*  11.57")
chk("w/o 108 3.03", "3.03 per IMU-hour at c = 1", T, " 1.00     18.87          3.03")
chk("w/o 108 c=0.7 2.10", "2.10 at c = 0.7", T, " 0.70     13.29          2.10")
# X5
chk_val("(3,0,1) -4.0", "-4.0 (0.808 vs 0.848)", round(100 * (0.808 - 0.848), 1))
chk("(3,0,1) row", "0.808 vs 0.848", S, "3 0 1    0.848  0.848  0.805    0.792    0.808")
chk_val("(3,1,0) +3.8", "gain +3.8", round(100 * (0.794 - 0.756), 1))
chk("(3,1,0) row", "M = 3 isolation 0.98", S, "0.31/0.98")
chk("(3,1,1) D-INCO 0.15", "0.55 → 0.15".replace("→", "→"), S, "3 1 1    0.531  0.531  0.609    0.487    0.520    0.562     0.55/0.65        0.33/0.35              0.15")
chk("tradeoff detect at 0.12", "from 0.41 to 0.11 in X3 and from 0.91 to 0.27", T, " 0.12      2.01          0.10      13.5 |        +1.5      0.11     0.89 |       -2.0       +3.9     0.27")
chk("tradeoff c=1 detect", "+2.1 to +1.5", T, " 1.00     18.87          3.03     114.2 |        +2.1      0.41")
# X3-R1
chk("cs vs flags", "+2.0 [+0.9, +3.3]", S, "corrupted-stable +2.0 [+0.9, +3.3]")
chk("cc vs flags", "-1.5 [-3.7, -0.0]", S, "corrupted-changing -1.5 [-3.7, -0.0]")
chk("endo vs crit cs", "-1.0 [-2.2, -0.2]", S, "corrupted-stable -1.0 [-2.2, -0.2]")
chk("endo vs crit clean", "-1.8 [-4.7, +0.2]", S, "clean-stable -1.8 [-4.7, +0.2]")
chk("detect 0.414->0.164", "0.414 → 0.164", S, "0.737  0.414  0.846")
chk("isol 0.885", "0.846 → 0.885", S, "0.737  0.164  0.885")
chk("loss flags 2.6", "2.6 (flags-only) vs 4.5 (HMM fused)", S, "0.831    2.6")
# X4-R1
chk("set B -1.7", "-1.7 [-3.7, +0.8]", S, "[c=1] - supervised: -1.7 [-3.7, +0.8]")
chk("endo effect B", "+2.3 [-0.1, +4.9]", S, "+2.3 [-0.1, +4.9]")
chk("gain", "0.512 → **0.654**", S, "B gain         0.617 / 0.512 / 0.654")
chk("noise", "0.572 → 0.773", S, "B noise_burst  0.898 / 0.572 / 0.773")
chk("rotation", "0.735 → 0.635", S, "B rotation     0.610 / 0.735 / 0.635")
chk("axis", "0.848 → 0.786", S, "B axis_swap    0.819 / 0.848 / 0.786")
chk("mimic", "0.950 → 0.921", S, "A mimic        0.900 / 0.950 / 0.921")
chk("sat", "0.785 → 0.798", S, "B saturation   0.736 / 0.785 / 0.798")
chk("set A -1.6", "set A -1.6", S, "both c=1 (the endogenous effect): -1.6")
# 108 and M=2
chk("108 alarms", "140, 124 and 124", B, "108: alarms [140, 124, 124]")
chk("108 pairs", "+0.49 to +0.57", B, "h-c +0.53, h-a +0.49, c-a +0.57")
chk("others pairs", "-0.26 to +0.06", B, "c-a +0.06")
chk("M2 pooled 0.53", "0.53 (SE 0.04)", M2, "c* all-IMU groups      detect 0.62 (n=192)  isolate 0.53 (n=135 alarmed)")
chk("M2 subset 0.46", "it is 0.46", M2, "c* subset groups       detect 0.60 (n=192)  isolate 0.46")
print("\nFAILED:", fails)
