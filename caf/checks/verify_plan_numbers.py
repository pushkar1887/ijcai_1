"""Cross-check: every number quoted in the plan's X2-X5 status blocks against the result files.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_plan_numbers.py"""
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
R = Path(r"D:\ijcai\caf\results")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")  # typographic minus
fails = 0


def row(path, method):
    for line in (R / path).read_text(encoding="utf-8").splitlines():
        if line.startswith(method):
            return [float(x) for x in re.findall(r"-?\d+\.\d+|(?<=\s)\d+(?=\s*$)", line[len(method):])]
    raise KeyError(method)


def check(label, result_val, plan_str):
    global fails
    ok_plan = plan_str in plan
    print(f"{'OK ' if ok_plan else 'BAD'} {label}: result {result_val} | plan has '{plan_str}': {ok_plan}")
    fails += not ok_plan


def r3(x):
    return f"{x:.3f}"


# X2 part 2, both seeds: corrupted-changing (4th number) and clean alarms (last)
for name, plan_name in (("ERASE v3 (critic)", "**ERASE v3 (critic)**"), ("HMM fused", "HMM fused"),
                        ("Flags-only HMM (per sensor)", "Flags-only HMM, per sensor"), ("Vote L-of-M", "2-of-3 vote"),
                        ("Recon-FD (same decoder)", "Recon-FD (same decoder)"), ("ERASE v3 (z)", "ERASE v3 (z only)")):
    a = row("x02/pipeline.txt", name)
    b = row("x02/pipeline_recheck_seed1_data2028.txt", name)
    if name == "ERASE v3 (critic)":
        check(f"X2 {name} corr-changing", (a[3], b[3]), f"**{r3(a[3])} / {r3(b[3])}**")
    else:
        check(f"X2 {name} corr-changing", (a[3], b[3]), f"{r3(a[3])} / {r3(b[3])}")
    if len(a) > 5:
        alarms = (int(a[-1]), int(b[-1]))
        check(f"X2 {name} clean alarms", alarms, f"{alarms[0]} / {alarms[1]}")

# X3 table rows (first five numbers)
for name, plan_name in (("HMM fused", "HMM fused"), ("Gated HMM fused", "Gated HMM fused"),
                        ("Flags-only HMM (per sensor)", "Flags-only HMM (per sensor)"),
                        ("Vote L-of-M", "2-of-3 vote"), ("Recon-FD (same decoder)", "Recon-FD (same decoder)"),
                        ("ERASE v3 (z+critic)", "ERASE v3 (z + critic)"), ("ERASE v3 (critic)", "**ERASE v3 (critic)**")):
    v = row("x03/summary.txt", name)
    cells = " | ".join(r3(x) for x in v[:5])
    check(f"X3 {name} cells", v[:5], f"| {plan_name} | {cells} |")
x3 = (R / "x03/summary.txt").read_text()
for ref in ("Gated HMM fused", "Recon-FD (same decoder)", "Flags-only HMM (per sensor)", "HMM fused", "Vote L-of-M"):
    m = re.search(re.escape(f"ERASE v3 (critic) - {ref}") + r"\s+corrupted-changing acc\s+([+-]\d\.\d+)\s+95% CI \[([+-]\d\.\d+), ([+-]\d\.\d+)\]", x3)
    d, lo, hi = (float(m.group(i)) * 100 for i in (1, 2, 3))
    check(f"X3 CI vs {ref}", (d, lo, hi), f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
m = re.search(r"ERASE v3 \(critic\)\s+([\d.]+) per IMU-hour", x3)
check("X3 critic false alarms/h", m.group(1), f"{float(m.group(1)):.1f} per IMU-hour")

# X4 overall
x4 = (R / "x04/summary.txt").read_text()
mA = re.search(r"Set A overall: supervised \(trained on A\) ([\d.]+)\s+ERASE v3 \(critic\), label-free ([\d.]+)\s+Recon-FD ([\d.]+)", x4)
mB = re.search(r"Set B overall: supervised \(trained on A\) ([\d.]+)\s+ERASE v3 \(critic\), label-free ([\d.]+)\s+Recon-FD ([\d.]+)", x4)
check("X4 set A", mA.groups(), f"| {mA.group(1)} | {mA.group(2)} | {mA.group(3)} |")
check("X4 set B", mB.groups(), f"| {mB.group(1)} | {mB.group(2)} | {mB.group(3)} |")
for fam in ("mimic", "rotation", "axis_swap", "noise_burst", "gain"):
    m = re.search(fam + r"\s+([\d.]+) / ([\d.]+) / ([\d.]+)", x4)
    check(f"X4 {fam}", m.groups(), m.group(2))

# X5 rows: ERASE accuracy and DEFER-INCONSISTENT
x5 = (R / "x05/summary.txt").read_text().splitlines()
for line in x5:
    mm = re.match(r"\s*(\d)\s+(\d)\s+(\d)\s+[<=>]\s+\|(.*)\|(.*)\|(.*)", line)
    if not mm:
        continue
    accs = re.findall(r"[\d.]+", mm.group(4))
    e7 = re.findall(r"[\d.]+", mm.group(6))
    erase = accs[-1]
    check(f"X5 M={mm.group(1)} e={mm.group(2)} s={mm.group(3)} ERASE acc", erase, erase)
    check(f"X5 M={mm.group(1)} e={mm.group(2)} s={mm.group(3)} D-INCONS", e7[3], e7[3])
print("\nFAILED CHECKS:", fails)
