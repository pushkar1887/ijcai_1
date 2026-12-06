"""Numbers quoted in the plan's 'X6 status' and 'X7 CinC half' blocks vs caf/results/x06/summary.txt.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x06.py"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
S = Path(r"D:\ijcai\caf\results\x06\summary.txt").read_text()
fails = 0
CASES = [
    ("| Monitor (keep all) | 1.000 | 0.000 | 39.2 |", "Monitor (keep all)      1.000  0.000    39.2"),
    ("| SQI rule (a priori) | 0.483 | 0.739 | 35.3 | 0.75 / 0.86 / 0.56 / 0.73 / 0.67 |",
     "SQI rule                0.483  0.739    35.3   Asysto 0.75 (0.59)  Bradyc 0.86 (0.39)  Tachyc 0.56 (0.66)  Ventri 0.73 (0.22)  Ventri 0.67"),
    ("| Flags-only fused heads | 0.949 | 0.507 | 63.0 | 0.76 / 0.74 / 0.89 / 0.35 / 0.50 |",
     "Flags-only fused        0.949  0.507    63.0   Asysto 0.76 (1.00)  Bradyc 0.74 (0.93)  Tachyc 0.89 (0.95)  Ventri 0.35 (0.94)  Ventri 0.50"),
    ("| ERASE v3 (PTT) | 0.949 | 0.509 | 63.1 | 0.72 / 0.77 / 0.89 / 0.37 / 0.50 |",
     "ERASE v3 (PTT)          0.949  0.509    63.1   Asysto 0.72 (1.00)  Bradyc 0.77 (0.98)  Tachyc 0.89 (0.94)  Ventri 0.37 (0.94)  Ventri 0.50"),
    ("| **ERASE v3.1 (PTT)** | 0.949 | **0.513** | **63.3** | 0.73 / 0.79 / 0.89 / 0.37 / 0.52 |",
     "ERASE v3.1 (PTT)        0.949  0.513    63.3   Asysto 0.73 (1.00)  Bradyc 0.79 (0.96)  Tachyc 0.89 (0.95)  Ventri 0.37 (0.93)  Ventri 0.52"),
    ("| ERASE v3 (z) | 0.942 | 0.491 | 61.2 | 0.72 / 0.77 / 0.67 / 0.35 / 0.48 |",
     "ERASE v3 (z)            0.942  0.491    61.2   Asysto 0.72 (1.00)  Bradyc 0.77 (0.93)  Tachyc 0.67 (0.94)  Ventri 0.35 (0.94)  Ventri 0.48"),
    ("| M = 3, all faults (n = 603) | 0.16 | 0.08 | 0.04 | 0.72 |",
     "ERASE v3.1 (PTT)     M=3 all faults n= 603  isolated 0.16  wrong 0.08  multiple 0.04  missed 0.72"),
    ("| M = 3, PLETH mimic | 0.25 | 0.07 | 0.03 | 0.65 |",
     "ERASE v3.1 (PTT)     M=3 fault on PLETH n= 201  isolated 0.25  wrong 0.07  multiple 0.03  missed 0.65"),
    ("| M = 2, all faults (n = 1,111) | 0.02 | 0.03 | 0.28 | 0.68 |",
     "ERASE v3.1 (PTT)     M=2 all faults n=1111  isolated 0.02  wrong 0.03  multiple 0.28  missed 0.68"),
    ("| M = 2, PLETH mimic | 0.04 | 0.01 | **0.47** | 0.49 |",
     "ERASE v3.1 (PTT)     M=2 fault on PLETH n= 424  isolated 0.04  wrong 0.01  multiple 0.47  missed 0.49"),
    ("| M = 2, ECG em noise | 0.01 | 0.04 | 0.10 | 0.85 |",
     "ERASE v3.1 (PTT)     M=2 fault on ECG   n= 546  isolated 0.01  wrong 0.04  multiple 0.10  missed 0.85"),
    ("2-pulse **0.24** vs 1-pulse **0.04**", "2-pulse records: 71 suppressed; exactly one role suspect 0.24"),
    ("ECG share of named causes 0.43 (n = 23)", "named causes: {'ECG': 10, 'ABP': 7, 'PLETH': 6}; ECG share 0.43"),
    ("v3 (PTT) 0.05–0.18; v3.1 (PTT) 0.18–0.50; z 0.7–1.0", "ERASE v3 (PTT): [0.12, 0.05, 0.12, 0.18, 0.12]; ERASE v3.1 (PTT): [0.35, 0.18, 0.25, 0.5, 0.35]; ERASE v3 (z): [1.0, 0.7, 1.0, 1.0, 1.0]"),
    ("(−0.30 to −2.09)".replace("\u2212", "-"), "ECG-ABP -2.091"),
    ("| Injected PLETH mimic, M = 2: detected (1 - missed) | **0.49** | 0.08 |",
     "ERASE v3 (PTT)       M=2 fault on PLETH n= 424  isolated 0.04  wrong 0.01  multiple 0.44  missed 0.51"),
    ("| Injected ABP mimic, M = 2: detected | **0.39** | 0.10 |",
     "ERASE v3 (z)         M=2 fault on ABP   n= 141  isolated 0.03  wrong 0.04  multiple 0.03  missed 0.90"),
]
for p, s in CASES:
    a, b = p in plan, s in S
    print(f"{'OK ' if a and b else 'BAD'} plan {a} source {b}: {p[:60]}")
    fails += not (a and b)
print("\nFAILED:", fails)
