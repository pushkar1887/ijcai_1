"""Checks IJCAI27_PLAN.md: numbers against the saved result files, section references, tables, links, leftovers of the old plan.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_plan.py [plan file]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "caf" / "results"
text = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "IJCAI27_PLAN.md").read_text(encoding="utf-8")
plan = text.replace("\u2212", "-")
lines = plan.splitlines()
bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print(("ok   " if ok else "BAD  ") + name + (f": {info}" if info and not ok else ""))


def has(name, want):
    check(name, want in plan, want)


# ------------------------------------------------------------------------------------- numbers
pre = {}
for ln in (R / "pre" / "tep_score.txt").read_text(encoding="utf-8").splitlines():
    m = re.match(r"(old|contrast|gate)\s+(one fit|all fits)\s+promise (\S+) \| net right (\S+) \[(\S+), (\S+)\] \| without stuck (\S+) \| wrong (\S+) \| false blame (\S+)", ln)
    if m:
        pre[m[1], m[2], m[3]] = [float(x) for x in m.groups()[3:]]
    m = re.match(r"(old|contrast|gate)\s+(one fit|all fits)((?:\s+\d\.\d\d){8})$", ln)
    if m:
        pre[m[1], m[2], "moved"] = [float(x) for x in m[3].split()]
E0 = R / "e0"
NAME = "R old ratio, clear .5"


def row(f, name, use="one"):
    """Numbers of one row of an E0 table, one list per block between the bars."""
    v = next(x for x in (E0 / f"{f}.txt").read_text(encoding="utf-8").splitlines() if x.startswith(name + " ") and x.split("|")[0].split()[-1] == use)
    return [re.findall(r"-?\d\.\d{2,3}", c) for c in v.split("|")[1:]]


sh = {}
for ln in (E0 / "shared.txt").read_text(encoding="utf-8").splitlines():
    m = re.match(r"(\w+, .+?)\s+(one|all)\s+(\d\.\d\d)\s+(.+)$", ln)
    if m:
        sh[m[1], m[2]] = re.findall(r"\d\.\d\d", m[4])
for lab, k, u, fits in (("Ratio, no gate", "ratio, no gate", "one", "one"), ("Ratio, strict gate (`e_A <= τ` only)", "ratio, strict gate", "one", "one"),
                        ("**Ratio, clear gate**", "ratio, clear gate .5", "one", "one"), ("Ratio, no gate", "ratio, no gate", "all", "every fit agrees"),
                        ("**Ratio, clear gate**", "ratio, clear gate .5", "all", "every fit agrees")):
    has(f"5.3 table, {k}, {u}", f"| {lab} | {fits} | " + " | ".join(f"{sh[k, u][2 * n]} / {sh[k, u][2 * n + 1]}" for n in (1, 2, 3)) + " |")
one, every = row("plant", NAME), row("plant", NAME, "all")
for al, b in (("0.100", 1), ("0.125", 2), ("0.200", 3)):
    bold = "**" if al == "0.125" else ""
    has(f"5.4 table, promise {al}", f"| {al} | {one[b][1]} / {one[b][0]} | {bold}{every[b][1]} / {every[b][0]}{bold} |")
has("5.4 price", f"the proof costs {float(one[2][1]) - float(every[2][1]):.3f} net right")
a, b = pre["gate", "one fit", "0.111"], pre["gate", "all fits", "0.111"]
has("6.1 wrong names on TEP", f"on TEP it was {100 * b[4]:.1f}% of faults")
has("17 price of the exact promise", f"the exact promise costs {a[0] - b[0]:.3f} net right")

# E0 run card and status table
LAB = {"plant": "Plant (TEP)", "wearables": "Wearables (PAMAP2)", "icu": "ICU (CinC 2015)"}
stop = {m[1]: b for b in (E0 / "stop_rule.txt").read_text(encoding="utf-8").replace("\u2212", "-").split("\n\n") for m in [re.search(r"^(\w+): .*unseen worlds", b, re.M)] if m}
summ, cur = {}, None
for ln in (E0 / "summary.txt").read_text(encoding="utf-8").splitlines():
    m = re.match(r"(\w+), \d+ unseen worlds", ln)
    cur = m[1] if m else cur
    if cur and not m and ln.strip():
        summ[cur, ln[:18].strip() if ln[0] != " " else "cols"] = ln[18:].split()
for f, lab in LAB.items():
    n = re.findall(r"-?\d\.\d{3}", stop[f])
    d = re.search(r"measured false blame \((?:all|one)\): (\S+) against (\S+) \((B\d).*?difference (\S+) \[(\S+), (\S+)\]", stop[f])
    num = re.search(r"1 false blame (\S+) .*?2 net right (\S+) .*?without stuck (\S+) ", stop[f], re.S)
    vs = f"{d[1]} against {d[2]} ({d[3]}), {d[4]} [{d[5]}, {d[6]}]"
    r0 = next((x for x in lines if x.startswith(f"| {lab} | ") and vs in x), "")
    check(f"10 E0 stop rule, {f}", bool(r0) and all(v in r0 for v in num.groups()), r0)
    has(f"0.3 {f}", f"Net right {num[2]} ({num[3]} without stuck faults) at {100 * float(num[1]):.1f}% false blame, exact promise 0.125. At equal false blame: {vs}")
    for key, tail in (("all but stuck", ""), ("kinds new to B7", ", fault kinds new to B7")):
        q = dict(zip(summ[f, "cols"], summ[f, key]))
        has(f"10 E0 baselines, {f}{tail}", f"| {lab}{tail} | **{q['VOUCH']}** | " + " | ".join(q.get(f"B{k}", "–") for k in range(1, 8)) + " |")
tr = {}
for ln in (E0 / "trust.txt").read_text(encoding="utf-8").splitlines():
    c = re.findall(r"\d\.\d{3} ([+-]\d+\.\d) \[([+-]\d+\.\d), ([+-]\d+\.\d)\]", ln)
    if len(c) == 6:
        tr[ln[:52].strip()] = c
for lab, k in (("W3 QMF", "W3 QMF"), ("W6 trained with faults", "W6 trained with faults"), ("**W8 trust, α = 0.125**", "W8 trust (0, 0.5, 0.2) 0.125 0.1"),
               ("**W8 trust, α = 0.20**", "W8 trust (0, 0.5, 0.2) 0.2 0.1"), ("W9 perfect knowledge", "W9 known"),
               ("W8 trust from one fit, α = 0.20 (no proof covers it)", "W8 trust, one fit (0, 0.5, 0.2) 0.2 0.1"),
               ("W6 and W8 together, α = 0.125", "W6+W8 (0, 0.5, 0.2) 0.125 0.1"), ("W6 and W8 together, α = 0.20", "W6+W8 (0, 0.5, 0.2) 0.2 0.1")):
    has(f"10 E0 trust, {k}", f"| {lab} | " + " | ".join("{} [{}, {}]".format(*tr[k][j]) for j in (0, 1, 2, 3, 5)) + " |")
two = {f: row(n, "recipe", u)[-1] for f, n, u in (("wearables", "wearables_f", "all"), ("icu", "icu_f", "one"))}
has("10 E0 two broken", "named completely in {:.0f}% (wearables) and {:.0f}% (ICU) of the cases, and partly in {:.0f}% and {:.0f}%".format(
    *(100 * float(two[f][k]) for k in (0, 1) for f in ("wearables", "icu"))))

# E0 round 2: one change at a time against the first recipe (tag _u1), and the first recipe against the new one (tag _f)
for lab, fl, f, n, u, dec in (("First recipe", "Plant", "plant_u1", "recipe", "all", ""), ("+ jump check", "Plant", "plant_u1", "+ jump", "all", "out"),
                              ("First recipe", "Wearables", "wearables_u1", "recipe", "all", ""), ("+ recheck", "Wearables", "wearables_u1", "+ recheck", "all", "**in**"),
                              ("First recipe", "ICU", "icu_u1", "recipe", "one", ""), ("+ recheck", "ICU", "icu_u1", "+ recheck", "one", "**in**"),
                              ("+ quality indices", "ICU", "icu_u1", "+ quality", "one", "out")):
    r = row(f, n, u)
    has(f"10 E0 round 2, {fl}, {lab}", f"| {lab} | {fl} | {r[0][0]} | {r[2][0]} / {r[2][1]} | {r[4][0]} / {r[4][1]} | {dec} |")
oc, cur = {}, None
for ln in (E0 / "outcomes.txt").read_text(encoding="utf-8").splitlines():
    m = re.match(r"(\w+): VOUCH", ln)
    cur = m[1] if m else cur
    m = re.match(r"\s+(VOUCH|B\d[^,]*?)(?: \(best| *$)", ln)
    who = m[1].split()[0] if m else (who if cur else None)
    m = re.match(r"\s+(one|two) broken\s+(\S+)\s+\d+\s+((?:\s*\d\.\d\d){6})", ln)
    if m and cur:
        oc[cur, who, m[1], m[2]] = m[3].split()
for f, lab in (("plant", "Plant"), ("wearables", "Wearables"), ("icu", "ICU")):
    v, b = oc[f, "VOUCH", "one", "all"], next(oc[k] for k in oc if k[0] == f and k[1] != "VOUCH" and k[2:] == ("one", "all"))
    has(f"10 E0 outcomes, {f}", f"| {lab} | {v[0]} | {v[2]} | {v[3]} | {b[0]} | {b[2]} | {b[3]} |")

easy = [ln for ln in (E0 / "sane.txt").read_text(encoding="utf-8").splitlines() if re.search(r"(\s+\d\.\d\d){5}\s*$", ln)]
check("10 E0 easy case has six methods", len(easy) == 6, str(len(easy)))
for ln in easy:
    has(f"10 E0 easy case, {ln[:36].strip()}", f"| {ln[:36].strip()} | " + " | ".join(ln[36:].split()) + " |")

# E1 run card (fresh data): every row and number rebuilt from caf/results/e1/{e1,outcomes}.txt and caf/results/main_tests.txt
e1 = (R / "e1" / "e1.txt").read_text(encoding="utf-8").replace("\u2212", "-")
NR = {d: dict(re.findall(r"(VOUCH|B\d) (\d\.\d+)", b)) for d, b in re.findall(r"^  (\w+): \d+ unseen worlds, promise \S+\. Net right.*?\n    (.*?)\s+best baseline", e1, re.M)}
WN = {d: n for d, n in re.findall(r"^  (\w+): (\d+) unseen worlds", e1, re.M)}
check("E1 four datasets", set(NR) == {"plant", "dsads", "realdisp", "vtac"}, str(set(NR)))
nob = plan.replace("**", "")                                                # bold marks the best value of a row
hasn = lambda name, want: check(name, want in nob, want)                   # noqa: E731
for d, lab in (("plant", "Multi-mode TEP (0.10)"), ("dsads", "DSADS (0.125)"), ("realdisp", "REALDISP (0.10)"), ("vtac", "VTaC (0.10)")):
    v = NR[d]
    hasn(f"E1 net right, {d}", f"| {lab} | {WN[d]} | " + " | ".join(v.get(k, "–") for k in ["VOUCH"] + [f"B{i}" for i in range(1, 8)]) + " |")
FD = {f: m for f, *m in re.findall(r"FIELD (\w+): VOUCH minus best baseline (\S+) \[(\S+), (\S+)\], one-sided p (\S+) -> (PASS|no pass)", e1)}
for f, lab, b in (("plant", "Plant", "B1"), ("wearables", "Wearables", "B4"), ("icu", "ICU", "B4")):
    m = FD[f]
    hasn(f"E1 field {f}", f"| {lab} | {m[0]} [{m[1]}, {m[2]}] against {b} | {m[3]} | " + ("yes" if m[4] == "PASS" else "no"))
    has(f"E1 field {f} in 0.3", f"{ {'plant': 'Plant', 'wearables': 'wearables', 'icu': 'ICU'}[f]} {m[0]} [{m[1]}, {m[2]}] against {b}")
check("E1 verdict", ("NO PASS" in e1) == ("**Pass line met? No.**" in plan) and "E1 main test: passes in 1 of 3" in e1)
for d, fb, nr in re.findall(r"^  (\w+): .*?\n.*?\n    VOUCH at its promised limit: false blame (\S+) .*?net right without stuck (\S+),", e1, re.M):
    has(f"E1 promised limit, {d}", f"{ {'plant': 'plant', 'dsads': 'DSADS', 'realdisp': 'REALDISP', 'vtac': 'VTaC'}[d]} {fb} / {nr}")
has("E1 p", f"One-sided p of E1 = {float(re.search(r'E1: p ([0-9.]+)', (R / 'main_tests.txt').read_text(encoding='utf-8'))[1]):.3f}")

# E1R (round-2 test sets): rebuilt from caf/results/e1r/e1r.txt
er = (R / "e1r" / "e1r.txt").read_text(encoding="utf-8").replace("\u2212", "-")
NRr = {d: dict(re.findall(r"(VOUCH|B\d) (\d\.\d+)", b)) for d, b in re.findall(r"^  (\w+): \d+ unseen worlds, promise \S+\. Net right.*?\n    (.*?)\s+best baseline", er, re.M)}
WNr = {d: n for d, n in re.findall(r"^  (\w+): (\d+) unseen worlds", er, re.M)}
check("E1R three datasets", set(NRr) == {"hydraulic", "luo", "vitaldb"}, str(set(NRr)))
for d, lab in (("hydraulic", "Hydraulic rig"), ("luo", "Luo 2020"), ("vitaldb", "VitalDB")):
    hasn(f"E1R net right, {d}", f"| {lab} | {WNr[d]} | " + " | ".join(NRr[d].get(k, "–") for k in ["VOUCH"] + [f"B{i}" for i in range(1, 8)]) + " |")
FDr = {f: m for f, *m in re.findall(r"FIELD (\w+): VOUCH minus best baseline (\S+) \[(\S+), (\S+)\], one-sided p (\S+) -> (PASS|no pass)", er)}
for f, lab, b in (("plant", "Plant", "B4"), ("wearables", "Wearables", "B4"), ("icu", "ICU", "B3")):
    m = FDr[f]
    hasn(f"E1R field {f}", f"| {lab} | {m[0]} [{m[1]}, {m[2]}] against {b} | {m[3]} | " + ("yes" if m[4] == "PASS" else "no"))
    has(f"E1R field {f} in 0.3 and 17", f"{ {'plant': 'Plant', 'wearables': 'wearables', 'icu': 'ICU'}[f]} {m[0]} [{m[1]}, {m[2]}]")
check("E1R verdict", "passes in 0 of 3" in er and "**Pass line met? No: no field of three.**" in plan)
ps = sorted(float(m[3]) for m in FDr.values())
has("E1R p", f"One-sided p of E1R = {ps[1]:.3f}")
for d, fb, nr in re.findall(r"^  (\w+): .*?\n.*?\n    VOUCH at its promised limit: false blame (\S+) .*?net right without stuck (\S+),", er, re.M):
    has(f"E1R promised limit, {d}", f"{ {'hydraulic': 'hydraulic', 'luo': 'Luo', 'vitaldb': 'VitalDB'}[d]} {fb} / {nr}")

# E1R-2 (the same sets, VOUCH-3): rebuilt from caf/results/e1r2/e1r2.txt, against E1R's numbers above
e2 = (R / "e1r2" / "e1r2.txt").read_text(encoding="utf-8").replace("\u2212", "-")
NR2 = {d: dict(re.findall(r"(VOUCH|B\d) (\d\.\d+)", b)) for d, b in re.findall(r"^  (\w+): \d+ unseen worlds, promise \S+\. Net right.*?\n    (.*?)\s+best baseline", e2, re.M)}
WN2 = {d: n for d, n in re.findall(r"^  (\w+): (\d+) unseen worlds", e2, re.M)}
D3 = ("hydraulic", "luo", "vitaldb")
check("E1R-2 three datasets, same worlds", set(NR2) == set(D3) and WN2 == WNr, str(set(NR2)))
check("E1R-2 baselines are E1R's", all({k: v for k, v in NR2[d].items() if k != "VOUCH"} == {k: v for k, v in NRr[d].items() if k != "VOUCH"} for d in D3))
for d, lab in (("hydraulic", "Hydraulic rig"), ("luo", "Luo 2020"), ("vitaldb", "VitalDB")):
    hasn(f"E1R-2 net right, {d}", f"| {lab} | {WN2[d]} | " + " | ".join(NR2[d].get(k, "–") for k in ["VOUCH"] + [f"B{i}" for i in range(1, 8)]) + " |")
has("E1R-2 VOUCH-2 at E1R", f"VOUCH-2 at E1R: {NRr['hydraulic']['VOUCH']}, {NRr['luo']['VOUCH']} and {NRr['vitaldb']['VOUCH']}.")
FD2 = {f: m for f, *m in re.findall(r"FIELD (\w+): VOUCH minus best baseline (\S+) \[(\S+), (\S+)\], one-sided p (\S+) -> (PASS|no pass)", e2)}
for f, lab, b, why in (("plant", "Plant", "B4", "no: a tie"), ("wearables", "Wearables", "B4", "no: the interval reaches below 0"), ("icu", "ICU", "B3", "no")):
    m = FD2[f]
    check(f"E1R-2 field {f} no pass", m[4] == "no pass")
    hasn(f"E1R-2 field {f}", f"| {lab} | {m[0]} [{m[1]}, {m[2]}] against {b} | {m[3]} | {why} |")
    has(f"E1R-2 field {f} in 0.3 and 17", f"{ {'plant': 'Plant', 'wearables': 'wearables', 'icu': 'ICU'}[f]} {m[0]} [{m[1]}, {m[2]}]")
check("E1R-2 verdict", "passes in 0 of 3" in e2 and plan.count("**Pass line met? No: no field of three.**") == 2)
p2 = sorted(float(m[3]) for m in FD2.values())
has("E1R-2 p", f"One-sided p of E1R-2 = {p2[1]:.3f}")
has("E1R-2 wearables p", f"p = {float(FD2['wearables'][3]):.3f}, but the interval reaches {FD2['wearables'][1]}")
rise = {f: float(FD2[f][0]) - float(FDr[f][0]) for f in FD2}
has("E1R-2 change against E1R", f"on the plant ({rise['plant']:+.3f}) and on wearables ({rise['wearables']:+.3f}), and as it said on the ICU ({rise['icu']:+.3f})")
LIM = {e: dict((d, (fb, nr)) for d, fb, nr in re.findall(r"^  (\w+): .*?\n.*?\n    VOUCH at its promised limit: false blame (\S+) .*?net right without stuck (\S+),", x, re.M))
       for e, x in (("e1r", er), ("e1r2", e2))}
nm = {"hydraulic": "hydraulic", "luo": "Luo", "vitaldb": "VitalDB"}
has("E1R-2 promised limit", "VOUCH-3 false blame / net right without stuck: " + ", ".join(f"{nm[d]} {LIM['e1r2'][d][0]} / {LIM['e1r2'][d][1]}" for d in D3)
    + " (VOUCH-2 at E1R: " + ", ".join(f"{nm[d]} {LIM['e1r'][d][0]} / {LIM['e1r'][d][1]}" for d in D3) + ")")
has("E1R-2 gain at the limit", "(" + ", ".join(f"{float(LIM['e1r2'][d][1]) - float(LIM['e1r'][d][1]):+.3f}" for d in D3) + " net right without stuck)")
check("E1R-2 ahead of VOUCH-2 everywhere", all(float(NR2[d]["VOUCH"]) > float(NRr[d]["VOUCH"]) and float(LIM["e1r2"][d][1]) > float(LIM["e1r"][d][1]) for d in D3))
has("E1R-2 false blame within the promise", "(" + ", ".join(LIM["e1r2"][d][0] for d in D3) + ")")
check("E1R-2 false blame at the limit <= 0.10", all(float(LIM["e1r2"][d][0]) <= 0.10 for d in D3))

# Round 3 (5.11): every candidate's line rebuilt from caf/results/dev2/r3_select.txt
rs = (R / "dev2" / "r3_select.txt").read_text(encoding="utf-8")
for c, ref, n, g, w in re.findall(r"^  (M\d \S+(?: \S+)?)\s+vs (I2\+I3)\s+on (\d) sets: gain (\S+) .*?worst field (\S+) ", rs, re.M):
    has(f"5.11 round 3, {c}", f"| {c.replace('I5+reliab', 'I5 + reliab')} | {float(g):+.3f} on {n} sets |")
check("5.11 round 3 kept nothing", "Kept single changes: none" in rs and "**Nothing is kept, so VOUCH-2 stays the method" in plan)

# Round 4, step 1 (5.12): the diagnosis tables rebuilt from caf/results/diag4/diag4.txt
dg = (R / "diag4" / "diag4.txt").read_text(encoding="utf-8")
check("5.12 every set checked against sweep s1", dg.count("all equal to sweep s1") == 7)
for f, lab in (("wearables", "Wearables"), ("plant", "Plant"), ("icu", "ICU")):
    m = re.search(rf"^   {f} .*\n +first cause, equal false blame: right (\S+), unseen (\S+), relations miss it (\S+), wrong pattern (\S+), ranking (\S+), "
                  rf"gate (\S+), weak score (\S+), conservative \S+, healthy named (\S+)", dg, re.M)
    has(f"5.12 field split, {f}", f"| {lab} | " + " | ".join(m.groups()) + " |")
SETS12 = (("pamap2", "PAMAP2"), ("dsads", "DSADS"), ("realdisp", "REALDISP"), ("tep", "TEP"), ("plant", "Multi-mode TEP"), ("cinc", "CinC"), ("vtac", "VTaC"))
for d, lab in SETS12:
    blk = dg.split(f"== {d} (")[1].split("\n== ")[0]
    st = re.search(r"detect \S+ \((\S+)\), rank \S+ \((\S+)\), gate \S+ \((\S+)\), strength \S+ \((\S+)\)", blk).groups()
    eq = re.search(r"equal false blame: right \S+ \(attribution (\S+)\); actual right (\S+),", blk).groups()
    lim = re.search(r"promised limit: passes \S+ \(calibration (\S+) against equal false blame\), right \S+; actual right (\S+);", blk).groups()
    has(f"5.12 stages, {d}", f"| {lab} | " + " | ".join(st) + f" | {eq[0]} | {eq[1]} | {lim[0]} | {lim[1]} |")
    rows = dict((r, (v, fb, nr)) for r, v, fb, nr in re.findall(r"^   (all|peak|split|plus|but1|med|one) +\S+(?: \S+)? +(\d\.\d+) \| +(\S+) +(\S+)$", blk, re.M))
    for r, name in (("all", "Every fit at the same moment (VOUCH)"), ("peak", "Every fit within the last H windows"), ("split", "Split"),
                    ("plus", "Jackknife+ at α"), ("but1", "All fits but one"), ("med", "Half of the fits"), ("one", "One fit on all worlds")):
        v, fb, nr = rows[r]
        i = [x[0] for x in SETS12].index(d)
        line = next(x for x in plan.splitlines() if x.startswith(f"| {name} |"))
        cell = line.split(" | ")[2 + i].rstrip(" |")
        check(f"5.12 rule {r}, {d}", cell == f"{v}; {fb} / {nr}", f"{cell!r} vs {v}; {fb} / {nr}")
    h = re.search(r"^   plus/2 +alpha +\| +(\S+) +(\S+)$", blk, re.M).groups()
    line = next(x for x in plan.splitlines() if x.startswith("| Jackknife+ at α/2 |"))
    check(f"5.12 rule plus/2, {d}", line.split(" | ")[2 + [x[0] for x in SETS12].index(d)].rstrip(" |") == f"; {h[0]} / {h[1]}")
v1 = re.findall(r"== vtac \(.*?\n   VOUCH-2 net right at equal false blame \(E1's number, the sweeps' cuts\) (\d\.\d+); with the finer grid of cuts (\d\.\d+)", dg)[0]
has("5.12 grid flag, VTaC", f"rises from {v1[0]} to {v1[1]}")

# Round 4, step 2 (5.13): the rule's table, the Delta tables and reports 1 and 2 rebuilt from caf/results/dev2/r4_select.txt
r4 = (R / "dev2" / "r4_select.txt").read_text(encoding="utf-8")
check("5.13 every set checked against sweep s1", r4.count("all equal to sweep s1") == 7 and "69 development folds" in plan)
LAB4 = {"I2+I3": "VOUCH-2", "R4A copy": "R4-A copy", "R4B context": "R4-B context", "R4A+R4B": "R4-A + R4-B"}
SETS4 = ("pamap2", "dsads", "realdisp", "tep", "plant", "cinc", "vtac")
FLD4 = dict(zip(SETS4, ("wearables",) * 3 + ("plant",) * 2 + ("ICU",) * 2))


def r4rows(head, stop):
    blk = r4.split(head)[1].split(stop)[0]
    return {m[0]: m[1].split() for m in re.findall(r"^  (I2\+I3|V2 check|R4A copy|R4B context|R4A\+R4B) +((?:[+-]?\d\.\d+ *)+)$", blk, re.M)}


D4, R1, R2 = r4rows("Delta per set", "  best baseline"), r4rows("1. Without replay faults", "2. Limit"), r4rows("2. Limit at the promise", "Final choice")
FB4 = r4rows("false blame at the promised limit minus the promise:", "Rule 1")
check("5.13 VOUCH-2 inside r4a = sweep s1 (Delta and false blame rows)", D4["V2 check"] == D4["I2+I3"] and FB4["V2 check"] == FB4["I2+I3"])
for c, lab in LAB4.items():
    has(f"5.13 Delta, {c}", f"| {lab} | " + " | ".join(D4[c]) + " |")
    has(f"5.13 report 1, {c}", f"| {lab} | " + " | ".join(R1[c]) + " |")
bl = re.findall(r"(B\d) (\d\.\d+)", next(x for x in r4.splitlines() if x.startswith("  best baseline")))
has("5.13 best baselines", "| Best baseline | " + " | ".join(f"{b} {v}" for b, v in bl) + " | |")
for c in ("R4A copy", "R4B context", "R4A+R4B"):
    has(f"5.13 report 2, {c}", f"| {LAB4[c]}, limit ratio | " + " | ".join(R2[c]) + " |")
for c in ("I2+I3", "R4A copy"):
    has(f"5.13 report 2 false blame, {c}", f"| {LAB4[c]}, false blame minus promise | " + " | ".join(FB4[c]) + " |")
RULE4 = {m[0]: m[1:] for m in re.findall(r"^  (R4A copy|R4B context)\s+vs I2\+I3\s+on (\d) sets: gain (\S+) .*?worst field (\S+) .*?"
                                         r"false blame minus promise (\S+) .*?-> (KEEP|no)   \[(.*)\]$", r4, re.M)}
for c, (n, g, w, fb, keep, br) in RULE4.items():
    per = {d: float(v) for d, v in re.findall(r"(\w+) ([+-]\d\.\d+)", br)}
    fm = {f: np.mean([per[d] for d in SETS4 if FLD4[d] == f]) for f in ("wearables", "plant", "ICU")}
    worst = min(fm, key=fm.get)
    kept = "**yes**" if keep == "KEEP" else "no: gain below +0.010" if float(g) < 0.010 else "no"
    has(f"5.13 rule 1, {c}", f"| {LAB4[c]} | {g} on {n} sets | {worst} {w} | {fb} | {kept} |")
gA, gB = float(RULE4["R4A copy"][1]), float(RULE4["R4B context"][1])
check("5.13 R4-A kept, R4-B not, rule 4 all pools, final choice",
      RULE4["R4A copy"][4] == "KEEP" and RULE4["R4B context"][4] == "no" and "wins: I2+I3 0, R4A copy 7" in r4
      and r4.rstrip().endswith("Final choice: R4A copy") and "**VOUCH-3 = VOUCH-2 + the copy check**" in plan and "all 7 pools" in plan)
perA = {d: float(v) for d, v in re.findall(r"(\w+) ([+-]\d\.\d+)", RULE4["R4A copy"][5])}
has("5.13 gain range with replay", f"from {min(perA.values()):+.3f} on REALDISP to {max(perA.values()):+.3f} on PAMAP2 and TEP")
check("5.13 gain range sets", min(perA, key=perA.get) == "realdisp" and {d for d, v in perA.items() if v == max(perA.values())} == {"pamap2", "tep"})
lost = [float(a) - float(b) for a, b in zip(R1["R4A copy"][:7], R1["I2+I3"][:7])]
NAMES4 = ("PAMAP2", "DSADS", "REALDISP", "TEP", "multi-mode TEP", "CinC", "VTaC")
has("5.13 report 1 loss per set", ", ".join(f"{n} {x:+.3f}" for n, x in zip(NAMES4, lost)))
wo = float(re.search(r"R4A copy: D-bar change \S+ with replay, (\S+) without", r4)[1])
has("5.13 report 1 loss of D-bar", f"R4-A lowers D̄ by {-wo:.3f} and loses on every set")
check("5.13 report 1 loses on every set", all(x < 0 for x in lost))
has("0.3 round 4 result", f"D̄ {gA:+.3f} over VOUCH-2, every field gains, all 7 leave-one-out pools; R4-B {gB:+.3f}")
has("0.3 round 4 loss without replay", f"Without replay faults R4-A loses {-wo:.3f} and loses on every set (plant {lost[3]:+.3f} / {lost[4]:+.3f})")
has("17 round 4 line", f"R4-A kept: D̄ {gA:+.3f}, worst field {RULE4['R4A copy'][2]}; R4-B {gB:+.3f}, not kept; without replay R4-A {wo:+.3f}")
ra = [float(x) for x in R2["R4A copy"]]
check("5.13 limit rise range sets", ra.index(min(ra)) == 1 and ra.index(max(ra)) == 4)
has("5.13 limit rise range", f"from {(min(ra) - 1) * 100:.1f}% on DSADS to {(max(ra) - 1) * 100:.0f}% on multi-mode TEP")
has("0.3 limit rise", f"the copy kind raises the limit by up to {(max(ra) - 1) * 100:.0f}%")
rb = dict(zip(SETS4, R2["R4B context"]))
perB = {d: float(v) for d, v in re.findall(r"(\w+) ([+-]\d\.\d+)", RULE4["R4B context"][5])}
has("5.13 R4-B text", f"Its largest gain is on PAMAP2 ({perB['pamap2']:+.3f}), where the scratch check had seen more even healthy peaks across "
                      f"people, but even there the limit does not fall (ratio {rb['pamap2']}). The limit falls on DSADS ({rb['dsads']}), CinC "
                      f"({rb['cinc']}) and multi-mode TEP ({rb['plant']}) without Δ rising with it (DSADS {perB['dsads']:+.3f}, CinC "
                      f"{perB['cinc']:+.3f}, multi-mode TEP {perB['plant']:+.3f})")
check("5.13 R4-B: the limit falls exactly there", sorted(d for d, v in rb.items() if float(v) < 1) == ["cinc", "dsads", "plant"]
      and max(perB, key=perB.get) == "pamap2")
gc = np.mean([float(a) - float(b) for a, b in zip(D4["R4A+R4B"][:7], D4["I2+I3"][:7])])
has("5.13 combination", f"The combination ({gc:+.3f} against VOUCH-2)")
fa, fv = dict(zip(SETS4, FB4["R4A copy"])), dict(zip(SETS4, FB4["I2+I3"]))
has("5.13 false blame text", f"(multi-mode TEP {fv['plant']} → {fa['plant']}); VTaC, one fold of the split version, is just above it for both "
                             f"({fv['vtac']} and {fa['vtac']})")
check("5.13 false blame below the promise on six sets", sum(float(x) < 0 for x in FB4["R4A copy"]) == 6 and float(fa["vtac"]) > 0)

# Round 4, report 3 (5.13): the stress table rebuilt from caf/results/dev2/r4_stress.txt
st4 = (R / "dev2" / "r4_stress.txt").read_text(encoding="utf-8")
ST = {}
for d, al, blk in re.findall(r"^== (\w+): promise (\S+);.*?\n(.*?)(?=^== |\Z)", st4, re.M | re.S):
    for c, *x in re.findall(r"^   (V2 check|R4A copy|R4B context|R4A\+R4B) +" + r" +".join([r"(\S+) / (\S+) \((\d+)\)"] * 3) + "$", blk, re.M):
        ST[d, c] = (al, [(x[i], x[i + 1], x[i + 2]) for i in (0, 3, 6)])
check("5.13 report 3 three sets, four configs", len(ST) == 12 and {a for a, _ in ST.values()} == {"0.125"} and "the promise 0.125 on all three sets" in plan)
for d, lab in (("pamap2", "PAMAP2"), ("tep", "TEP"), ("cinc", "CinC 2015")):
    for c, who in (("V2 check", "VOUCH-2"), ("R4A copy", "VOUCH-3 (R4-A)")):
        cells = ST[d, c][1]
        check(f"5.13 report 3 case counts, {d}", len({n for *_, n in cells}) == 1)
        has(f"5.13 report 3, {d}, {c}", f"| {lab} ({cells[0][2]}) | {who} | " + " | ".join(f"{a} / {b}" for a, b, _ in cells) + " |")
ex = {d: float(ST[d, "R4A copy"][1][0][0]) for d in ("pamap2", "tep", "cinc")}
gn = {d: float(ST[d, "R4A copy"][1][2][0]) for d in ex}
ns = {d: ST[d, "R4A copy"][1][1][0] for d in ex}
has("5.13 report 3 exact and gain", f"An exact copy is found almost always ({min(ex.values()):.3f} to {max(ex.values()):.3f} at equal false blame), and a gain "
                                   f"about the healthy mean changes little ({min(gn.values()):.3f} to {max(gn.values()):.3f})")
has("5.13 report 3 noise", f"TEP falls to {ns['tep']} (VOUCH-2 {ST['tep', 'V2 check'][1][1][0]}), while PAMAP2 and CinC keep {ns['pamap2']} and {ns['cinc']}")
mv = max(abs(float(a) - float(b)) for d in ex for (a1, a2, _), (b1, b2, _) in zip(ST[d, "R4B context"][1], ST[d, "V2 check"][1]) for a, b in ((a1, b1), (a2, b2)))
has("5.13 report 3 R4-B", f"R4-B alone moves VOUCH-2's numbers here by at most {mv:.3f}")

# Round 4, report 4 (5.13): VOUCH-3's diagnosis against VOUCH-2's (caf/results/diag4/diag4.txt, diag4_v3.txt) and the kernel check
# (caf/results/diag4/copy_kernel.txt)
dg3, ckt = (R / "diag4" / "diag4_v3.txt").read_text(encoding="utf-8"), (R / "diag4" / "copy_kernel.txt").read_text(encoding="utf-8")


def d4fields(x):
    pat = (r"^   (wearables|plant|icu)\s+\(.*?\): detect -(\S+), .*?; right (\S+) \(one fit (\S+)\); at the limit: calibration -(\S+), right (\S+) "
           r"\(one fit (\S+)\)\n\s+first cause, equal false blame: right \S+, unseen (\S+),")
    return {f: dict(zip(("det", "eq", "one", "cal", "lim", "onel", "uns"), v)) for f, *v in re.findall(pat, x, re.M)}


def d4kinds(x):
    out = {}
    for blk in re.split(r"^(?=== \w+ \()", x, flags=re.M)[1:]:
        s = blk.split()[1]
        for k, v, lim in re.findall(r"^ {5}(\w+) +n +\d+ +((?:\d\.\d\d ){9}) *\| +(\d\.\d\d)", blk, re.M):
            out[s, k] = dict(eq=v.split()[0], uns=v.split()[1], lim=lim)
    return out


G2, G3, Q2, Q3 = d4fields(dg), d4fields(dg3), d4kinds(dg), d4kinds(dg3)
check("5.13 report 4 three fields in both files", len(G2) == len(G3) == 3)
dd = lambda F, f, a, b: f"{float(F[f][a]) - float(F[f][b]):+.3f}"          # noqa: E731
for f, lab in (("wearables", "Wearables"), ("plant", "Plant"), ("icu", "ICU")):
    agr = (lambda a, b: f"{dd(G2, f, a, b)} → {dd(G3, f, a, b)}") if f != "icu" else (lambda a, b: "one split fit")
    has(f"5.13 report 4 field row, {f}", f"| {lab} | {G2[f]['det']} → {G3[f]['det']} | {G2[f]['uns']} → {G3[f]['uns']} | {G2[f]['eq']} → {G3[f]['eq']} | "
        f"{agr('eq', 'one')} | {G2[f]['cal']} → {G3[f]['cal']} | {G2[f]['lim']} → {G3[f]['lim']} | {agr('lim', 'onel')} |")
S7 = ("pamap2", "dsads", "realdisp", "tep", "plant", "cinc", "vtac")
for who, Q in (("VOUCH-2", Q2), ("VOUCH-3", Q3)):
    has(f"5.13 report 4 replay row, {who}", f"| {who} | " + " | ".join(Q[s, "replay"]["lim"] for s in S7) + " |")
for k in ("bias", "clip", "drift", "gain", "noise", "spike", "loss"):
    has(f"5.13 report 4 plant kind, {k}", f"| {k} | {Q2['tep', k]['eq']} → {Q3['tep', k]['eq']} ({Q2['tep', k]['uns']} → {Q3['tep', k]['uns']}) | "
        f"{Q2['plant', k]['eq']} → {Q3['plant', k]['eq']} ({Q2['plant', k]['uns']} → {Q3['plant', k]['uns']}) |")
six = [float(Q2[s, k]["eq"]) - float(Q3[s, k]["eq"]) for s in ("tep", "plant") for k in ("bias", "clip", "drift", "gain", "noise", "spike")]
check("5.13 report 4 every other plant kind loses", min(six) > 0 and all(float(Q2[s, "loss"]["eq"]) > float(Q3[s, "loss"]["eq"]) for s in ("tep", "plant")))
has("5.13 report 4 plant loss range", f"the six other kinds of both TEP sets lose {min(six):.2f} to {max(six):.2f}")
heads = dict(re.findall(r"^== (\w+) \(\w+\): .*?folds, (all equal to|the same cases as) sweep r4a", dg3, re.M))
check("5.13 report 4 bit for bit except DSADS and REALDISP", len(heads) == 7 and {s for s, v in heads.items() if v != "all equal to"} == {"dsads", "realdisp"})
KF = {s: m for s, *m in re.findall(r"^== (\w+) .*?\n   \[FLAG\] BLAS kernel \(another GitHub runner\): (\d+) of (\d+) folds .*?and (\d+) of (\d+) case "
                                     r"outcomes differ; net right at equal false blame (\S+) there, (\S+) here; false blame at the limit (\S+), (\S+)$", dg3, re.M)}
check("5.13 report 4 kernel: the rule's numbers within 5e-4", set(KF) == {"dsads", "realdisp"}
      and all(abs(float(v[5]) - float(v[4])) <= 5e-4 and abs(float(v[7]) - float(v[6])) <= 5e-4 for v in KF.values()))
has("5.13 report 4 kernel folds", f"failed on DSADS ({KF['dsads'][0]} of {KF['dsads'][1]} folds) and REALDISP ({KF['realdisp'][0]} of {KF['realdisp'][1]})")
has("5.13 report 4 kernel outcomes", f"{int(KF['dsads'][2]):,} of {int(KF['dsads'][3]):,} case outcomes differ on DSADS and {int(KF['realdisp'][2]):,} of "
    f"{int(KF['realdisp'][3]):,} on REALDISP; net right at equal false blame is {KF['dsads'][4]} / {KF['dsads'][5]} and {KF['realdisp'][4]} / "
    f"{KF['realdisp'][5]}")
ok2 = re.findall(r"the same kernel twice, person \d+: best match differs in (\d+) .*?second match in (\d+) .*?evidence differs in (\d+) ", ckt)
ot = [tuple(map(float, v)) for v in re.findall(r"the other kernel, person \d+: best match differs in (\d+) of (\d+) .*?evidence differs in (\d+) .*?at most "
                                               r"(\S+) ", ckt)]
check("5.13 report 4 kernel check: same kernel identical, Sandybridge run", len(ok2) == 2 and all(set(v) == {"0"} for v in ok2) and len(ot) == 2
      and "OpenBLAS core Sandybridge" in ckt)
p1 = lambda x: f"{100 * x:.1f}%"                                            # noqa: E731
has("5.13 report 4 kernel sizes", f"the best match changes for {p1(min(a / n for a, n, _, _ in ot))} to {p1(max(a / n for a, n, _, _ in ot))} of windows and "
    f"signals and the evidence for {p1(min(e / n for _, n, e, _ in ot))} to {p1(max(e / n for _, n, e, _ in ot))}, by at most {max(m for *_, m in ot):.3f}")
for s, d0 in (("pamap2", "+0.041"), ("dsads", "+0.035"), ("realdisp", "+0.035"), ("tep", "+0.321"), ("plant", "+0.278"), ("cinc", "+0.071"), ("vtac", "+0.049")):
    m = re.search(rf"^== {s} .*?\n(?:   \[FLAG\].*\n)?   VOUCH-3 net right at equal false blame \(E1's number, the sweeps' cuts\) (\S+);.*? (\d\.\d+)$", dg3, re.M)
    check(f"5.13 report 4 {s}: the same net right as the rule's Delta", m and abs(float(m[1]) - float(m[2]) - float(d0)) <= 0.0015, m and m.groups())
for x in ("51783940964", "51783945892", "51783950552"):
    check(f"5.13 report 4 GitHub run {x} in 5.13 and 17", plan.count(x) >= 2)
has("15 row 26", "| 26 | Two GitHub runs of the same code disagreed: the copy check's float32 search")
has("E1R-2 card: the kernel", "- [FLAG] **These numbers are this machine's** (found after the run, on development data; §5.13, report 4)")

# E2 (VOUCH-3 on faults we did not make): rebuilt from caf/results/e2/e2.txt
e2t = (R / "e2" / "e2.txt").read_text(encoding="utf-8").replace("\u2212", "-")
E2S = {m[1]: m[2] for m in re.finditer(r"== (HuGaDB|LBNL|REALDISP)[^\n]*==\n(.*?)(?=\n\n)", e2t, re.S)}
check("E2 three sets in the result file", set(E2S) == {"HuGaDB", "LBNL", "REALDISP"})
E2N = ["VOUCH", "VOUCH-2"] + [f"B{i}" for i in range(1, 8)]
E2EQ, E2T = {}, {}
for d, lab in (("HuGaDB", "HuGaDB (11 people)"), ("LBNL", "LBNL (4 bias cases, 12 equipment cases)")):
    w = re.search(r"right at 0.10 measured false blame: (.*)", E2S[d])[1].split()
    E2EQ[d] = dict(zip(w[0::2], w[1::2]))
    check(f"E2 {d}: VOUCH-3, VOUCH-2 and B1 to B7 at equal false blame", list(E2EQ[d]) == E2N, str(list(E2EQ[d])))
    best = max((k for k in E2EQ[d] if k.startswith("B")), key=lambda k: float(E2EQ[d][k]))
    has(f"E2 equal-false-blame row, {d} (bold: the best baseline)", f"| {lab} | " + " | ".join(f"**{E2EQ[d][k]}**" if k == best else E2EQ[d][k] for k in E2N) + " |")
    m = re.search(rf"{d}: VOUCH minus best baseline \((B\d)\) (\S+) \[(\S+), (\S+)\], one-sided p (\S+) -> (no pass|PASS)", E2S[d])
    E2T[d] = m.groups()
    check(f"E2 {d}: the best baseline is the one tested", m[1] == best and abs(float(E2EQ[d]["VOUCH"]) - float(E2EQ[d][best]) - float(m[2])) <= 0.0015)
    hasn(f"E2 test row, {d}", f"| {d} | {m[2]} [{m[3]}, {m[4]}] against {m[1]} | {m[5]} | no")
    check(f"E2 {d} no pass", m[6] == "no pass" and float(m[4]) >= 0 if d == "HuGaDB" else m[6] == "no pass" and float(m[4]) < 0)
    d32 = re.search(r"VOUCH-3 minus VOUCH-2 \(shown, not tested\): (\S+)", E2S[d])[1]
    check(f"E2 {d}: VOUCH-3 minus VOUCH-2 is 0.000", abs(float(d32)) < 0.0005 and E2EQ[d]["VOUCH"] == E2EQ[d]["VOUCH-2"])
E2main = re.search(r"E2 main test: (NO PASS|PASS) \(HuGaDB (\w+), LBNL (\w+)\); one-sided p (\S+)", e2t)
check("E2 main test no pass", E2main and E2main[1] == "NO PASS" and float(E2main[4]) == max(float(E2T[d][4]) for d in E2T))
has("E2 verdict and p", f"E2 main test: no pass (HuGaDB no, LBNL no); one-sided p of E2 = {E2main[4]} (the larger of the two)")
E2H = {}
for ln in E2S["HuGaDB"].splitlines():
    m = re.match(r"  (VOUCH-2|VOUCH|B\d)[^\n]*?promised limit: false blame (\S+), right (\S+), exact (\S+); per unit: corrupted named (\S+), listed-healthy named (\S+); "
                 r"six-of-six recordings with nobody named (\S+)", ln)
    if m:
        E2H[m[1]] = m.groups()[1:]
check("E2 HuGaDB nine rows at the promised limit", list(E2H) == E2N)
for k, v in E2H.items():
    hasn(f"E2 HuGaDB promised limit, {k}", f"| {'VOUCH-3' if k == 'VOUCH' else k} | " + " | ".join(v) + " |")
E2L = re.findall(r"  (VOUCH-2|VOUCH|B\d)[^\n]*?promised limit: false blame (\S+), right (\S+)", E2S["LBNL"])
check("E2 LBNL: nobody named at the promised limit", len(E2L) == 9 and all(a == b == "0.000" for _, a, b in E2L))
E2R = {m[0]: m[1:] for m in re.findall(r"  (VOUCH-2|VOUCH|B\d)[^\n]*?ideal (\S+), self-placed (\S+), mutual (\S+)", E2S["REALDISP"])}
check("E2 REALDISP six rows", list(E2R) == ["VOUCH", "VOUCH-2", "B1", "B2", "B3", "B4"])
for k, v in E2R.items():
    hasn(f"E2 REALDISP row, {k}", f"| {'VOUCH-3' if k == 'VOUCH' else k} | " + " | ".join(v) + " |")
check("E2 REALDISP: VOUCH-3 and VOUCH-2 within 0.008", max(abs(float(a) - float(b)) for a, b in zip(E2R["VOUCH"], E2R["VOUCH-2"])) <= 0.008 + 1e-9)
has("E2 card: the corrupted gyroscopes", f"it names {E2H['VOUCH'][3]} of the listed-corrupted gyroscopes and {E2H['VOUCH'][4]} of the listed-healthy ones")
check("E2 card: a named gyroscope is more often healthy", float(E2H["VOUCH"][3]) < float(E2H["VOUCH"][4]))
has("E2 card: B5", f"B5 (an autoencoder per sensor) names {E2H['B5'][3]} of the corrupted ones ({E2H['B5'][4]} of the healthy)")
has("E2 card: B7", f"best at equal false blame ({E2EQ['HuGaDB']['B7']})")
has("E2 card: LBNL best", f"do best ({E2EQ['LBNL']['B3']}, {E2EQ['LBNL']['B4']})")
check("E2 card: none reaches 0.05 on LBNL", max(float(v) for v in E2EQ["LBNL"].values()) < 0.05)
has("E2 card: within the promise", f"(HuGaDB {E2H['VOUCH'][0]}, LBNL 0.000, REALDISP's ideal recordings {E2R['VOUCH'][0]})")
has("E2 card: REALDISP sentence", f"VOUCH-3 blames {E2R['VOUCH'][1]} of the two-minute runs with self-placed units and {E2R['VOUCH'][2]} of those with units")
for t in (f"HuGaDB {E2T['HuGaDB'][1]} [{E2T['HuGaDB'][2]}, {E2T['HuGaDB'][3]}] against {E2T['HuGaDB'][0]}",
          f"LBNL {E2T['LBNL'][1]} [{E2T['LBNL'][2]}, {E2T['LBNL'][3]}] against {E2T['LBNL'][0]}"):
    check(f"E2 in 0.3 and 17: {t[:6]}", plan.count(t) >= 2, t)
for c in ("9da86b7", "3033301", "61804b6"):
    check(f"E2 commit {c} in the card and 17", plan.count(c) >= 2)
check("E2 old LBNL outputs kept apart", sorted(p.name for p in (ROOT / "data" / "proc" / "e2" / "bad_lbnl_float32_few").glob("*.pkl")) == [f"lbnl_classic_{k}.pkl" for k in range(3)])
has("15 row 27", "| 27 | Code that only the fresh run executes met two things it had never seen (E2)")
has("E2 written down before the run", "**Written down on 2026-12-26, before any E2 run** (Pushkar's go \"start e2\"")

# E2 diagnosis: rebuilt from caf/results/e2/diag_e2.txt
dg = (R / "e2" / "diag_e2.txt").read_text(encoding="utf-8").replace("\u2212", "-")
dgH, dgL = dg.split("== LBNL")[0], dg.split("== LBNL")[1]
st_ = lambda sec, lab: re.search(rf"    {re.escape(lab)}\s+(\d\.\d\d\d)", sec)[1]                   # noqa: E731
for a, b, c in (("Seen by VOUCH-3 or its alarms", "seen by VOUCH-3 or its alarms", "seen by VOUCH-3 or its alarms"),
                ("The unit that stands out is a broken one (no cut)", "the unit that stands out is a listed-broken one", "the sensor that stands out is the supply-air temperature"),
                ("The gate lets a broken unit score (no cut)", "the gate lets a listed-broken unit score", "the gate lets the supply-air temperature score"),
                ("A broken unit clears VOUCH-3's cut", "a listed-broken unit clears VOUCH-3's cut", "the supply-air temperature clears VOUCH-3's cut"),
                ("Right, one fit", "right, one fit", "right, one fit"), ("Right, every fit (the E2 test's rule)", "right, every fit (VOUCH-3)", "right, every fit (VOUCH-3)"),
                ("Right at the promised limit", "right at the promised limit", "right at the promised limit"),
                ("Unseen by every probe (alarms, VOUCH-3, B1 to B7)", "unseen by every probe (alarms, VOUCH-3, B1 to B7)", "unseen by every probe (alarms, VOUCH-3, B1 to B7)")):
    has(f"E2 diagnosis stage: {a}", f"| {a} | {st_(dgH, b)} | {st_(dgL, c)} |")
check("E2 diagnosis: right every fit near the E2 test", abs(float(st_(dgH, "right, every fit (VOUCH-3)")) - float(E2EQ["HuGaDB"]["VOUCH"])) <= 0.002
      and abs(float(st_(dgL, "right, every fit (VOUCH-3)")) - float(E2EQ["LBNL"]["VOUCH"])) <= 0.002)
check("E2 diagnosis: right at the limit equals E2's", st_(dgH, "right at the promised limit") == E2H["VOUCH"][1])
V5 = {h: re.search(rf"  {h} \(written rule[^\n]*-> (YES|no)", dg)[1] for h in ("H1", "H2", "H3", "H4", "H5")}
check("E2 diagnosis verdicts H1-H4 no, H5 yes", V5 == {"H1": "no", "H2": "no", "H3": "no", "H4": "no", "H5": "YES"}, str(V5))
for h, lab in (("H1", "H1, HuGaDB, the limit | no |"), ("H2", "H2, HuGaDB, the features | no |"), ("H3", "H3, HuGaDB, the labels | no |"),
               ("H4", "H4, LBNL, the control loop | no |"), ("H5", "H5, LBNL, the limit | yes, for another reason |")):
    has(f"E2 diagnosis verdict row {h}", lab)
m = re.search(r"reaches the promised limit: (\d+) of (\d+)", dg)
has("E2 diagnosis H1 counts", f"{m[1]} of {int(m[2]):,} healthy left-out recordings reach the promised limit")
m = re.search(r"H2 \(written rule.*?\): (\S+) against (\S+) ->", dg)
has("E2 diagnosis H2 numbers", f"best raw statistic (gyroscope saturation) {m[1]} against VOUCH's best number {m[2]}")
m = re.search(r"acc mean y \(med\) (\d\.\d+); acc mean y \(p95\)", dg)
has("E2 diagnosis H2 within position", f"{1 - float(m[1]):.3f} within each position")
m = re.search(r"H3: outside .*?listed-broken (\S+), listed-healthy of the same recordings (\S+)", dg)
has("E2 diagnosis H3 numbers", f"{float(m[1].rstrip(',')):.0%} of the listed-broken gyroscopes lie outside the healthy range of some statistic, but so do {float(m[2]):.0%}")
m = re.search(r"each fold has K = ([\d, ]+) training worlds", dg)
check("E2 diagnosis: K = 8 in every fold", [int(x) for x in m[1].split(",")] == [8, 8, 8])
has("E2 diagnosis H5 reason", "K = 8 training worlds in each fold, and the limit of T1 needs 1/(K+1) ≤ 0.10, so K ≥ 9")
check("E2 diagnosis: LBNL limits infinite", "promised limits per fold inf, inf, inf" in dg)
m = re.search(r"    saturated listed-broken\s+n\s+(\d+): (\S+), (\S+), (\S+); (\S+); (\S+); (\S+)", dg)
has("E2 diagnosis saturated gyroscopes", f"For saturated listed-broken gyroscopes ({m[1]}) its scaled errors barely pass the healthy scale (between {m[2].rstrip(',')}, inside {m[3].rstrip(',')}")
has("E2 diagnosis saturated share above the limit", f"and {float(m[6].rstrip(';')):.1%} clear the limit")
m = re.search(r"listed-broken units named (\d+) of (\d+); of those, the largest error is on the gyroscope in (\S+) \(axes x, y, z: (\d+), (\d+), (\d+)\); listed-healthy units named (\d+)", dg)
check("E2 diagnosis: every B5 catch is on the gyroscope", m[3] == "1.000")
has("E2 diagnosis B5", f"Every listed-broken unit that B5 names ({m[1]} of {m[2]}) is named through its gyroscope's own error (axes x {m[4]}, y {m[5]}, z {m[6]})")
check("E2 diagnosis: the B5 rerun equals E2", "correlation with E2's B5 seed 0 1.0000, largest relative difference 0)" in dg)
m = re.search(r"B7: listed-broken units named by at least 2 of its 3 seeds .*?: (\d+) of (\d+)", dg)
has("E2 diagnosis B7", f"B7 names {m[1]} of {m[2]} (2 of its 3 seeds)")
pt = {q: re.search(rf"    {q}\s+(\S+) \(\d+ days\) / (\S+) \(", dg).groups() for q in ("B3", "B4", "VOUCH-3")}
has("E2 diagnosis LBNL pointing", f"({float(pt['B4'][0]):.0%} of bias days against {float(pt['B4'][1]):.0%} of equipment days; B3 {float(pt['B3'][0]):.0%} / "
    f"{float(pt['B3'][1]):.0%}; VOUCH-3 {float(pt['VOUCH-3'][0]):.0%} / {float(pt['VOUCH-3'][1]):.0%})")
check("E2 diagnosis: old B5 files kept apart", len(list((ROOT / "data" / "proc" / "diag_e2" / "bad_b5_unheld").glob("b5_*.pkl"))) == 11)
check("E2 diagnosis commit 37353dc in the card and 17", plan.count("37353dc") >= 2)
has("15 row 28", "| 28 | A test whose promise its own design cannot reach: E2's LBNL leaves 8 training worlds per fold")

# E3 (VOUCH's steps around other detectors): rebuilt from caf/results/e3/e3.txt
e3t = (R / "e3" / "e3.txt").read_text(encoding="utf-8").replace("\u2212", "-")
E3SEC = {m[1]: m[2] for m in re.finditer(r"== (DSADS|REALDISP|VTaC|multi-mode TEP): .*?==\n(.*?)(?=\n\n)", e3t, re.S)}
check("E3 four datasets", set(E3SEC) == {"DSADS", "REALDISP", "VTaC", "multi-mode TEP"})
E3SETS = [("DSADS", "DSADS"), ("REALDISP", "REALDISP"), ("VTaC", "VTaC"), ("multi-mode TEP", "Multi-mode TEP")]
E3DETS = [("B3 PCA", "B3"), ("B4 regression", "B4"), ("B5 autoencoder", "B5"), ("B6 GDN", "B6")]
E3A = {"DSADS": 0.125, "REALDISP": 0.10, "VTaC": 0.10, "multi-mode TEP": 0.10}
E3R = {}
for nm, _ in E3SETS:
    for d, _ in E3DETS:
        arms = {}
        for arm, k in (("alone, its own threshold", "own"), ("alone, world-wise limit", "lim"), ("VOUCH around it", "vouch")):
            m = re.search(rf"  {re.escape(d)}\s+{re.escape(arm)}\s+(\S+) \[(\S+), (\S+)\]\s+(\S+)\s+\| (\S+)", E3SEC[nm])
            if m:
                arms[k] = m.groups()
        if arms:
            dd = re.search(rf"  {re.escape(d)}\s+VOUCH around it\s+[^\n]+\n\s+VOUCH around it minus alone, at equal false blame: (\S+) \[(\S+), (\S+)\]", E3SEC[nm])
            E3R[d, nm] = dict(arms=arms, diff=dd.groups())
check("E3 runs: B3, B4 on four sets, B5, B6 on three (no VTaC)", len(E3R) == 14 and ("B5 autoencoder", "VTaC") not in E3R)
E3P = {m[1]: m.groups() for m in re.finditer(r"  (B\d \S+)\s+\(a\) false blame at the promised limit within the promise: (yes|NO) \([^)]*\); \(b\) mean gain at equal false blame (\S+) -> (yes|NO)", e3t)}
check("E3 verdict: 4 of 4", "E3: 4 of 4 detectors pass (needs 3) -> PASS" in e3t and all(v[1] == "yes" and v[3] == "yes" for v in E3P.values()) and len(E3P) == 4)
has("E3 card verdict", "**Pass line met? Yes: 4 of 4 detectors.**")
for d, _ in E3DETS:
    cells = []
    for nm, _ in E3SETS:
        r = E3R.get((d, nm))
        cells.append("–" if r is None else f"{r['arms']['lim'][4]} → {r['arms']['vouch'][4]} ({r['diff'][0]} [{r['diff'][1]}, {r['diff'][2]}])")
    has(f"E3 table 1, {d}", f"| {d} | " + " | ".join(cells) + f" | **{E3P[d][2]}** |")
    ds = [nm for nm, _ in E3SETS if (d, nm) in E3R]
    check(f"E3 {d}: mean gain = mean of the set differences", abs(np.mean([float(E3R[d, nm]["diff"][0]) for nm in ds]) - float(E3P[d][2])) <= 0.0015)
    check(f"E3 {d}: (a) by the written rule", all(float(E3R[d, nm]["arms"]["vouch"][1]) <= E3A[nm] for nm in ds))
    for nm, lab in E3SETS:
        r = E3R.get((d, nm))
        if r:
            o, l_, v = r["arms"]["own"], r["arms"]["lim"], r["arms"]["vouch"]
            has(f"E3 table 2, {d}, {nm}", f"| {d.split()[0]}, {lab} | {o[0]} / {o[3]} | {l_[0]} / {l_[3]} | {v[0]} [{v[1]}, {v[2]}] / {v[3]} |")
v3 = [re.search(r"VOUCH-3 \(its own relations.*?\|\s+(\d\.\d+)", E3SEC[nm])[1] for nm, _ in E3SETS]
has("E3 VOUCH-3 row", "| VOUCH-3, its own relations | " + " | ".join(v3) + " | |")
gains = ", ".join(f"{s_} {E3P[d][2]}" for d, s_ in E3DETS)
check("E3 gains in the card, 0.3 and 17", plan.count(gains) >= 3, gains)
g = lambda d, nm, k, i: E3R[d, nm]["arms"][k][i]                            # noqa: E731
has("E3 card: DSADS at the limit", f"on DSADS VOUCH around B3 or B4 names {g('B3 PCA', 'DSADS', 'vouch', 3)} and {g('B4 regression', 'DSADS', 'vouch', 3)} against "
    f"{g('B3 PCA', 'DSADS', 'lim', 3)} and {g('B4 regression', 'DSADS', 'lim', 3)}")
has("E3 card: REALDISP B4 at the limit", f"on REALDISP around B4 {g('B4 regression', 'REALDISP', 'vouch', 3)} against {g('B4 regression', 'REALDISP', 'lim', 3)}")
has("E3 card: B6 DSADS at the limit", f"(B6 on DSADS {g('B6 GDN', 'DSADS', 'vouch', 3)} against {g('B6 GDN', 'DSADS', 'lim', 3)})")
has("E3 card: B4 VTaC world-wise limit", f"except for B4 on VTaC ({g('B4 regression', 'VTaC', 'lim', 0)})")
check("E3 card: B4 on VTaC above the promise with E1's limit", float(g("B4 regression", "VTaC", "lim", 0)) > 0.10)
has("E3 card: B6 REALDISP own threshold", f"(B6 on REALDISP sits at {g('B6 GDN', 'REALDISP', 'own', 0)})")
over = sorted((d.split()[0], nm) for (d, nm), r in E3R.items() if float(r["arms"]["own"][0]) > E3A[nm])
check("E3 card: who blames more than promised alone", over == [("B4", "multi-mode TEP"), ("B5", "REALDISP"), ("B5", "multi-mode TEP"), ("B6", "multi-mode TEP")], str(over))
for c in ("22441c4", "6c2f619", "5cdfce5"):
    check(f"E3 commit {c} in the card and 17", plan.count(c) >= 2)
for x in ("52028799749", "52028810399", "52028821093"):
    check(f"E3 GitHub run {x} in the card and 17", plan.count(x) >= 2)

# E3R (E3 on the locked round-2 sets): rebuilt from caf/results/e3/e3r.txt
e3rt = (R / "e3" / "e3r.txt").read_text(encoding="utf-8").replace("\u2212", "-")
E3RS = {m[1]: m[2] for m in re.finditer(r"== (Luo 2020|hydraulic rig|VitalDB): .*?==\n(.*?)(?=\n\n)", e3rt, re.S)}
check("E3R three datasets", set(E3RS) == {"Luo 2020", "hydraulic rig", "VitalDB"})
E3RSETS = [("Luo 2020", "Luo 2020"), ("hydraulic rig", "Hydraulic rig"), ("VitalDB", "VitalDB")]
Q = {}
for nm, _ in E3RSETS:
    for d, _ in E3DETS:
        arms = {}
        for arm, k in (("alone, its own threshold", "own"), ("alone, world-wise limit", "lim"), ("VOUCH around it", "vouch")):
            m = re.search(rf"  {re.escape(d)}\s+{re.escape(arm)}\s+(\S+) \[(\S+), (\S+)\]\s+(\S+)\s+\| (\S+)", E3RS[nm])
            if m:
                arms[k] = m.groups()
        if arms:
            dd = re.search(rf"  {re.escape(d)}\s+VOUCH around it\s+[^\n]+\n\s+VOUCH around it minus alone, at equal false blame: (\S+) \[(\S+), (\S+)\]", E3RS[nm])
            Q[d, nm] = dict(arms=arms, diff=dd.groups())
check("E3R runs: B3, B4 on three sets, B5, B6 on two (no VitalDB)", len(Q) == 10 and ("B5 autoencoder", "VitalDB") not in Q)
QP = {m[1]: m.groups() for m in re.finditer(r"  (B\d \S+)\s+\(a\) false blame at the promised limit within the promise: (yes|NO) \([^)]*\); \(b\) mean gain at equal false blame (\S+) -> (yes|NO)", e3rt)}
check("E3R verdict: 3 of 4, B4 fails (b)", "E3R: 3 of 4 detectors pass (needs 3) -> PASS" in e3rt and QP["B4 regression"][3] == "NO"
      and all(QP[d][1] == "yes" for d in QP) and all(QP[d][3] == "yes" for d in QP if d != "B4 regression"))
has("E3R card verdict", "**Pass line met? Yes: 3 of 4 detectors** (B3, B5, B6; B4 fails (b), " + QP["B4 regression"][2] + ")")
for d, _ in E3DETS:
    cells = []
    for nm, _ in E3RSETS:
        r = Q.get((d, nm))
        cells.append("–" if r is None else f"{r['arms']['lim'][4]} → {r['arms']['vouch'][4]} ({r['diff'][0]} [{r['diff'][1]}, {r['diff'][2]}])")
    ok_ = QP[d][1] == "yes" and QP[d][3] == "yes"
    has(f"E3R table 1, {d}", f"| {d} | " + " | ".join(cells) + f" | **{QP[d][2]}** ({'passes' if ok_ else 'fails (b)'}) |")
    ds = [nm for nm, _ in E3RSETS if (d, nm) in Q]
    check(f"E3R {d}: mean gain = mean of the set differences", abs(np.mean([float(Q[d, nm]["diff"][0]) for nm in ds]) - float(QP[d][2])) <= 0.0015)
    check(f"E3R {d}: (a) by the written rule", all(float(Q[d, nm]["arms"]["vouch"][1]) <= 0.10 for nm in ds))
    for nm, lab in E3RSETS:
        r = Q.get((d, nm))
        if r:
            o, l_, v = r["arms"]["own"], r["arms"]["lim"], r["arms"]["vouch"]
            has(f"E3R table 2, {d}, {nm}", f"| {d.split()[0]}, {lab} | {o[0]} / {o[3]} | {l_[0]} / {l_[3]} | {v[0]} [{v[1]}, {v[2]}] / {v[3]} |")
v3r = [re.search(r"VOUCH-3 \(its own relations.*?\|\s+(\d\.\d+)", E3RS[nm])[1] for nm, _ in E3RSETS]
has("E3R VOUCH-3 row", "| VOUCH-3, its own relations (E1R-2) | " + " | ".join(v3r) + " | |")
check("E3R VOUCH-3 row equals E1R-2's net right", [float(x) for x in v3r] == [float(NR2[d]["VOUCH"]) for d in ("luo", "hydraulic", "vitaldb")], str(v3r))
qv = lambda d, nm, k, i: Q[d, nm]["arms"][k][i]                            # noqa: E731
check("E3R VitalDB above the promise in point estimate", float(qv("B3 PCA", "VitalDB", "vouch", 0)) > 0.10 and float(qv("B4 regression", "VitalDB", "vouch", 0)) > 0.10)
has("E3R card VitalDB flag", f"for VOUCH around B3 and B4 ({qv('B3 PCA', 'VitalDB', 'vouch', 0)} and {qv('B4 regression', 'VitalDB', 'vouch', 0)}, intervals "
    f"[{qv('B3 PCA', 'VitalDB', 'vouch', 1)}, {qv('B3 PCA', 'VitalDB', 'vouch', 2)}] and [{qv('B4 regression', 'VitalDB', 'vouch', 1)}, {qv('B4 regression', 'VitalDB', 'vouch', 2)}])")
sure = sorted((d.split()[0], nm) for (d, nm), r in Q.items() if float(r["diff"][1]) > 0)
check("E3R: only B5 and B6 on the rig have intervals above 0", sure == [("B5", "hydraulic rig"), ("B6", "hydraulic rig")], str(sure))
check("E3R: VOUCH-3 ahead of every wrapped detector", all(float(v3r[i]) > max(float(Q[d, nm]["arms"]["vouch"][4]) for d, _ in E3DETS if (d, nm) in Q) for i, (nm, _) in enumerate(E3RSETS)))
gr = f"B3 {QP['B3 PCA'][2]}, B5 {QP['B5 autoencoder'][2]}, B6 {QP['B6 GDN'][2]}"
check("E3R gains in the card, 0.3 and 17", plan.count(gr) >= 3, gr)
e8rt = (R / "e8" / "e8r.txt").read_text(encoding="utf-8").replace("\u2212", "-")
e8r0 = (ROOT / "data" / "proc" / "e8r" / "bad_nan_heads" / "e8r_first.txt").read_text(encoding="utf-8").replace("\u2212", "-")
F8 = {m[1]: m.groups() for m in re.finditer(r"FIELD (\w+): W8 minus W1 while broken (\S+) points \[(\S+), (\S+)\], one-sided p (\S+) -> (PASS|no pass); without faults (\S+) \[(\S+), (\S+)\]", e8rt)}
L8 = {m[1]: m[2] for m in re.finditer(r"  (\w+): \d+ worlds, trust wrongly taken from healthy sensors (\S+) \(promise", e8rt)}
check("E8R three fields pass, side conditions met", set(F8) == {"wearables", "icu", "plant"} and all(v[5] == "PASS" for v in F8.values())
      and "E8R main test: PASS (3 of 3 fields; side conditions met)" in e8rt and all(float(v[6]) >= -0.5 for v in F8.values()) and all(float(x) <= 0.10 for x in L8.values()))
check("E8R first scoring: 2 of 3, every ICU rule the same", "E8R main test: PASS (2 of 3 fields" in e8r0
      and len({ln.split()[-6] for ln in e8r0.split("== icu ==")[1].split("FIELD")[0].splitlines() if ln.startswith("    W")}) == 1)
for f, d, lab in (("wearables", "luo", "Wearables: Luo 2020, walking surface"), ("plant", "hydraulic", "Plant: hydraulic rig, valve condition"), ("icu", "vitaldb", "ICU: VitalDB, ventricular rhythm")):
    x = F8[f]
    has(f"E8R row {f}", f"| {x[1]} [{x[2]}, {x[3]}] | {x[6]} [{x[7]}, {x[8]}] | {L8[d]} |")
has("E8R in 0.3", f"W8 minus W1 while broken {F8['wearables'][1]} (Luo), {F8['plant'][1]} (rig), {F8['icu'][1]} (VitalDB) points")
check("E8R the rig's rerun identical (kept files)", all((ROOT / "data" / "proc" / "e8r" / "bad_nan_heads" / f"hydraulic_{k}.pkl").exists() for k in range(6)))
has("15 row 29", "| 29 | A code test that passed without testing anything: E8's ICU classifiers saw only zeros")
# E8 on its own sets (development data, VOUCH-3): rebuilt from caf/results/e8/e8.txt
e8t = (R / "e8" / "e8.txt").read_text(encoding="utf-8").replace("\u2212", "-")
F8d = {m[1]: m.groups() for m in re.finditer(r"FIELD (\w+): W8 minus W1 while broken (\S+) points \[(\S+), (\S+)\], one-sided p (\S+) -> (PASS|no pass); without faults (\S+) \[(\S+), (\S+)\]", e8t)}
L8d = {m[1]: (m[2], m[3]) for m in re.finditer(r"  (\w+): \d+ worlds, trust wrongly taken from healthy sensors (\S+) \(promise (\S+)\)", e8t)}
check("E8 all three fields gain, no pass on a side condition", set(F8d) == {"wearables", "icu", "plant"} and all(v[5] == "PASS" and float(v[6]) >= -0.5 for v in F8d.values())
      and "E8 main test: NO PASS (3 of 3 fields; side conditions NOT met)" in e8t)
check("E8 only VTaC above its promise", [d for d, (x, a_) in L8d.items() if float(x) > float(a_) + 1e-9] == ["vtac"], str(L8d))
for f in ("wearables", "plant", "icu"):
    x = F8d[f]
    has(f"E8 row {f}", f"| {f} | {x[1]} [{x[2]}, {x[3]}] | {x[6]} [{x[7]}, {x[8]}] | ")
has("E8 pass line", f"**trust wrongly taken from healthy sensors on VTaC's true alarms is {L8d['vtac'][0]}, against a promise of 0.1**")
has("E8 in 0.3", f"(wearables {F8d['wearables'][1]}, plant {F8d['plant'][1]}, ICU {F8d['icu'][1]} points), but trust wrongly taken on VTaC's true alarms is {L8d['vtac'][0]}")
check("E8 every result file", sorted(q.name for q in (ROOT / "data" / "proc" / "e8").glob("*.pkl")) == sorted(
    [f"dsads_{k}.pkl" for k in range(8)] + [f"realdisp_{k}.pkl" for k in range(17)] + ["vtac_0.pkl"] + [f"plant_{m}.pkl" for m in range(2, 7)]))
has("15 row 30", "| 30 | A rule fixed in one place but not where a second experiment builds its own list")
# Round 5 (plan 5.14), step 0b: every registered test reaches its promise (only E2's LBNL does not), and the corrections are in place
sys.path.insert(0, str(ROOT / "caf" / "checks"))
import k_alpha  # noqa: E402
_rows, _fine = k_alpha.check()
check("every registered test has K >= 1/alpha - 1 except E2's LBNL (k_alpha)", _fine, str([r for r in _rows if not r[-1]]))
has("15 row 31", "| 31 | A rule inherited from the host method without checking what the plugged-in part produces")
has("5.14 written before", "### 5.14 Round 5: evidence for the wrapper and for VOUCH (written down on 2026-12-29, before any code or sweep of round 5)")
check("E8 VTaC per world as T4 (0.1082)", "0.1082 over 71 worlds (mean over runs 0.1035)" in (R / "e8" / "e8.txt").read_text(encoding="utf-8"))
for t_ in ("e8r", "e8r-2"):
    check(f"tag {t_} exists", __import__("subprocess").run(["git", "-C", str(ROOT), "tag", "--list", t_], capture_output=True, text=True).stdout.strip() == t_)
check("E3R tag e3r at the commit in the card", plan.count("c3dcc83") >= 2 and "e3r" in [t_.strip() for t_ in __import__("subprocess").run(["git", "-C", str(ROOT), "tag", "--points-at", "c3dcc83"], capture_output=True, text=True).stdout.splitlines()])

# Round 2 development numbers in 5.10, rebuilt from caf/results/dev2/dev2.txt
dv = (R / "dev2" / "dev2.txt").read_text(encoding="utf-8")
DV = {}
for blk in dv.split("== ")[1:]:
    d = blk.split(":")[0]
    b = re.search(r"best baseline (B\d)\S* .*? (\d\.\d+) at equal", blk.splitlines()[0])
    v = dict(re.findall(r"^   (frozen|I2\+I3)\s+(\d\.\d+)", blk, re.M))
    DV[d] = (v.get("frozen"), v.get("I2+I3"), b[1], b[2])
for d, lab in (("dsads", "DSADS"), ("realdisp", "REALDISP"), ("pamap2", "PAMAP2"), ("vtac", "VTaC"), ("cinc", "CinC"), ("plant", "multi-mode TEP"), ("tep", "TEP")):
    f, v2, b, bv = DV[d]
    has(f"5.10 development, {d}", f"{lab} {f} → {v2} ({b} {bv})")

# E1 bug-fix rerun (frozen method after the SD-floor and ICU-level fixes): rebuilt from caf/results/e1/e1_fixed.txt
e1f = (R / "e1" / "e1_fixed.txt").read_text(encoding="utf-8").replace("\u2212", "-")
NRf = {d: dict(re.findall(r"(VOUCH|B\d) (\d\.\d+)", b)) for d, b in re.findall(r"^  (\w+): \d+ unseen worlds, promise \S+\. Net right.*?\n    (.*?)\s+best baseline", e1f, re.M)}
check("E1 rerun four datasets", set(NRf) == {"plant", "dsads", "realdisp", "vtac"}, str(set(NRf)))
for d, lab in (("plant", "Multi-mode TEP (0.10)"), ("dsads", "DSADS (0.125)"), ("realdisp", "REALDISP (0.10)"), ("vtac", "VTaC (0.10)")):
    hasn(f"E1 rerun net right, {d}", f"| {lab} | {WN[d]} | " + " | ".join(NRf[d].get(k, "–") for k in ["VOUCH"] + [f"B{i}" for i in range(1, 8)]) + " |")
FDf = {f: m for f, *m in re.findall(r"FIELD (\w+): VOUCH minus best baseline (\S+) \[(\S+), (\S+)\], one-sided p (\S+) -> (PASS|no pass)", e1f)}
for f, lab, b in (("plant", "Plant", "B1"), ("wearables", "Wearables", "B4"), ("icu", "ICU", "B7")):
    m = FDf[f]
    hasn(f"E1 rerun field {f}", f"| {lab} | {m[0]} [{m[1]}, {m[2]}] against {b} | {m[3]} | " + ("yes" if m[4] == "PASS" else "no"))
check("E1 rerun verdict", "E1 main test: passes in 1 of 3" in e1f and "after the fix, VOUCH false blame / net right" in plan)
for d, fb, nr in re.findall(r"^  (\w+): .*?\n.*?\n    VOUCH at its promised limit: false blame (\S+) .*?net right without stuck (\S+),", e1f, re.M):
    has(f"E1 rerun promised limit, {d}", f"{ {'plant': 'plant', 'dsads': 'DSADS', 'realdisp': 'REALDISP', 'vtac': 'VTaC'}[d]} {fb} / {nr}")
OC, dd, mm = {}, None, None
for ln in (R / "e1" / "outcomes.txt").read_text(encoding="utf-8").splitlines():
    if re.match(r"^\w+: \d+ unseen worlds", ln):
        dd = ln.split(":")[0]
    elif re.match(r"^  \S", ln):
        mm = ln.split()[0].rstrip(",")
    elif re.match(r"^    (one|two) broken", ln):
        p = ln.split()
        OC[dd, mm, p[0], p[2]] = p[4:8]
DN = {"plant": "Multi-mode TEP", "dsads": "DSADS", "realdisp": "REALDISP", "vtac": "VTaC"}
for x in re.findall(r"^\| (Multi-mode TEP|DSADS|REALDISP|VTaC) \| (one|two) broken, (\w+(?: kinds)?) \| .*\|$", plan, re.M):
    d = next(k for k, v in DN.items() if v == x[0])
    fam = "all" if x[2] == "all kinds" else x[2]
    b = "B1" if d == "plant" else "B4"
    s, sb = OC[d, "VOUCH", x[1], fam], OC[d, b, x[1], fam]
    has(f"E1 outcome, {d} {x[1]} {fam}", f"| {x[0]} | {x[1]} broken, {x[2]} | {s[2]} / {s[0]} / {s[3]} | {b} {sb[2]} / {sb[0]} / {sb[3]} |")
check("E1 outcome rows present", len(re.findall(r"^\| (?:Multi-mode TEP|DSADS|REALDISP|VTaC) \| (?:one|two) broken, ", plan, re.M)) == 16)

t = json.loads((R / "study" / "tep" / "table.json").read_text())
for key, lab in (("T6 W=2 - usual T6", "Relations learned across worlds"), ("T6 W=2 - T5 W=2", "Boundary rule"), ("T6 W=2 - T6 no floor", "Noise floor"),
                 ("T6 W=2 - T6 no wait", "Waiting two windows"), ("T6 W=2 - T6 no spread", "Spread relations")):
    v = t[key]
    row = next((x for x in lines if x.startswith("| " + lab)), "")
    check(f"15 {lab}", f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" in row, f"{v} / {row}")
f = t["T7|0.111"]["family"]
has("15 by fault", f"{f['stuck']:.2f} / {f['bias10']:.2f}, {f['bias6']:.2f}, {f['bias3']:.2f} / {f['drift6']:.2f} / {f['noise3']:.2f}")
icu = (R / "study" / "icu" / "summary.txt").read_text(encoding="utf-8")
g = {s: [float(x) for x in re.search(rf"^{s}\s+0\.10 \|\s+(\S+) \[(\S+), (\S+)\]\s+\S+ \|\s+\S+ \|\s+(\S+)", icu, re.M).groups()] for s in ("I0", "I5")}
has("15 failure study row", f"TEP {t['T0|0.111']['net']:.3f} → {t['T7|0.111']['net']:.3f} net right; ICU {g['I0'][3]:.3f} → {g['I5'][3]:.3f}")

w = (R / "pre" / "weight_gain.txt").read_text(encoding="utf-8")
clean = [float(re.search(rf"^clean\|{re.escape(k)}\s+(\d\.\d+)", w, re.M)[1]) for k in ("equal", "healthy one at 0.25", "healthy one at 0.0", "confident")]
has("E8 clean row", "| " + " | ".join(f"{v:.3f}" for v in clean) + " |")
for nm, lab in (("all faults", "One broken, all fault kinds"), ("harmful faults", "One broken, harmful kinds")):
    blk = w[w.index(f"one broken, {nm}"):]
    v = {k: float(re.search(rf"^\s+{re.escape(k)}\s+(\d\.\d+)", blk, re.M)[1]) for k in ("w0.25", "w0.0", "confident")}
    e = float(re.search(r"equal weights (\d\.\d+)", blk)[1])
    row = next((x for x in lines if x.startswith("| " + lab)), "").replace("**", "")
    check(f"E8 {lab}", f"| {e:.3f} | {v['w0.25']:.3f} | {v['w0.0']:.3f} | {v['confident']:.3f} |" in row, row)
two = re.search(r"two broken, harmful faults: equal (\S+), only the healthy one (\S+)\s+difference (\S+)", w)
row = next((x for x in lines if x.startswith("| Two broken, harmful kinds")), "")
check("E8 two broken", f"| {two[1]} | – | {two[2]} |" in row, row)
gain = re.search(r"one broken, all faults.*?w0\.25\s+\S+\s+minus equal (\S+)", w, re.S)[1]

th = (R / "pre" / "theory.txt").read_text(encoding="utf-8")
r = {m[1]: m for m in re.finditer(r"K=\s*(\d+) coefficients=\s*\d+ rows/world=80 alpha=0\.10: one fit (\S+?)\+-\S+ \| all fits (\S+?)\+-", th)}
has("6.5 T1", f"one fit {r['16'][2]} / {r['40'][2]}; every fit agrees {r['16'][3]} / {r['40'][3]}")
m = re.search(r"coefficients=17 .*?one fit (\S+?)\+-\S+ \| all fits (\S+?)\+-.*hits: one fit (\S+), all fits (\S+)", th)
has("6.5 T1 shaky", f"one fit {m[1]}; every fit agrees {m[2]}, at the price of hits ({m[3]} to {m[4]})")
has("6.5 T3", ", ".join(f"{a} / {b}" for a, b in re.findall(r"hit rate (\S+), ceiling alpha/pi (\S+)", th)))
v = re.findall(r"K=\s*(?:9|17) alpha=0\.10: average trust wrongly taken in a new world (\S+)", th)
has("6.5 T4", f"| T4, trust wrongly taken, α = 0.10, K = 9 / 17 | {v[0]} / {v[1]} |")
check("6.5 T2", "not named, or where another sensor was: 0 of 4000" in th)

# simple arithmetic quoted in the plan
for n, s in ((8, "0.21"), (17, "0.14"), (42, "0.09"), (226, "0.04"), (777, "0.02")):
    check(f"9.3 half-width n={n}", f"{1.96 * (0.1 * 0.9 / n) ** 0.5:.2f}" == s)
for k, s in ((7, "0.125"), (16, "0.059"), (41, "0.024"), (904, "0.001")):
    check(f"6.1 smallest alpha K={k}", f"{1 / (k + 1):.3f}" == s)
check("7.2 HuGaDB counts", 170 + 182 + 283 == 635 and 28 + 43 + 77 + 5 + 29 == 182 and 28 + 43 + 77 == 148)
check("7.2 VTaC counts", 1441 + 3596 == 5037 and 1808 + 226 + 226 == 2260)

# Pass lines of 9.5 (2026-12-29, three levels): level 1 rebuilt from the numbers parsed above, the written line from the same files
def lv1(vals, need, of):
    n = sum(float(v) >= 0 for v in vals)
    return f"**PASS, {n} of {of}**" if n >= need else f"no pass, {n} of {of}"


F3 = (("plant", "plant"), ("wearables", "wearables"), ("icu", "ICU"))
for name, fd in (("E1 (22 Dec)", FD), ("E1 bug-fix rerun (23–24 Dec)", FDf), ("E1R (24 Dec)", FDr), ("E1R-2 (25 Dec)", FD2)):
    w = sum(fd[f][4] == "PASS" for f, _ in F3)
    has(f"9.5 row {name}", f"| {name} | best of B1 to B7 | " + ", ".join(f"{lab} {fd[f][0]}" for f, lab in F3)
        + f" | {lv1([fd[f][0] for f, _ in F3], 2, 3)} | {'pass' if w >= 2 else 'no pass'}, {w} of 3 |")
w = sum(E2T[d][5] == "PASS" for d in ("HuGaDB", "LBNL"))
has("9.5 row E2", f"| E2 (26 Dec) | best of B1 to B7 | HuGaDB {E2T['HuGaDB'][1]}, LBNL {E2T['LBNL'][1]} | "
    f"{lv1([E2T[d][1] for d in ('HuGaDB', 'LBNL')], 2, 2)} | {'pass' if w == 2 else 'no pass'}, {w} of 2 |")
for name, P in (("E3 (27 Dec)", E3P), ("E3R (27 Dec)", QP)):
    ks = sorted(P)
    w = sum(P[k][1] == "yes" and P[k][3] == "yes" for k in ks)
    has(f"9.5 row {name}", f"| {name} | the detector alone | " + ", ".join(f"{k.split()[0]} {P[k][2]}" for k in ks)
        + f" | {lv1([P[k][2] for k in ks], 3, 4)} | {'pass' if w >= 3 else 'no pass'}, {w} of 4 |")
for name, F, wr in (("E8 (27 Dec)", F8d, f"no pass: trust wrongly taken {L8d['vtac'][0]} on VTaC"), ("E8R (27 Dec)", F8, "pass, 3 of 3")):
    has(f"9.5 row {name}", f"| {name} | equal weights while broken | " + ", ".join(f"{lab} {F[f][1]}" for f, lab in F3)
        + f" points | {lv1([F[f][1] for f, _ in F3], 2, 3)} | {wr} |")
check("9.5 one level-1 line under each of the 9 run cards", plan.count("**Level 1 (§9.5, set on 2026-12-29): ") == 9)
has("9.5 in 0.3", "| Pass lines (29 Dec, Pushkar's decision) | **Level 1 decides every experiment (§9.5)")
has("9.5 in Appendix B", "| 2026-12-29 | Pass lines in three levels (§9.5)")

# ---- E1R-3, written down on 2026-12-29 before the run: the card, and the round-5 numbers it quotes, from r5_select.txt
r5s = (R / "dev2" / "r5_select.txt").read_text(encoding="utf-8")
_d5 = r5s.split("Delta per set")[1].split("false blame at the promised limit")[0]
_v3 = re.search(r"^  V3 check\s+.*$", _d5, re.M)[0].split()
_jc = re.search(r"^  R5J\+R5C\s+(\S+)\s+(\S+)\s*$", _d5, re.M)
has("E1R-3 card written before the run", "### E1R-3. VOUCH-3 with round 5's two changes on the same locked test sets (written down on 2026-12-29, before the run)")
_g5c = re.search(r"R5C copy branch  vs V3 check .*?gain (\S+)", r5s)[1]
_g5j = re.search(r"R5J joint windows vs V3 check .*?gain (\S+)", r5s)[1]
has("E1R-3 why: R5C rule 1 gain", f"R5C passed rules 1 to 4 ({_g5c} over VOUCH-3")
_r8 = re.search(r"Rule 8, R5C copy branch: D-bar without replay (\S+) against VOUCH-2's (\S+)", r5s)
has("E1R-3 why: rule 8", f"(D̄ without replay {_r8[1]} against VOUCH-2's {_r8[2]})")
has("E1R-3 why: R5J", f"R5J added {_g5j} (rule 1 needs +0.010)")
has("E1R-3 why: the ICU combination", f"CinC {_jc[1]} and VTaC {_jc[2]} against the best baseline, VOUCH-3 {_v3[-3]} and {_v3[-2]})")
has("E1R-3 in 0.3", "| E1R-3 (29 Dec, Pushkar's word) |")
# ---- E1R-3's result, from caf/results/e1r3/e1r3.txt
e13 = (R / "e1r3" / "e1r3.txt").read_text(encoding="utf-8").replace("\u2212", "-")
F13 = {m[1]: m.groups()[1:] for m in re.finditer(r"FIELD (\w+): VOUCH minus best baseline (\S+) \[(\S+), (\S+)\], one-sided p (\S+)", e13)}
_n13 = list(re.finditer(r"^  (hydraulic|luo|vitaldb): \d+ unseen worlds.*\n    (.*?)   best baseline (B\d)", e13, re.M))
N13, B13 = {m[1]: m[2].split() for m in _n13}, {m[1]: m[3] for m in _n13}
C13 = {m[1]: m.groups()[1:] for m in re.finditer(r"^  (\w+) \(\w+\): combination (\S+), VOUCH-3 (\S+), difference (\S+) \[(\S+), (\S+)\], one-sided p (\S+); "
                                                  r"false blame at the promised limit (\S+) against (\S+)", e13, re.M)}
L13 = re.search(r"E1R-3, level 1: (\d) of 3 fields -> (\w+)", e13)
check("E1R-3 level 1 passes 3 of 3 in the result file", L13 and L13.groups() == ("3", "PASS"), str(L13 and L13.groups()))
for f, lab, d in (("plant", "Plant", "hydraulic"), ("wearables", "Wearables", "luo"), ("icu", "ICU", "vitaldb")):
    v, lo, hi, p = F13[f]
    has(f"E1R-3 field {f}", f"| {lab} | {v} [{lo}, {hi}] against {B13[d]} | {p} |")
    c = C13[f]
    has(f"E1R-3 against VOUCH-3, {f}", f"| {lab} | {c[2]} [{c[3]}, {c[4]}] | {c[5]} | {c[6]} / {c[7]} |")
for d, lab in (("hydraulic", "Hydraulic rig"), ("luo", "Luo 2020"), ("vitaldb", "VitalDB")):
    x = dict(zip(N13[d][0::2], N13[d][1::2]))
    c = C13[{"hydraulic": "plant", "luo": "wearables", "vitaldb": "icu"}[d]]
    has(f"E1R-3 table row {d}", f"| **{x['VOUCH']}** | {c[1]} | {x['B1']} | {x['B2']} | {x['B3']} | {x['B4']} |")
has("9.5 row E1R-3", f"| E1R-3 (29 Dec) | best of B1 to B7 | plant {F13['plant'][0]}, wearables {F13['wearables'][0]}, ICU {F13['icu'][0]} | **PASS, 3 of 3** | pass, 2 of 3 |")
has("E1R-3 in Appendix B", "| 2026-12-29 | E1R-3: VOUCH-3 with R5C and R5J together on the locked sets (fifth use)")

# ---- Round 5's result (plan 5.14), from caf/results/e3/e3_r5.txt and caf/results/dev2/r5_select.txt
e35 = (R / "e3" / "e3_r5.txt").read_text(encoding="utf-8")
check("round 5: every fold present and checked", "STOP" not in e35 and "not judged yet" not in e35)
check("round 5: neither E3 arm kept", "E3 line, round 5: neither arm passes; E3's wrapper stays as it is" in e35)
for nm in ("+ checks", "+ checks + copy"):
    m = re.search(r"^  " + re.escape(nm) + r": \(i\) mean G (\S+) .*?\[B3 (\S+), B4 (\S+), B5 (\S+), B6 (\S+)\]; \(ii\) worst detector (\S+) .*?"
                  r"\(iv\) detectors adding to the control (\d) of 4 \[B3 (\S+), B4 (\S+), B5 (\S+), B6 (\S+)\]; \(v\) mean G without replay (\S+) ", e35, re.M)
    g = m.groups()
    has(f"round 5 row {nm}", f"| {nm} | {g[0]} | {g[1]} / {g[2]} / {g[3]} / {g[4]} | {g[5]} | yes | **{g[6]} of 4** (B3 {g[7]}, B4 {g[8]}, B5 {g[9]}, B6 {g[10]}) | {g[11]} | no |")
e3a = {m[1]: m[2] for m in re.finditer(r"^  (B\d) \S+ +\(a\) yes .*?\(b\) mean gain (\S+)", e35, re.M)}
check("round 5: E3 with step 0a passes 4 of 4", "E3 with step 0a: 4 of 4 detectors pass (needs 3) -> PASS" in e35)
has("round 5: E3 with step 0a gains", f"B3 {e3a['B3']}, B4 {e3a['B4']}, B5 {e3a['B5']}, B6 {e3a['B6']}; false blame at the limit within the promise")
r5s = (R / "dev2" / "r5_select.txt").read_text(encoding="utf-8")
has("round 5: R5J gain", "| R5J joint windows (ICU) | " + re.search(r"R5J joint windows vs V3 check .*?gain (\S+)", r5s)[1])
has("round 5: R5C gain", "| R5C copy branch | " + re.search(r"R5C copy branch  vs V3 check .*?gain (\S+)", r5s)[1])
has("round 5: rule 8", "**" + re.search(r"Rule 8, R5C copy branch: D-bar without replay (\S+)", r5s)[1] + ", no**")
check("round 5: VOUCH-3 stays", "Final choice: VOUCH-3 (V3 check)" in r5s)
has("round 5 in Appendix B", "| 2026-12-30 | Round 5: nothing kept by its rules; VOUCH-3 and E3's wrapper stay")

# ---- E4's result (plan 10), from caf/results/e4/e4.txt
e4t = (R / "e4" / "e4.txt").read_text(encoding="utf-8")
m4 = re.search(r"^E4: (\d+) of (\d+) tested \(set, K\) within the promise -> (\w+)", e4t, re.M)
check("E4 passes in the result file", m4 and m4[1] == m4[2] and m4[3] == "PASS", str(m4 and m4.groups()))
has("E4 pass line in the card", f"**Pass line met? Yes: PASS, {m4[1]} of {m4[2]}**")
rp = re.findall(r"^  (\S.*?): (\d+) of (\d+) folds; repeat: (\d+) equal, (\d+) differ", e4t, re.M)
check("E4 repeats round 5 on every fold", all(a == b == c and d == "0" for _, a, b, c, d in rp) and len(rp) == 7, str(rp))
has("E4 repeat count", f"({sum(int(x[1]) for x in rp)} of {sum(int(x[2]) for x in rp)} folds;")
NM4 = {"DSADS": "DSADS", "REALDISP": "REALDISP", "TEP": "TEP", "multi-mode TEP": "Multi-mode TEP", "PAMAP2": "PAMAP2", "CinC": "CinC", "VTaC": "VTaC"}
for blk in re.finditer(r"^  (\S.*?) \(promise (\S+)\):\n((?:    K = .*\n)+)", e4t, re.M):
    rows = {x[1]: x[2] for x in re.finditer(r"^    K = (\S+).*?test worlds .*?\"(?:all|one)\" (\S+ \[\S+, \S+\])", blk[3], re.M)}
    if "all" in rows:
        has(f"E4 table, {blk[1]} K = all", f"| {rows['all']} (K = ")
    for K in ("10", "20", "50", "100"):
        if K in rows:
            has(f"E4 table, {blk[1]} K = {K}", rows[K])
mm = re.search(r"other modes, all pairs: (\S+ \[\S+, \S+\]) over (\d+)", e4t)
has("E4 new mode", f"{mm[1]} over {mm[2]} (fitted mode, test fault) pairs")
na = re.findall(r"activities (?:1 to 12|13 to 19).*?\"all\" (\S+ \[\S+, \S+\])", e4t)
has("E4 new activity, same", f"activities 1 to 12 of the new person: {na[0]}")
has("E4 new activity, new", f"activities 13 to 19: {na[1]}")
has("9.5 row E4", f"| E4 (30 Dec) | the promise α (a check of the promise, no method; the card's own line) | {m4[2]} (set, K) pairs | **PASS, {m4[1]} of {m4[2]}** |")
has("E4 in Appendix B", "| 2026-12-30 | E4 passes, 19 of 19 (set, K) pairs within the promise;")

# ---- E4L's result (plan 10), from caf/results/e4/e4l.txt
e4l = (R / "e4" / "e4l.txt").read_text(encoding="utf-8")
m4l = re.search(r"^E4L: (\d+) of (\d+) tested \(set, K\) within the promise -> (\w+)", e4l, re.M)
check("E4L passes in the result file", m4l and m4l[1] == m4l[2] and m4l[3] == "PASS", str(m4l and m4l.groups()))
has("E4L pass line in the card", f"**Pass line met? Yes: PASS, {m4l[1]} of {m4l[2]}** tested (set, K) pairs within the promise; every K whose limit is finite at 0.10")
rpl = re.findall(r"^  (\S.*?): (\d+) of (\d+) folds; repeat: (\d+) equal, (\d+) differ", e4l, re.M)
check("E4L repeats E1R-3 on every fold", all(a == b == c and d == "0" for _, a, b, c, d in rpl) and len(rpl) == 3, str(rpl))
has("E4L repeat count", f"({sum(int(x[1]) for x in rpl)} of {sum(int(x[2]) for x in rpl)} folds;")
for blk_ in re.finditer(r"^  (\S.*?) \(promise (\S+)\):\n((?:    K = .*\n)+)", e4l, re.M):
    rows = {x[1]: x[2] for x in re.finditer(r"^    K = (\S+).*?test worlds .*?\"(?:all|one)\" (\S+ \[\S+, \S+\])", blk_[3], re.M)}
    for K, cell in rows.items():
        has(f"E4L table, {blk_[1]} K = {K}", f"| {cell} (K = " if K == "all" else cell)
has("9.5 row E4L", f"| E4L (30 Dec) | the promise α (a check of the promise, no method; the card's own line) | {m4l[2]} (set, K) pairs | **PASS, {m4l[1]} of {m4l[2]}** |")
has("E4L in Appendix B", "| 2026-12-30 | E4L passes, 11 of 11 (set, K) pairs within the promise on the locked round-2 sets")

# ---- E5's result (plan 10), from caf/results/e5/e5.txt
e5t = (R / "e5" / "e5.txt").read_text(encoding="utf-8")
m5 = re.search(r"^E5: (\d+) of (\d+) parts help; helps: (.*?); no effect: (.*?); hurts: (.*)$", e5t, re.M)
check("E5 judged in the result file", bool(m5) and m5[2] == "15", str(m5 and m5.groups()))
has("E5 line in the card", f"**Line: {m5[1]} of {m5[2]} parts help.** Helps: {m5[3]}. No effect: {m5[4]}. Hurts: {m5[5]}.")
rp5 = re.findall(r"^  (\S.*?): (\d+) of (\d+) folds; repeat: (\d+) equal, (\d+) differ, (\d+) without round 5's file; "
                 r"round 4's cases equal to E5's: (\w+)", e5t, re.M)
check("E5 every fold present and compared, round 4's cases equal",
      len(rp5) == 7 and all(a == b and int(c) + int(d) == int(a) and e == "0" and f == "yes" for _, a, b, c, d, e, f in rp5), str(rp5))
check("E5 repeats round 5 exactly outside DSADS and REALDISP (run here, round 5 on GitHub)",
      all(x[4] == "0" for x in rp5 if x[0] not in ("DSADS", "REALDISP")), str(rp5))
has("E5 repeat count", f"exactly on {sum(int(x[3]) for x in rp5)} of {sum(int(x[1]) for x in rp5)} folds")
S5, SET5 = ["DSADS", "REALDISP", "PAMAP2", "TEP", "multi-mode TEP", "CinC", "VTaC"], r"(multi-mode TEP|DSADS|REALDISP|PAMAP2|TEP|CinC|VTaC)"
IV5 = r"([+-]\d\.\d{3}) \[([+-]\d\.\d{3}), ([+-]\d\.\d{3})\]"
v5 = dict(re.findall(rf"{SET5} (\d\.\d{{3}})", e5t[e5t.index("== VOUCH-3"):].split("\n")[1]))
has("E5 VOUCH-3 row", "| VOUCH-3, one broken | " + " | ".join(v5.get(s, "–") for s in S5) + " |")
D5 = {}
for two, sec in ((False, "== Delta = "), (True, "== Pairs and recheck")):
    for ln in e5t[e5t.index(sec):].split("\n\n")[0].splitlines()[1:]:
        mm = re.match(rf"^  (.{{32}}) {IV5}  (helps|no effect|hurts)\s*(\(one broken; judged on two below\))? \| (.*)$", ln)
        if not mm:
            continue                                                        # the line of V3 on two broken
        lab = mm[1].strip() + (" (two broken)" if two else (" (one broken; shown)" if mm[6] else ""))
        cells = {s: f"{a} [{b}, {c}]" for s, a, b, c in re.findall(rf"{SET5} {IV5}", mm[7])}
        D5[lab] = (f"{mm[2]} [{mm[3]}, {mm[4]}]", cells)
        has(f"E5 table, {lab}", f"| {lab} | {mm[2]} [{mm[3]}, {mm[4]}] | {'–' if mm[6] else '**' + mm[5] + '**'} | "
                                + " | ".join(cells.get(s, "–") for s in S5) + " |")
check("E5 table has every part", len(D5) == 17, str(len(D5)))
FB5 = {"V3": "VOUCH-3", "copy check": "no copy check (VOUCH-2, round 4's run)", "agreement of the left-out fits": "no agreement (VOUCH-3's rule \"one\")"}
for ln in e5t[e5t.index("== Measured false blame"):].split("\n\n")[0].splitlines()[1:]:
    lab = FB5.get(ln[2:34].strip(), ln[2:34].strip())
    cells = dict(re.findall(rf"{SET5} ([+-]\d\.\d{{3}})(?=\s|$)", ln[34:]))
    has(f"E5 false blame, {lab}", f"| {lab} | " + " | ".join(cells.get(s, "–") for s in S5) + " |")
for nI, mean, kI in re.findall(r"^  (\d) IMUs: mean (\d\.\d{3}) over (\d+) subsets", e5t, re.M):
    has(f"E5 fewer IMUs, {nI}", f"| {nI} | {kI} | {mean} | ")
five5 = re.search(r"^  5 IMUs: (\d\.\d{3})", e5t, re.M)[1]
has("E5 five IMUs", f"| 5 (E5's VOUCH-3) | 1 | {five5} |")
sw, sp = D5["scale by worlds"], D5["spread relations"]
has("5.2 carries E5's number", f"they add {sw[0]} over five sets (TEP {sw[1]['TEP'].split()[0]}).")
has("15 spread relations in E5", f"there they did not: {sp[0]} on the plants (§10, E5) |")
check("5.1 no longer says the warm-up is tested in E5", '("warm-up") is tested in E5' not in plan)
has("E5 in 0.3", f"| E5 (31 Dec, Pushkar's go) | **{m5[1]} of {m5[2]} parts help** on the seven development sets")
has("9.5 row E5", f"| E5 (31 Dec) | VOUCH-3 without one part (the card's own line: §9.5's level 1 applied to a part) | {m5[2]} parts; hurt: ")
has("9.5 row E5 verdict", f"| **{m5[1]} of {m5[2]} help** | the same line |")
has("17 E5 written down", "| 2026-12-30 | E5: written down | none | 2eb8a4a (dc01edd, 918d96b before any code) | none |")
has("17 E5 result", f"| **{m5[1]} of {m5[2]} parts help**; hurt: scale by worlds ")
has("E5 in Appendix B", f"| 2026-12-31 | E5: {m5[1]} of {m5[2]} parts of VOUCH-3 help on the development sets;")
has("15 mistake 34", "| 34 | A run whose warnings were filtered from the screen:")

# ---- E5X's result (plan 10), from caf/results/e5/e5x.txt
e5x = (R / "e5" / "e5x.txt").read_text(encoding="utf-8")
mx = re.search(r"^E5X: relations between sensors (helps|no effect|hurts) \(mean Delta over the seven sets " + IV5
               + r"\); above the sum of E5's two single Deltas on (\d) of (\d) sets$", e5x, re.M)
check("E5X judged in the result file", bool(mx))
fx = re.findall(r"^  (\S.*?): (\d+) of (\d+) folds; cases equal to E5's: (\w+)", e5x, re.M)
check("E5X every fold present, the arm's cases equal E5's", len(fx) == 5 and all(a == b and c == "yes" for _, a, b, c in fx), str(fx))
verb = {"helps": "help", "hurts": "hurt", "no effect": "have no effect"}[mx[1]]                    # the card says "the relations ... help"
has("E5X line in the card", f"**Line: the relations between sensors {verb}**, {mx[2]} [{mx[3]}, {mx[4]}] over the seven sets")
has("E5X above the sum in the card", f"costs more than the sum of removing each alone on {mx[5]} of {mx[6]} sets.")
DX = {}
for sec in ("== Delta = ", "== The same on two broken"):
    ln = e5x[e5x.index(sec):].split("\n")[1]
    DX[sec] = {s_: f"{a} [{b}, {c}]" for s_, a, b, c in re.findall(rf"{SET5} {IV5}", ln.split(" | ", 1)[1])}
has("E5X table, one broken", "| Δ: relations between sensors removed (one broken) | " + " | ".join(DX["== Delta = "][s_] for s_ in S5) + " |")
has("E5X table, two broken", "| Δ on two broken sensors (shown) | " + " | ".join(DX["== The same on two broken"].get(s_, "–") for s_ in S5) + " |")
sgx = {s_: (a, b, c) for s_, a, b, c, _ in re.findall(rf"{SET5} ([+-]\d\.\d{{3}}) \+ ([+-]\d\.\d{{3}}) = ([+-]\d\.\d{{3}}) \(both: ([+-]\d\.\d{{3}})\)", e5x)}
has("E5X table, single sums", "| E5's single Δs: between + joint = sum | " + " | ".join(
    (f"{sgx[s_][0]} + {sgx[s_][1]} = {sgx[s_][2]}" if s_ in sgx else "– (no joint relation)") for s_ in S5) + " |")
fbx = dict(re.findall(rf"{SET5} ([+-]\d\.\d{{3}})(?=\s|$)", e5x[e5x.index("== Measured false blame"):].split("\n")[1][34:]))
has("E5X table, false blame", "| the arm's false blame at the limit minus the promise | " + " | ".join(fbx[s_] for s_ in S5) + " |")
check("E5X's plant values are E5's between relations", all(DX["== Delta = "][s_] == D5["between relations"][1][s_] for s_ in ("TEP", "multi-mode TEP")))
check("E5X's single deltas are E5's", all(sgx[s_][0] == D5["between relations"][1][s_].split()[0] and sgx[s_][1] == D5["joint relation"][1][s_].split()[0] for s_ in sgx))
has("E5X in 0.3", f"| E5X (31 Dec, Pushkar's go) | **The relations between sensors help, {mx[2]} [{mx[3]}, {mx[4]}]** over the seven development sets")
has("9.5 row E5X", f"| E5X (31 Dec) | VOUCH-3 without its relations between sensors (E5's line) | 7 sets: {mx[2]} [{mx[3]}, {mx[4]}] | **{mx[1]}** | the same line |")
has("17 E5X and E5L written down", "| 2026-12-31 | E5X and E5L: written down | none | 2e44072 | none |")
has("17 E5X result", f"| **The relations between sensors help**, {mx[2]} [{mx[3]}, {mx[4]}] over seven sets; above the sum of the two single Δs on {mx[5]} of {mx[6]};")

# ---- E5L's result (plan 10), from caf/results/e5/e5l.txt
e5l = (R / "e5" / "e5l.txt").read_text(encoding="utf-8")
ml = re.search(r"^E5L: (\d+) of (\d+) parts help; helps: (.*?); no effect: (.*?); hurts: (.*?); the same verdict as E5 \(E5X\) for (\d+) of (\d+)$", e5l, re.M)
check("E5L judged in the result file", bool(ml) and ml[2] == ml[7] == "15")
fl = re.findall(r"^  (\S+): (\d+) of (\d+) folds; repeat of E1R-3: (\d+) equal, (\d+) differ; the copy check's arm against E1R's VOUCH-2: (\d+) equal, (\d+) differ", e5l, re.M)
check("E5L every fold present", len(fl) == 3 and all(a == b for _, a, b, *_ in fl), str(fl))
check("E5L repeats E1R-3 and E1R exactly on every fold", all(a == c == e and d == f == "0" for _, a, b, c, d, e, f in fl), str(fl))
nf = sum(int(x[1]) for x in fl)
has("E5L repeat count", f"V3 gives back E1R-3's \"V3 check\" outcomes exactly on {nf} of {nf} folds, and the copy check's arm gives back E1R's VOUCH-2 exactly on {nf} of {nf} folds")
other = re.search(r"^  verdicts not the same as E5's \(E5X's\): (.*)$", e5l, re.M)[1]
has("E5L line in the card", f"**Line: {ml[1]} of {ml[2]} parts help** on the locked sets. Helps: {ml[3]}. No effect: {ml[4]}. Hurts: {ml[5]}. "
    f"**The same verdict as E5 (E5X) for {ml[6]} of {ml[7]}**; not the same: {other}.")
SL, SETL = ["Luo", "rig", "VitalDB"], r"(Luo|rig|VitalDB)"
v5l = e5l[e5l.index("== VOUCH-3"):].split("\n")
o1, o2 = (dict(re.findall(rf"{SETL} (\d\.\d{{3}})", v5l[i])) for i in (1, 2))
has("E5L VOUCH-3 row", "| VOUCH-3, one broken | " + " | ".join(o1[s_] for s_ in SL) + " |")
has("E5L VOUCH-3 two broken", "| VOUCH-3, two broken (both and only both named) | " + " | ".join(o2.get(s_, "–") for s_ in SL) + " |")
REF = {x: v for v, g in zip(("helps", "no effect", "hurts"), m5.groups()[2:]) for x in g.split(", ") if x != "none"}
REF["relations between sensors"] = mx[1]
nl = 0
for two, sec in ((False, "== Delta = "), (True, "== Pairs and recheck")):
    for ln in e5l[e5l.index(sec):].split("\n\n")[0].splitlines()[1:]:
        mm = re.match(rf"^  (.{{32}}) {IV5}  (helps|no effect|hurts)\s*(\(one broken; judged on two below\))? \| (.*)$", ln)
        check(f"E5L result line parsed: {ln[:40]}", bool(mm))
        lab0 = mm[1].strip()
        lab = lab0 + (" (two broken)" if two else (" (one broken; shown)" if mm[6] else ""))
        cells = {s_: f"{a} [{b}, {c}]" for s_, a, b, c in re.findall(rf"{SETL} {IV5}", mm[7])}
        has(f"E5L table, {lab}", f"| {lab} | {mm[2]} [{mm[3]}, {mm[4]}] | {'–' if mm[6] else '**' + mm[5] + '**'} | {'–' if mm[6] else REF[lab0]} | "
            + " | ".join(cells.get(s_, "–") for s_ in SL) + " |")
        nl += 1
check("E5L table has every part", nl == 17, str(nl))
FBL = {"V3": "VOUCH-3", "copy check": "no copy check (VOUCH-2)", "agreement of the left-out fits": "no agreement (VOUCH-3's rule \"one\")",
       "relations between sensors": "no relations between sensors (E5X's arm)"}
for ln in e5l[e5l.index("== Measured false blame"):].split("\n\n")[0].splitlines()[1:]:
    lab0 = ln[2:34].strip()
    cells = dict(re.findall(rf"{SETL} ([+-]\d\.\d{{3}})(?=\s|$)", ln[34:]))
    has(f"E5L false blame, {lab0}", f"| {FBL.get(lab0, 'no ' + lab0)} | " + " | ".join(cells.get(s_, "–") for s_ in SL) + " |")
has("E5L in 0.3", f"| E5L (31 Dec, Pushkar's go) | **{ml[1]} of {ml[2]} parts help** on the locked round-2 sets (seventh use); the same verdict as E5 for {ml[6]} of {ml[7]}")
has("9.5 row E5L", f"| E5L (31 Dec) | VOUCH-3 without one part, on the locked sets (E5's line) | {ml[2]} parts; hurt: gate ")
has("9.5 row E5L verdict", f"| **{ml[1]} of {ml[2]} help** | the same line |")
has("17 E5L result", f"| **{ml[1]} of {ml[2]} parts help**; the same verdict as E5 for {ml[6]} of {ml[7]}; repeat of E1R-3 and of E1R's VOUCH-2 {nf} of {nf} folds |")
has("E5X and E5L in Appendix B", f"E5L: {ml[1]} of {ml[2]} parts help on the locked sets, the same verdict as E5 for {ml[6]} of {ml[7]}")
# ---- E6's result (plan 10), from caf/results/e6/e6.txt
e6t = (R / "e6" / "e6.txt").read_text(encoding="utf-8")
mn = lambda x: x.replace("-", "−") if x.startswith("-") else x                                        # noqa: E731
m6 = re.search(r"^E6: (PASS|no pass), (\d) of (\d) sets with VOUCH-3 at least as good as the best of B1 to B4$", e6t, re.M)
check("E6 judged in the result file", bool(m6))
has("E6 pass line in the card", f"**Pass line met? {'Yes: PASS' if m6[1] == 'PASS' else 'No: no pass'}, {m6[2]} of {m6[3]} sets.**")
f6 = re.findall(r"^  (\S.*?): (\d+) of (\d+) folds; repeat: (\d+) equal, (\d+) differ, (\d+) without round 5's file", e6t, re.M)
check("E6 every fold present and repeated", len(f6) == 3 and all(a == b == c and d == e == "0" for _, a, b, c, d, e in f6), str(f6))
n6 = sum(int(x[1]) for x in f6)
has("E6 repeat count", f"equal round 5's \"V3 check\" on {n6} of {n6} folds")
S6, SET6 = ["DSADS", "REALDISP", "multi-mode TEP"], r"(multi-mode TEP|DSADS|REALDISP)"
for x in re.finditer(rf"^  {SET6} \(promise (\S+), (\d+) test worlds\): V3 (\S+), B1 (\S+), B2 (\S+), B3 (\S+), B4 (\S+); V3 minus (B\d) {IV5} -> (passes|does not pass)$", e6t, re.M):
    bs = dict(zip(("B1", "B2", "B3", "B4"), x.groups()[4:8]))                  # groups: set, promise, worlds, V3, B1 to B4, best, delta
    a6 = {"0.1": "0.10"}.get(x[2], x[2])
    has(f"E6 level-1 row, {x[1]}", f"| {x[1]} ({a6}) | {x[3]} | {x[4]} | " + " | ".join(f"**{bs[k]}**" if k == x[9] else bs[k] for k in bs)
        + f" | {x[10]} [{x[11]}, {x[12]}] against {x[9]} | {'**passes**' if x[13] == 'passes' else 'does not pass'} |")
BD6 = [("bias", "small"), ("bias", "medium"), ("bias", "large"), ("drift", "small"), ("drift", "medium"), ("drift", "large"), ("noise", "small"), ("noise", "medium and large")]
for x in re.finditer(rf"^  {SET6} \(against (B\d)\): (.*)$", e6t, re.M):
    c6 = {(k, b): f"{p} [{lo}, {hi}]" for k, b, p, lo, hi in re.findall(rf"(bias|drift|noise) (small|medium and large|medium|large) {IV5}", x[3])}
    has(f"E6 band row, {x[1]}", f"| {x[1]} ({x[2]}) | " + " | ".join(c6[b] for b in BD6) + " |")
TY6 = {"DSADS": ("acc", "gyro"), "REALDISP": ("acc", "gyro"), "multi-mode TEP": ("continuous", "boundary", "analyser")}
TN6 = {"acc": "accelerometer", "gyro": "gyroscope"}
sm6 = {(a, k, t): v for a, k, t, v in re.findall(rf"^  {SET6} (bias|drift|noise) (\S+): .*\| smallest named half of the time: (\S+)$", e6t, re.M)}
check("E6 smallest sizes parsed", len(sm6) == 21, str(len(sm6)))
for s_ in S6:
    for ty in TY6[s_]:
        has(f"E6 smallest size, {s_} {ty}", f"| {s_} | {TN6.get(ty, ty)} | " + " | ".join(sm6[s_, k, ty] for k in ("bias", "drift", "noise")) + " |")
for x in re.finditer(rf"^  {SET6}: (bias small .*)$", e6t[e6t.index("== (b)"):], re.M):
    c6 = dict((tuple(q.split(" ", 2)[:2]) if not q.startswith("noise medium") else ("noise", "medium and large"),
               q.split(" ", 2)[2] if not q.startswith("noise medium") else q[len("noise medium and large "):]) for q in x[2].split("; "))
    has(f"E6 delay row, {x[1]}", f"| {x[1]} | " + " | ".join(re.sub(r" \((\d+) cases\)$", r" (\1)", c6[b]) for b in BD6) + " |")
for x in re.finditer(rf"^  {SET6}: same start (\S+) \[(\S+), (\S+)\] \((\d+) cases\); second 20 s later (\S+) \[(\S+), (\S+)\] \((\d+) cases\)$", e6t, re.M):
    has(f"E6 pairs row, {x[1]}", f"| {x[1]} | {mn(x[2])} [{mn(x[3])}, {mn(x[4])}] ({x[5]} cases) | {mn(x[6])} [{mn(x[7])}, {mn(x[8])}] ({x[9]} cases) |")
has("E6 in 0.3", f"| E6 (31 Dec, Pushkar's go) | **No pass, {m6[2]} of {m6[3]} sets** (level 1)")
has("9.5 row E6", f"| E6 (31 Dec) | best of B1 to B4 (bias, drift and noise over the published sizes) |")
has("9.5 row E6 verdict", f"| no pass, {m6[2]} of {m6[3]} | the same line |")
has("17 E6 written down", "| 2026-12-31 | E6: written down | none | a5f5760 | none |")
has("17 E6 result", f"| **No pass, {m6[2]} of {m6[3]}**: DSADS ")
has("E6 in Appendix B", f"| 2026-12-31 | E6: no pass, {m6[2]} of {m6[3]} sets;")
# ---- E6L's result (plan 10), from caf/results/e6/e6l.txt
e6lt = (R / "e6" / "e6l.txt").read_text(encoding="utf-8")
m6l = re.search(r"^E6L: (PASS|no pass), (\d) of (\d) sets with VOUCH-3 at least as good as the best of B1 to B4$", e6lt, re.M)
check("E6L judged in the result file", bool(m6l))
has("E6L pass line in the card", f"**Pass line met? {'Yes: PASS' if m6l[1] == 'PASS' else 'No: no pass'}, {m6l[2]} of {m6l[3]} sets.**")
f6l = re.findall(r"^  (Luo 2020|hydraulic rig): (\d+) of (\d+) folds; repeat: (\d+) equal, (\d+) differ$", e6lt, re.M)
check("E6L every fold present and repeated", len(f6l) == 2 and all(a == b == c and d == "0" for _, a, b, c, d in f6l), str(f6l))
n6l = sum(int(x[1]) for x in f6l)
has("E6L repeat count", f"equal E1R-3's \"V3 check\" on {n6l} of {n6l} folds")
a6l = {}
for x in re.finditer(rf"^  (Luo 2020|hydraulic rig) \((\d+) test worlds, (\d+) cases\): V3 (\S+), B1 (\S+), B2 (\S+), B3 (\S+), B4 (\S+); V3 minus (B\d) "
                     rf"{IV5} -> (passes|does not pass); V3 at its promised limit (\S+)$", e6lt, re.M):
    a6l[x[1]] = x                                                           # groups: set, worlds, cases, V3, B1 to B4, best, delta, limit
    bs = dict(zip(("B1", "B2", "B3", "B4"), x.groups()[4:8]))
    has(f"E6L level-1 row, {x[1]}", f"| {x[1]} | {x[2]} | {x[3]} | {x[4]} | " + " | ".join(f"**{bs[k]}**" if k == x[9] else bs[k] for k in bs)
        + f" | {x[10]} [{x[11]}, {x[12]}] against {x[9]} | {'**passes**' if x[13] == 'passes' else 'does not pass'} |")
check("E6L level-1 rows parsed", len(a6l) == 2, str(list(a6l)))
d6l = {x[1]: x for x in re.finditer(r"^  (Luo 2020|hydraulic rig): (\S+) / (\S+) (s|min) \((\d+) cases\)$", e6lt, re.M)}
c6l = re.search(r"^  Luo 2020: same start (\S+) \[(\S+), (\S+)\] \((\d+) cases\); second 20 s later (\S+) \[(\S+), (\S+)\] \((\d+) cases\)$", e6lt, re.M)
check("E6L delay and pairs parsed", len(d6l) == 2 and bool(c6l))
lu, rg, dl, dr = a6l["Luo 2020"], a6l["hydraulic rig"], d6l["Luo 2020"], d6l["hydraulic rig"]
has("E6L shown row, Luo", f"| Luo 2020 | {lu[14]} | {dl[2]} / {dl[3]} {dl[4]} ({dl[5]}) | {c6l[1]} [{c6l[2]}, {c6l[3]}] ({c6l[4]} cases) | "
    f"{c6l[5]} [{c6l[6]}, {c6l[7]}] ({c6l[8]} cases) |")
has("E6L shown row, rig", f"| hydraulic rig | {rg[14]} | {dr[2]} / {dr[3]} {dr[4]} ({dr[5]}) | – | – |")
has("E6L flag numbers, rig", f"{rg[8]} against {rg[4]}, {rg[10]} [{rg[11]}, {rg[12]}], while on E1R's whole menu")
has("E6L flag numbers, limit", f"{lu[14]}, against {lu[4]} at equal measured false blame")
has("E6L in 0.3", f"| E6L (31 Dec, Pushkar's go) | **No pass, {m6l[2]} of {m6l[3]} sets** (level 1) on the locked sets with a level to shift (eighth "
    f"use): VOUCH-3 minus the best of B1 to B4 is {lu[10]} [{lu[11]}, {lu[12]}] on Luo 2020")
has("E6L in 0.3, rig", f"and {rg[10]} [{rg[11]}, {rg[12]}] on the hydraulic rig (B4 {rg[8]} against {rg[4]}). V3 repeats E1R-3 on {n6l} of {n6l} folds.")
has("9.5 row E6L", f"| E6L (31 Dec) | best of B1 to B4 (E6 on the locked sets) | Luo {lu[10]}, rig {rg[10]} | no pass, {m6l[2]} of {m6l[3]} | the same line |")
has("17 E6L written down", "| 2026-12-31 | E6L: written down | none | c6f97f0 | none |")
has("17 E6L result", f"| **No pass, {m6l[2]} of {m6l[3]}**: Luo {lu[10]}, the rig {rg[10]} against B4; repeat of E1R-3 {n6l} of {n6l} folds |")
has("E6L in Appendix B", f"| 2026-12-31 | E6L: no pass, {m6l[2]} of {m6l[3]} sets; Luo a tie with B4 ({lu[10]}), the rig {rg[10]} against B4:")
swl = re.search(rf"^  scale by worlds\s+{IV5}.*?\| Luo {IV5}  rig {IV5}", e5l, re.M)
has("5.2 carries E5L's number", f"On the locked sets (E5L): {swl[1]} [{swl[2]}, {swl[3]}] (Luo {swl[4]}, the rig {swl[7]}).")

# ---- E7's result (plan 10), from caf/results/e7/e7.txt
e7t = (R / "e7" / "e7.txt").read_text(encoding="utf-8")
E7N = r"(PAMAP2|DSADS|REALDISP|multi-mode TEP|VTaC)"
m7 = re.search(r"^E7: (PASS|no pass), Delta1 " + IV5 + r" and Delta2 " + IV5 + r" over the (\d) fields that count \(([^)]*)\); sets that count: (.*)$", e7t, re.M)
check("E7 judged in the result file", bool(m7))
has("E7 pass line in the card", f"**Pass line met? {'Yes: PASS, both numbers' if m7[1] == 'PASS' else 'No: no pass'}.**")
c7 = {x[1]: x for x in re.finditer(rf"^  {E7N}: (\d+) changes; sensors moved 0: (\d+), 1: (\d+), 2: (\d+), 3 or more: (\d+); one-sensor changes (\d+) in "
                                   rf"(\d+) of (\d+) worlds(?: \(at least two channels present\))? -> (counts|does not count)$", e7t, re.M)}
check("E7 changes parsed", len(c7) == 5, str(list(c7)))
for d, x in c7.items():
    has(f"E7 changes row, {d}", f"| {d} | {x[2]} | {x[3]} | {x[4]} | {x[5]} | {x[6]} | {x[7]} ({x[8]} of {x[9]}) | {'yes' if x[10] == 'counts' else 'no'} |")
r7 = re.findall(rf"^  {E7N}: V3 equal on (\d+) of (\d+) folds, B2 equal on (\d+) of (\d+)$", e7t, re.M)
check("E7 every fold repeated by B2", len(r7) == 5 and all(x[2] == x[3] == x[4] for x in r7), str(r7))
nv7, na7, nb7 = (sum(int(x[i]) for x in r7) for i in (1, 2, 3))
has("E7 repeat count", f"\"B2 count rule\" on {nb7} of {na7} folds; V3's equal round 5's \"V3 check\" on {nv7} of {na7}.")
s1 = e7t[e7t.index("== (1)"):e7t.index("== (2)")]
s2 = e7t[e7t.index("== (2)"):e7t.index("== fields")]
o7 = {x[1]: x for x in re.finditer(rf"^  {E7N} \((\S+)\): V3 (\S+), B2 (\S+)(?:  B2 minus V3 {IV5})?; the moved sensor itself named: V3 (\S+), B2 (\S+)"
                                   r"(  \(does not count\))?$", s1, re.M)}
t7 = {x[1]: x for x in re.finditer(rf"^  {E7N} \((\S+)\): V3 (\S+), B2 ([0-9.]+)(?:  V3 minus B2 {IV5})?(  \(does not count\))?$", s2, re.M)}
check("E7 numbers (1) and (2) parsed", len(o7) == len(t7) == 5, f"{len(o7)} {len(t7)}")
pr7 = lambda x: "0.125" if x == "0.125" else "0.10"                       # noqa: E731
for d in o7:
    a, b = o7[d], t7[d]
    if c7[d][10] == "counts":
        has(f"E7 level-1 row, {d}", f"| {d} ({pr7(a[2])}) | {c7[d][7]} | {a[3]} | {a[4]} | {a[5]} [{a[6]}, {a[7]}] | {b[3]} | {b[4]} | {b[5]} [{b[6]}, {b[7]}] |")
    else:
        has(f"E7 row that does not count, {d}", f"| {d} ({pr7(a[2])}), does not count | {c7[d][7]} | {a[3]} | {a[4]} | – | {b[3]} | {b[4]} | – |")
hasn("E7 mean row", f"| Mean over the three fields | {sum(int(x[7]) for x in c7.values() if x[10] == 'counts')} | | | {m7[2]} [{m7[3]}, {m7[4]}] | | | "
     f"{m7[5]} [{m7[6]}, {m7[7]}] |")
h7 = {x[1]: x for x in re.finditer(rf"^  {E7N}:\n    changes that move two or more sensors \((\d+)\), blamed at equal measured false blame: V3 (\S+), B2 (\S+)\n"
                                   r"    at the promised limit (\S+): false blame V3 (\S+), B2 (\S+); blamed at one-sensor changes V3 (\S+), B2 (\S+); net right "
                                   r"V3 (\S+), B2 (\S+)\n    pi (\S+) \(worlds with a one-sensor change: (\d+) of (\d+)\); T3's ceiling min\(1, alpha/pi\) (\S+); "
                                   r"shares blamed V3 (\S+), B2 ([0-9.]+)(?:; net right on E1's faults most like such a change: (.*))?$", e7t, re.M)}
check("E7 shown parsed", len(h7) == 5, str(list(h7)))
for d, x in h7.items():
    lk = ", ".join(f"{k} {a} / {b}" for k, a, b in re.findall(r"(\w+) V3 (\S+), B2 ([0-9.]+)", x[18] or "")) or "–"
    has(f"E7 shown row, {d}", f"| {d} | {o7[d][8]} / {o7[d][9]} | {x[3]} / {x[4]} ({x[2]}) | {x[6]} / {x[7]} | {x[8]} / {x[9]} | {x[10]} / {x[11]} | "
        f"{x[12]} ({x[13]} of {x[14]}) | {x[15]} | {lk} |")
dd, pp, vv = o7["DSADS"], o7["multi-mode TEP"], o7["VTaC"]
has("E7 in 0.3", f"Δ1 = {m7[2]} [{m7[3]}, {m7[4]}] (DSADS a tie at {dd[3]}, multi-mode TEP {pp[3]} against {pp[4]}, VTaC {vv[3]} against {vv[4]}), and "
    f"names faults far better, Δ2 = {m7[5]} [{m7[6]}, {m7[7]}].")
has("E7 in 0.3, pi", f"π {h7['VTaC'][12]} and {h7['multi-mode TEP'][12]} in the ICU and on the plant (T3's ceiling {h7['VTaC'][15]} and "
    f"{h7['multi-mode TEP'][15]})")
has("9.5 row E7", f"| E7 (31 Dec) | the count rule B2 (real one-sensor changes blamed; net right) | blamed: DSADS {dd[5]}, plant {pp[5]}, ICU {vv[5]}, mean "
    f"{m7[2]}; net right: mean {m7[5]} | **PASS, both numbers** | the same line |")
has("17 E7 written down", "| 2026-12-31 | E7: written down | none | 382b396 | none |")
has("17 E7 result", f"| **PASS, both numbers**: Δ1 {m7[2]}, Δ2 {m7[5]} against the count rule B2; repeat of round 5 {nv7} of {na7} folds (B2 {nb7} of {na7}) |")
has("E7 in Appendix B", f"| 2026-12-31 | E7: passes, both numbers; at equal false blame VOUCH-3 blames no more real one-sensor changes than the count rule "
    f"({m7[2]}, a near-tie) and names faults far better ({m7[5]});")
has("E7 in G2", f"they are {c7['PAMAP2'][7]} of {c7['PAMAP2'][2]} on PAMAP2, {c7['DSADS'][7]} of {c7['DSADS'][2]} on DSADS (joins of recordings made "
    f"apart), {c7['REALDISP'][7]} of {c7['REALDISP'][2]} on REALDISP, {c7['multi-mode TEP'][7]} of the {c7['multi-mode TEP'][2]} process faults of "
    f"multi-mode TEP and {c7['VTaC'][7]} of VTaC's {c7['VTaC'][2]} true alarms; at equal false blame the count rule blames {pp[4]} to {vv[4]} of them")
has("E7 flag numbers, near-tie", f"Δ1 = {m7[2]} [{m7[3]}, {m7[4]}]: DSADS ties exactly ({dd[3]} each), multi-mode TEP {pp[5]} [{pp[6]}, {pp[7]}], VTaC "
    f"{vv[5]} [{vv[6]}, {vv[7]}] on {c7['VTaC'][7]} alarms.")
has("E7 flag numbers, ceiling", f"π = {h7['multi-mode TEP'][12]} and {h7['VTaC'][12]} give a ceiling of {h7['multi-mode TEP'][15]} and {h7['VTaC'][15]}")
has("E7 flag numbers, two moved", f"{h7['VTaC'][3]} against {h7['VTaC'][4]} of VTaC's {h7['VTaC'][2]} true alarms that move two channels")


# ---- E7L's result (plan 10), from caf/results/e7/e7l.txt; every check inside the E7L card unless it names another section
e7lt = (R / "e7" / "e7l.txt").read_text(encoding="utf-8")
E7LN = r"(Luo 2020|hydraulic rig|VitalDB)"
e7ls = plan[plan.index("### E7L. "):plan.index("### E8. Do trust weights")]
hl = lambda name, want: check(name, want in e7ls, want)                     # noqa: E731
hln = lambda name, want: check(name, want in e7ls.replace("**", ""), want)  # noqa: E731
fm7 = lambda x: "–" if x == "nan" else x                                    # noqa: E731
m7l = re.search(r"^E7L: (PASS|no pass), Delta1 " + IV5 + r" and Delta2 " + IV5 + r" over the (\d) fields that count \(([^)]*)\); sets that count: (.*)$", e7lt, re.M)
check("E7L judged in the result file", bool(m7l))
hl("E7L pass line in the card", f"**Pass line met? {'Yes: PASS, both numbers' if m7l[1] == 'PASS' else 'No: no pass'}.**")
c7l = {x[1]: x for x in re.finditer(rf"^  {E7LN}: (\d+) changes; sensors moved 0: (\d+), 1: (\d+), 2: (\d+), 3 or more: (\d+); one-sensor changes (\d+) in "
                                    rf"(\d+) of (\d+) worlds(?: \(at least two channels present\))? -> (counts|does not count)$", e7lt, re.M)}
check("E7L changes parsed", len(c7l) == 3, str(list(c7l)))
for d, x in c7l.items():
    hl(f"E7L changes row, {d}", f"| {d} | {x[2]} | {x[3]} | {x[4]} | {x[5]} | {x[6]} | {x[7]} ({x[8]} of {x[9]}) | {'yes' if x[10] == 'counts' else 'no'} |")
r7l = re.findall(rf"^  {E7LN}: V3 equal on (\d+) of (\d+) folds, B2 equal on (\d+) of (\d+)$", e7lt, re.M)
check("E7L repeat parsed", len(r7l) == 3, str(r7l))
nv7l, na7l, nb7l = (sum(int(x[i]) for x in r7l) for i in (1, 2, 3))
hl("E7L repeat count", f"equal E1R-2's on {nv7l} of {na7l} folds, and B2's equal E1R's \"B2 count rule\" on {nb7l} of {na7l}")
s1l = e7lt[e7lt.index("== (1)"):e7lt.index("== (2)")]
s2l = e7lt[e7lt.index("== (2)"):e7lt.index("== fields")]
o7l = {x[1]: x for x in re.finditer(rf"^  {E7LN} \((\S+)\): V3 (\S+), B2 (\S+)(?:  B2 minus V3 {IV5})?; the moved sensor itself named: V3 (\S+), B2 (\S+)"
                                    r"(  \(does not count\))?$", s1l, re.M)}
t7l = {x[1]: x for x in re.finditer(rf"^  {E7LN} \((\S+)\): V3 (\S+), B2 ([0-9.]+)(?:  V3 minus B2 {IV5})?(  \(does not count\))?$", s2l, re.M)}
check("E7L numbers (1) and (2) parsed", len(o7l) == len(t7l) == 3, f"{len(o7l)} {len(t7l)}")
for d in o7l:
    a, b = o7l[d], t7l[d]
    if c7l[d][10] == "counts":
        hl(f"E7L level-1 row, {d}", f"| {d} (0.10) | {c7l[d][7]} | {a[3]} | {a[4]} | {a[5]} [{a[6]}, {a[7]}] | {b[3]} | {b[4]} | {b[5]} [{b[6]}, {b[7]}] |")
    else:
        hl(f"E7L row that does not count, {d}", f"| {d} (0.10), does not count | {c7l[d][7]} | {fm7(a[3])} | {fm7(a[4])} | – | {b[3]} | {b[4]} | – |")
wd7l = {"1": "one field", "2": "two fields", "3": "three fields"}[m7l[8]]
hln("E7L mean row", f"| Mean over the {wd7l} | {sum(int(x[7]) for x in c7l.values() if x[10] == 'counts')} | | | {m7l[2]} [{m7l[3]}, {m7l[4]}] | | | "
    f"{m7l[5]} [{m7l[6]}, {m7l[7]}] |")
h7l = {x[1]: x for x in re.finditer(rf"^  {E7LN}:\n    changes that move two or more sensors \((\d+)\), blamed at equal measured false blame: V3 (\S+), B2 (\S+)\n"
                                    r"    at the promised limit (\S+): false blame V3 (\S+), B2 (\S+); blamed at one-sensor changes V3 (\S+), B2 (\S+); net right "
                                    r"V3 (\S+), B2 (\S+)\n    pi (\S+) \(worlds with a one-sensor change: (\d+) of (\d+)\); T3's ceiling min\(1, alpha/pi\) (\S+); "
                                    r"shares blamed V3 (\S+), B2 (\S+)$", e7lt, re.M)}
check("E7L shown parsed", len(h7l) == 3, str(list(h7l)))
for d, x in h7l.items():
    nm_ = "–" if o7l[d][8] == "nan" else f"{o7l[d][8]} / {o7l[d][9]}"
    tw_ = "–" if x[3] == "nan" else f"{x[3]} / {x[4]}"
    bl_ = "–" if x[8] == "nan" else f"{x[8]} / {x[9]}"
    hl(f"E7L shown row, {d}", f"| {d} | {nm_} | {tw_} ({x[2]}) | {x[6]} / {x[7]} | {bl_} | {x[10]} / {x[11]} | {x[12]} ({x[13]} of {x[14]}) | {x[15]} |")
lo7, vi7, hv7, hlu7, hg7 = o7l["Luo 2020"], o7l["VitalDB"], h7l["VitalDB"], h7l["Luo 2020"], h7l["hydraulic rig"]
hl("E7L pass paragraph", f"Number 2 passes: Δ2 = {m7l[5]} ≥ 0, VOUCH-3 names faults far better than the count rule on both sets that count (Luo "
   f"{t7l['Luo 2020'][5]}, VitalDB {t7l['VitalDB'][5]}). Number 1 fails: Δ1 = {m7l[2]} < 0.")
hl("E7L pass paragraph, sets", f"({lo7[3]} against {lo7[4]}, {lo7[5]} [{lo7[6]}, {lo7[7]}]); on VitalDB VOUCH-3 blames {vi7[3]} of the "
   f"{c7l['VitalDB'][7]} rhythm onsets that move one channel and the count rule {vi7[4]} ({vi7[5]} [{vi7[6]}, {vi7[7]}], the interval wholly below 0)")
hl("E7L flag numbers, VitalDB", f"VOUCH-3 blames {vi7[3]} of VitalDB's {c7l['VitalDB'][7]} one-channel rhythm onsets and the count rule {vi7[4]}, and every "
   f"blame of VOUCH-3 there names the channel that moved ({vi7[8]})")
check("E7L: every blame of VOUCH-3 on VitalDB names the moved channel", vi7[3] == vi7[8], f"{vi7[3]} {vi7[8]}")
hl("E7L flag numbers, limit", f"At its promised limit it blames {hv7[8]} of them (B2 {hv7[9]}). On Luo the two tie and neither names the IMU that moved "
   f"({lo7[8]} each). VitalDB's interval rests on {c7l['VitalDB'][7]} events in {c7l['VitalDB'][8]} cases.")
hl("E7L flag numbers, B2 names little", f"B2 names {t7l['VitalDB'][4]} of E1R's faults on VitalDB at equal false blame ({hv7[11]} at its limit), VOUCH-3 "
   f"{t7l['VitalDB'][3]} ({hv7[10]})")
hl("E7L flag numbers, ICU two moved", f"VitalDB {hv7[3]} against {hv7[4]} on {hv7[2]} events")
hl("E7L flag numbers, rig", f"All {c7l['hydraulic rig'][2]} steps stay below every sensor's threshold (blocks of 5 cycles, q = 0.9964), so the rig does not "
   f"count and its π is {hg7[12]}")
check("E7L: the rig moves no sensor at all", c7l["hydraulic rig"][2] == c7l["hydraulic rig"][3], str(c7l["hydraulic rig"].groups()[1:6]))
hl("E7L flag numbers, ceiling", f"Luo's π = {hlu7[12]} ({hlu7[13]} of {hlu7[14]} people have a run with a one-IMU change) gives a ceiling of {hlu7[15]} at "
   f"α = 0.10, where the development wearables had π at most 0.033 and a ceiling of 1; VitalDB's π = {hv7[12]} gives {hv7[15]}.")
has("E7L in 0.3", f"| E7L (31 Dec, Pushkar's go) | **{'PASS, both numbers' if m7l[1] == 'PASS' else 'No pass'}** (level 1) on the locked sets (ninth use): "
    f"number 2 passes, VOUCH-3 names faults far better than the count rule B2, Δ2 = {m7l[5]} [{m7l[6]}, {m7l[7]}]; number 1 fails, Δ1 = {m7l[2]} "
    f"[{m7l[3]}, {m7l[4]}]: on Luo 2020 the two tie at real one-IMU changes ({lo7[3]} against {lo7[4]}), on VitalDB VOUCH-3 blames {vi7[3]} of the "
    f"one-channel rhythm onsets against {vi7[4]}.")
has("E7L in 0.3, pi", f"π {hlu7[12]} on Luo (T3's ceiling {hlu7[15]})")
has("9.5 row E7L", f"| E7L (31 Dec) | the count rule B2 (E7 on the locked sets) | blamed: Luo {lo7[5]}, ICU {vi7[5]}, mean {m7l[2]}; net right: mean "
    f"{m7l[5]} | no pass (number 1) | the same line |")
has("17 E7L written down", "| 2026-12-31 | E7L: written down | none | cd6ca4b | none |")
has("17 E7L result", f"| **No pass**: Δ1 {m7l[2]} (Luo {lo7[5]}, VitalDB {vi7[5]}), Δ2 {m7l[5]} against the count rule B2; the rig does not count; repeat "
    f"of E1R-2 and E1R {nv7l} of {na7l} folds (B2 {nb7l} of {na7l}) |")
has("E7L in Appendix B", f"| 2026-12-31 | E7L: no pass; number 2 passes ({m7l[5]}), number 1 fails ({m7l[2]}): on VitalDB VOUCH-3 blames {vi7[3]} of the "
    f"real one-channel rhythm onsets against the count rule's {vi7[4]}, on Luo 2020 the two tie; the rig does not count.")


# ---- 0.2: C2 and C3 by the runs (2027-01-01), every number from the parsed results above
has("0.2 C2", f"every (set, K) pair, {m4[1]} of {m4[2]} on the development sets (E4) and {m4l[1]} of {m4l[2]} on the locked sets (E4L). Its second half "
    f"holds on the locked sets (E8R, side conditions met in all 3 fields) but not on VTaC's true alarms, where the trust wrongly taken is "
    f"{L8d['vtac'][0]} against the promise 0.10 (E8).")
cs7 = [h7["multi-mode TEP"][15], h7["VTaC"][15], hlu7[15], hv7[15]]
has("0.2 C3, pi", f"π is measured on real data: {h7['multi-mode TEP'][12]} on multi-mode TEP, {h7['VTaC'][12]} on VTaC and at most "
    f"{max((h7[d][12] for d in ('PAMAP2', 'DSADS', 'REALDISP')), key=float)} on the development wearables (E7); {hlu7[12]} on Luo 2020, {hv7[12]} on "
    f"VitalDB and {hg7[12]} on the rig (E7L). So T3's ceiling falls below 1 on the plant, in the ICU and on Luo ({min(cs7, key=float)} to "
    f"{max(cs7, key=float)}).")
check("0.2 C3, the ceilings below 1 are the four named", all(float(x) < 1 for x in cs7) and hg7[15] == "1.000", str(cs7))
has("0.2 C3, E7 and E7L", f"sets (E7 passes) and on Luo, but far more on VitalDB ({vi7[3]} against {vi7[4]}), so E7L does not pass."
    if m7[1] == "PASS" and m7l[1] == "no pass" else "0.2 C3: the verdicts of E7 and E7L changed")

# ------------------------------------------------------------------------------------- structure
secs = {m[1] for m in re.finditer(r"^#{2,3} (\d+(?:\.\d+)?|E\d|Appendix [A-C])[. ]", plan, re.M)}
contents = re.findall(r"^\| (\d+) \| [A-Z]", plan[:plan.index("## 0. Summary")], re.M)
check("contents match the sections", all(c in secs for c in contents) and len(contents) == 18, str(contents))
refs = {m for m in re.findall(r"§(\d+(?:\.\d+)?)", plan)}
allowed = {"2", "3", "4.2.4", "3.1", "4", "5"}                              # section numbers of other papers in Appendix C
check("every § reference exists", not {x for x in refs if x not in secs} - allowed, str(sorted(x for x in refs if x not in secs)))
code = False
for i, x in enumerate(lines):
    if x.startswith("```"):
        code = not code
    if not code and x.startswith("|") and i and not lines[i - 1].startswith("|"):
        j, n = i, None
        while j < len(lines) and lines[j].startswith("|"):
            c = len(re.findall(r"(?<!\\)\|", lines[j]))
            n = n or c
            if c != n:
                check(f"table row {j + 1} has {c - 1} cells instead of {n - 1}", False, lines[j][:90])
            j += 1
check("code fences are closed", not code)
links = re.findall(r"\]\((https?://(?:[^()\s]|\([^()\s]*\))+)\)", plan)
check("links look complete", len(links) == len(re.findall(r"\]\(https?://", plan)), f"{len(links)}")
body = plan[:plan.index("## 15. What the old runs taught us")]
left = [x[:80] for x in body.splitlines() if re.search(r"ERASE|syndrome|codeword|Kalman|X1[0-4]|§U", x) and "old plan" not in x]
check("no leftovers of the old plan before section 15", not left, str(left))
check("no invisible or odd characters", not re.search(r"[\u200b\ufeff\u00a0]", text))
print(f"\n{len(lines)} lines, {len(links)} links, {bad} BAD")
sys.exit(bool(bad))
