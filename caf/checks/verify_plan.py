"""Checks IJCAI27_PLAN.md: numbers against the saved result files, section references, tables, links, leftovers of the old plan.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_plan.py [plan file]
"""
import json
import re
import sys
from pathlib import Path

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
MV = {"2": (0, 1), "3": (2, 3), "10": (6, 7)}
for lab, key in (("Old", ("old", "one fit")), ("Contrast only", ("contrast", "one fit")), ("**Contrast + gate**", ("gate", "one fit")),
                 ("**Contrast + gate, every fit must agree** (step 4)", ("gate", "all fits"))):
    s, net = pre[key + ("moved",)], pre[key + ("0.111",)][0]
    has(f"5.3 table, {key}", f"| {lab} | " + " | ".join(f"{s[a]:.2f} / {s[b]:.2f}" for a, b in MV.values()) + f" | {net:.3f} |")
for al in ("0.056", "0.111", "0.200"):
    a, b = pre["gate", "one fit", al], pre["gate", "all fits", al]
    bold = "**" if al == "0.111" else ""
    has(f"5.4 table, promise {al}", f"| {al} | {a[0]:.3f} / {a[5]:.3f} | {bold}{b[0]:.3f} / {b[5]:.3f}{bold} |")
a, b = pre["gate", "one fit", "0.111"], pre["gate", "all fits", "0.111"]
has("0.3 plant row", f"Net right {a[0]:.2f} at {100 * a[5]:.1f}% false blame with the new score. With the exact promise: **{b[0]:.2f}** at {100 * b[5]:.1f}%. Without stuck faults: {a[3]:.2f} and {b[3]:.2f}")
has("6.1 wrong names on TEP", f"on TEP it was {100 * b[4]:.1f}% of faults")
has("17 price of the exact promise", f"the exact promise costs {a[0] - b[0]:.3f} net right")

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
has("0.3 ICU row", f"Net right {g['I5'][3]:.2f} at {100 * g['I5'][0]:.1f}% false blame")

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
has("0.3 possible gain", f"{gain} points with one broken sensor, {two[3]} with two broken by harmful faults")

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
