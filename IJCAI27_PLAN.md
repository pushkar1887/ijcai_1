# IJCAI-27 Plan: Sensor or World?

**Method: VOUCH.** Rewritten 2026-12-20. This is the only plan file. The old plan (coding theory, ERASE, experiments X0 to X14, the kill test, 4,151 lines) is in git at commit `e60d048`; what it taught us is in §15.

**How to read this file.** Every section starts with a short *In plain words* box, then one table, then details only where needed. Every special word is in §1. `[FLAG]` marks a problem that could sink the paper. "Net right", "promise" and "fresh data" have exact meanings; look them up once.

| § | Section | What it holds |
|---|---|---|
| 0 | Summary | The problem, the method in six lines, the claims, where we stand |
| 1 | Key terms | Every special word, in plain and exact form |
| 2 | Problem statement | Inputs, outputs, what a "world" is, the gaps, the assumptions |
| 3 | Literature | What each line of work gives and what is missing |
| 4 | Novelty | What others did first, what is ours, what we will not claim |
| 5 | Method | VOUCH step by step, with every setting |
| 6 | Theory | Four results with short proofs |
| 7 | Datasets and faults | One card per dataset, and the published formulas behind every added fault |
| 8 | Baselines | Who we compare with, why, and from which code |
| 9 | Evaluation rules | Splits, metrics, statistics, what we may claim |
| 10 | Experiments | E0 to E8, one card each |
| 11 | Paper outline | 7 pages, figures and tables |
| 12 | Risks | What can go wrong and the fallback |
| 13 | Stages and dates | Work list, stop rules, cut order |
| 14 | Code, data and rules of the house | Folders, commands, disk, safety rules |
| 15 | What the old runs taught us | One row per old run, and mistakes not to repeat |
| 16 | Reviewer attacks | Attack, answer, where we show it |
| 17 | Run log | One entry per new run |
| A to C | Appendices | Short history, decision log, sources |

---

## 0. Summary

> **In plain words.** Many systems watch the world through several sensors: motion sensors on the body, an ECG and a blood-pressure line, gauges in a plant. Sometimes the readings suddenly change. Either **the world changed** (the person started running, the heart stopped) or **a sensor broke** (it froze, drifted, came loose). Mixing them up is costly: one mistake gives false alarms, the other misses emergencies.
>
> VOUCH asks one question: *is there one sensor, or a very small group, whose failure alone explains everything that looks wrong?* If yes, it names that sensor and trusts it less. If no, it blames nobody.
>
> It only listens to relations that stayed true in many different worlds (people, patients, plant states). And it makes a promise: in a new world, the chance of blaming a healthy sensor is at most α, for example 10%.

### 0.1 VOUCH in six lines

1. **Relate.** Predict every sensor from the others, and check every sensor against itself.
2. **Scale.** Divide each error by how much that error varies from world to world.
3. **Explain.** Find the smallest set of sensors whose failure explains the errors, and measure how much better it explains them than any other set.
4. **Limit.** Blame only above a limit that was set on worlds left out of training.
5. **Answer.** "Sensor X broke", "can't tell", or "fine".
6. **Trust.** Lower the blamed sensor's weight, or repair its reading. Give trust back slowly.

### 0.2 What the paper claims

| | Claim | Proof | Evidence |
|---|---|---|---|
| **C1** | In worlds never seen, VOUCH names the broken sensor more often than existing methods at the same false-blame rate, also on faults we did not create | none, it is empirical | E1, E2 |
| **C2** | In a new world of the same kind, it blames a healthy sensor with probability at most α, and takes at most α trust from healthy sensors on average | T1, T4 | E4, E8 |
| **C3** | No method that keeps false blame at α or below can catch more than α/π of the faults that look exactly like a real change seen in a share π of worlds. We measure π on real data | T3 | E7 |

These are hypotheses until the fresh-data runs of §13. If one fails, we report it and do not claim it.

**By the pass lines of §9.5 (2026-12-29):** the first half of C1 holds at level 1 on the locked sets with VOUCH-3 (E1R-2, 3 of 3 fields; at level 3 the lead is significant in none); its second half, faults we did not create, does not (E2, 0 of 2). With round 5's two changes added (E1R-3, run on the locked sets after round 5's rule had rejected them), level 1 holds in 3 of 3 fields and the interval clears 0 in 2 of 3 (wearables, ICU).

**C2 and C3 (2027-01-01, after E4 to E8 and their locked runs):** C2's first half holds: false blame stays within the promise in every (set, K) pair, 19 of 19 on the development sets (E4) and 11 of 11 on the locked sets (E4L). Its second half holds on the locked sets (E8R, side conditions met in all 3 fields) but not on VTaC's true alarms, where the trust wrongly taken is 0.104 against the promise 0.10 (E8). For C3, π is measured on real data: 0.163 on multi-mode TEP, 0.153 on VTaC and at most 0.033 on the development wearables (E7); 0.210 on Luo 2020, 0.134 on VitalDB and 0.000 on the rig (E7L). So T3's ceiling falls below 1 on the plant, in the ICU and on Luo (0.477 to 0.748). Beside T3, VOUCH-3 blames real one-sensor changes no more than the count rule on the development sets (E7 passes) and on Luo, but far more on VitalDB (0.481 against 0.071), so E7L does not pass.

### 0.3 Where we stand (2027-01-01, after E7L; the first rows from 2026-12-22, Stage 1)

| Item | State |
|---|---|
| Method | All six steps run in all three fields with one recipe (`caf/recipe.py`) |
| Plant (TEP), development data | Passes the E0 bar. Net right 0.399 (0.324 without stuck faults) at 5.0% false blame, exact promise 0.125. At equal false blame: 0.403 against 0.177 (B1), +0.226 [+0.058, +0.391] |
| Wearables (PAMAP2), development data | Passes the E0 bar. Net right 0.427 (0.366 without stuck faults) at 0.0% false blame, exact promise 0.125. At equal false blame: 0.641 against 0.589 (B4), +0.052 [-0.059, +0.145] |
| ICU (CinC 2015), development data | Passes the E0 bar. Net right 0.427 (0.383 without stuck faults) at 11.2% false blame, exact promise 0.125. At equal false blame: 0.356 against 0.345 (B3), +0.011 [-0.045, +0.067] |
| Weighting (PAMAP2), development data | Trust weights, scored as T4 requires, gain +11.5 points with one broken sensor and +14.8 with two (α = 0.20); +9.1 and +13.0 at α = 0.125. With training on broken inputs (W6): +15.9 and +26.5 at α = 0.125 |
| Theory | T1 to T4 proved (§6) and checked in simulation; T2 is now checked on the method's own code |
| Baselines | B1 to B7 and W1 to W9 run. B5, B6 and the fault menu give the same output as the original public code (checked on GitHub runners) |
| Fresh data | **Frozen; E1 and E2 scored, E8 not yet.** Tag `freeze-1` = 56daa82 (2026-12-22). All downloads are complete (multi-mode TEP 168 files, VTaC 10,077 files, checksums passed). Definitions in §7.4 |
| [FLAG] | Every number above comes from data we already tuned on. None may appear in the paper as a result |
| Round 2 (2026-12-21) | A review of the code found five bugs, now fixed (§15, rows 15 to 19). One change kept: the recheck for a second broken sensor. Two tried and dropped: a jump check for the plant, published quality indices for the ICU (§10, E0) |
| E1, fresh data (22 Dec) | **No pass: one field of three.** Plant +0.189 [+0.039, +0.267] against B1; wearables -0.069 [-0.090, -0.055] against B4; ICU +0.020 [-0.126, +0.176] against B4. C1 cannot be claimed as written (§10, E1) |
| E1 bug-fix rerun (23–24 Dec) | Two number bugs found after E1 (§15 rows 22, 23), fixed for every method; E1 redone with the frozen method: **still no pass**, plant +0.189 [+0.039, +0.267], wearables -0.067 [-0.087, -0.054], ICU -0.013 [-0.119, +0.098] (§10, E1) |
| Round 2 (23–24 Dec, Pushkar's go) | VOUCH-2 built on development data only (§5.10): window-pooled scales and added evidence, in every field. Three new untouched test sets defined and downloaded (§7.5). Tag `freeze-2` before any of them is opened; then E1R (§10) |
| E1R, round-2 test sets (24 Dec) | **No pass: no field of three.** Plant -0.084 [-0.113, -0.041] against B4; wearables +0.087 [-0.078, +0.168] against B4; ICU +0.002 [-0.090, +0.084] against B3 (§10, E1R) |
| Round 3 (24 Dec, Pushkar's go) | Improve on the seven development sets only, by the rule of §5.11 written before any sweep; then E1R-2 once on the locked sets. No new datasets |
| Round 3 result (24 Dec) | **No candidate passes the rule** (§5.11): all six lower net right against VOUCH-2 or add less than +0.010. VOUCH-2 stays; no freeze-3, no E1R-2 |
| Round 4, step 1 (24 Dec, Pushkar's go) | Failure diagnosis on the seven development sets (§5.12): the main limit is faults no probe sees (0.20 / 0.43 / 0.34 of faults per field at E1's operating point); every decision step together loses 0.065 to 0.116; requiring every fit to agree costs nothing at equal false blame and is the best rule that keeps the proof at the limit |
| Round 4, step 2 (25 Dec, Pushkar's go) | Two changes written down before any code or sweep (§5.13): R4-A, a check that a sensor plays back its own past; R4-B, scales by context. Judged by the rule of §5.11; E1R-2 only if one is kept |
| Round 4 result (25 Dec) | **R4-A is kept** (§5.13): D̄ +0.037 over VOUCH-2, every field gains, all 7 leave-one-out pools; R4-B +0.003, not kept. VOUCH-3 = VOUCH-2 + the copy check (`recipe.V3`, tag `freeze-3`). [FLAG] Without replay faults R4-A loses 0.038 and loses on every set (plant -0.077 / -0.106): the copy kind raises the limit by up to 20% |
| E1R-2, round-2 test sets again (25 Dec) | **No pass: no field of three.** Plant +0.003 [-0.032, +0.049] against B4 (a tie; -0.084 at E1R); wearables +0.143 [-0.022, +0.232] against B4 (p 0.044); ICU +0.040 [-0.060, +0.106] against B3 (§10, E1R-2). VOUCH-3 is ahead of VOUCH-2 on all three sets |
| Round 4 reports (25 Dec) | Reports 1 to 4 of §5.13, development data: VOUCH-3's whole gain is replay; on the plant every other fault kind loses, at detection, because healthy copy evidence lifts the limit; a replay with fresh noise beats the copy check on the plant (TEP 0.281). [FLAG] On wearables the copy search's near ties are settled by the CPU's BLAS kernel; no number of the rule moves |
| E2 (26 Dec, Pushkar's go) | **No pass.** HuGaDB -0.170 [-0.334, +0.018] against B7; LBNL -0.043 [-0.095, -0.010] against B3. VOUCH-3 names almost none of the faults nobody added; the copy check changes nothing there. Two bugs fixed before any score (§10, E2) |
| E2 diagnosis (26 Dec, Pushkar's go) | Of five expected causes only H5 holds, for another reason: LBNL's promised limit is infinite (8 training worlds, T1 needs 9). HuGaDB's listed-healthy gyroscopes often look broken; VOUCH-3's numbers barely see a saturated gyroscope, which B5 catches in the raw waveform (§10, E2) |
| E3 (27 Dec, Pushkar's go) | **Pass, 4 of 4.** VOUCH's steps 2 to 5 around B3, B4, B5 and B6 keep false blame within the promise and raise net right at equal false blame (B3 +0.115, B4 +0.061, B5 +0.062, B6 +0.057). [FLAG] Development data, on which the steps were chosen (§10, E3) |
| E3R (27 Dec, Pushkar's request) | **Pass, 3 of 4** on the locked round-2 sets (third use): B3 +0.029, B5 +0.075, B6 +0.040; B4 fails (-0.064). [FLAG] VitalDB's false blame at the limit 0.124 around B3 and B4 (§10, E3R) |
| E8 and E8R (27 Dec, Pushkar's go) | **E8R passes, 3 of 3 fields** on the locked round-2 sets (fourth use): W8 minus W1 while broken +9.3 (Luo), +12.4 (rig), +3.7 (VitalDB) points, side conditions met. [FLAG] The ICU number comes after a bug fix found on the first scoring (§10, E8R). E8 on its own sets (development data): **no pass**: all 3 fields gain while broken (wearables +6.5, plant +0.7, ICU +4.5 points), but trust wrongly taken on VTaC's true alarms is 0.104 against the promise 0.10 (§10, E8) |
| Round 5 (29 Dec, Pushkar's go) | One E3 error fixed (B5 and B6 could not name the plant's 7 boundary sensors), four test measures corrected, then three changes on the seven development sets by rules fixed before any code: VOUCH's checks inside E3's wrapper; the ICU joint relation fitted on windows; the copy kind as its own branch (§5.14) |
| Pass lines (29 Dec, Pushkar's decision) | **Level 1 decides every experiment (§9.5): VOUCH at least as good as the method it is compared with, however small the lead; a loss never passes.** E1R-2 passes 3 of 3 and E1R 2 of 3; E1 does not after its bug fix (1 of 3: ICU 0.013 below; 2 of 3 as first run); E2 does not (0 of 2); E3 4 of 4, E3R 3 of 4, E8 and E8R 3 of 3 pass. The pass lines written before the runs are kept as level 3, with their results. [FLAG] Set after these runs (§9.5) |
| E1R-3 (29 Dec, Pushkar's word) | **Level 1 passes, 3 of 3** with VOUCH-3 + R5C, and R5J in the ICU, on the locked sets (fifth use): plant +0.003 [-0.032, +0.050] against B4 (a tie), wearables +0.166 [+0.009, +0.248] against B4, ICU +0.068 [+0.004, +0.141] against B3; the line written before E1R passes in 2 of 3. Against VOUCH-3 on the same cases: -0.000, +0.023, +0.029 (only the ICU's interval above 0). [FLAG] Neither change passed round 5's rule on development data (§10, E1R-3) |
| Round 5 result (30 Dec) | **Nothing is kept; VOUCH-3 and E3's wrapper stay.** E3 line: + checks and + checks + copy raise G by +0.166 and +0.210 but fail rule (iv), since B5 and B6 do not add to the checks alone (−0.082, −0.086). VOUCH line: R5J +0.006 (no), R5C +0.017 but fails rule 8. E3 with step 0a: pass, 4 of 4 (B5 +0.057, B6 +0.058) (§5.14) |
| E4 (30 Dec, Pushkar's go) | **PASS, 19 of 19** (set, K) pairs within the promise on the seven development sets; every K = all fold repeats round 5 exactly. With K = 5 the limit is infinite and VOUCH blames nobody; the single fit blames more than VOUCH's rule on the plants (TEP 0.110 against 0.010). A new mode or new activities: within the promise at the promise (0.011, 0.015), clearly not at α = 0.20 (0.215, 0.331) (§10, E4) |
| E4L (30 Dec, Pushkar's go) | **PASS, 11 of 11** (set, K) pairs within the promise on the locked round-2 sets (sixth use); every K = all fold repeats E1R-3 exactly. Luo 0.070, the rig 0.028, VitalDB 0.089 at K = all; on the rig at K = 10 the single fit blames 0.119 against VOUCH's 0.037. [FLAG] VitalDB at K = 100 is 0.102 as a number (passes on its interval) (§10, E4L) |
| E5 (31 Dec, Pushkar's go) | **12 of 15 parts help** on the seven development sets (§9.5's level 1 applied to a part). The inside checks (+0.111), the boundary rule (+0.108) and the joint relation (+0.080) carry most; pairs and recheck add +0.139 and +0.068 on two broken sensors. Scale by worlds (−0.006), the gate (−0.004) and the spread relations (−0.029) hurt; the between relations add +0.004. V3 repeats round 5 on every fold (17 of 69 within the CPU kernel). [FLAG] Seven verdicts lie within noise; E5 does not support §5.2's "core of the method" for the left-out scales (§10, E5) |
| E5X (31 Dec, Pushkar's go) | **The relations between sensors help, +0.114 [+0.077, +0.138]** over the seven development sets when the between and joint kinds are taken out together (DSADS +0.153, REALDISP +0.190, PAMAP2 +0.074, CinC +0.107, VTaC +0.246; the plant's +0.041 and −0.013 are E5's); more than the two single Δs added on 5 of 5 sets. [FLAG] The family names the sensor, not either kind alone; not on the development plants (§10, E5X) |
| E5L (31 Dec, Pushkar's go) | **13 of 15 parts help** on the locked round-2 sets (seventh use); the same verdict as E5 for 12 of 15 (scale by worlds, the spread relations and agreement differ, each within noise in both). The relations between sensors +0.187 [+0.063, +0.234]; on the rig the between relations carry the naming (+0.290) and the inside checks add +0.017. V3 repeats E1R-3 and the copy check's arm E1R's VOUCH-2 on 17 of 17 folds (§10, E5L) |
| E6 (31 Dec, Pushkar's go) | **No pass, 1 of 3 sets** (level 1): on bias, drift and noise from 1 to 10σ (k = 0.5 to 3), VOUCH-3 minus the best of B1 to B4 at equal false blame is −0.059 [−0.086, −0.041] on DSADS (B4), −0.004 [−0.027, +0.021] on REALDISP (B4) and +0.023 [−0.054, +0.097] on multi-mode TEP (B3, every method below 0.08). The accelerometer is named from 1σ, DSADS's gyroscope and the plant's sensors at no size; two broken one after the other are named about as often as at once. [FLAG] On level faults B4 is as good as VOUCH-3 or better (§10, E6) |
| E6L (31 Dec, Pushkar's go) | **No pass, 1 of 2 sets** (level 1) on the locked sets with a level to shift (eighth use): VOUCH-3 minus the best of B1 to B4 is +0.012 [−0.169, +0.145] on Luo 2020 (B4, a tie that passes as a number) and −0.158 [−0.182, −0.124] on the hydraulic rig (B4 0.969 against 0.811). V3 repeats E1R-3 on 16 of 16 folds. [FLAG] With E6: where bias, drift and noise are named at all, VOUCH-3 at best ties B4 (§10, E6L) |
| E7 (31 Dec, Pushkar's go) | **PASS, both numbers** (level 1) on the development sets: at equal measured false blame VOUCH-3 blames no more real one-sensor changes than the count rule B2, Δ1 = +0.028 [−0.077, +0.096] (DSADS a tie at 0.095, multi-mode TEP 0.000 against 0.033, VTaC 0.105 against 0.156), and names faults far better, Δ2 = +0.379 [+0.308, +0.433]. π 0.153 and 0.163 in the ICU and on the plant (T3's ceiling 0.655 and 0.612); PAMAP2 and REALDISP have too few such changes to count. [FLAG] Number 1 is a near-tie, and the count rule hardly blames these changes either (§10, E7) |
| E7L (31 Dec, Pushkar's go) | **No pass** (level 1) on the locked sets (ninth use): number 2 passes, VOUCH-3 names faults far better than the count rule B2, Δ2 = +0.386 [+0.247, +0.442]; number 1 fails, Δ1 = −0.201 [−0.323, −0.060]: on Luo 2020 the two tie at real one-IMU changes (0.064 against 0.070), on VitalDB VOUCH-3 blames 0.481 of the one-channel rhythm onsets against 0.071. The rig does not count (no valve step moves one sensor). π 0.210 on Luo (T3's ceiling 0.477). [FLAG] In the ICU VOUCH-3 takes real one-channel changes for faults far more often than the count rule (§10, E7L) |
| Next | Review with Pushkar |

---

## 1. Key terms

> **In plain words.** If a word in this file is unclear, it is here. The middle column is the everyday meaning, the right column the exact one.

**The problem**

| Term | In plain words | Exactly |
|---|---|---|
| Sensor | One measuring unit that can break on its own | Index m = 1..M. May have several signals (an IMU has 6) |
| World | One situation the system can live in | Wearables: a person. ICU: a patient record. Plant: one kind of plant fault (or normal running), or one well |
| Run | One stretch of data inside a world | Two minutes of wearing, one alarm, one simulated day |
| World change | Something really happened | The healthy readings x\* move |
| Sensor fault | The reading is wrong, the world is fine | x = x\* + f on that sensor only |
| Blame | The method says "sensor X broke" | The answer is a non-empty set of sensors |
| False blame | A healthy sensor gets blamed | Any blame in a run where no sensor is broken |
| Can't tell | Something is off, but no small set of sensors explains it | Some scaled error is above 1, nobody passes the limit |
| Promise (α) | "We blame a healthy sensor in at most 10% of new worlds" | P(false blame in a new run of a new world) ≤ α |
| Boundary sensor | A sensor on something that enters from outside, which no other sensor sees | Example: cooling-water temperature. Nobody can confirm or deny it |

**The method**

| Term | In plain words | Exactly |
|---|---|---|
| Relation | Something that should be about zero when all sensors are healthy | r_j, for example "sensor 3 minus its prediction from sensors 1, 2, 7" |
| Between / inside relation | Compares sensors with each other / one sensor with itself | Uses several sensors / only one |
| Scale s_j | How much relation j normally moves from world to world | 95% quantile over training worlds of the largest error when that world was left out of the fit |
| Scaled error q_j | Error in units of its scale. Above 1 = unusual | q_j = r_j / s_j |
| Pattern space S_m | Every error pattern that sensor m alone can cause | Span of m's columns in the scaled relation matrix |
| Leftover e_A | What stays unexplained if the sensors in A broke | Distance from q to S_A |
| Score B_A | How much better A explains the errors than any other set of the same size | (e_next − e_A) / (1 + e_A) |
| Gate τ | "A must really explain the errors, not just be the least bad" | The score counts only if e_A ≤ τ |
| Limit c | How large the score must be before we blame | Set on left-out worlds (§6, T1) |
| Trust r_m | How much we listen to sensor m now | A number from 0 to 1. Not a probability |
| Weight / repair | Let a sensor vote less / replace its reading by its prediction | Two ways to use trust, never both on one sensor |

**The data and the statistics**

| Term | In plain words | Exactly |
|---|---|---|
| Development data | Data we may look at and tune on | PAMAP2, TEP (Rieth), CinC 2015 |
| Fresh data | Data nobody on the project has scored anything on | Used once, after the freeze |
| Freeze | From here on, code and settings do not change | A commit and tag, written in §13 |
| Net right | Correct names, minus the credit we would get with no fault there | P(first blame is the broken sensor) − the same on the same run without the fault |
| Left-out world | A training world scored by a model that never saw it | Leave-one-world-out fit |
| Exchangeable | The new world could just as well have been one of the training worlds | Joint law does not change if worlds are swapped |
| Conformal limit | A limit from ranking left-out scores; works without assuming any distribution | §6, T1 |
| σ of a sensor | Its normal spread | SD of its healthy training readings |
| Bias, drift, gain, noise, stuck, spike, clipping | Constant offset; slowly growing offset; wrong scale; extra noise; frozen value; single wild reading; flat tops | Formulas in §7.3 |
| IMU | A motion sensor: acceleration and rotation speed | 3 axes each |
| ECG, ABP, PPG | Heart's electrical signal; arterial blood pressure; pulse seen by light | Waveforms in the ICU |
| TEP | A simulated chemical plant used in many fault-detection papers | 41 measured and 11 control variables in the Rieth files |
| AHU | The machine that heats, cools and mixes air in a building | Used in the LBNL data |

---

## 2. Problem statement

> **In plain words.** We see a stream from several sensors. Most of the time all are healthy. Sometimes one or a few break. Sometimes the world itself changes, possibly in a way we have never seen. At every moment we want to say which sensors broke, or admit that we cannot tell, and we must not blame healthy sensors just because the world did something new.

**Model.** x(t) = x\*(t) + Ξ_A f(t).

- x\*(t): what healthy sensors would read. A world change moves x\*.
- A: the set of broken sensors, empty most of the time. Ξ_A switches on the rows of those sensors.
- f(t): any signal at all. A sensor fault is f ≠ 0.

This is the fault model of Dunia & Qin (1998). Every fault in §7.3 is a special f.

**Output at time t.** (1) A set of blamed sensors, or "can't tell", or "fine". (2) A trust value r_m(t) in [0, 1] for every sensor.

**What is a world?**

| Field | World | Run | A world change looks like |
|---|---|---|---|
| Wearables | a person | two minutes (48 windows) | a new activity; another way of walking |
| ICU | a patient record | one alarm | a real arrhythmia |
| Plant | one kind of process fault, or normal running; for oil wells: one well | one simulated day or one event | a leak, a valve that sticks, lost cooling |

**The gaps we attack.**

- **G1. Real changes never seen in training.** Published methods either assume the training data cover all conditions (Kullaa 2011 says so himself) or never report false blame on new real changes.
- **G2. Real changes that touch only one sensor.** The common rule "one sensor moves = fault, many move = world" is wrong here. On PAMAP2, 24 of 77 real changes (31%) moved one IMU only. With E7's rule, written down before its run (§10, E7), they are 2 of 14 on PAMAP2, 12 of 96 on DSADS (joins of recordings made apart), 1 of 72 on REALDISP, 91 of the 556 process faults of multi-mode TEP and 19 of VTaC's 137 true alarms; at equal false blame the count rule blames 0.033 to 0.156 of them, and VOUCH-3 no more.
- **G3. A controlled false-blame rate** for new people, patients and plants, with dependent sensors and unknown distributions.

**Assumptions, and where they break.**

| # | Assumption | Breaks when | What we do then |
|---|---|---|---|
| A1 | The new world comes from the same source as the training worlds (exchangeable) | A new plant mode, a new hospital, a new device | We **measure** false blame there and do not promise it |
| A2 | Training data are healthy | Some recordings already contain broken sensors | Use only files marked clean; robust quantiles for the rest |
| A3 | Few sensors break at once, and each leaves its own pattern | All sensors fail the same way | The answer must be "can't tell" (T2) |
| A4 | A broken reading does not change the plant | A controller acts on the broken sensor | Test on LBNL, where one biased sensor feeds the controller |

---

## 3. Literature

> **In plain words.** Many papers solve a part of this. The question itself is old. What is missing is a method that names which of many sensors broke, keeps quiet in situations it never saw, and can promise how often it is wrong.

All entries were checked against OpenAlex, arXiv or the publisher (Appendix C). "Read" says how much of the paper we read ourselves.

### 3.1 Closest work: sensor or world?

| Paper | What it already does | What is missing for us | Read |
|---|---|---|---|
| **Alippi, Ntalampiras & Roveri 2013**, IEEE TNNLS | Same question, same words: sensor fault, change in the environment, or model error. A graph of pairwise relations; if only one sensor's relations change it is a fault, if others change too it is the environment | No error guarantee; thresholds from one training stretch; a real change on one sensor is called a fault | Method |
| **LaRosa et al. 2022**, IEEE SPL | One sensor deviates = data anomaly, two or more = process anomaly. Learned predictors, nested test, a theorem | Assumes predictors stay accurate in new conditions; one simulator, 10 anomalies | Full |
| **Dunia & Qin 1998**, Control Eng. Practice | Process and sensor faults as directions in one PCA model, and the condition for when two faults cannot be told apart | Linear, one operating state, needs the direction of each process fault | Full |
| **Alcala & Qin 2009**, Automatica | Reconstruction-based contributions: a large single-sensor fault is always named correctly | One operating state; no false-blame control in new states | Abstract |
| **He et al. 2012**, J. Process Control | Finds several faulty variables at once by searching small sets | Same | Abstract |
| **Kullaa 2011, 2013**, MSSP | Sensor fault vs damage vs environment on bridges; estimate each sensor from the rest; remove the suspect and re-test | Says himself that a new environment raises false alarms | 2011 full |
| **Zhang, Luo & Dai 2021**, Sensors | Sensor vs process fault on TEP with kernel PCA and contributions | Four hand-picked cases; no false-blame rate | Parts |
| **Suhr, Kaltenpoth & Vreeken 2026**, arXiv 2601.23026 | Measurement error vs changed mechanism, with an identifiability theorem | Needs a causal graph; tables, not streams | Main text |
| **Klymenko 2026**, arXiv 2610.18904 | Process, instrument or data path, else "undetermined"; proves one channel cannot separate them all; public code | One or two channels; does not name which of many sensors; no guarantee for new conditions | Main text, code |
| **Kulinski et al. 2020**, NeurIPS | Names the shifted features with learned conditional tests | With the real time order kept, at most 11% precision; does not ask why a feature shifted | Main text |
| **Wang, Lu & Wang 2026**, Sensors | Normal / sensor-local / process on wearables | Trained on labelled injected faults; 77% false alarms on UCI HAR | Method, results |
| **Darvishi et al. 2023**, IEEE Sensors J. | Estimators per sensor plus a classifier; finds, names and replaces the faulty sensor | Classifier trained on synthetic faults; no unseen conditions | Abstract |

### 3.2 General detectors, and detectors under shift

| Paper | Gives | Missing |
|---|---|---|
| **GDN**, AAAI 2021; **TranAD**, PVLDB 2022 | Learned graph or transformer; one error per sensor | Errors also jump when the world changes. Their code sets thresholds or scales with test data, or uses point adjustment (§15) |
| **Garg et al. 2021**, IEEE TNNLS | Fair comparison: a small autoencoder per channel with a moving Gaussian score is the best at naming the faulty channel | Looks at each channel alone |
| **Sarfraz et al. 2024**, ICML position paper | Simple linear methods match deep ones under fair scoring | Detection only |
| **DIVAD**, PVLDB 2025 | Anomaly detection that should carry over to unseen domains | Says "something is wrong", not which sensor |
| **CANDI**, AAAI 2026 | Adapts to the new condition at test time to cut false alarms | Adapting can also absorb a slowly breaking sensor |

### 3.3 Weighting sensors by reliability

| Paper | Gives | Missing |
|---|---|---|
| **QMF**, ICML 2023; **PDF**, ICML 2024 | Weights per sample from the model's own confidence, with a generalisation argument | A broken sensor can be confident |
| **AEMRL**, IJCAI 2026 | Evidence-based reliability per modality | Same; no public code found |
| **Sagha et al. 2013**, Pattern Recognition Letters | Body-worn sensors: drop the classifier that disagrees with the fused decision; reports perfect removal as the upper limit | No guarantee; the fused decision may itself be wrong |
| **Centaur**, IEEE Sensors J. 2024; **Brandt et al. 2025**, NeurIPS | Train with corrupted inputs so the model copes | Does not say which sensor is broken |

### 3.4 The mathematics we use

| Paper | What we take |
|---|---|
| Dunn, Wasserman & Ramdas 2022; Lee, Barber & Willett 2023 | Limits for new groups when runs come in groups |
| Barber et al. 2021; Duchi et al. 2024 | Leave-one-out calibration with a real guarantee: every left-out fit must agree ("jackknife-minmax") |
| Angelopoulos et al. 2022; Cohen et al. 2024 | Conformal risk control: bound an average loss, not only an error rate |
| Reiter 1987; de Kleer & Williams 1987 | Classic AI diagnosis: the smallest set of broken parts that explains what we see |

### 3.5 Where fault formulas come from

Balaban et al. 2009 (NASA), Ni et al. 2009, Sharma et al. 2010, Simon 2010 (NASA ProDiMES), Windmann et al. 2026 (SensorFault-Bench, NeurIPS), Brandt et al. 2025, Sagha et al. 2013, Mo & Sinopoli 2009, Moody et al. 1984, Li et al. 2009, Paliakaitė et al. 2021. Details in §7.3.

---

## 4. Novelty

> **In plain words.** We say openly what others did first. Our part is the combination that makes blame safe in worlds nobody trained on: relations judged by how well they survive a change of world, a score that stays silent when no small set of sensors explains the errors, and a promise that covers both blame and trust.

### 4.1 Who did what first

| Idea | First | Left for us |
|---|---|---|
| One sensor moves = fault, many = world | Alippi 2013, Kullaa 2011, LaRosa 2022 | Nothing. We test where it fails (G2) |
| Each sensor leaves its own error pattern; some faults cannot be told apart | Dunia & Qin 1998, Alcala & Qin 2009, Suhr 2026 | The same idea on relations scaled across worlds, tied to a false-blame promise |
| Smallest set that explains | Reiter 1987, de Kleer & Williams 1987, He 2012 | A noisy, streaming version with a limit |
| Guarantees for new groups | Dunn 2022, Lee 2023, Duchi 2024 | Their use for naming sensors; a short two-layer proof (T1) |
| Risk control | Angelopoulos 2022, Cohen 2024 | Applied to trust wrongly taken from healthy sensors (T4) |
| Reliability weights | QMF, PDF, AEMRL, Sagha 2013 | Weights that a new world cannot easily fool |
| "Undetermined" as an answer | Klymenko 2026 | Many sensors, and naming which one |

### 4.2 What we believe is ours

- **N1.** Relations earn their say by surviving left-out worlds, and lose it if a world can break them.
- **N2.** A score for small sets of sensors (how much better than the next best, plus a gate) that stays quiet when nothing explains the errors.
- **N3.** A false-blame promise in a new world for **naming which of many sensors** broke.
- **N4.** Trust that falls and recovers with a bound on what healthy sensors lose.
- **N5.** A ceiling that holds for every method, and the first measurement of it on real data.
- **N6.** A test in three fields with unseen worlds and faults we did not create.

"Ours" means: not found in the papers we read. It is not proof that nobody did it. The search is repeated on 2 January (§13).

### 4.3 What we will not claim

- That we are first to ask the question, to use an "undetermined" answer, or to compare sensors with each other.
- That the guarantee mathematics is new.
- That trust is a probability.
- That "can't tell" means the world changed. Two broken sensors can look like a world change.
- A promise for new plant modes, new hospitals or new devices.
- Anything from development data.

---

## 5. Method: VOUCH

> **In plain words.** Each relation between sensors is a witness. First we learn which witnesses stay reliable when the world changes. When some of them complain, we ask which small group of sensors could have caused exactly these complaints. If one group fits well and no other group does, we blame it. If several groups fit, or none does, we say "can't tell". After that, a sensor's trust falls fast when it is blamed and comes back slowly.

```
 sensors --> 1 relations --> 2 scale by worlds --> 3 smallest set that explains --> 4 limit --> 5 answer --> 6 trust
             (between and      (how much does        (leftover, gate, ratio)         (left-out   X broke /    weight or
              inside)           it survive?)                                          worlds)    can't tell /  repair
                                                                                                 fine
```

### 5.1 Step 1: relations

A relation is any number that should be near zero while all sensors are healthy. Any predictor can supply them (§5.8); the default is the simplest one that works.

| Field | Between sensors | Inside one sensor |
|---|---|---|
| Wearables | Each IMU's features (mean of every axis, log motion energy) predicted from the other IMUs | Gravity must have length g; gravity must turn the way the gyroscope says; noise floor; samples stuck at the window's extremes; spikes; roughness |
| ICU | Each heartbeat in one channel has its partner in the other, at this patient's own delay; one relation per direction | Amplitude, share of fast power, slow drift, share of flat samples, share of samples at the extremes, level, largest peak, all against the patient's own calm stretch |
| Plant | Each sensor's hourly level and hourly spread predicted from at most 4 others | The noise floor cannot fall below the sensor's own noise; single-reading spikes; readings tied at the hour's extreme (clipping) |
| All (new) | | Reading outside its physical range; noise rising; missing samples (marked missing, never counted as a correct blame) |

- **Joint relation (wearables and ICU).** All features of all sensors at once, whitened by the pooled training worlds. Removing a sensor from it is the classic "remove and test again" of Kullaa (2013), so our strongest classic baseline becomes one of our relations. On the plant it hurts (new process faults break the whole covariance), so the plant does not use it.
- **Default predictor:** linear least squares, at most 4 partner sensors, chosen on training worlds. Copies of a sensor (for example the valve that follows it) are not allowed as partners.
- **Patient's or person's own baseline:** the ICU checks compare with the same patient's calm stretch. A wearable version of this ("warm-up") is not part of VOUCH-3 and was not tested in E5: as a new part it needs its own design talk first (§10, E5). Its risk: a sensor that is broken from the start would look normal.

### 5.2 Step 2: scale by worlds

For every training world k: fit the relations without k, and keep the largest error p_kj of relation j inside world k.

`s_j = 95% quantile over k of p_kj` and `q_j = r_j / s_j`

A relation that some world can break gets a large s_j, so it says little later. This is the core of the method: on TEP it gave +0.141 net right over relations learned from normal running only (§15). E5 (§10) measured a narrower part, the left-out scales alone (the relations still learned across worlds, the limit still from left-out peaks): they add −0.006 [−0.015, +0.007] over five sets (TEP +0.024). On the locked sets (E5L): +0.038 [−0.018, +0.065] (Luo +0.086, the rig −0.009).

### 5.3 Step 3: the smallest set that explains

1. **Patterns.** S_m = all scaled error patterns that sensor m alone can cause. For linear relations these are m's columns of the relation matrix, each row divided by s_j. For a black-box predictor, move sensor m a little on training data and take the directions in which the errors move.
2. **Leftover.** For a set A, `e_A = distance from q to S_A`, where S_A is the span of S_m for m in A.
3. **Smallest set first.** Try single sensors. Only if the gate stays shut for all of them, try pairs. Plants with 41 sensors stop at single sensors (820 pairs). HuGaDB, with 6 sensors and up to three broken ones in 77 files, also tries triples.
   **Recheck\*.** If the best single sensor passed only because it was clearly best (`e_A <= 0.5 e_next`), while its leftover is still above τ, pairs are tried too, and a pair that leaves at most τ adds its members. Without it a strong fault hid a weaker second one: two broken stuck sensors on wearables were named together in only 16% of cases (E0, round 2).
4. **Score.**

`B_A = e_next / (1 + e_A)` if the gate is open, otherwise 0. The gate opens if `e_A <= τ` or `e_A <= 0.5 e_next`

e_next is the smallest leftover among the other sets of the same size. τ is the 95% quantile over left-out training worlds of the largest leftover a healthy world shows.

5. **Per sensor.** B_m = the largest B_A over the tried sets that contain m. The kinds of relations are scored apart, and so are the window lengths (L, 4L, 8L; the ICU has one). Each of these channels is divided by its own g (95% quantile over left-out worlds of its peak), and the largest counts.

**Why this score and this gate (E0).** When several sensors move together, that is a world change and nobody should be blamed. TEP development data, promise 0.125, share of normal runs where somebody is blamed after n sensors were moved together by 6 / 20 SD:

| Score and gate | Fits | 2 sensors | 3 sensors | 10 sensors |
|---|---|---|---|---|
| Ratio, no gate | one | 0.31 / 0.35 | 0.28 / 0.32 | 0.01 / 0.06 |
| Ratio, strict gate (`e_A <= τ` only) | one | 0.26 / 0.18 | 0.10 / 0.01 | 0.00 / 0.00 |
| **Ratio, clear gate** | one | 0.26 / 0.25 | 0.12 / 0.10 | 0.00 / 0.00 |
| Ratio, no gate | every fit agrees | 0.08 / 0.10 | 0.04 / 0.10 | 0.00 / 0.00 |
| **Ratio, clear gate** | every fit agrees | 0.08 / 0.06 | 0.01 / 0.03 | 0.00 / 0.00 |

- Without a gate, shared changes are blamed on somebody far too often. The strict gate is safest but misses the most obvious faults in the ICU, because during a real alarm the other channels are disturbed too.
- The clear gate also opens when one explanation leaves at most half of what the next best leaves. It keeps almost all of the safety.
- The earlier idea, the contrast `(e_next - e_A) / (1 + e_A)`, was dropped: 0.56 against 0.64 net right on wearables, equal in the ICU, slightly better on the plant.

**Boundary sensors.** Sensors on streams that enter from outside may explain errors, but relations with other sensors may not blame them, because nobody can confirm or deny what they saw. Their inside checks still can. The list is written down per dataset before the data are opened.

### 5.4 Step 4: the limit, and what exactly is promised

- For every training world k: score its runs with the fit that left k out, and keep the peak of every run.
- c = the limit computed from these peaks (§6, T1).
- **Few worlds (up to 50): every fit must agree.** A new run is scored by all K left-out fits, and the smallest of the K scores is compared with c. This is what makes the promise exact.
- **Many worlds (ICU): split.** Half of the training worlds give the fit, scales and gate; the other half gives c. One fit, exact promise.

**[FLAG] The exact promise has a price.** In the failure study, the limit came from left-out fits but the new run was scored by one fit on all worlds. That version has no proof, although it kept its promise in practice. TEP development data, recipe of §5.7, net right without stuck faults / false blame:

| Promise | One fit | Every fit agrees |
|---|---|---|
| 0.100 | 0.317 / 0.100 | 0.292 / 0.045 |
| 0.125 | 0.343 / 0.100 | **0.324 / 0.050** |
| 0.200 | 0.419 / 0.100 | 0.388 / 0.080 |

At 0.125 the proof costs 0.019 net right. With the first version of the score it cost 0.066 at 0.111.

The paper reports both. The exact version is the headline, the other one shows what the proof costs.

### 5.5 Step 5: the answer

| Answer | When |
|---|---|
| **Sensor(s) X broke** | B_m > c for W windows in a row. Every such sensor is named (one, two or three) |
| **Can't tell** | Some scaled error is above 1 for W windows, but nobody passes the limit |
| **Fine** | Otherwise |

"Can't tell" is not "the world changed". We report how often it appears, but we promise nothing about it.

### 5.6 Step 6: trust, weights, repair, recovery

- **Target trust:** `u_m = 1` if `B_m <= c_r`, otherwise `u_m = max(0, 1 - (B_m / c_r - 1) / κ)`. Below the limit nothing happens, so normal noise never moves the weights.
- **Memory:** `r_m(t) = r_m(t-1) + η (u_m - r_m(t-1))`, with a large η when trust falls and a small one when it returns.
- **The limit c_r** is set so that healthy sensors lose at most α trust on average in a new world (§6, T4).
- **Use A, weights** (each sensor gives its own class scores): `p(y) ∝ Π p_m(y)^(w_m)`, `w_m = max(r_m, w_min)` divided by the sum. Equal importance by default.
- **Use B, repair** (one model needs every input): replace x_m by its prediction x̂_m from the healthy sensors once r_m < 0.5. E8 also tries the blend `r_m x_m + (1 - r_m) x̂_m`. Boundary sensors cannot be repaired; they are marked missing.
- **Never both** on the same sensor: a repaired reading is made from the other sensors and would count them twice.
- **All sensors low:** if the mean trust is below 0.4 (start value, E0 decides), the output is "can't tell" instead of a weighted guess.
- **Recovery:** scoring always uses the raw reading, never the repaired one. Otherwise the method would congratulate itself on its own repair.

### 5.7 Settings

| Symbol | Meaning | Value | Decided |
|---|---|---|---|
| α | Promise | 0.10; 0.125 where only 7 training people exist | Fixed |
| s_j, τ, g, c, c_r | Scales, gate, limits | Learned from training worlds | Rule fixed, values learned |
| Relations | Kinds per field | Wearables and ICU: between (ICU: timing), inside, joint. Plant: between, inside | E0 |
| Partners | Sensors per relation | 4 | Failure study |
| W | Windows in a row | 3; in the ICU 1, because there is one decision per alarm | Failure study (two *extra* windows), kept in E0 |
| L | Window | Wearables 2.56 s, ICU 16 s before the alarm, plant 1 h; also averages over 4 and 8 windows, except in the ICU | E0 |
| Gate | Opens if | `e_A <= τ` or `e_A <= 0.5 e_next` | E0 |
| Sets | Largest set tried | Pairs, with the recheck of §5.3; plant single sensors; HuGaDB triples | E0 (recheck: round 2) |
| η down / up | Speed of losing / regaining trust | 0.8 / 0.2 | E0 |
| κ | Width of the trust ramp | 0.5 | E0 |
| w_min | Smallest weight | 0.1 | E0 |

Everything is fixed at the freeze. Nothing is tuned per dataset except L, the relation list and the largest set, which are also written down at the freeze. The whole recipe is one file, `caf/recipe.py`.

### 5.8 VOUCH around another detector

Any model that gives one error per sensor can replace step 1: its errors are the r_j, its patterns come from moving one sensor at a time, steps 2 to 6 stay the same. E3 tests this with PCA, GDN, an autoencoder and our old critic.

### 5.9 The whole loop

```
train:  for every training world k: fit relations without k -> errors, patterns
        s, tau, g from left-out worlds;  c and c_r from left-out peaks
run:    for every window t:
            for every left-out fit k:   q = errors / s_k;  B_mk = score of sensor m (steps 3.1 to 3.5)
            B_m = min over k of B_mk
            if any B_m > c for W windows: blame these sensors
            elif some |q_j| > 1 for W windows: "can't tell"
            else: "fine"
            r_m = update(B_m, c_r);  weight or repair
```

Cost: K linear fits once, then a few matrix products per window. The TEP study (15 variants, 5 folds) took 44 s on this computer.

### 5.10 VOUCH-2 (round 2, frozen at the tag `freeze-2`)

> **In plain words.** Two changes, the same in every field. (1) Scales, gate and part scales come from all healthy windows of the left-out worlds, not from each world's single worst window. (2) The parts (each kind of relation at each window length) add their evidence instead of the largest one deciding. The limit is learned exactly as before, so the promise (T1) is untouched.

- **Why** (the E1 study, §15 rows 22 to 24 and §10 E1): every scale was the 95% quantile, over 7 to 16 training worlds, of each world's worst window, so one person's worst moment shaped the whole score; and the score was the largest of up to nine parts, each normalised by its own worst case, which raises the healthy peak. B4 adds its evidence over all features and won on wearables.
- **Step 2, new:** for relation *j*, *s_j* = the 0.99 quantile of |error_j| over all healthy windows of the left-out worlds pooled, every world with the same total weight; the gate *τ* and the part scale *g* the same way (`core.pooled_quantile`). In the ICU, one window per patient, this is the 0.99 quantile over patients.
- **Step 5, new:** for part *p* and sensor *m*, evidence = −log of the share of healthy windows (same weights) whose raw score reaches the window's score, with an exponential tail beyond the healthy 95% point (peaks over a threshold, Balkema & de Haan 1974), so a fault far outside the healthy range keeps adding; computed in logs (§15 row 24). The sensor's score is the sum over parts (Fisher 1932), then the wait, then the limit of §5.4.
- **Kept:** relations, sets, gate rule, recheck, wait, the limit from left-out worlds, trust. **Left out after testing** (development data, `caf/results/dev2/dev2.txt`): three disjoint witnesses per sensor (I5: −0.031 on multi-mode TEP, +0.020 on TEP, nothing on wearables), a price for a second sensor (I6: no gain), a separate per-window joint gate (I4: the joint relation alone already ties B4 on DSADS, −0.024 [−0.050, +0.009]).
- **Development numbers** (net right at equal false blame = the promise; frozen → VOUCH-2, best baseline): DSADS 0.556 → 0.644 (B4 0.636), REALDISP 0.681 → 0.761 (B4 0.741), PAMAP2 0.647 → 0.625 (B4 0.639), VTaC 0.503 → 0.533 (B7 0.517), CinC 0.396 → 0.419 (B4 0.397), multi-mode TEP 0.333 → 0.394 (B1 0.144), TEP 0.417 → 0.453 (B1 0.188). [FLAG] These are development numbers: the E1 sets were studied case by case before VOUCH-2 was built. None may appear in the paper as a result; E1R decides.
- **[FLAG] One recipe, not the best per field.** Per field, I3 alone was best on wearables (PAMAP2 0.660) and I2 alone on the plant at the limit; one choice for all fields was taken on purpose, as for the frozen recipe. On the plant VOUCH-2's limit is conservative: net right at the promised limit 0.203 against 0.241 frozen (multi-mode TEP).

### 5.11 Round 3: candidates and the rule that chooses among them (written down on 2026-12-24, before any round-3 sweep)

> **In plain words.** Pushkar's go of 2026-12-24: improve VOUCH on the seven development sets only, choose by a rule fixed in advance, freeze, then test once more on the three locked sets of §7.5 (Hydraulic, Luo 2020, VitalDB), which are not looked at or analysed in any other way. No new datasets.

**Development sets:** PAMAP2, DSADS, REALDISP (wearables); TEP, multi-mode TEP (plant); CinC 2015, VTaC (ICU). **Reference:** VOUCH-2 (`recipe.V2`).

**What development data show** (per fault kind, net right at equal false blame; `caf/results/dev2/dev2.txt` and a per-kind table computed from the same files):

| Gap | Numbers (VOUCH-2 against the best baseline) |
|---|---|
| Noise-type ICU faults | VTaC: baseline wander 0.19 vs 0.49, electrode motion 0.21 vs 0.45, muscle 0.34 vs 0.69, white noise 0.76 vs 0.92 (B7) |
| Noise and clipping on wearables | PAMAP2 noise 0.67 vs 0.85; DSADS clipping 0.41 vs 0.49 (B4) |
| Small plant bias and drift | bias 0.13 to 0.20, drift 0.07 to 0.12; the best baseline is no better |
| Combination depends on the field | I3 helps wearables (DSADS 0.572 → 0.648) and lowers the plant's net right at the limit (multi-mode TEP 0.276 → 0.191) |
| The plant's careful limit (diagnosed on TEP) | With one left-out fit VOUCH-2's false blame is 0.088 at the promise 0.125; the minimum over the 16 left-out fits ("every fit agrees") makes it 0.000. Adding the same relation over window lengths 1, 4, 8 is a smaller cause (0.088 → 0.11 when removed) |

**Candidates, each one change on top of VOUCH-2** (`caf/exp/dev2.py`, sets `r3a`, `r3b`; code `caf/core.py`, defaults keep VOUCH-1 and VOUCH-2 bit for bit, checked on a DSADS fold):

| # | Candidate | Hypothesis | Where |
|---|---|---|---|
| M1 kind | Largest evidence over the window lengths of a kind, added over kinds | The same relation at three lengths is counted once | all |
| M1 hmp | −log of the weighted harmonic mean of the parts' tail shares (Wilson 2019) | A combination that stays valid under dependence, between "largest" and "sum" | all |
| M2 reliab | Each part weighted by how well its healthy tail carries over to a left-out world (no fault labels) | Parts whose healthy behaviour changes between worlds count less | all |
| M3 quality | Adds the published signal-quality indices (kurtosis, skewness, QRS and baseline band shares, beat template) as a kind | ICU noise-type faults | ICU |
| M4 cusum | Evidence builds up over windows, S_t = max(0, S_(t−1) + B_t − k), k = the healthy 95% point of the most suspect sensor (Page 1954), instead of having to hold for 2 windows | Small lasting faults (plant bias and drift) | plant, wearables |
| M5 I5 + reliab | Three disjoint witness relations per sensor, weighted by M2 | Tests the earlier suggestion that I5 helps the plant | plant, wearables |

**Rule** (Δ = net right at equal false blame = the promise, minus the best baseline of that set, as in the E1 test; D̄ = mean of Δ over the development sets where the candidate changes anything, every set the same weight):
1. A single change is kept if D̄ rises by at least +0.010 over VOUCH-2; no field loses more than 0.020 on the mean of its sets; and the mean, over its sets, of (false blame at the promised limit − promise) is not above 0.
2. Of the two M1 forms at most one is kept, the one with the larger D̄. M5 is judged against what it is added to.
3. All kept single changes are combined (set `r3c`); the combination replaces the best single change only if its D̄ is at least as high.
4. **Leave one dataset out:** the final choice must have the largest D̄ among VOUCH-2, the kept single changes and their combination in at least 6 of the 7 pools that leave one development set out; else the next simpler choice that does.
5. One recipe in every field; a change that exists only in some fields (M3, M4, M5) is judged on those fields.
6. If nothing is kept, VOUCH-2 stays; then there is no freeze-3 and no E1R-2.
7. Every candidate appears as an ablation row in the paper, kept or not.

**Not tried:** per-field hand choices; weights trained on our own fault menu (an ablation at most); anything taken from the E1R numbers.

**Result of round 3** (2026-12-24; `caf/exp/r3_select.py` → `caf/results/dev2/r3_select.txt`; sweeps r3a, r3b on all seven development sets, DSADS, REALDISP and three modes of multi-mode TEP on GitHub runs 51539332444, 51539347908, 51542741665, 51542759392, 51549989268, the rest here; a GitHub fold gave exactly the outcomes of this machine):

| Candidate | Mean change of Δ against VOUCH-2 | Worst field | Kept? |
|---|---|---|---|
| M1 kind | -0.029 on 7 sets | plant -0.073 | no |
| M1 hmp | -0.015 on 7 sets | wearables -0.026 | no |
| M2 reliab | -0.027 on 7 sets | plant -0.074 | no |
| M3 quality | +0.003 on 2 sets | ICU +0.003 | no |
| M4 cusum | -0.022 on 5 sets | plant -0.032 | no |
| M5 I5 + reliab | -0.040 on 5 sets | plant -0.073 | no |

- **Nothing is kept, so VOUCH-2 stays the method (rule 6): no freeze-3, no E1R-2.** E1R-2 would score exactly the E1R numbers again. The locked sets were not opened in round 3.
- **What the hypotheses got wrong** (development data): counting a relation once over window lengths (M1 kind) loses most on TEP (-0.100), so the three lengths carry different evidence, not copies. Down-weighting checks whose healthy tail shifts between worlds (M2) loses on both plants (-0.066, -0.082): the checks that vary most from one process fault to another are also the ones that see sensor faults. The running sum (M4) and disjoint witnesses (M5) lose on the plants too; the ICU quality indices (M3) add +0.003.
- **The plant's careful limit** comes mostly from "every fit agrees" (minimum over the left-out fits), not from the way parts are added: on TEP one left-out fit gives false blame 0.088 at the promise 0.125, the minimum over 16 fits 0.000. It is the price of the exact promise (T1) and is reported, not changed.
- All six candidates are ablation rows of the paper.

### 5.12 Round 4, step 1: where VOUCH-2 loses its faults (a diagnosis on development data only; written down on 2026-12-24 before the run)

> **In plain words.** Pushkar's go of 2026-12-24: before any round-4 change, follow every development fault through VOUCH-2's stages and count how many are lost at each, then compare other ways for the left-out fits to agree. The seven development sets only; the locked sets of §7.5 are not read. Nothing here changes the method or chooses a variant; round-4 changes are put to Pushkar in chat first.

**Stages** (per fault case of the E1 selection: one broken sensor, large, stuck left out; each stage needs the ones before it in the same window of the fault's horizon; shares per world, then the mean over worlds, as in E1). Every quantity is taken under the method's own rule: the smallest over the left-out fits, per sensor (ICU: the split fit). The alarms name no sensor: per sensor, −log of its healthy tail as in VOUCH-2's evidence, added over parts, held like the score, then the largest over sensors.

| Stage | Passed when | A loss here means |
|---|---|---|
| Detection | One of two alarms passes the cut (one cut for both) at equal measured false alarm = the promise. Explained length: the length of a part's scaled errors that one sensor's pattern explains (the matched-subspace statistic, Scharf & Friedlander 1994). Stands out: VOUCH-2's own score with the gate open everywhere | The fault does not move the relations beyond healthy variation |
| Ranking | The sensor that stands out most is the broken one | Another sensor explains the errors better: the patterns overlap (it fits, another fits better) or its pattern is wrong (it does not fit, leftover above τ) |
| Selection | The gate lets the broken sensor score | The gate closed |
| Strength | Its score passes the method's cut at equal measured false blame | The evidence is too weak against healthy variation |
| Attribution | The first blame names only broken sensors | A healthy sensor is named first |
| Calibration | It passes the promised limit c instead (signed: c can be looser than the equal-false-blame cut) | A careful limit |

**Agreement** is not a nested stage: requiring every left-out fit to agree can make the score better or worse, so it is reported as a signed comparison, right with every fit against right with one fit on all worlds, each at its own cut (equal false blame, and the promised limit). The ICU uses the split version, so it has none. Cases that end right although an earlier stage failed are counted and reported ("bypass").

**Two alarms tried first and replaced on 2026-12-24, before these tables** (development data, a diagnosis instrument, not the method): (1) the whole length of each part's scaled errors, one tail for all sensors: blind to a fault that moves only the few relations of one sensor among 41 to 52 (multi-mode TEP: it saw 0.3% of the faults while VOUCH-2 named 55% of them right); (2) the two alarms above with one tail for all sensors and under one fit on all worlds: on multi-mode TEP, 32% of the faults VOUCH-2 names right were still unseen, because one fit names far less than every left-out fit there (0.229 against 0.550 on one fold). Per sensor and under the method's rule, faults named right but not detected are 0.3% (TEP), 5.5% (multi-mode TEP), 1.8% (CinC), 2.6% (DSADS) on one fold each. The whole-length alarm stays in the tables for comparison.

**Agreement rules**, scored on the same fits (diagnostic only): every fit at the same moment (VOUCH; T1, proved at α); every fit at some moment of the last H windows (T1 still holds, since a healthy run blamed this way has every fit's peak above c); all fits but one, half of the fits (no proof); one fit on all worlds with the left-out limit (no proof, Barber et al. 2021 show it can fail); jackknife+ (proved at 2α, at α/2 it keeps α); split (proved at α).

**Missing information or missing relations:** for the cases lost at each stage, the share that the best baseline of the set names correctly at its own equal-false-blame cut.

Code: `caf/diag.py` (tests `caf/tests/test_diag.py`: the same scores as `core.Vouch`, bit for bit), `caf/exp/diag4.py`; its outcomes equal those of sweep s1 bit for bit (checked on a CinC and a DSADS fold before the run, and on every fold by the table script; folds run on GitHub differ only in the last bits of the cuts). Tables: `caf/exp/diag4_test.py` → `caf/results/diag4/diag4.txt`. DSADS and REALDISP on GitHub (`dev2.yml`, what = diag4), the rest here.

**Result of the diagnosis** (2026-12-24; `caf/exp/diag4.py` on all 69 development folds, DSADS and REALDISP on GitHub runs 51610839636 and 51610855180, the rest here; `caf/exp/diag4_test.py` → `caf/results/diag4/diag4.txt`; every fold's outcomes equal sweep s1 bit for bit; faults named right but missed by an earlier stage: at most 0.002 per set). A fault counts as seen if one of the two alarms fires or VOUCH-2 blames any sensor in the fault's horizon; "unseen" also needs that no baseline sees it (names the broken sensor on the faulty run and not on the same run without the fault). Every probe works at the promised false-blame rate, so their union is generous and "unseen" is a lower bound on what these data hide from all our methods.

*Where the faults go, per field* (first cause per fault, mean of the field's sets; at equal false blame = the promise, the point of E1's test):

| Field | Right | Unseen | Relations miss it (a baseline sees it) | Wrong pattern | Ranking | Gate | Weak score | Healthy named first |
|---|---|---|---|---|---|---|---|---|
| Wearables | 0.691 | 0.203 | 0.040 | 0.012 | 0.004 | 0.000 | 0.034 | 0.015 |
| Plant | 0.423 | 0.429 | 0.032 | 0.048 | 0.034 | 0.006 | 0.020 | 0.008 |
| ICU | 0.513 | 0.344 | 0.066 | 0.040 | 0.008 | 0.000 | 0.016 | 0.011 |

At the promised limit the same split adds "conservative" (passes at equal false blame, not at the limit): wearables right 0.428, conservative 0.275; plant 0.234 and 0.196; ICU 0.523 and 0.007.

*Per development set* (share of faults lost at each stage; right at equal false blame; change from calibration; right at the promised limit):

| Set | Detection | Ranking | Gate | Strength | Attribution | Right | Calibration | Right at the limit |
|---|---|---|---|---|---|---|---|---|
| PAMAP2 | -0.288 | -0.015 | -0.000 | -0.033 | -0.020 | 0.644 | -0.358 | 0.305 |
| DSADS | -0.259 | -0.024 | -0.000 | -0.045 | -0.010 | 0.661 | -0.388 | 0.284 |
| REALDISP | -0.183 | -0.010 | -0.000 | -0.025 | -0.013 | 0.768 | -0.078 | 0.696 |
| TEP | -0.412 | -0.093 | -0.009 | -0.024 | -0.009 | 0.454 | -0.196 | 0.265 |
| Multi-mode TEP | -0.509 | -0.073 | -0.003 | -0.017 | -0.007 | 0.393 | -0.196 | 0.203 |
| CinC | -0.449 | -0.065 | -0.001 | -0.016 | -0.016 | 0.453 | -0.014 | 0.442 |
| VTaC | -0.372 | -0.034 | -0.000 | -0.016 | -0.006 | 0.573 | +0.004 | 0.605 |

*Fault kinds no probe sees* (share unseen at equal false blame; per kind and set in `diag4.txt`): misplacement on wearables 0.69 to 0.79 (some baseline sees 0.10 to 0.13); on the plant replay 0.82 / 0.87, drift 0.64 / 0.73, bias 0.47 / 0.59, gain 0.39 / 0.49; on CinC baseline wander 0.81, electrode motion 0.76, muscle noise 0.69, spikes 0.69, replay 0.72, gain 0.63, the four PPG artifacts 0.65 to 0.81; on VTaC spikes 0.77, gain 0.63, replay 0.54. Where information exists but VOUCH-2's relations miss it, B7 (trained on our added faults) is the one that sees it: VTaC baseline wander, electrode motion and muscle noise 0.25 / 0.25 / 0.31 of faults, wearable noise 0.04 to 0.15.

*Ranking losses* (the part where a sensor stands out most): the broken sensor's pattern does not fit (leftover above τ) in 0.48 to 0.96 of them, the patterns overlap in 0.00 to 0.32, the boundary rule forbids it in 0.00 to 0.08.

*Agreement rules on the same fits* (net right at equal false blame on the finer grid of cuts, the same for every rule; then false blame / net right at the promised limit):

| Rule | Promise proved | PAMAP2 | DSADS | REALDISP | TEP | Multi-mode TEP | CinC | VTaC |
|---|---|---|---|---|---|---|---|---|
| Every fit at the same moment (VOUCH) | α (T1) | 0.624; 0.004 / 0.305 | 0.642; 0.000 / 0.284 | 0.761; 0.042 / 0.693 | 0.454; 0.000 / 0.265 | 0.393; 0.005 / 0.203 | 0.450; 0.099 / 0.418 | 0.530; 0.066 / 0.504 |
| Every fit within the last H windows | α (T1) | 0.606; 0.004 / 0.305 | 0.622; 0.000 / 0.284 | 0.746; 0.042 / 0.686 | 0.452; 0.005 / 0.267 | 0.388; 0.009 / 0.204 | 0.450; 0.099 / 0.418 | 0.530; 0.066 / 0.504 |
| Split | α | 0.593; 0.000 / 0.000 | 0.599; 0.000 / 0.000 | 0.722; 0.000 / 0.000 | 0.366; 0.055 / 0.258 | 0.247; 0.054 / 0.165 | 0.421; 0.105 / 0.413 | 0.561; 0.116 / 0.574 |
| Jackknife+ at α/2 | α | ; 0.000 / 0.000 | ; 0.000 / 0.000 | ; 0.000 / 0.000 | ; 0.000 / 0.206 | ; 0.007 / 0.114 | ; 0.071 / 0.364 | ; 0.038 / 0.413 |
| Jackknife+ at α | 2α | 0.640; 0.004 / 0.335 | 0.640; 0.003 / 0.296 | 0.751; 0.043 / 0.712 | 0.455; 0.030 / 0.335 | 0.326; 0.043 / 0.266 | 0.424; 0.126 / 0.424 | 0.538; 0.069 / 0.521 |
| All fits but one | none | 0.625; 0.004 / 0.308 | 0.640; 0.000 / 0.291 | 0.757; 0.042 / 0.699 | 0.496; 0.015 / 0.306 | 0.349; 0.025 / 0.231 | 0.437; 0.109 / 0.420 | 0.533; 0.066 / 0.508 |
| Half of the fits | none | 0.625; 0.004 / 0.315 | 0.645; 0.000 / 0.308 | 0.750; 0.050 / 0.710 | 0.413; 0.085 / 0.358 | 0.331; 0.066 / 0.281 | 0.424; 0.126 / 0.424 | 0.544; 0.069 / 0.521 |
| One fit on all worlds | none (can fail) | 0.620; 0.004 / 0.315 | 0.646; 0.003 / 0.314 | 0.747; 0.051 / 0.712 | 0.414; 0.085 / 0.362 | 0.328; 0.066 / 0.284 | 0.424; 0.126 / 0.424 | 0.544; 0.069 / 0.521 |

The ICU's method is the split version; its row "every fit" uses all 235 (CinC) or 706 (VTaC) left-out fits.

**What the diagnosis says** (development data only):
- **The main limit is information, not the decision steps.** At E1's operating point 0.20 (wearables), 0.43 (plant) and 0.34 (ICU) of all faults are seen by no probe at all, against 0.065, 0.116 and 0.075 lost in every later step together (wrong pattern, ranking, gate, weak score, healthy named first) and 0.040, 0.032 and 0.066 that a baseline sees but VOUCH-2's relations miss. Even a perfect ranking, gate and score would add at most those 0.065 to 0.116; round 3 (§5.11) tried to win there and lost.
- **Requiring every left-out fit to agree costs nothing at equal false blame.** Against one fit on all worlds it changes right by -0.001 (PAMAP2), -0.006 (DSADS), +0.014 (REALDISP), +0.047 (TEP) and +0.063 (multi-mode TEP): on the plant, agreement is what removes the false blames of process faults. At the promised limit it costs 0.010 to 0.099 against one fit, which has no proof (its measured false blame stays below the promise on these sets: 0.003 to 0.085).
- **No rule that keeps the proof does better at the limit.** "Within the last H windows" (proved by T1, one line) changes it by -0.007 to +0.002, split and jackknife+ at α/2 lose. On PAMAP2 and DSADS (8 people, promise 0.125 = 1/(K+1)) the limit is the largest healthy peak in every fold, so no world-wise conformal rule can do better there; the -0.36 / -0.39 at the limit is the price of the promise with 7 training people. Rules that gain at the limit (one fit, half of the fits, all but one) would need a new proof, for example under algorithmic stability; none is planned.
- **Two refuted ideas, checked on development data before proposing them:** relation errors referred to the same run's first windows are not less spread than the raw errors (99% spread ratio 1.05 to 1.14 on TEP, 0.96 to 1.02 on DSADS), so most healthy variation is inside each run, not a per-world offset; and the plant relations already use the hour before (`caf/exp/study_tep.py`, `rows`), so plain lagged relations would repeat what exists.
- **[FLAG] E1's statistic depends on the grid of cuts.** With a finer grid VOUCH-2's number on VTaC rises from 0.533 to 0.561 (+0.028); on the other sets it moves by at most 0.002. Baselines were scored on the coarse grid only, so the E1, E1R and development numbers stay as computed; the paper must say the grid is fixed in advance and the same for every method.
- Round-4 changes, if any, are put to Pushkar in chat first; none is adopted here.

### 5.13 Round 4, step 2: two changes, chosen by the rule of §5.11 (written down on 2026-12-25, before any code or sweep of round 4)

> **In plain words.** Pushkar's go of 2026-12-25, after the proposal in chat: two changes on top of VOUCH-2, the same in every field, judged on the seven development sets by the rule of §5.11. R4-A asks whether a sensor is playing back its own past. R4-B learns the size of healthy errors separately for calm and for disturbed moments. Neither touches the limit, so T1 holds as it is. The locked sets of §7.5 are not read; only E1R-2 uses them, and only if a change is kept.

**Why** (§5.12). Replay is the largest block of faults that no probe sees (plant 0.82 / 0.87, CinC 0.72, VTaC 0.54): a recorded stretch of the sensor's own signal looks healthy to every relation. And on PAMAP2 and DSADS the limit is the largest healthy peak of seven people, so whatever makes healthy peaks more even across people lowers it. A scratch check on fold 0 of five sets (development data, not a result): scales learned on the calmest fifth of healthy windows were 0.46 (VTaC) to 0.84 (TEP) of the pooled scale, on the most disturbed fifth 1.04 to 1.86; with such scales the worst person's healthy peak over the median person's fell from 1.78 to 1.18 (PAMAP2) and from 1.77 to 1.30 (DSADS), and rose from 1.75 to 2.87 on multi-mode TEP. [FLAG] That check took "disturbed" from the window's own relation errors, which one broken sensor moves; R4-B uses a context that no single sensor can move much.

**R4-A: a sensor that plays back its own past.** A new inside kind `copy` in every field. The search is a left matrix profile ([Yeh et al. 2016](https://doi.org/10.1109/icdm.2016.0179); left = past only, [Zhu et al. 2017](https://doi.org/10.1109/icdm.2017.79)), the score is the ratio of the best to the second-best match ([Lowe 2004](https://doi.org/10.1023/b:visi.0000029664.99615.94), §7.1), the fault is the replay of Mo & Sinopoli (2009).
1. **Signal.** Each sensor's own samples: on wearables the accelerometer and the gyroscope apart, three axes each; on the plant the sensor's readings; in the ICU the raw channel. They are averaged over blocks of k = max(1, ⌊L/32⌋) samples, the resolution the learned baselines see (32 numbers per window; plant windows have 20 readings, so k = 1). Blocks are taken at every start, so a copy at any lag lines up exactly. On wearables a missing sample carries the last reading; the plant and the ICU keep their own filling.
2. **Distance.** For the window [t0, t0 + L): D(s) = root mean square, over the window's blocks and the signal's axes, of its difference to the stretch that starts at s, for every s with s + L ≤ t0 since the stream began (the person's whole recording, the plant run, the ICU record before the alarm). Best match d1 = min D, at s\*; second match d2 = min D over |s − s\*| ≥ L/4, the matrix profile's exclusion zone. The whole history is kept because the menu's replay reaches back to the start of the stream; a deployed monitor would keep a bounded one.
3. **Own evidence** c = −log max(d1 / d2, 10⁻³); c = 0 if d2 is zero up to rounding or there is no second match. A periodic healthy movement has many equally good matches (d1 ≈ d2, c ≈ 0); a constant or stuck signal fits everywhere (c = 0; stuck faults have their own checks); an exact copy has d1 = 0 and gets the cap, log 1000.
4. **Synchronisation** (Codex, U3-B). For every signal of every other sensor, a = −log max(D′(s\*) / d2′, 10⁻³) says how well it, too, repeats at the same start s\* (D′ and d2′: its own distance there and its own second match). The evidence is v = max(0, c − max(0, largest a)): a moment that the whole system repeats (a batch plant, a person doing the same thing twice) counts for nobody.
5. Only samples before the window are used. `copy` stays out of the joint relation and out of every baseline's input, so the baselines' outcome files stay valid.

**Amendment (2026-12-25, before any sweep; found while building R4-A, from the copy numbers alone).** In item 2 the best match must lie at least one window further back: d1 = min D over the starts with s + 2L ≤ t0. The second match is unchanged (every start with s + L ≤ t0, at least L/4 from s\*). As first written, the start of anything new (a stuck or lost signal, a large bias, a person beginning a new activity) had a single close match, the window just before it, so d2 came from before the change: on a test stream c reached the cap at a stuck fault's second window and about 1.6 at a large bias's, against item 3's own statement that a stuck signal gives c = 0. Now a stretch the sensor has only just shown competes as a second match but is never the match, and both give 0 from their second window on (the first window of anything new is compared with older readings only and gets the small value of any new-looking window). Every replay of the menu reaches back at least 60 s (wearables, ICU) or 4 h (plant), far beyond 2L, so no replay is lost. Baseline B2, which reads every kind of a field, skips `copy`; an ICU channel that ends before 300 s has no copy number. [FLAG] While building, the implementing agent also ran VOUCH-2 with the first form of the check on CinC fold 0 as a smoke test and saw net right on replay faults (0.175 → 0.833 at 0.10); no other outcome was looked at, and the amendment rests on the copy numbers above, not on that.

**R4-B: scales by context.** Step 2 only; the idea of Mondrian categories ([Vovk et al. 2005](https://doi.org/10.1007/b106715)) and of locally weighted conformal scores ([Lei et al. 2018](https://doi.org/10.1080/01621459.2017.1307116), §5.2).
1. **Context** of a window: the median, over the signals below, of each signal standardised by its median and MAD over the healthy windows of the fit's worlds. Wearables: the two motion energies of every IMU (log SD of the acceleration's length, log RMS of the rotation; between features of §5.1); plant: the hourly log spread of every sensor that can be blamed; ICU: each channel's amplitude against the patient's own calm stretch, in calm MADs. A broken sensor moves only its own signals, so the median stays between healthy values. For window lengths 4 and 8, the mean context of the same windows.
2. **Five categories** per part (kind × window length), cut at the 20, 40, 60 and 80% points of the context of the healthy windows of the left-out worlds, every world the same weight.
3. **Factor** per part and category b: f_b = the median over relations j of (the 0.99 quantile of |error_j| over the category's healthy windows, same weights, plus the floor) / s_j; for the joint relation the same with the length of the error vector. f_b = 1 where fewer than two worlds have windows in b, and for windows without a context. Scaled errors become q = r / (s_j f_b); gate, part scale and healthy tails are then learned from these q exactly as in VOUCH-2.
4. One factor per part scales every pattern of the part alike, so the span of each set, and with it which set explains best, stays as in VOUCH-2; only the sizes move. Everything is learned from the worlds of each fit, so a new run's peak and the left-out peaks stay exchangeable: T1 holds unchanged.

**Sweep** `r4a` on the seven development sets: R4-A, R4-B and R4-A + R4-B, each on top of VOUCH-2 (`recipe.V2`), next to VOUCH-2 itself in the same jobs, which must give exactly the outcomes of sweep s1 (checked on every fold by the selection script). The combination counts only under rule 3. Code: `caf/core.py` (`Options.context`), `caf/fields/copycheck.py` (R4-A), the fields in `caf/fields/`, and `caf/exp/icu_copy.py`, which adds the copy numbers to the ICU case files and changes nothing else in them. All defaults keep VOUCH-1 and VOUCH-2 bit for bit.

**Rule:** rules 1 and 3 to 7 of §5.11, unchanged (rule 2 has no counterpart here), applied by `caf/exp/r4_select.py` with the functions of `r3_select.py`.

**Reported, not part of the rule** (fixed now):
1. Δ per set and D̄, with and without replay faults.
2. What the copy kind costs healthy runs: per set, the limit at the promise of R4-A over that of VOUCH-2 (mean over folds), and false blame at the limit.
3. Stress tests on one set per field (PAMAP2, TEP, CinC 2015): every fold, one broken sensor, replay cases only, in three forms drawn with the menu's lag rule from seeds of their own: the exact replay; the replay plus fresh white noise at the sensor's own noise level (SD of second differences over the ten fault lengths before the fault, divided by √6); the replay times a gain k ~ U(0.95, 1.05) about the sensor's healthy mean. Net right at equal false blame and at the limit, for VOUCH-2, R4-A and the chosen recipe.
4. If a change is kept: the diagnosis of §5.12 (`caf/exp/diag4.py`) with VOUCH-3, so the losses at calibration and agreement can be set against VOUCH-2's (Codex, U5-B).

**Afterwards.** If a change is kept: `recipe.V3` = VOUCH-2 plus the kept change(s), the tag `freeze-3`, then E1R-2 once (§10); the copy numbers of the locked sets are computed by the same code inside that run. If nothing is kept, VOUCH-2 stays: no freeze-3, no E1R-2. Either way the work stops before E2.

**[FLAG]s, written before the sweep.**
- R4-A finds what our replay injects: an exact copy. That is the published fault (Mo & Sinopoli record the sensor's output and play it back), and stress test 3 measures what is left when the copy is not exact. The paper's replay rows must say this.
- A new kind adds healthy evidence to the Fisher sum and can raise the limit for every other fault; the plant's jump check failed in exactly this way (E0, round 2). Report 2 measures it.
- R4-B may lose on the plant (the scratch check above); one recipe in every field means it is judged as a whole, by the worst-field bar of rule 1.
- A replay with fresh noise of a sensor at rest (a still person, a plant in steady state) cannot be told from health by any method (T3); stress test 3 shows how often that happens.
- Both changes answer gaps that §5.12 found on these same development sets; nothing of the locked sets was used to choose them.

**Not taken from Codex's list, and why.** U1, a sensor predicted from its own history next to the other sensors: a lasting fault is what the between relations already see, and the new part, the jump at onset, was the E0 jump check and the M4 running sum, both dropped. U4, orientation checks for misplaced wearables: wearables only; the inside checks keep gravity's length and the gyroscope-gravity link under any rotation, by physics; no baseline sees more than 0.13 of these faults, B7 included, which is trained on them; reported as a limit. U5-A, calibrating the "every fit agrees" score itself: the exact version needs fits trained with the new run (remark after T1, §6.1).

**Result of round 4** (2026-12-25; `caf/exp/r4_select.py` → `caf/results/dev2/r4_select.txt`; sweep r4a on all 69 development folds, DSADS, REALDISP and modes 5 and 6 of multi-mode TEP on GitHub runs 51759033991, 51759043386 and 51759053421, the rest here; VOUCH-2 inside the sweep gave exactly the outcomes of sweep s1 on every fold, the cuts of GitHub folds equal up to the last bits; no warning in any log):

| Candidate | Mean change of Δ against VOUCH-2 | Worst field | False blame at the limit minus the promise, mean | Kept? |
|---|---|---|---|---|
| R4-A copy | +0.0374 on 7 sets | wearables +0.0325 | -0.0696 | **yes** |
| R4-B context | +0.0034 on 7 sets | plant -0.0026 | -0.0752 | no: gain below +0.010 |

- **R4-A is kept, R4-B is not (rule 1).** Rule 3 does not apply (one change kept). R4-A has the larger mean Δ in all 7 pools that leave one development set out (rule 4). **VOUCH-3 = VOUCH-2 + the copy check** (`recipe.V3`), frozen at the tag `freeze-3`; E1R-2 runs once (§10).

Δ per set (net right at equal false blame = the promise, minus the best baseline of the set; stuck left out, the E1 selection):

| Config | PAMAP2 | DSADS | REALDISP | TEP | Multi-mode TEP | CinC | VTaC | D̄ |
|---|---|---|---|---|---|---|---|---|
| VOUCH-2 | -0.014 | +0.008 | +0.020 | +0.266 | +0.251 | +0.022 | +0.016 | +0.0812 |
| R4-A copy | +0.041 | +0.035 | +0.035 | +0.321 | +0.278 | +0.071 | +0.049 | +0.1186 |
| R4-B context | +0.009 | +0.000 | +0.022 | +0.266 | +0.245 | +0.029 | +0.021 | +0.0846 |
| R4-A + R4-B | +0.044 | +0.032 | +0.046 | +0.320 | +0.282 | +0.073 | +0.044 | +0.1202 |
| Best baseline | B4 0.639 | B4 0.636 | B4 0.741 | B1 0.188 | B1 0.144 | B4 0.397 | B7 0.517 | |

*Report 1: the same with replay faults left out too.*

| Config | PAMAP2 | DSADS | REALDISP | TEP | Multi-mode TEP | CinC | VTaC | D̄ |
|---|---|---|---|---|---|---|---|---|
| VOUCH-2 | -0.009 | +0.012 | +0.024 | +0.302 | +0.285 | +0.013 | -0.005 | +0.0889 |
| R4-A copy | -0.014 | -0.007 | +0.012 | +0.225 | +0.179 | -0.002 | -0.035 | +0.0512 |
| R4-B context | +0.013 | +0.004 | +0.026 | +0.302 | +0.279 | +0.015 | -0.001 | +0.0913 |
| R4-A + R4-B | -0.011 | -0.011 | +0.024 | +0.224 | +0.184 | +0.000 | -0.041 | +0.0527 |

*Report 2: what the copy kind costs healthy runs* (the limit at the promise over VOUCH-2's, mean over folds, both from sweep r4a; then false blame at the promised limit minus the promise):

| Config | PAMAP2 | DSADS | REALDISP | TEP | Multi-mode TEP | CinC | VTaC |
|---|---|---|---|---|---|---|---|
| R4-A copy, limit ratio | 1.034 | 1.004 | 1.021 | 1.105 | 1.202 | 1.138 | 1.175 |
| R4-B context, limit ratio | 1.016 | 0.883 | 1.026 | 1.007 | 0.984 | 0.955 | 1.009 |
| R4-A + R4-B, limit ratio | 1.050 | 0.885 | 1.046 | 1.104 | 1.181 | 1.129 | 1.175 |
| VOUCH-2, false blame minus promise | -0.121 | -0.125 | -0.058 | -0.125 | -0.095 | -0.020 | +0.016 |
| R4-A copy, false blame minus promise | -0.121 | -0.125 | -0.062 | -0.115 | -0.061 | -0.009 | +0.006 |

**What this says** (development data only):
- [FLAG] **The whole gain is replay.** With replay faults left out, R4-A lowers D̄ by 0.038 and loses on every set: PAMAP2 -0.005, DSADS -0.019, REALDISP -0.012, TEP -0.077, multi-mode TEP -0.106, CinC -0.015, VTaC -0.030. This is the risk written down before the sweep: the copy kind adds healthy evidence to the Fisher sum, the limit at the promise rises (from 0.4% on DSADS to 20% on multi-mode TEP), and every other fault needs more evidence to be named. The rule counts replay as one fault kind of the menu, as E1 does, so R4-A is kept. The paper must show both rows and call VOUCH-3's gain what it is: a check for one fault that no relation sees, paid for by every other fault, most on the plant.
- With replay, R4-A gains on every set, from +0.015 on REALDISP to +0.055 on PAMAP2 and TEP; its worst field, wearables, gains +0.0325.
- R4-B adds +0.003, below the bar. Its largest gain is on PAMAP2 (+0.023), where the scratch check had seen more even healthy peaks across people, but even there the limit does not fall (ratio 1.016). The limit falls on DSADS (0.883), CinC (0.955) and multi-mode TEP (0.984) without Δ rising with it (DSADS -0.008, CinC +0.007, multi-mode TEP -0.005).
- The combination (+0.039 against VOUCH-2) is not considered: rule 3 combines only kept changes.
- Measured false blame at the limit stays below the promise on six sets and rises a little with R4-A, most on the plant (multi-mode TEP -0.095 → -0.061); VTaC, one fold of the split version, is just above it for both (+0.016 and +0.006).
- **Errors found:** code that only the locked run executes had never met an edge case. `copycheck.evidence` crashed on an ICU event with no channel at all, which VitalDB has (the one event left out of its test), so `caf/exp/icu_copy.py vitaldb` would have stopped there. Found by reading the code before E1R-2; fixed (NaN, no copy number, as for a missing channel) with a synthetic test, without opening VitalDB; no development number changes (§15, row 25).
- Both changes are ablation rows of the paper (rule 7).

*Report 3: the copy check when the replay is not an exact copy* (2026-12-25; `caf/exp/r4_stress.py` → `caf/results/dev2/r4_stress.txt`; every fold, here; stress cases from seeds of their own, the fits, clean runs and cuts those of sweep r4a; one broken sensor, large; net right at equal false blame / at the promised limit, the promise 0.125 on all three sets):

| Set (cases per form) | Method | Exact replay | Replay + fresh noise | Replay × gain |
|---|---|---|---|---|
| PAMAP2 (1326) | VOUCH-2 | 0.409 / 0.001 | 0.320 / 0.000 | 0.412 / 0.003 |
| PAMAP2 (1326) | VOUCH-3 (R4-A) | 1.000 / 1.000 | 0.880 / 0.589 | 0.945 / 0.866 |
| TEP (7708) | VOUCH-2 | 0.012 / 0.001 | 0.108 / 0.040 | 0.014 / 0.001 |
| TEP (7708) | VOUCH-3 (R4-A) | 0.990 / 0.895 | 0.281 / 0.103 | 0.903 / 0.588 |
| CinC 2015 (929) | VOUCH-2 | 0.110 / 0.098 | 0.175 / 0.162 | 0.130 / 0.119 |
| CinC 2015 (929) | VOUCH-3 (R4-A) | 0.902 / 0.874 | 0.870 / 0.860 | 0.850 / 0.844 |

- An exact copy is found almost always (0.902 to 1.000 at equal false blame), and a gain about the healthy mean changes little (0.850 to 0.945).
- [FLAG] **Fresh noise defeats the copy check on the plant.** With noise at the sensor's own level added, TEP falls to 0.281 (VOUCH-2 0.108), while PAMAP2 and CinC keep 0.880 and 0.870. This is the case written down before the sweep: a plant sensor in steady state moves by little more than its noise, so a noisy copy matches many stretches of its past about as well as the one it came from, and no check of the sensor alone can tell it from health (T3). The paper's replay rows must say that the menu's replay is an exact copy and show this row next to them.
- R4-B and the combination are in the same file; R4-B alone moves VOUCH-2's numbers here by at most 0.044.

*Report 4: where VOUCH-3 loses its faults, against VOUCH-2* (2026-12-25; `caf/exp/diag4.py <data> --v3`, then `caf/exp/diag4_test.py --v3` → `caf/results/diag4/diag4_v3.txt`; PAMAP2, TEP, CinC and VTaC here, DSADS, REALDISP and multi-mode TEP on GitHub runs 51783940964, 51783945892 and 51783950552, no warning in any log; every fold checked against "R4A copy" of sweep r4a, bit for bit on five sets, on DSADS and REALDISP see the kernel [FLAG] below; the E1 selection; per field the mean over its sets; VOUCH-2 → VOUCH-3, VOUCH-2's numbers those of §5.12):

| Field | Lost at detection | Seen by no probe | Right at equal false blame | Agreement at equal false blame (all fits minus one fit) | Lost at calibration | Right at the limit | Agreement at the limit |
|---|---|---|---|---|---|---|---|
| Wearables | 0.244 → 0.216 | 0.203 → 0.176 | 0.691 → 0.728 | +0.002 → +0.005 | 0.275 → 0.221 | 0.428 → 0.520 | -0.020 → -0.018 |
| Plant | 0.460 → 0.443 | 0.429 → 0.401 | 0.423 → 0.462 | +0.055 → +0.011 | 0.196 → 0.173 | 0.234 → 0.296 | -0.090 → -0.082 |
| ICU | 0.410 → 0.371 | 0.344 → 0.296 | 0.513 → 0.545 | one split fit | 0.005 → 0.005 | 0.523 → 0.547 | one split fit |

Replay faults, right at the promised limit:

| Method | PAMAP2 | DSADS | REALDISP | TEP | Multi-mode TEP | CinC | VTaC |
|---|---|---|---|---|---|---|---|
| VOUCH-2 | 0.00 | 0.00 | 0.57 | 0.00 | 0.00 | 0.14 | 0.33 |
| VOUCH-3 | 1.00 | 1.00 | 0.99 | 0.89 | 0.78 | 0.90 | 0.94 |

The plant's other fault kinds, right at equal false blame (in brackets: seen by no probe), VOUCH-2 → VOUCH-3:

| Kind | TEP | Multi-mode TEP |
|---|---|---|
| bias | 0.20 → 0.14 (0.47 → 0.50) | 0.13 → 0.06 (0.59 → 0.68) |
| clip | 0.50 → 0.44 (0.32 → 0.35) | 0.41 → 0.33 (0.42 → 0.46) |
| drift | 0.12 → 0.07 (0.64 → 0.67) | 0.07 → 0.02 (0.73 → 0.82) |
| gain | 0.50 → 0.39 (0.39 → 0.47) | 0.42 → 0.25 (0.49 → 0.68) |
| noise | 0.61 → 0.50 (0.27 → 0.35) | 0.50 → 0.33 (0.40 → 0.60) |
| spike | 0.71 → 0.61 (0.16 → 0.24) | 0.60 → 0.38 (0.31 → 0.56) |
| loss | 0.98 → 0.96 (0.00 → 0.00) | 0.99 → 0.96 (0.00 → 0.02) |

**What this says** (development data only):
- [FLAG] **The gain is replay, and so is the smaller loss at calibration.** Replay faults right at the promised limit rise from between 0.00 and 0.57 to between 0.78 and 1.00 on every set: an exact copy gets evidence at or near the cap, far above any limit. Calibration loses 0.054 less on wearables and 0.023 less on the plant only because these faults now clear the limit; the limit itself rose (report 2).
- [FLAG] **On the plant every other fault kind loses, at detection.** At equal false blame the six other kinds of both TEP sets lose 0.05 to 0.22 (multi-mode TEP spike 0.60 → 0.38) and the loss kind 0.02 to 0.03, and the share that no probe sees rises with it (multi-mode TEP gain 0.49 → 0.68, noise 0.40 → 0.60, spike 0.31 → 0.56). The diagnosis's alarms add over the parts as the score does (`caf/diag.py`), so the copy part's healthy evidence lifts their cut too: a plant sensor in steady state now and then matches its own past well, and those healthy peaks set the bar for every fault (report 2: the limit ×1.105 on TEP, ×1.202 on multi-mode TEP). Report 1's loss without replay (TEP -0.077, multi-mode TEP -0.106) is this. VTaC shows the same, smaller (clip 0.72 → 0.64, drift 0.97 → 0.91, gain 0.17 → 0.11); on wearables the other kinds move little (the largest loss DSADS noise 0.69 → 0.60, the largest gain DSADS spike 0.77 → 0.81).
- **R4-A does not change what agreement costs.** At the promised limit, every left-out fit agreeing costs against one fit about what it cost VOUCH-2 (wearables -0.020 → -0.018, plant -0.090 → -0.082). At equal false blame its gain on the plant shrinks from +0.055 to +0.011: one fit gains more from the copy kind (0.368 → 0.451) than the left-out fits do (0.423 → 0.462).
- The largest block of lost faults is still the faults that no probe sees, 0.176 / 0.401 / 0.296 (wearables / plant / ICU): misplaced IMUs, the plant's slow kinds (bias, drift, gain), and in the ICU baseline wander, electrode motion, muscle noise, the PPG faults, spikes and gains, as in §5.12.
- [FLAG] **On wearables VOUCH-3's numbers depend on the CPU.** The check that every fold of this report repeats sweep r4a failed on DSADS (2 of 8 folds) and REALDISP (12 of 17); both sets ran on GitHub for the sweep and again for this report, on different runners. Cause (`caf/checks/copy_kernel.py` → `caf/results/diag4/copy_kernel.txt`; development data, the healthy recordings of DSADS persons 1 and 2): on wearables the copy search runs on float32 dot products over a person's whole recording (`copycheck._fast`), and where two stretches match almost equally well, as in a periodic movement, the CPU's matrix-product kernel decides which one is the best match; the second match, the synchronisation and the evidence follow it. With this machine's OpenBLAS kernel twice nothing changes; with the Sandybridge kernel the best match changes for 0.8% to 1.2% of windows and signals and the evidence for 1.2% to 1.3%, by at most 0.250 (the cap is 6.908). The plant searches its short runs in float64 and agreed across machines to 10⁻¹¹; PAMAP2 and the ICU ran here both times. On r4a's cuts, 19 of 513,828 case outcomes differ on DSADS and 30 of 1,033,508 on REALDISP; net right at equal false blame is 0.6712 / 0.6712 and 0.7760 / 0.7761, false blame at the limit the same: no number of the rule moves at the fourth decimal. `diag4_test.py` keeps the bit-for-bit check on the other five sets; on these two it checks the cases and those two numbers to 5·10⁻⁴ instead, and prints the difference; this report's DSADS and REALDISP rows are those of the report-4 runs. The ICU searches in float32 as the wearables do, so E1R-2's Luo and VitalDB numbers are this machine's (§10, E1R-2). The fix, ranking near ties again in float64 so that no kernel can decide, changes VOUCH-3 and waits for Pushkar's go.
- **Errors found:** the kernel dependence above, by the check that each fold repeats the sweep (§15, row 26).

### 5.14 Round 5: evidence for the wrapper and for VOUCH (written down on 2026-12-29, before any code or sweep of round 5)

> **In plain words.** Pushkar's go of 2026-12-29 ("Approve round 5"), after the chat of 2026-12-28 with Codex's two reviews. E3, VOUCH's steps around any detector, is the main contribution. First one E3 error is fixed and four test measures are corrected. Then three changes are tried on the seven development sets only, each judged by a rule fixed here. Nothing is called VOUCH-4 unless a change passes. The three locked sets, HuGaDB, LBNL and 3W are not used.

**Why** (development data; scratch checks on saved outputs, chat of 2026-12-28):
- **E3's wrapper fails by naming nobody, not by blaming the wrong sensor.** At equal false blame, VOUCH around a detector names nobody in 0.23 to 0.87 of the faults and a healthy sensor in 0.03 to 0.06. Its only evidence is the detector's own (`caf/fields/detector.py`, kind `det`), so it misses what VOUCH-3's own checks catch: replay (wrapped 0.00 to 0.67, VOUCH-3 0.97 to 0.98), signal loss (B5 and B6 0.00 to 0.03; VOUCH-3 0.91 to 0.96), spikes and clipping (B5 and B6 near 0). The stronger the detector, the smaller E3's gain (B4: +0.047, 0.000, +0.039 on DSADS, REALDISP, VTaC).
- **VOUCH-3's ICU joint relation is fitted on one row per patient** (each patient's mean features, `caf/fields/icu.py`), so its covariance is between patients; the wearable joint relation and B4 are fitted on windows, every world the same weight. VOUCH around B4 names VTaC's waveform faults far more often than VOUCH-3: ECG baseline wander 0.45 against 0.04, electrode motion 0.44 against 0.07, muscle noise 0.48 against 0.14, PPG on the forearm 0.78 against 0.22.
- **The copy kind adds its healthy evidence to every sensor's sum and lifts the limit** (§5.13, report 2: ×1.202 on multi-mode TEP). On multi-mode TEP every other kind lost against VOUCH-2 at equal false blame: bias 0.13 → 0.06, gain 0.42 → 0.25, noise 0.50 → 0.33, spike 0.60 → 0.38 (§5.13).

**Step 0a. An E3 error, fixed first** (§15, row 31). E3's wrapper gave its kind `det` the boundary rule of the between relations. That is right for B3 and B4, whose errors relate sensors, and wrong for B5 and B6, whose errors are each signal's own (an inside kind, by the file's own description; VOUCH's inside kinds may blame boundary sensors). On multi-mode TEP, 7 of 41 sensors could never be named by VOUCH around B5 or B6. Fix: the boundary rule for linear detectors only. E3's plant runs of B5 and B6 are run again inside round 5's E3 runs (their arms "alone" and "VOUCH around" unchanged otherwise); every other E3 file is unaffected (wearables and the ICU have no boundary sensors), and so is E3R (none of the three locked sets has one, §7.5).

**Step 0b. Four test corrections** (measures only; every verdict written down earlier stays as it was):
1. **E8, trust wrongly taken per world, as T4 defines it** (mean over a world's runs, then over worlds), next to the mean over runs. DSADS, REALDISP and multi-mode TEP have the same number of runs in every world, so both are equal there; VTaC: 0.108 per record against 0.104 per alarm, both above 0.10, so E8's verdict stays. `caf/exp/e8.py` keeps each run's trust lost (VTaC run again for it, nothing else changes) and `caf/exp/e8_test.py` shows both. E8R only on Pushkar's word, since it touches a locked result.
2. **Every registered test is checked for K ≥ 1/α − 1 training worlds in every fold** (`caf/checks/k_alpha.py`, run by `caf/checks/verify_plan.py`). E2's LBNL is the one that fails (K = 8 at α = 0.10).
3. **LBNL at a promise it can reach:** 0.125 (the smallest stored promise at or above 1/9), from E2's saved files, labelled as added afterwards. E2's test at measured false blame 0.10 stands.
4. **HuGaDB per unit with the authors' labels.** A gyroscope listed as healthy stays healthy in every main number (Codex: a check that uses saturation must not decide which units count against it); a label audit can only be a separate sensitivity table.

**Step 1. Arms.**

*E3 line* (`caf/exp/e3.py`, set `r5`; E3's folds and cases on E1's four sets, round 2's on PAMAP2, TEP and CinC 2015):

| Arm | What |
|---|---|
| X alone | The detector at its own threshold, and with the world-wise limit, as in E3 |
| VOUCH around X | As in E3, with step 0a |
| VOUCH around X + checks | The field's inside kinds as further parts next to `det` (wearables `inside`; ICU `inside`; plant `floor`, `shape`), in the same evidence sum, explaining set and limit |
| VOUCH around X + checks + copy | Also the copy kind |
| Checks alone; checks + copy alone | VOUCH's steps on those kinds only, no detector (controls, one per fold) |

Settings: VOUCH-3's settings of the field (`recipe.V3`) with these kinds. B3 and B4 on all seven sets (every fit agrees; ICU split); B5 and B6 on DSADS, REALDISP, multi-mode TEP, PAMAP2 and TEP (the ICU benches keep no raw samples), with E1's 4 groups, and, as E3 did for `det`, every part's scales from the errors of each fit's own worlds (T1 was not proved for them in E3 either). On E1's four sets the arms "alone" and "VOUCH around" must repeat E3's files exactly (except B5 and B6 around the detector on the plant, step 0a).

*VOUCH line* (`caf/exp/dev2.py`, set `r5`, on VOUCH-3):

| Arm | Where | What |
|---|---|---|
| V3 check | all | VOUCH-3 again; must repeat sweep r4a's "R4A copy" on every fold (on wearables up to the CPU effect of §5.13) |
| R5J joint windows | ICU | The joint relation fitted on windows, every patient the same total weight, as the wearable joint relation and B4, instead of one row per patient |
| R5C copy branch | all | The copy kind as a branch of its own: score = the larger of (evidence added over the other parts) and (evidence added over the copy parts), instead of one sum |
| R5J+R5C | ICU | Both |

Every arm is a fixed score of the fit's own worlds and the limit is unchanged, so T1 holds as before for the linear detectors and for VOUCH.

**Rules, fixed now.**

*E3 line.* G(A, X, d) = net right at equal measured false blame = the promise (E3's cases: one broken sensor, medium and large faults, stuck left out) of arm A around detector X on set d, minus that of "VOUCH around X" on d.
1. An arm A (+ checks, or + checks + copy) is kept as E3's wrapper if (i) the mean over the four detectors (each the same weight) of the mean of G over each detector's sets (each the same weight) is at least +0.010; (ii) no detector's mean G is below −0.020; (iii) at the promised limit its measured false blame is not above the promise beyond its 95% interval (10,000 resamples of worlds) on any set; (iv) the detector still adds something: for at least 3 of the 4 detectors, A's net right at equal false blame minus that of its control (checks alone, or checks + copy alone), averaged over the detector's sets, is above 0; (v) (i) recomputed without replay faults is at least 0.
2. If both arms pass, the one with the larger mean in (i) is kept; within 0.005 of each other, the simpler one (+ checks).
3. If neither passes, E3's wrapper stays as it is.

*VOUCH line.* Rules 1 and 3 to 7 of §5.11 unchanged, with VOUCH-3 as the reference in place of VOUCH-2; R5J exists only in the ICU and is judged on CinC and VTaC (rule 5). Added: (8) the chosen recipe's D̄ without replay faults is not below VOUCH-2's (r4a's "V2 check", the same folds). If nothing is kept, VOUCH-3 stays.

*Both.* A kept change gets a name (VOUCH-4, E3's wrapper 2) only after this rule; then Pushkar decides whether and where to confirm it (a fifth use of the locked sets, or 3W, with its definitions written first). Until then E3, E3R, E8 and E8R describe VOUCH-3 and E3's wrapper as they ran.

**Reported, not part of the rules:** per fault kind, with and without replay; false blame and the height of the limit at the promise against E3 and VOUCH-3; on the plant, faults of the 7 boundary sensors named or not; E3's corrected plant rows (B5 and B6) as E3's card update; time per fold.

**Where:** B3 and B4 and the VOUCH line on GitHub (`dev2.yml`, what = `e3r5linear` and `r5`); B5 and B6 here on the RTX 4060. Scoring: `caf/exp/e3_r5_test.py` and `caf/exp/r5_select.py`. All defaults of `caf/core.py`, `caf/fields/` and `caf/fields/detector.py` keep VOUCH-3 and E3 bit for bit (tests).

**Forecast (Claude, written before the run):** + checks + copy passes the E3 line (mean G +0.03 to +0.08, largest for B5 and B6 and on the plant; smallest for B4 on REALDISP); + checks alone passes too but gains less; (iv) holds for B3 and B4, and is at risk for B6, whose own evidence is weak. R5J gains on VTaC (+0.02 to +0.06) and little on CinC; R5C recovers part of the plant's non-replay loss and costs a little replay at the limit; whether either clears the +0.010 of rule 1 is a coin toss.

**Run card round 5** (2026-12-29 and 30; development data only)

- **Commands and where:** `e3.py <set> linear --r5` for B3 and B4 on GitHub (`dev2.yml`, what = `e3r5linear`) and here (PAMAP2, TEP, CinC, VTaC); `e3.py <set> learned --r5` for B5 and B6 here on the RTX 4060; `dev2.py r5` for the VOUCH line on GitHub. Scoring: `caf/exp/e3_r5_test.py` → `caf/results/e3/e3_r5.txt`, `caf/exp/r5_select.py` → `caf/results/dev2/r5_select.txt`; the kernel check `caf/checks/plant_kernel.py` → `caf/results/e3/plant_kernel.txt`.
- **Folds:** all present: DSADS 8 + 8, REALDISP 17 + 17, VTaC 1, multi-mode TEP 25 + 25, PAMAP2 8 + 8, TEP 5 + 5, CinC 5 (linear + learned; the ICU has no learned detectors). Every fold has E1's cases (round 2's on PAMAP2, TEP and CinC).
- **Time per fold here:** B5 and B6 on multi-mode TEP about 38 min, REALDISP about 34 min (two at a time), DSADS about 11 min, PAMAP2 about 9 min; TEP linear 60 min alone (about 2 h two at a time), TEP learned 32 min alone.
- **Memory crashes:** four, all with two large folds at once (REALDISP learned and TEP linear on 29 Dec; TEP linear fold 3 and TEP learned fold 1 on 30 Dec), each `_ArrayMemoryError` with nothing written for the fold. The lost folds were run again alone, and `e3.py` skips every fold whose file exists, so no fold ran twice to completion (§15, row 33). TEP runs here only: Harvard Dataverse answers GitHub's runners with 403.
- **Warnings (rule 20):** only E1's known one for missing ICU channels (`caf/fields/icu.py`).

**E3 line (rule fixed in this section).** G = arm minus "VOUCH around X", net right at equal false blame = the promise; control = the same kinds with no detector.

| Arm | (i) mean G (≥ +0.010) | per detector B3 / B4 / B5 / B6 | (ii) worst (≥ −0.020) | (iii) false blame | (iv) adds to the control, 3 of 4 needed | (v) without replay (≥ 0) | Kept |
|---|---|---|---|---|---|---|---|
| + checks | +0.1660 | +0.071 / +0.064 / +0.212 / +0.318 | +0.0636 | yes | **2 of 4** (B3 +0.074, B4 +0.084, B5 −0.082, B6 −0.017) | +0.1878 | no |
| + checks + copy | +0.2101 | +0.114 / +0.099 / +0.256 / +0.371 | +0.0991 | yes | **2 of 4** (B3 +0.118, B4 +0.119, B5 −0.086, B6 −0.012) | +0.1439 | no |

**Neither arm passes; E3's wrapper stays as it is (rule 3).** Controls, net right at equal false blame: checks alone 0.481 (DSADS), 0.519 (REALDISP), 0.506 (VTaC), 0.393 (multi-mode TEP), 0.570 (PAMAP2), 0.407 (TEP), 0.413 (CinC); checks + copy alone 0.518, 0.586, 0.320, 0.435, 0.606, 0.468, 0.361.

**E3 with step 0a** (its test of §10, from these files): **PASS, 4 of 4** (needs 3). Mean gain of VOUCH around the detector over the detector alone: B3 +0.115, B4 +0.061, B5 +0.057, B6 +0.058; false blame at the limit within the promise on every set. On multi-mode TEP the fix changes B5's gain from +0.063 to +0.049 and B6's from +0.072 to +0.076 (§10, E3).

**Boundary sensors (reported):** on multi-mode TEP, large single faults of the 7 boundary sensors, net right at the promised limit, VOUCH around B5 0.063 (E3's file before step 0a: 0.000), around B6 0.042 (0.000); the other 34 sensors 0.018 and 0.017.

**VOUCH line (rules of §5.11 with VOUCH-3 as the reference, and rule 8).** V3 check repeats r4a's "R4A copy" on every fold of PAMAP2, TEP, multi-mode TEP, CinC and VTaC; on DSADS (3 of 8) and REALDISP (7 of 17) folds differ by the CPU kernel of §5.13 (counted, not a stop).

| Change | Gain over VOUCH-3 (rule 1, ≥ +0.010) | Rule 4 (leave one set out) | Rule 8 (D̄ without replay ≥ VOUCH-2's +0.0889) | Kept |
|---|---|---|---|---|
| R5J joint windows (ICU) | +0.0056 (CinC +0.000, VTaC +0.011) | – | – | no |
| R5C copy branch | +0.0168 (worst field +0.0104) | 7 of 7 | **+0.0701, no** | no |

**VOUCH-3 stays.** Against the best baseline, mean over the seven sets: VOUCH-2 +0.0812, VOUCH-3 +0.1186, R5C +0.1354; ICU, R5J+R5C: CinC +0.079, VTaC +0.090 (VOUCH-3 +0.071, +0.049). Limit at the promise of R5C over VOUCH-3's: 0.850 (multi-mode TEP) to 0.996 (DSADS).

**Step 0b (measures only):** (1) E8, VTaC trust wrongly taken per world, as T4: 0.1082 over 71 worlds (per run 0.1035); both above 0.10, E8's verdict stays; on DSADS, REALDISP and multi-mode TEP equal to the mean over runs (`caf/results/e8/e8.txt`). (2) `caf/checks/k_alpha.py`: every registered test has K ≥ 1/α − 1 except E2's LBNL (K = 8 at α = 0.10). (3) LBNL at the promise 0.125, added afterwards: VOUCH false blame 0.047, right 0.001; of the others only B7 names the biased sensor often (right 0.138, at false blame 0.241) (`caf/results/e2/e2_lbnl_0125.txt`). (4) HuGaDB per unit with the authors' labels: VOUCH names a corrupted gyroscope in 0.002 of the unit cases and a listed-healthy one in 0.034 (`caf/results/e2/e2.txt`).

**Forecast against result.** Forecast: + checks + copy passes with mean G +0.03 to +0.08; (iv) at risk for B6. Result: mean G far larger (+0.21), but (iv) fails for B5 and B6 alike, so neither arm passes. R5J on VTaC: forecast +0.02 to +0.06, result +0.011. R5C cleared rule 1 (+0.017) and failed rule 8.

- [FLAG] **For B5 and B6 the checks do the work.** With the field's checks inside the wrapper, B5 and B6 lose 0.082 and 0.017 (+ checks) against the checks with no detector at all. Their gains G (+0.21 to +0.37) are VOUCH's checks finding the faults the detectors miss (signal loss, spikes, clipping, replay), not the detectors helping. The paper may claim that VOUCH's steps improve any detector (E3, E3R), not that a weak learned detector adds to VOUCH's own checks.
- [FLAG] **B3 and B4 do add** (+0.074 to +0.119 over the control), so for linear detectors the wrapper with checks is better than either part. Rule (iv) asked for 3 of 4 detectors, so this does not change E3; it is reported.
- [FLAG] **CinC: + checks + copy around B4 has false blame at the limit 0.126 [0.088, 0.167] at the promise 0.125** (around B3 0.116). Within the rule (the interval reaches below the promise) but at the edge; the copy kind costs false blame in the ICU, as for R5C on VTaC (+0.022).
- [FLAG] **Added to the scorer after the run (deviation):** on multi-mode TEP, E3's linear arms are not repeated bit for bit on 9 of 25 folds, because GitHub's runners differ in their BLAS kernel (Haswell or SkylakeX). `e3_r5_test.py` now accepts, for sets run on GitHub both times, the same cases and both rule numbers within 5e-4, as §5.13 did, and prints them: VOUCH around B3 +0.00000, around B4 +0.00003. `plant_kernel.py` compares three GitHub runs of the 25 folds: E3's (52028821093), round 5's (52481938250) and a third kept apart (52515843340): at most two outcomes per fold in three runs, and round 5's code repeats E3's file wherever the runner's kernel matches.

**Errors found:** none in a number. The scorer's last line read "none: E3's wrapper stays as it is is kept"; its wording was corrected and the test run again (no number changes).

**Next:** stop for review with Pushkar. VOUCH-3 and E3's wrapper stay; E3, E3R, E8 and E8R describe them as they ran.

---

## 6. Theory

> **In plain words.** Four statements. (1) We can promise how often a new world fools us. (2) A big fault can be named exactly when no other sensor leaves the same pattern. (3) If real changes sometimes look exactly like a fault, no method on earth can catch all such faults without false blame. (4) The same promise works for trust.

| # | Statement | New? | Checked |
|---|---|---|---|
| T1 | P(a healthy sensor is blamed in a new run of a new world) ≤ α, if α ≥ 1/(K+1) | Known mathematics; the two-layer version with "every fit agrees" is a short proof of ours | Simulation |
| T2 | A large fault is named if and only if no other set of the same size leaves the same pattern | Known for PCA (Dunia & Qin 1998, Alcala & Qin 2009); extended to our score and to sets | 0 failures in 4,000 random cases |
| T3 | Hit rate ≤ α/π for faults that look like real changes seen in a share π of worlds | Elementary; we have not seen it stated for this problem | Best possible test reaches it (0.495 vs 0.500) |
| T4 | Average trust wrongly taken from healthy sensors in a new world ≤ α | Conformal risk control; our part is that fast-fall, slow-return trust keeps it valid | Simulation |

### 6.1 T1: the promise

**Setting.** Training worlds 1..K and the new world K+1 are exchangeable; runs inside a world are exchangeable; the fitting procedure treats all worlds alike. V_ka is the peak score of healthy run a of world k under the fit without k. World k has n_k runs.

`c = smallest value with  Σ_k Σ_a 1{V_ka > c} / ((K+1) n_k) + 1/(K+1) <= α`

A new run is blamed only if its peak exceeds c under **every** left-out fit.

**Claim.** P(false blame) ≤ α. This needs α ≥ 1/(K+1); with fewer worlds, c is infinite and nobody is ever blamed.

**Proof.** For worlds i ≠ j let V_ia^j be the peak of run a of world i under the fit without i and j. So V_ia^(K+1) is the calibration score of run (i,a), and V_(K+1)b^j, j = 1..K, are the K scores of a new run b. Give every run of world j the weight 1/((K+1) n_j). Call run (i,a) *strange* if the runs (j,b), j ≠ i, with V_jb^i < min_l V_ia^l have total weight at least 1 − α. By the definition of c, a new run that is blamed is strange.
Take the strange run (i\*,a\*) with the smallest min_l V_(i\*a\*)^l. Every strange run (j,b) with j ≠ i\* satisfies V_jb^(i\*) ≥ min_l V_jb^l ≥ min_l V_(i\*a\*)^l, so it is not counted for (i\*,a\*). World i\* itself is not counted either. Hence 1 − α ≤ 1 − weight(all strange runs), so the strange runs weigh at most α. Because worlds and runs are exchangeable, the new run is strange with probability at most α. ∎

**Remarks.**
- Comparing at each moment (all fits above c at the same time) is stricter than comparing peaks, so the promise also covers a stream watched continuously.
- With a split, the fit does not depend on the calibration worlds and the standard argument applies with K = number of calibration worlds (Lee et al. 2023).
- Using one fit on all worlds has no such proof: Barber et al. (2021) show that it can fail. Their corrected version (jackknife+) is proved only at 2α. Their version in which every fit must agree (Theorem 3) is proved at α and is known to be cautious, which is the price we saw in §5.4.
- **Why every fit agreeing is careful, and why that cannot be mended online** (round 4, §5.13). Add the new run as world 0 and let R_ij be the peak of world i under the fit trained without i and j. The new run is blamed on A_0 = min over k ≥ 1 of R_0k. The exact counterpart of world k is A_k = min over j ≠ k of R_kj, and the A's are exchangeable; we compare instead with R_k0 ≥ A_k, which is valid but larger, so the limit is careful (TEP at the limit: net right 0.265 when every fit agrees, 0.362 with one fit, which has no proof; §5.12). The other terms R_kj, j ≥ 1, come from fits trained on the new run, which need its future and would learn its fault. Leaving the new run out of them as well (fits without k, j and the new run, Codex's suggestion) breaks exchangeability, so a proof would need a stability assumption (Barber et al. 2021, §5). Not pursued.
- **The promise covers runs where every sensor is healthy.** Naming the wrong sensor while another one is broken is not covered. We report it separately ("wrong"); on TEP it was 0.8% of faults.
- Normal running is always part of the fit, so it does not count as a world.
- The promise is an average over new worlds. It does not hold for every single alarm type. On CinC development data, 25% of true asystoles got a false blame at α = 0.10 (n = 22).

**Smallest α per dataset** (leave one world out, so K = worlds − 1):

| Worlds | 8 people | 17 people | 40 wells | 16 training plant faults | 1,808 ICU records (half for c) |
|---|---|---|---|---|---|
| Smallest α | 0.125 | 0.059 | 0.025 | 0.059 | 0.001 |

### 6.2 T2: which faults can be named

Let `q = a u + n` with u in S_A, |u| = 1, a > 0 the size of the fault, and |n| ≤ ρ ≤ τ the healthy part. Let θ be the smallest distance from u to S_A' over all other sets A' of the same size.

**Claim.** If `a > ((1 + ρ) c + ρ) / θ`, then B_A > c and every other set of that size scores 0. If θ = 0, another set can produce exactly the same errors, so no rule that sees only these relations can tell them apart; VOUCH then gives B_A ≤ ρ for any fault size.

**Proof.** e_A ≤ ρ ≤ τ, so the gate is open. For any other set, e_A' ≥ aθ − ρ, so e_next ≥ aθ − ρ and B_A = e_next / (1 + e_A) ≥ (aθ − ρ)/(1 + ρ) > c. Only the set with the smallest leftover scores, and e_A' > e_A, so every other set scores 0. If θ = 0, then e_next ≤ ρ, so B_A ≤ ρ. ∎

**What it means.** A pair is reached only if no single sensor explains the errors, or (recheck) if the best one still leaves more than τ, so both faults must be clearly visible. A change that leaves every small set with a leftover above τ, and where no set explains at least twice as well as the next one, is never blamed; that is the repair of the old score. The clear gate gives up a part of this: a set that explains far better than all others can be blamed although its leftover is above τ. T1 is not touched, because the limit is set on the whole procedure.

### 6.3 T3: a ceiling for every method

Suppose a share π of worlds contains a real change whose data have the same law as a certain fault. Then every method with false blame ≤ α catches that fault with probability at most α/π.

**Proof.** The method cannot see the difference, so it blames with the same probability h in both cases. False blame is at least π h. Hence h ≤ α/π. ∎

If the two laws differ by total variation ε, the bound is α/π + ε. More training worlds do not help; other kinds of information do (a boundary list, an inside check, an extra sensor). On TEP, faults 6, 17 and 18 are real changes that a single sensor sees, which is why the first version of the method caught almost nothing.

### 6.4 T4: the promise for trust

L_k(c) = the trust lost by the worst healthy sensor, averaged over time and over the runs of world k, when the limit is c. It lies in [0, 1].

**(a) L_k never grows when c grows.** The target u is non-decreasing in c. The update r' = r + η(u − r), with one η in (0, 1] for falling and another for rising, is non-decreasing in both r and u: it is linear with slopes 1 − η and η on each side of r = u, and continuous there. So r(t) is non-decreasing in c at every t.

**(b) Claim.** Let c_r be the smallest c with `(Σ_k L_k(c) + 1) / (K+1) <= α`, where L_k uses the fit without k, and score the new world with the smallest of its K scores. Then E[L_new] ≤ α.

**Proof.** Let L_i^j be the loss of world i under the fit without i and j, and c_j the limit we would compute if world j were the new one. Let j\* have the smallest c_j. For every other j, using the smallest score and then (a), the loss of j as new world is at most L_j^(j\*)(c_j) ≤ L_j^(j\*)(c_(j\*)). World j\* itself loses at most 1. So the K+1 losses sum to at most Σ_(j≠j\*) L_j^(j\*)(c_(j\*)) + 1 ≤ α(K+1). Worlds are exchangeable, so the average loss is at most α. ∎

E0 and E8 compute trust exactly this way: from the smallest of the K scores. Until 2026-12-21, E0 used one fit on all training worlds, which this claim does not cover (§15, row 15); that version stays in the tables as a comparison.

### 6.5 Checks in simulation

`caf/exp/pre/theory.py`, output `caf/results/pre/theory.txt`. These become unit tests in Stage 1.

| What | Result |
|---|---|
| T1, healthy runs blamed, α = 0.10, K = 16 / 40 | one fit 0.049 / 0.086; every fit agrees 0.037 / 0.073 |
| T1, shaky fits (2 rows per world, 17 coefficients, K = 9, α = 0.20) | one fit 0.194; every fit agrees 0.029, at the price of hits (0.79 to 0.55) |
| T2, named when the size bound is met, scored by the method's own code (`core.Part.raw`, ratio score, clear gate) | 4,000 of 4,000; two sensors with the same pattern score at most 0.500 (bound ρ = 1) |
| T3, best possible test vs ceiling | 0.495 / 0.500, 0.166 / 0.167, 0.199 / 0.200 |
| T4, trust wrongly taken, α = 0.10, K = 9 / 17 | 0.012 / 0.055 |

---

## 7. Datasets and faults

> **In plain words.** We build on three datasets we already know, then test once on new ones. Wherever possible the faults are real or were made by other people. When we add faults ourselves, every formula comes from a published paper, and so do the sizes. Only two durations and the line between small and medium are ours.

### 7.1 Which data for what

| Field | Build on (already used) | Fresh, must | Fresh, should |
|---|---|---|---|
| Wearables | PAMAP2 | **DSADS**, **HuGaDB** | **REALDISP** |
| ICU | CinC 2015 | **VTaC** | |
| Plant | TEP (Rieth) | **Multi-mode TEP**, **LBNL air handler** | **3W oil wells** |

| Question | Data |
|---|---|
| Names added faults in unseen worlds (E1) | DSADS, REALDISP, VTaC, multi-mode TEP |
| Names faults we did not make (E2) | HuGaDB (real), REALDISP (real), LBNL (added by its authors), 3W (real frozen sensors) |
| Stays quiet when the world changes | VTaC true alarms, multi-mode TEP, LBNL equipment faults, 3W real well events |
| Dynamic weights help the task (E8) | DSADS, REALDISP, VTaC, multi-mode TEP |

### 7.2 Dataset cards

Facts were read at the source on 2026-12-19/20. "Check" = open question, to settle before the freeze.

**Wearables**

| | PAMAP2 (development) | DSADS | HuGaDB v1 | REALDISP |
|---|---|---|---|---|
| People | 8 (a ninth did one activity) | 8 | 18 | 17 |
| Sensors | 3 IMUs | 5 IMUs | 6 IMUs, 2 muscle sensors | 9 IMUs |
| Activities | 12 | 19 | 12 | 33 |
| Real sensor trouble | Missing packets | None known | **Broken gyroscopes, listed per file by the authors** | **Sensors placed by the user, and placed wrong on purpose** |
| Role | Build, tune | E1, E8 | E2 | E2, E1, E7 |
| Smallest promise | 0.125 | 0.125 | none (see below) | 0.059 |
| Licence | UCI (check) | CC BY 4.0 | **No licence stated** | CC BY 4.0 |
| Download | have it | 163 MB | 163 MB | 2.5 GB |
| Sampling, range | 100 Hz | 25 Hz; wrists ±5 g, other units ±18 g, ±1200°/s | 56.35 Hz on average; ±2 g, ±2000°/s | 50 Hz |
| Check | | | Ask the authors about use and licence | Settled: 17 people placed 3 of 9 units themselves; subjects 2, 5 and 15 had 4 to 7 units moved. **The files do not say which units** |

- **[FLAG] HuGaDB has little clean data.** Counted from the archive's file list and the authors' table: of 635 recordings, 170 have six healthy gyroscopes, 182 have one to five broken ones, 283 have all six broken. Only five people (1, 2, 6, 8, 10) have more than 4 MB of clean text. So HuGaDB is a **test of naming real faults**, not a place to claim a promise.
- Broken gyroscopes per mixed file: one in 28 files, two in 43, three in 77, four in 5, five in 29. With sets of up to three sensors, 148 of the 182 files can be named in principle. Four or more must end as "can't tell". The fault itself: the signal was amplified ten times and clipped. One cell of the authors' table is empty (`sitting_05_01`, right thigh): that sensor is never scored.
- **[FLAG] REALDISP cannot score naming of real displacement.** Manual, file names and paper (Banos 2014) give the number of moved units, not which ones; the positions were only filmed. It can show whether the method reacts at all, not whether the right unit is named.
- With DSADS and PAMAP2, seven training people allow no promise below 0.125. REALDISP is the stronger wearable set and should not be cut lightly.

**ICU**

| | CinC 2015 (development) | VTaC 1.1 |
|---|---|---|
| Alarms | 750 public: 294 true, 456 false | 5,037: 1,441 true, 3,596 false |
| Records | 750, no patient IDs | 2,260 (777 with a true alarm); official split 1,808 / 226 / 226, no record in two parts |
| Channels | 2 ECG + blood pressure and/or PPG, 250 Hz | At least 2 ECG + PPG and/or blood pressure, 250 Hz |
| Alarm types | 5 | Ventricular tachycardia only |
| Labels | True / false alarm by experts | True / false alarm by at least two annotators |
| Licence | Open access | CC BY-SA 4.0, open access |
| Download | have it | about 4 GB for the annotated part (estimate) |
| Check | | Whether two records can share a patient; overlap with the CinC 2015 hospitals |

- **[FLAG]** Neither set says *which channel* was bad. Naming can only be scored on added faults. On real false alarms we report the blame rate next to the rate on true alarms, as a sign of use, not as accuracy.

**Plant**

| | TEP, Rieth (development) | Multi-mode TEP, Reinartz 2021 | LBNL air handler (SDAHU) | 3W 2.0.0 oil wells |
|---|---|---|---|---|
| Real or simulated | Simulated | Simulated | Simulated | **Real** (plus simulated parts we do not use) |
| World changes | 20 process faults | 28 process faults in 6 operating modes | 12 equipment-fault cases: valve leaking (4), valve stuck (4), damper stuck (4) | 9 kinds of real well events |
| Amount | 500 runs per fault, 50 used | Up to 500 runs per fault; we take a few runs each | One year per case, every minute, 30 signals | 1,119 real recordings from 40 wells (counted in the files on 2026-12-22; 42 was wrong), every second |
| Sensor trouble | Added by us | Added by us | **8 sensor-bias cases added by its authors**: outdoor and supply air temperature, ±2 and ±4 °C | Over the whole set 9.8% of signals are frozen and 65.9% missing |
| Does a broken sensor act on the plant? | No | No | **Yes**: the valve is controlled on the biased supply-air reading | Yes, it is a real plant |
| Counts as fresh | no | Modes 2 to 6, and faults 21 to 28 | all | all |
| Licence | Harvard Dataverse | CC0 | CC BY 4.0 | CC BY 4.0 |
| Download | have it | about 3 GB by reading parts of six 24 GB files | 608 MB | 1.7 GB |
| Check | | Which runs trip and repeat their last value (§15) | Boundary rule for outdoor air temperature | Which wells have at least 3 working sensors |

- TEP (Rieth): hours after a plant trip are dropped. Faults 6, 12, 13 and 18 have them.
- LBNL has only three kinds of equipment faults, so we measure false blame there and promise nothing. Its outdoor-air flow (`OA_CFM`) holds one constant for the whole healthy year, so it is not a live reading and is left out: 12 sensors remain. Only hours with the fan running count.
- Multi-mode TEP: same 3-minute step as TEP, 100 hours per run, the process fault starts at hour 30.
- 3W is the only **real** plant data in the project. It answers the attack "your industrial data are simulated" for the false-blame side. Faults are still added by us, except frozen signals.

### 7.3 Added faults: published formulas only

**Model.** y = x + f on the broken sensors (Dunia & Qin 1998). x = healthy reading, y = broken reading, σ = that sensor's SD in healthy training data, t0 = start of the fault.

| # | Fault | Formula | Formula from | Sizes | Sizes from |
|---|---|---|---|---|---|
| F1 | Bias | y = x + δ | Balaban 2009; SensorFault-Bench Def. 3 | δ = ±(1–4)σ small, ±(4–7)σ medium, ±(7–10)σ large, uniform inside the band | NASA ProDiMES (Simon 2010) |
| F2 | Drift | y = x + δ min((t − t0)/T, 1) | Balaban 2009; "rapid" fault in ProDiMES | Final δ as in F1; T = 8 h plant, 60 s wearables | ProDiMES; T is ours |
| F3 | Gain | y = μ + a (x − μ) | Balaban 2009; SensorFault-Bench Def. 4 | a in [0.25, 1) or (1, 2] | SensorFault-Bench, Tables 8 and 10 |
| F4 | Noise | y = x + N(0, (kσ)²) | Sharma 2010; SensorFault-Bench Def. 5 | k = 0.5, 1.5, 3 | Sharma 2010 |
| F5 | Stuck | y = x(t0) | Sharma 2010; SensorFault-Bench Def. 9; DSN 2024 "freeze" | to the end of the fault | same |
| F6 | Spikes | y = x ± h at one random moment per window | SensorFault-Bench Def. 6 | h up to 7.5σ | SensorFault-Bench |
| F7 | Clipping | y = min(max(x, μ − bσ), μ + bσ) | Brandt 2025; SensorFault-Bench "trimming" | b from 1 to 3 | same |
| F8 | Loss of signal | y = 0 + small noise | Balaban 2009; DSN 2024 "zeros" | | |
| F9 | Replay | y(t) = x(t − Δ) | Mo & Sinopoli 2009 | Δ at least 60 s | Δ is ours |
| F10 | Misplaced IMU | y = R(θ) x for acceleration and rotation | Sagha 2013 | θ = 10° to 60°, random axis | Sagha 2013 |
| F11 | ECG noise | Real recorded noise added at a chosen signal-to-noise ratio | Moody 1984, MIT-BIH Noise Stress Test data | 12, 6 and 0 dB | Moody 1984 |
| F12 | Blood-pressure artifacts | Six models: rise to maximum (200 ± 10 mmHg, tanh curve), fall to minimum, shrinking pulse, square waves (5 to 20 s), noise at 1.5 to 18 Hz, impulse | Li, Mark & Clifford 2009, with their public Matlab code | as published | same |
| F13 | PPG artifacts | White noise shaped to a spectral slope, scaled to the pulse; four types | Paliakaitė 2021 | table below | same |

**F13 parameters** (read from Figs. 7 to 9 of the paper, day-time):

| Type | Mean length (s) | Slope (dB/decade), mean ± SD | Size relative to the pulse, gamma(shape, rate), mean |
|---|---|---|---|
| Device displacement | 10.0 (rate 0.10) | −32.34 ± 6.03 | (0.88, 0.04), 22.0 |
| Forearm motion | 4.5 (0.22) | −29.39 ± 5.71 | (1.44, 0.31), 4.65 |
| Hand motion | 5.6 (0.18) | −25.45 ± 4.13 | (1.40, 0.45), 3.11 |
| Poor contact | 5.9 (0.17) | −18.12 ± 4.10 | (2.01, 1.24), 1.62 |

**[FLAG]** F13 was measured at the wrist of people in rehabilitation. ICU sensors sit on the finger. We use it because it is the published model, and say so.

**Rules for adding faults.**
1. **Parameters are drawn at random** from the ranges above. Seeds and every fault are logged.
2. **Where.** On an IMU a fault hits the accelerometer, the gyroscope, or both, one third each (the three targets of the DSN 2024 study).
3. **When.** Half of the faults start in a calm stretch, half while the world is really changing.
4. **Placebo.** Every faulty run is also scored without its fault. Credit earned there is subtracted.
5. **Two broken sensors.** Same menu, drawn separately, same start or the second one later. One fifth of the runs.
6. **Headline numbers** use medium and large sizes and leave stuck faults out of the average; everything is also shown per fault and per size. Medium and large means: F1 and F2 from 4σ, F3 with a ≤ 0.5 or a ≥ 1.5, F4 with k ≥ 1.5, F6 from 4σ, F7 with b ≤ 2, F10 from 30°, F11 at 6 dB or worse, and all of F8, F9, F12, F13.
7. **Check against the original.** F1, F3 to F7 must give the same output as SensorFault-Bench's public operators on the same input (for noise: the same distribution) (E0).
8. Our two old inventions (swap with another patient, plausible "mimic" segment) move to a stress test in the supplement.
9. **A fault must respect how the sensor reports.** 19 of the 41 plant sensors are analysers that update every 6 or 15 minutes and hold their value in between. The fault is added to their own readings, which are then held as before. Added at every sample, it would leave a fingerprint that no real fault has (§10, E0, error 3).

**What added faults cannot show.** They are added to recorded signals, so a controller never reacts to them. LBNL and the real faults cover that.

### 7.4 Before a fresh dataset is opened

1. Write down: worlds, runs, relations, window lengths, boundary sensors, fault menu, seeds.
2. Write the loader using only documentation, file names, column names and one healthy training file.
3. Freeze (§13). Then run once. No second run because a number looks bad.

**Written down on 2026-12-20, before anything was opened** (loaders: `caf/data/fresh.py`; they refuse every file except one healthy example per dataset until the tag `freeze-1` exists):

| | DSADS | REALDISP | VTaC | Multi-mode TEP | HuGaDB | LBNL |
|---|---|---|---|---|---|---|
| World | Person (8) | Person (17), ideal placement | Patient record with a true alarm (777) | Process fault inside one mode (28 in each of modes 2 to 6) | Person | Equipment-fault case (12) |
| Run | Two minutes: 48 windows | Same | One alarm | 24 h after the process fault | One recording | One day |
| Window | 2.56 s (64 samples) | 2.56 s (128) | 16 s before the alarm | 1 h (20 samples) | 2.56 s (144) | 1 h (60 samples), fan running |
| Test split | Leave one person out | Leave one person out | Official test part; training and validation parts set the limit | Five folds over the 28 faults, one model per mode; faults 1 to 28 in order, every fifth | Files with one to five listed gyroscopes; learned on the 170 clean files of the other people | Leave one kind of equipment fault out |
| Sensors | 5 | 9 | 4: first two ECG leads in the file, pressure, finger pulse | 41 | 6 | 12 |
| Boundary sensors | none | none | none | Same 7 as TEP | none | none |
| Added faults | §7.3, wearable menu | Same | §7.3, ICU menu | §7.3, general menu | none, real ones | none, the authors' 8 bias cases |
| Promise | 0.125 | 0.10 | 0.10 | 0.10 | none | none |

- **Relations:** wearables and ICU use between, inside and joint (§5.1); plants use between and inside.
- **Runs per fault in multi-mode TEP:** the first 12 stored runs teach, the next 4 test. Normal running = hours 5 to 29 of the same files, before the fault starts.
- **Damaged runs in multi-mode TEP:** the published mode 2 file has spots filled with zeros, although its checksum matches. Skipped so far: run 8 of fault 17, runs 11 and 17 of fault 18, runs 2, 4, 5, 16 and 18 of fault 28. A run that cannot be opened, or that holds a row of zeros only, is skipped and the next readable run in order takes its place. This looks at damage only, never at a score. The loader stops if such a row is left.
- **One slip:** on 2026-12-20 the 448 stored runs of mode 1 were scanned for rows of zeros, missing values and time jumps (none found), although the rule allows one file. Only counts were looked at, and mode 1 is not among the tested modes 2 to 6. Modes 2 to 6 were not scanned.
- **LBNL outdoor temperature is not a boundary sensor:** the mixed-air temperature depends on it, so other readings can confirm or deny it.
- **Intervals for multi-mode TEP** resample the 28 faults, not the 140 pairs of fault and mode, because the same fault in two modes is not independent.
- **Seed:** 0 everywhere, as in E0.

**Written down on 2026-12-22, after the freeze and before any fresh data were scored** (from `caf/checks/fresh_open.py`, which opened all 7,034 data files and looked at shapes, missing values and units only; output `caf/results/stage2/open_check.txt`):

- **Multi-mode TEP:** all 168 files sound (no rows of zeros, gaps or time jumps). 128 of 2,688 stored runs end before hour 60 because the plant tripped; the loader already cuts them. Mode 1 is used for the pipeline test only (`caf/exp/stage2_smoke.py`, output `caf/results/stage2/smoke_mode1.txt`), never for a result. That test ran VOUCH, B1 to B4 on all five folds and B5 to B7 on one, without a crash; every method gave outcomes for all 28 faults and 112 clean runs. Bench: `caf/bench_fresh.py`, same protocol as the TEP bench of E0 (sensor faults start 4, 8 or 12 h after the process fault, horizon 8 h, two large single faults, one small, one pair per sensor and run). Signals constant in normal running (three control signals) are centred, not scaled.
- **HuGaDB:** 635 recordings (the archive's `ReadMe.txt` is not one). The accelerometers reach only 2 g, so feet clip during running and walking in many files; that is the device, not a fault, and it happens in the training files too. In three bicycling files of person 01 (`bicycling_01_13`, `_17`, `_18`) the right-foot accelerometer sits at full scale on all three axes for 67 to 97% of the samples: a broken accelerometer that the authors' table, which covers gyroscopes only, lists as healthy. **These three files are left out of E2 everywhere** (training and test) and reported apart. Label table as in §7.2: 28 / 43 / 77 / 5 / 29 / 283 files with 1 to 6 corrupted gyroscopes, 170 healthy files.
- **REALDISP:** 46 recordings: 17 ideal, 17 self-placed, 12 mutual. Three are zero in every sample (`subject6_self`, `subject13_self`, `subject15_mutual4`) and are left out of E2. All 17 ideal recordings are sound.
- **LBNL:** 21 cases, no missing values, fan running 53% of the time. `damper_stuck_100` covers 214 days, the others 365; it is used as it is.
- **3W:** 1,119 real recordings from 40 wells, 27 columns, 60% of the cells missing (as documented). No change to §7.2 except the count of wells.
- **VTaC:** 5,037 alarms, 1,441 true alarms from 777 records, as in §7.4. Arterial pressure is present in 36% of the alarms, finger pulse in 93%; a missing channel is never blamed and never scored.
- **DSADS:** 8 people, 19 activities each, no missing values, median acceleration 9.80 to 9.85 m/s² on every unit.

**Found during the E1 run on 2026-12-22 (a bug in our bench, found by a crash, not by a score):** in mode 4 of multi-mode TEP, process fault 7 trips the plant within the first hour in all 16 runs, so it leaves no window to learn from or to judge (window h counts only if h is below the hours before the trip). The bench kept it as a training world. Its empty data gave NaN second moments, so the between relations of VOUCH and B1 to B4 were NaN in the four mode-4 folds that trained on it (every between error of those folds was NaN); the learned baselines stopped on it. Fix: a fault none of whose 12 training runs lasts 2 h is no world (`no_window` in `caf/bench_fresh.py`; mode 4 fault 7 only, all other modes and faults unchanged); the folds stay every fifth fault of the full list. `caf/fields/linear.py` now stops on an empty world instead of returning NaN. All ten mode-4 runs of VOUCH and B1 to B4 were redone; the broken result files are kept apart in `data/proc/e1/bad_mode4_nan_fit/` and used nowhere. No other dataset has an empty world (the warning appears in the mode-4 logs only). Fault 7 stays one of the 28 plant worlds through modes 2, 3, 5 and 6; it never had test cases in mode 4, where it now also adds no clean runs.

**Found during the E1 run on 2026-12-22, second (a bug in our ICU case builder, found by reading the warnings of the run log under rule 20 of §15, before any E1 score was looked at):** a fault is sized on the patient's own calm stretch (30 to 200 s). Some VTaC channels are present but have no data there (size NaN) or a flat line (size about 0, through a floor of 1e-9), so their "faults" were none. In the test records this hit 2 channels and 12 of 2,465 cases; in the training records 15 channels and 88 cases (CinC, development: 3 channels of 294 true alarms; E0 is not redone, its role was to choose settings). Fix: a channel gets a fault only if its calm stretch has data that move (`sized` in `caf/exp/icu_cases.py`); it stays in the record as a healthy sensor, and `put` stops instead of returning NaN. Alarms whose channels are all usable draw exactly the same cases as before. The VTaC cases and the three VTaC runs of E1 were redone; the old files are kept apart in `data/proc/vtac/bad_unsized_faults/` and `data/proc/e1/bad_vtac_unsized_faults/` and used nowhere. The other warnings of the VTaC runs are by design: missing channels (all-NaN medians in `caf/fields/icu.py` and in B2) and the XQRS beat finder of `wfdb` dividing by zero on flat ECG stretches, where it then finds no beat.

### 7.5 Round 2: three new untouched test sets (written down on 2026-12-23, before anything was opened)

> **In plain words.** After E1 its four datasets were studied case by case to find out why VOUCH lost (§15, rows 22 to 24). Any number a changed method gets on them is now development. VOUCH-2 is built on them and on the old development sets, then tested once on three new sets, one per field, chosen here before anyone looked at them. E1 stays in the paper as it ran.

| | Luo 2020 gait | VitalDB + VitalDB Arrhythmia | UCI hydraulic rig |
|---|---|---|---|
| Source | Luo et al., Sci Data 2020; figshare 11980971, raw text files, CC0, 2.0 GB | Waveforms: Lee et al., Sci Data 2022, CC BY 4.0, api.vitaldb.net. Rhythm labels: Eun et al., PhysioNet 2026, open access | Helwig, Pignanelli & Schütze 2015; UCI 447, CC BY 4.0, 73 MB |
| Real world changes | 9 walking surfaces: stairs, slopes, banked paths, grass, cobblestone | Rhythm changes labelled by at least two anaesthesiologists | Component changes: valve, pump leak, accumulator, cooler (one at a time, 193 changes) |
| Sensor faults | Added, wearable menu of §7.3 | Added, ICU menu of §7.3 | Added, general menu of §7.3 |
| World | Person (30) | Surgical case with a kept rhythm onset | One combination of cooler, accumulator and pump (36) |
| Run | 48 windows (two minutes): the person's trials in order, each cut to whole windows, so no window spans two trials | One event: 300 s, onset at 290 s | A contiguous piece of the world's cycles of at least 20 cycles, cut into runs of at most 50 |
| Window | 2.56 s (256 samples) | The 16 s before 300 s, as VTaC | One 60 s cycle, every sensor averaged to 1 Hz |
| Sensors | 6 IMUs: trunk, wrist, both thighs, both shanks | 4: ECG II, ECG V5, arterial pressure, finger pulse | 14: PS1 to PS6, EPS1, FS1, FS2, TS1 to TS4, VS1 (the computed CE, CP, SE are left out) |
| Boundary sensors | none | none | none |
| Test split | 10 folds of 3 people (person i of the id order in fold i mod 10); 27 people learn | Cases with an event in a fixed random order (seed 0): 60% training, 15% validation (together they give fit and limit, split in half as for VTaC), 25% test | 6 folds over the 36 worlds in recording order, every sixth; 30 worlds learn |
| Promise | 0.10 | 0.10 | 0.10 |
| Bench | As DSADS (§7.4): eight large faults per sensor and run, one small, one pair | As VTaC (§7.4) | As multi-mode TEP: sensor faults start at cycle 10, 20 or 30 of a run where the run is long enough, horizon 8 cycles, drift T = 8 cycles; two large faults per sensor and run, one small, one pair |

- **VitalDB events.** Onset = a beat labelled atrial fibrillation, ventricular or supraventricular tachyarrhythmia, patterned ventricular or atrial ectopy, sinus node dysfunction, wandering atrial pacemaker or AV block, whose previous labelled beat is more than 10 s earlier or carries another rhythm. Kept: at least 300 s after the recording starts and 600 s after the previous kept onset, the first two per case. Waveforms at 500 Hz, resampled to 250 Hz (`resample_poly`).
- **What may be opened before the tag `freeze-2`:** label files (rhythm annotations; `profile.txt`), file names, documentation, and one example each (Luo: participant 1, calibration trial, trunk; hydraulic: the first two lines of `PS1.txt`; VitalDB: one event). Loaders `caf/data/luo.py`, `caf/data/vitaldb.py`, `caf/data/hydraulic.py` refuse everything else until `freeze-2` exists. Downloads and loaders were prepared by subagents under these rules; their reports are in the run log.
- **Why these three** (search of 2026-12-23): the most independent worlds among the open candidates that have at least three related sensors. RealWorld HAR, UP-Fall and DAMADICS state no licence; MGH/MF has no finger pulse; VitalDB has exactly the four VTaC channels; the hydraulic rig is real equipment.
- **[FLAG] Limits to say in the paper.** VitalDB patients are under anaesthesia, not in intensive care: the field is bedside monitoring. The hydraulic rig is one machine whose conditions follow a fixed order (cooler outermost), so its worlds are less exchangeable than people, and slow warm-up is mixed with condition; its promise is checked, not assumed (E4).
- **Development data from now on:** PAMAP2, CinC 2015, TEP, and the four E1 sets (DSADS, REALDISP, VTaC, multi-mode TEP).
- **Settled from labels, file names and the one example each, before opening (2026-12-23):**
  - *VitalDB:* 490 kept onsets from 401 cases (89 with two); 296 / 74 / 120 events in training / validation / test (240 / 60 / 101 cases). Rhythm strings in the files: `AFIB/AFL`, `VT`, `SVTA`, `Patterned Ventricular Ectopy`, `Patterned Atrial Ectopy`, `SND`, `WAP/MAT`, `AVB`. Channels: ECG II in all events, finger pulse 426, arterial pressure 360, ECG V5 242; a missing channel is never blamed. Time = the case's start in the API plus the annotation time (checked on the example: R-peaks within 4 ms). One event (4649_1) could not be fetched (HTTP 500 on every try) and is left out.
  - *Hydraulic rig:* all 144 condition combinations occur, in one fixed nested order (cooler, then accumulator, then pump, then valve; one component changes at a time). 36 worlds, 48 runs (35 of 41 cycles, 12 of 50, 1 of 60). Two rules above were changed before any signal was opened, because the labels showed them to be wrong: folds are `(w + w div 12) mod 6` (every sixth world put all three long warm-up worlds in fold 0), and fault starts rotate over cycles 2, 12, 22 (calm) and 8, 18, 28 (a valve step inside the horizon), since starts at 10, 20, 30 always sat one cycle before a valve step (rule 3 of §7.3). 65 replay cases cannot be placed at start 2 (the lag needs 4 cycles before the fault) and are dropped, as in multi-mode TEP.
  - *Luo:* 30 people × 57 trials × 6 sensors, no gaps; the files are already in m/s² and rad/s; the six sensors of a trial are aligned on their packet counter. Device range ±160 m/s² and ±2000°/s (Xsens product sheet; the files have no header).

---

## 8. Baselines

> **In plain words.** We compare with the simplest rule, the classic control-engineering methods, the best learned detectors, and the closest new paper. Everybody gets the same data, the same tuning effort and the same false-blame level.

### 8.1 Who names the broken sensor? (E1, E2)

| # | Method | What beating it shows | Code | Priority |
|---|---|---|---|---|
| B1 | **Simple checks**: each sensor against its own normal range; in the ICU published signal-quality rules | That sensors must be compared at all | ours | must |
| B2 | **Count rule**: one sensor's relations broken = fault, others too = world (Alippi 2013, LaRosa 2022) | That the common rule is not enough | ours, from the papers | must |
| B3 | **PCA with reconstruction** (Dunia & Qin 1998; contributions of Alcala & Qin 2009) | That scaling by worlds beats one-state statistics | ours, matches the paper's example to 1e-15 | must |
| B4 | **Regression, remove and re-test** (Kullaa 2011, 2013) | Same, for the sensor-by-sensor version | ours, from the papers | must |
| B5 | **One small autoencoder per sensor + moving Gaussian score** (Garg 2021) | That we beat the best simple deep method for naming | `astha-chem/mvts-ano-eval` @ ad93985, MIT | must |
| B6 | **GDN** (AAAI 2021) | That a learned graph does not solve it | `d-ailin/GDN` @ 9853899, MIT | must |
| B7 | **Estimators + classifier trained on added faults** (Darvishi 2023) | That we hold up against a method that has seen the faults | from the paper, no public code found | must |
| B8 | **Klymenko 2026**, run on every sensor separately | The closest new paper | `alxkm/telemetry-triage` @ 3d9d4c9, MIT, Java | should |
| B9 | **TranAD** (PVLDB 2022) | Same as B6, transformer | `imperial-qore/TranAD` @ 7ffb98d, BSD-3 | should |
| B10 | **DIVAD** (PVLDB 2025) | That "carries over to unseen domains" is not the same as knowing who broke. Detection only | `exathlonbenchmark/divad` @ 47a0893, Apache-2.0 | should |
| – | CANDI (AAAI 2026) | Discussed, not run: it changes the model at test time, and its licence limits use | `kimanki/CANDI` @ 28c9679 | cite |

### 8.2 Who weights sensors best? (E8)

| # | Method | Code |
|---|---|---|
| W1 | Equal weights | ours |
| W2 | Weight by the classifier's own certainty | ours |
| W3 | **QMF** (ICML 2023): weight = log-sum-exp of the scores, trained with a ranking loss | `QingyangZhang/QMF` @ fe6c4c6, MIT |
| W4 | **PDF** (ICML 2024): small nets predict each sensor's chance to be right, plus a relative term | `Yinan-Xia/PDF` @ 8648674, Apache-2.0 |
| W5 | **Sagha 2013**: drop the sensor that disagrees with the fused decision | from the paper |
| W6 | **Training with broken inputs** (Centaur 2024, Brandt 2025): the same classifier trained on our fault menu, tested on fault kinds it did not see | ours |
| W7 | VOUCH with hard removal | ours |
| W8 | **VOUCH trust weights** | ours |
| W9 | Perfect knowledge of the broken sensor (upper limit) | ours |

### 8.3 Fair play

1. **Same input:** windows, training worlds, partner sensors.
2. **Two limits for everybody.** First the paper's own threshold. Then our world-wise limit (§5.4) on the same score. The main table uses the second one, so all methods carry the same promise and only the naming differs.
3. **Same tuning:** at most 12 settings per method, on development data only.
4. **Three seeds** for anything learned.
5. **A port is checked** against the original code on a toy input before it is used.
6. **No test-set statistics, no point adjustment** (§15: both inflate published numbers).
7. A method that only detects is scored on detection, never marked wrong for not naming.
8. **Same windows count.** A window nobody may judge (a plant hour after a trip, a wearable window with a missing IMU) gives every method a score of zero, in learning, in the limit and in the test. Learned models do not train on it.
9. **Sizes from training worlds.** Added faults are sized, and raw inputs scaled, with statistics of the training worlds of the fold only.

---

## 9. Evaluation rules

> **In plain words.** We count how often the right sensor is named, how often a healthy one is blamed, and what that does to the final task. A correct name only counts if it would not have been given without the fault. Error bars come from worlds, not from windows.

### 9.1 Numbers we report

| Name | Definition |
|---|---|
| **Net right** (main) | P(first blame within the horizon names a broken sensor) − the same on the same run without the fault |
| All named | Share of runs with two or three broken sensors where exactly those are named |
| Wrong | First blame names a healthy sensor while another one is broken |
| **False blame** (main) | Share of healthy runs with any blame, per world, then averaged over worlds |
| Can't tell | Share of runs that end there; separately for faults and for real changes |
| Delay | Time from the start of the fault to the first right blame |
| Curve | Net right against false blame from 0 to 0.20 |
| Task score | Macro-F1 (activities, plant states); for VTaC true-positive and true-negative rate, and the CinC score |
| Share of possible gain | (method − equal weights) / (perfect knowledge − equal weights) |
| Trust | Average trust wrongly taken; time to drop a broken sensor; time to give trust back; returns that came too early |

Horizon: 8 h plant, 60 s wearables, the alarm window in the ICU.

**Which number leads.** The headline is net right **at the promised limit**: that is what a user gets. The curve at equal measured false blame compares methods fairly, but it chooses the cut after seeing the test worlds, so it is not what a user gets. On wearables the two differ most (0.64 on the curve, 0.37 at the limit), because 7 training people make 0.125 the smallest promise possible and the limit becomes the highest healthy peak. Both are always shown side by side.

### 9.2 Splits

- **Leave one world out** where worlds are few, the official split for VTaC, five folds over faults for TEP.
- The test world touches nothing: not the fit, not the scaling, not the choice of partners, not the limit.
- **New activity or new fault type** is left out together with the world when we claim "never seen".
- Methods trained on added faults (B7, W6) are also tested on fault kinds they did not see.

### 9.3 Statistics

- **The world is the unit.** 95% intervals from 10,000 resamples of worlds. With 12 worlds or fewer, also an exact sign-flip test.
- Differences between methods are paired on the same runs.
- Seeds are averaged first; the spread over seeds is shown separately.
- **Three main tests**, corrected together (Holm): (1) E1 net right against the best baseline, (2) E2 net right against the best baseline, (3) E8 task score against equal weights. Everything else is description. From 2026-12-29 these three tests are level 3 of §9.5: computed and shown beside every verdict, they no longer decide a pass.

**How sure can we be about the promise?** Half-width of a 95% interval around a false-blame rate of 0.10:

| Independent worlds | 8 | 17 | 42 | 226 | 777 |
|---|---|---|---|---|---|
| Half-width | 0.21 | 0.14 | 0.09 | 0.04 | 0.02 |

So the promise is **tested** properly only in the ICU. Elsewhere we can only say "no sign that it fails", and we write exactly that.

### 9.4 What we may write

| If | Then we write |
|---|---|
| Main test 1 wins in at least two fields; from 2026-12-29, VOUCH at least as good as the best baseline there (level 1, §9.5) | "Names the broken sensor as often as the best existing method or more often, at equal false blame in unseen worlds", with the intervals beside it |
| It wins in one field | The field by name, nothing general |
| It wins nowhere | No naming claim. The paper becomes: the promise, the ceiling, and steps 2 to 4 around existing detectors (E3) |
| Measured false blame is above α beyond its interval | "The promise fails here", with the reason |
| E8 gains less than 0.5 points | "Safe, but not needed on this task" |

### 9.5 Pass lines from 2026-12-29: three levels (Pushkar's decision, after E1 to E8 had run)

> **In plain words.** An experiment passes when VOUCH does at least as well as the method it is compared with, under the same conditions, however small the lead. A loss is "close" or a fail, never a pass. Intervals and p-values are still computed and shown next to every verdict; they no longer decide it.

- **Level 1, performance: decides the pass.** For each field, set or detector, Δ = VOUCH minus the method it is compared with, under the same conditions. Δ ≥ 0 passes (Δ = 0 is a tie and passes); Δ < 0 is close or a fail. An experiment passes when as many fields pass as its card asks: E1, E1R and E1R-2 two of three fields, E2 both sets, E3 and E3R three of four detectors (each by its mean Δ over its datasets), E7 both of its numbers, E8 and E8R two of three fields.
- **Close or fail.** How large a loss still counts as close is Pushkar's to set; until he does, every loss is shown with its size. No verdict depends on it, because close never passes. For scale: the plan's tolerance elsewhere is 0.020 (§5.11).
- **Level 2, reliability: shown, does not decide.** How many fields agree; false blame at the promised limit against the promise (E1, E1R, E1R-2, and rule (a) of E3 and E3R); in E8 and E8R the task score without faults and the trust wrongly taken against α.
- **Level 3, statistics: shown, does not decide.** The 95% intervals, the one-sided p-values and Holm over the three main tests (§9.3). The pass lines written before each run (§10) are level 3 now, and their results are kept as they were.
- **Conditions of a fair comparison, kept:** the same cases for every method, equal measured false blame where methods are compared on the curve, nothing of a test world in any fit, scale or limit (§9.2), and the locked sets used only in the runs written down for them.
- **What each experiment compares with:** E1, E1R, E1R-2 and E2 the best of B1 to B7 at equal measured false blame; E3 and E3R the detector alone at equal measured false blame; E7 the count rule; E8 and E8R equal weights (W1) while a sensor is broken. E4 compares with nothing (it checks the promise itself) and keeps its line. The rules of §5.11, §5.13 and §5.14 choose the method; they are not pass lines of experiments and stay as written.
- [FLAG] **Set after the results.** Every verdict below comes from a run scored before this rule existed. Both columns are reported.

| Experiment | Compared with | VOUCH minus it, per field or detector | Level 1 | Pass line written before the run (now level 3) |
|---|---|---|---|---|
| E1 (22 Dec) | best of B1 to B7 | plant +0.189, wearables -0.069, ICU +0.020 | **PASS, 2 of 3** | no pass, 1 of 3 |
| E1 bug-fix rerun (23–24 Dec) | best of B1 to B7 | plant +0.189, wearables -0.067, ICU -0.013 | no pass, 1 of 3 | no pass, 1 of 3 |
| E1R (24 Dec) | best of B1 to B7 | plant -0.084, wearables +0.087, ICU +0.002 | **PASS, 2 of 3** | no pass, 0 of 3 |
| E1R-2 (25 Dec) | best of B1 to B7 | plant +0.003, wearables +0.143, ICU +0.040 | **PASS, 3 of 3** | no pass, 0 of 3 |
| E1R-3 (29 Dec) | best of B1 to B7 | plant +0.003, wearables +0.166, ICU +0.068 | **PASS, 3 of 3** | pass, 2 of 3 |
| E2 (26 Dec) | best of B1 to B7 | HuGaDB -0.170, LBNL -0.043 | no pass, 0 of 2 | no pass, 0 of 2 |
| E3 (27 Dec) | the detector alone | B3 +0.115, B4 +0.061, B5 +0.062, B6 +0.057 | **PASS, 4 of 4** | pass, 4 of 4 |
| E3R (27 Dec) | the detector alone | B3 +0.029, B4 -0.064, B5 +0.075, B6 +0.040 | **PASS, 3 of 4** | pass, 3 of 4 |
| E4 (30 Dec) | the promise α (a check of the promise, no method; the card's own line) | 19 (set, K) pairs | **PASS, 19 of 19** | the same line |
| E4L (30 Dec) | the promise α (a check of the promise, no method; the card's own line) | 11 (set, K) pairs | **PASS, 11 of 11** | the same line |
| E5 (31 Dec) | VOUCH-3 without one part (the card's own line: §9.5's level 1 applied to a part) | 15 parts; hurt: scale by worlds −0.006, gate −0.004, spread relations −0.029 | **12 of 15 help** | the same line |
| E5X (31 Dec) | VOUCH-3 without its relations between sensors (E5's line) | 7 sets: +0.114 [+0.077, +0.138] | **helps** | the same line |
| E5L (31 Dec) | VOUCH-3 without one part, on the locked sets (E5's line) | 15 parts; hurt: gate −0.003, agreement −0.003 | **13 of 15 help** | the same line |
| E6 (31 Dec) | best of B1 to B4 (bias, drift and noise over the published sizes) | DSADS −0.059, REALDISP −0.004, multi-mode TEP +0.023 | no pass, 1 of 3 | the same line |
| E6L (31 Dec) | best of B1 to B4 (E6 on the locked sets) | Luo +0.012, rig −0.158 | no pass, 1 of 2 | the same line |
| E7 (31 Dec) | the count rule B2 (real one-sensor changes blamed; net right) | blamed: DSADS +0.000, plant +0.033, ICU +0.051, mean +0.028; net right: mean +0.379 | **PASS, both numbers** | the same line |
| E7L (31 Dec) | the count rule B2 (E7 on the locked sets) | blamed: Luo +0.007, ICU −0.410, mean −0.201; net right: mean +0.386 | no pass (number 1) | the same line |
| E8 (27 Dec) | equal weights while broken | plant +0.7, wearables +6.5, ICU +4.5 points | **PASS, 3 of 3** | no pass: trust wrongly taken 0.104 on VTaC |
| E8R (27 Dec) | equal weights while broken | plant +12.4, wearables +9.3, ICU +3.7 points | **PASS, 3 of 3** | pass, 3 of 3 |

- **With the method of the paper (VOUCH-3) on the locked sets:** E1R-2 3 of 3, E3R 3 of 4, E8R 3 of 3. The plant's lead in E1R-2 is +0.003, a tie that passes.
- **Where a loss decides:** E1's bug-fix rerun by wearables (-0.067) and the ICU (-0.013, the only loss smaller than 0.020); E1R by the plant (-0.084, a pass all the same, 2 of 3); E2 by both sets; E3R by B4 (-0.064, a pass all the same, 3 of 4).
- **Stricter than before in one place:** E3's rule (b) let a detector pass with a mean loss down to -0.020; level 1 does not. No verdict of E3 or E3R moves.

---

## 10. Experiments

> **In plain words.** E0 checks our own code on old data. E1 and E2 ask the main question. E8 asks whether the answer helps the final task. E3 to E7 explain why it works and where it stops working. Every card has one question and one pass line, written before the run.

| ID | Question | Data | Stage | Claim |
|---|---|---|---|---|
| E0 | Is the code right, and does the recipe hold on old data? | PAMAP2, TEP, CinC | 1 | – |
| **E1** | Who names the broken sensor best at equal false blame? | DSADS, REALDISP, VTaC, multi-mode TEP | 2 | C1 |
| **E2** | Does it work on faults we did not make? | HuGaDB, REALDISP, LBNL, 3W | 2 | C1 |
| **E8** | Do trust weights help the task? | DSADS, REALDISP, VTaC, multi-mode TEP | 2 | C2 |
| E3 | Can other detectors use our steps? | as E1 | 3 | C1 |
| E4 | When does the promise hold, and when does it break? | all fresh | 3 | C2 |
| E5 | Which parts matter? | development data | 3 | – |
| E6 | How small a fault, how fast, and two at once? | as E1 | 3 | – |
| E7 | Does it stay quiet when a real change hits one sensor? | PAMAP2, DSADS, REALDISP, multi-mode TEP, VTaC | 3 | C3 |

**Each card is filled in after its run:** command, commit, seed, time, result table, errors found, what to improve, next step. An independent checker in `caf/checks/` recomputes the numbers.

### E0. Code and old data

- **Do.** (a) Unit tests with known answers for T1 to T4. (b) Fault menu against SensorFault-Bench's operators. (c) The new recipe on PAMAP2, TEP and CinC with the published fault menu. (d) Choose W, the windows, η, κ, w_min. (e) Baselines B1 to B7 on the same runs.
- **Compare.** One fit against "every fit agrees"; old score against new; pairs and triples on and off.
- **Pass = the freeze is allowed,** if in at least two of three fields, with the exact promise and α ≤ 0.125:
  1. measured false blame is not above α beyond its interval;
  2. net right is at least 0.30 over all medium and large faults, and at least 0.25 without stuck faults;
  3. it beats the best of B1 to B4 at equal false blame.

**Run card E0**, 2026-12-20, development data, seed 0 (learned baselines: 3 seeds). Recipe: `caf/recipe.py`.

Commands: `caf\exp\icu_cases.py`, `caf\exp\e0.py <field> <variants|classic|learned>`, `caf\exp\e0_shared.py`, `caf\exp\e0_trust.py`, then `e0_stop.py` and `e0_learned.py`. Tables: `caf/results/e0/`.

*Forecast before the run:* ICU passes, TEP fails, PAMAP2 unknown.

| Stop rule, exact promise 0.125 | Unseen worlds | 1. False blame | 2. Net right (bar 0.30) | without stuck (bar 0.25) | 3. Against the best of B1 to B4 at 10% measured false blame |
|---|---|---|---|---|---|
| Plant (TEP) | 20 | 0.050 [0.000, 0.150] | 0.399 [0.364, 0.432] | 0.324 [0.287, 0.359] | 0.403 against 0.177 (B1), +0.226 [+0.058, +0.391] |
| Wearables (PAMAP2) | 8 | 0.000 [0.000, 0.000] | 0.427 [0.388, 0.470] | 0.366 [0.326, 0.412] | 0.641 against 0.589 (B4), +0.052 [-0.059, +0.145] |
| ICU (CinC 2015) | 294 | 0.112 [0.078, 0.150] | 0.427 [0.402, 0.451] | 0.383 [0.359, 0.408] | 0.356 against 0.345 (B3), +0.011 [-0.045, +0.067] |

**Pass line met (round 2 numbers above, `caf/results/e0/stop_rule.txt`): yes, in 3 of three fields (plant, wearables, icu). The freeze is allowed.**

- **[FLAG] Only the plant is a clear win.** On wearables and in the ICU the lead over the best classic baseline is inside its interval. E1 may well end in a tie there.
- **[FLAG]** Settings were chosen on these same data among about 40 variants, and three more in round 2. Expect lower numbers on fresh data.

Net right at 10% measured false blame, all faults but stuck:

| Field | VOUCH | B1 | B2 | B3 | B4 | B5 | B6 | B7 |
|---|---|---|---|---|---|---|---|---|
| Plant (TEP) | **0.403** | 0.177 | 0.004 | 0.104 | 0.055 | 0.004 | 0.000 | 0.058 |
| Wearables (PAMAP2) | **0.641** | 0.397 | 0.476 | 0.423 | 0.589 | 0.219 | 0.114 | 0.581 |
| ICU (CinC 2015) | **0.356** | 0.310 | 0.027 | 0.345 | 0.335 | – | – | 0.317 |
| Plant (TEP), fault kinds new to B7 | **0.493** | 0.214 | 0.004 | 0.118 | 0.059 | 0.000 | 0.000 | 0.019 |
| Wearables (PAMAP2), fault kinds new to B7 | **0.581** | 0.341 | 0.378 | 0.365 | 0.464 | 0.013 | 0.007 | 0.394 |
| ICU (CinC 2015), fault kinds new to B7 | **0.256** | 0.227 | 0.025 | 0.264 | 0.252 | – | – | 0.187 |

B5 and B6 need raw streams, which the ICU cases do not keep. They are left out there.

**Are the learned baselines broken?** On the plant B5 and B6 score about zero, so we checked the easy case (`caf/exp/e0_sane.py`): the plant runs normally, one sensor breaks, and the limit comes from normal runs only, as most papers do it.

| Method | Bias named | Noise named | Spike named | Blame in normal runs | Blame in unseen process faults, all sensors healthy |
|---|---|---|---|---|---|
| B1 simple checks | 0.62 | 0.72 | 0.80 | 0.10 | 0.50 |
| B4 regression, remove and re-test | 0.97 | 0.57 | 0.62 | 0.00 | 0.77 |
| B5 autoencoder per sensor | 0.50 | 0.70 | 0.42 | 0.10 | 0.40 |
| B6 GDN | 0.88 | 0.80 | 0.23 | 0.10 | 0.80 |
| B7 estimators + classifier | 0.72 | 0.65 | 0.47 | 0.00 | 0.57 |
| VOUCH (one fit) | 0.68 | 0.88 | 0.88 | 0.10 | 0.43 |

They work. But with that usual limit, GDN blames a healthy sensor in 80% of the unseen process faults, and VOUCH would do it in 43% (round 2: only now do all methods skip the hours after a plant trip; before, GDN's share was 87%). What solves this is the limit from left-out worlds. At that limit the baselines have almost nothing left to say. This table belongs in the paper.

Where VOUCH is weak (same measure):

| Field | Faults | Net right |
|---|---|---|
| Plant | Replay, drift, bias | 0.017, 0.075, 0.144 |
| Wearables | Misplaced, replay, noise | 0.034, 0.412, 0.574 |
| ICU | Electrode motion, muscle noise, baseline wander, gain, spike | 0.006, 0.017, 0.017, 0.087, 0.049 |

- **[FLAG]** On plant bias and drift the simple checks (B1) beat the exact version: 0.186 against 0.144, and 0.124 against 0.075.
- Noise on wearables and in the ICU: B4 and B7 are clearly better there.

Two broken sensors are named completely in 10% (wearables) and 21% (ICU) of the cases, and partly in 57% and 44% (first recipe: 6% and 11% completely). On the plant, where only single sensors are tried, 1%.

**Trust weights** (PAMAP2, 8 held-out people, small classifiers on window features; points against equal weights):

| Rule | No fault | One broken | Two broken | One broken, after it recovered | One broken, kinds new to W6 |
|---|---|---|---|---|---|
| W2 certainty | -0.7 [-1.3, +0.1] | -1.8 [-2.5, -0.7] | -2.5 [-3.9, -1.3] | -0.4 [-1.2, +0.6] | -1.2 [-2.3, +0.3] |
| W3 QMF | -0.3 [-1.0, +0.4] | -3.4 [-4.0, -2.9] | -4.7 [-5.8, -3.7] | -0.2 [-1.1, +0.7] | -2.1 [-2.9, -1.4] |
| W4 PDF | -0.4 [-0.9, +0.1] | -3.0 [-3.7, -2.3] | -4.6 [-5.8, -3.4] | -0.5 [-1.4, +0.4] | -2.0 [-2.7, -1.3] |
| W5 Sagha | -0.7 [-2.3, +0.8] | +0.9 [-0.3, +2.0] | +2.2 [+0.3, +3.9] | -0.1 [-2.0, +1.8] | -0.2 [-1.9, +1.2] |
| W6 trained with faults | +0.6 [-2.0, +4.9] | +14.3 [+12.2, +17.3] | +25.0 [+20.9, +28.8] | +0.7 [-3.1, +5.6] | +3.7 [+1.1, +7.3] |
| **W8 trust, α = 0.125** | +0.0 [+0.0, +0.0] | +9.1 [+8.0, +9.9] | +13.0 [+10.3, +15.8] | -0.3 [-0.6, +0.0] | +3.7 [+3.0, +4.4] |
| **W8 trust, α = 0.20** | +0.0 [-0.0, +0.1] | +11.5 [+10.5, +12.4] | +14.8 [+11.7, +18.2] | -0.3 [-0.8, +0.2] | +4.6 [+4.0, +5.2] |
| W8 trust from one fit, α = 0.20 (no proof covers it) | +0.1 [-0.0, +0.3] | +11.8 [+10.8, +12.6] | +15.3 [+12.4, +18.6] | -0.1 [-0.8, +0.7] | +4.8 [+4.1, +5.4] |
| W6 and W8 together, α = 0.125 | +0.6 [-2.0, +4.9] | +15.9 [+13.9, +18.5] | +26.5 [+22.8, +30.2] | +0.1 [-3.5, +4.9] | +5.7 [+3.4, +8.9] |
| W6 and W8 together, α = 0.20 | +0.7 [-2.0, +5.2] | +16.0 [+13.9, +18.7] | +26.5 [+23.2, +30.0] | +0.1 [-3.5, +4.9] | +5.8 [+3.2, +9.3] |
| W9 perfect knowledge | +0.0 [+0.0, +0.0] | +14.8 [+13.4, +16.2] | +21.7 [+17.2, +26.4] | +0.0 [+0.0, +0.0] | +4.6 [+3.4, +5.8] |

- Trust weights reach 78% of what perfect knowledge could gain with one broken sensor. Rules that follow the classifier's own confidence lose accuracy.
- **[FLAG]** Plain training with broken inputs (W6) gains more on the kinds it has seen. The honest claim is that both work best together.

**Round 2, 2026-12-21** (after a review of the code by Codex; development data). Five bugs were fixed first (§15, rows 15 to 19), then three changes were tried, each alone against the first recipe (tag `_u1`, commit 28b64b8). Single faults: curve at 10% measured false blame; promised limit 0.125: false blame / net right without stuck.

| Change | Field | Curve | Promised limit | Two broken: exactly / partly | Decision |
|---|---|---|---|---|---|
| First recipe | Plant | 0.403 | 0.050 / 0.324 | 0.01 / 0.57 |  |
| + jump check | Plant | 0.416 | 0.050 / 0.311 | 0.01 / 0.55 | out |
| First recipe | Wearables | 0.641 | 0.000 / 0.366 | 0.06 / 0.61 |  |
| + recheck | Wearables | 0.641 | 0.000 / 0.366 | 0.10 / 0.57 | **in** |
| First recipe | ICU | 0.361 | 0.112 / 0.390 | 0.11 / 0.55 |  |
| + recheck | ICU | 0.356 | 0.112 / 0.383 | 0.21 / 0.44 | **in** |
| + quality indices | ICU | 0.356 | 0.129 / 0.379 | 0.13 / 0.54 | out |

- **Recheck in.** It doubles the exact naming of two broken sensors in the ICU and raises it on wearables, for at most 0.007 net right on single faults.
- **Jump check out.** It was meant for plant bias, but bias did not move, and stuck and loss got worse at the limit: its healthy peaks raise the limit for every check.
- **Published quality indices out.** Kurtosis, skewness, pSQI, basSQI and beat template correlation (Li et al. 2008, Clifford et al. 2012, Li and Clifford 2012, Elgendi 2016) help no method on electrode motion, muscle noise or baseline wander: at most 0.035 for VOUCH and 0.08 for any baseline. During a true alarm the signal is already disturbed, so an artifact looks like part of the event (T3). This is a finding for the paper, not a gap we can close with more features.

**How VOUCH fails** (`caf/exp/e0_outcomes.py`, full table in `caf/results/e0/outcomes.txt`): single broken sensor, medium and large faults, promised limit 0.125, shares of cases.

| Field | VOUCH: nobody named | exactly right | a healthy one named | Best classic: nobody named | exactly right | a healthy one named |
|---|---|---|---|---|---|---|
| Plant | 0.58 | 0.40 | 0.02 | 0.70 | 0.24 | 0.06 |
| Wearables | 0.57 | 0.43 | 0.00 | 0.65 | 0.35 | 0.00 |
| ICU | 0.46 | 0.45 | 0.08 | 0.53 | 0.42 | 0.05 |

Best classic baseline at its own limit: plant B1, wearables B2, ICU B3. VOUCH fails by **saying nothing**, rarely by blaming the wrong sensor. In the ICU the wrong blames come from the alarm itself: they are as common in the same windows without any fault.

**Errors found**

| # | What | Found by | Fixed |
|---|---|---|---|
| 1 | The contrast score was weaker than the plain ratio on wearables | Comparing variants | Ratio score, clear gate (§5.3) |
| 2 | The ICU checks had no signal level: bias and drift scored 0.00 for every method | Table per fault | Level and peak check, for all methods |
| 3 | Faults on held plant sensors left a fingerprint: 0.48 net right instead of 0.32 | Drift was "found" by a check that cannot see drift | Rule 9 of §7.3; all earlier plant tables are void |
| 4 | 141 of 465 rows of HuGaDB's broken-sensor list were skipped, so broken sensors would have counted as healthy | Recount against §7.2 | Parser stops at any row it does not understand |
| 5 | Trust weights scored with one fit, outside what T4 covers | Codex review | Smallest of the left-out scores; one fit kept as a comparison row |
| 6 | The T2 check still ran the dropped contrast score | Codex review | Runs `core.Part.raw` with the recipe |
| 7 | Wearable fault sizes and learned-baseline input scale used the held-out person | Codex review | Training people of the fold only |
| 8 | Plant autoencoder and GDN learned from and were judged on zero-filled hours after a trip; the easy-case table counted those hours as blame | Codex review | Same skipped windows for every method; tables rerun |
| 9 | A missing IMU dropped a window in learning but not in new runs | Codex review | One rule |
| 10 | My first fix of row 9 gave the window mask one axis too many | The wearables run stopped | Fixed, with a test on made-up IMUs |

**Improve:** tried in round 2 for plant bias (jump check) and ICU artifacts (quality indices): neither helped. Both are now reported as limits, with T3 as the reason. Replay and misplacement stay invisible by design.

**Next:** Pushkar's go for the freeze tag, then E1, E2 and E8 on fresh data.

### E1. Who names the broken sensor best?

- **Why.** The main claim.
- **Do.** Leave a world out. Add faults from §7.3 to one sensor (four fifths of the runs) or two (one fifth). Run VOUCH and B1 to B7 (B8 to B10 if time allows).
- **Report.** Net right at false blame α; the whole curve; wrong names; can't-tell share; per fault and size.
- **Pass.** Paired difference to the best baseline above 0 (95% interval) in at least two of three fields. **From 2026-12-29 (§9.5): VOUCH minus the best baseline at least 0 in at least two of three fields;** the interval is level 3.
- **Forecast (Claude):** a clear lead on the plant and in the ICU; a small lead or a tie on DSADS, because seven training people set a high limit.
- **Exact test, written down on 2026-12-22 before any E1 run** (`caf/exp/e1.py`, `caf/exp/e1_test.py`): per dataset, net right on one broken sensor, medium and large faults, stuck faults left out, **at equal measured false blame equal to the dataset's promise** (DSADS 0.125, REALDISP, VTaC and multi-mode TEP 0.10), computed as in the E0 stop rule. VOUCH: exact version ("every fit agrees"); VTaC: the split version. Against the best of **B1 to B7** at that point (learned ones averaged over their 3 seeds), chosen on the same data, which favours the baselines. Paired, 95% interval from 10,000 resamples of worlds. Multi-mode TEP: a world is a process fault, its net right averaged over the five modes, so 28 worlds are resampled. Wearables are one field: the people of DSADS and of REALDISP are resampled together, each at its own promise. A field passes if the interval is above 0. Shown next to it, and leading the text: net right and false blame at the promised limit.
- **Settings as in E0:** two large faults per sensor and run, one small, one pair (plant); eight large, one small, one pair (wearables); the published ICU menu as built by `caf/exp/icu_cases.py`. VTaC: the training and validation records give the fit and the limit (split in half in a fixed random order, seed 0), the official test records are the unseen worlds; one decision per true alarm.

**Run card E1** (2026-12-22)

- **Commit and command:** runner and test written down in 2786d93 and 9c822ff before any fresh run; the two bugs found during the run fixed in ce3d958 and in this commit. `caf/exp/e1.py <plant|dsads|realdisp|vtac> <vouch|classic|learned>`, then `caf/exp/e1_test.py` (→ `caf/results/e1/e1.txt`) and `caf/exp/main_tests.py`. Written after the test, description only: `caf/exp/e1_outcomes.py` (→ `caf/results/e1/outcomes.txt`).
- **Seeds:** learned baselines 0, 1, 2; VTaC split 0; resamples 0.
- **Time:** about nine hours of machine time, almost all for the learned baselines (25 plant folds of about 32 minutes, two at a time; 17 REALDISP folds of 23 to 31 minutes); VOUCH and B1 to B4 take minutes.
- **Forecast (written before the run):** a clear lead on the plant and in the ICU; a small lead or a tie on DSADS.

Net right at equal measured false blame = the promise (one broken sensor, medium and large faults, stuck left out; learned baselines: mean of 3 seeds):

| Data (promise) | Unseen worlds | VOUCH | B1 | B2 | B3 | B4 | B5 | B6 | B7 |
|---|---|---|---|---|---|---|---|---|---|
| Multi-mode TEP (0.10) | 28 | **0.333** | 0.144 | 0.011 | 0.093 | 0.048 | 0.010 | 0.000 | 0.048 |
| DSADS (0.125) | 8 | 0.554 | 0.386 | 0.424 | 0.473 | **0.636** | 0.245 | 0.128 | 0.574 |
| REALDISP (0.10) | 17 | 0.678 | 0.425 | 0.419 | 0.509 | **0.741** | 0.190 | 0.153 | 0.657 |
| VTaC (0.10) | 71 | **0.504** | 0.410 | 0.084 | 0.465 | 0.484 | – | – | 0.441 |

| Field | VOUCH minus best baseline, 95% interval | One-sided p | Field passes? |
|---|---|---|---|
| Plant | +0.189 [+0.039, +0.267] against B1 | 0.0035 | **yes** |
| Wearables | -0.069 [-0.090, -0.055] against B4 | 1.0000 | no: B4 is better |
| ICU | +0.020 [-0.126, +0.176] against B4 | 0.4257 | no: a tie |

At the promised limit, VOUCH false blame / net right without stuck: plant 0.057 / 0.241, DSADS 0.000 / 0.236, REALDISP 0.026 / 0.621, VTaC 0.115 / 0.506.

**Pass line met? No.** One field of three passes (the plant). One-sided p of E1 = 0.426 (the second smallest field p), so it cannot hold under Holm whatever E2 and E8 give. **C1 cannot be claimed as written (§0.2).**

**Level 1 (§9.5, set on 2026-12-29): PASS, 2 of 3 fields** (plant +0.189, ICU +0.020; wearables -0.069 below). The line above is the pass line written before the run, now level 3.

- **[FLAG] VTaC false blame 0.115 at a promise of 0.10.** Its interval (0.053 to 0.188) contains 0.10, so the promise is not shown to fail, but the point is above it. E4 must look at it.
- **[FLAG] On wearables the loss is clear, not a tie:** B4 (regression, remove and re-test) is ahead on both datasets, and at equal false blame, so the limit alone does not explain it.

How the cases end at the promised limit (shares exactly right / nobody named / a healthy sensor named; `caf/results/e1/outcomes.txt`):

| Data | Faults | VOUCH | Best baseline |
|---|---|---|---|
| Multi-mode TEP | one broken, all kinds | 0.32 / 0.66 / 0.02 | B1 0.20 / 0.77 / 0.03 |
| Multi-mode TEP | one broken, loss | 0.97 / 0.00 / 0.02 | B1 0.27 / 0.70 / 0.03 |
| Multi-mode TEP | two broken, all kinds | 0.00 / 0.48 / 0.02 | B1 0.03 / 0.62 / 0.03 |
| DSADS | one broken, all kinds | 0.28 / 0.72 / 0.00 | B4 0.44 / 0.56 / 0.00 |
| DSADS | one broken, bias | 0.52 / 0.48 / 0.00 | B4 0.78 / 0.21 / 0.00 |
| DSADS | one broken, drift | 0.50 / 0.50 / 0.00 | B4 0.75 / 0.25 / 0.00 |
| DSADS | two broken, all kinds | 0.06 / 0.56 / 0.00 | B4 0.00 / 0.57 / 0.00 |
| REALDISP | one broken, all kinds | 0.66 / 0.32 / 0.02 | B4 0.74 / 0.24 / 0.01 |
| REALDISP | one broken, noise | 0.62 / 0.36 / 0.02 | B4 0.88 / 0.11 / 0.01 |
| REALDISP | one broken, replay | 0.48 / 0.50 / 0.02 | B4 0.68 / 0.30 / 0.02 |
| REALDISP | two broken, all kinds | 0.10 / 0.13 / 0.01 | B4 0.00 / 0.26 / 0.01 |
| VTaC | one broken, all kinds | 0.55 / 0.37 / 0.08 | B4 0.43 / 0.53 / 0.04 |
| VTaC | one broken, bias | 0.84 / 0.05 / 0.10 | B4 0.10 / 0.86 / 0.04 |
| VTaC | one broken, drift | 0.90 / 0.02 / 0.08 | B4 0.29 / 0.65 / 0.06 |
| VTaC | one broken, noise | 0.62 / 0.32 / 0.07 | B4 0.86 / 0.10 / 0.04 |
| VTaC | two broken, all kinds | 0.37 / 0.18 / 0.05 | B4 0.00 / 0.30 / 0.03 |

- **Where VOUCH wins:** plant loss of signal; ICU bias and drift (the level and peak checks); naming two broken sensors exactly on wearables and in the ICU, which B4 never does (the recheck). On the plant VOUCH names at most one sensor, by the recipe.
- **Where it loses:** wearable bias, drift, noise and replay, and ICU noise. On DSADS it names nobody far more often than B4 at almost the same false blame: seven training people set a high limit, as forecast, but B4 lives with the same kind of limit. In the ICU it also blames a healthy sensor twice as often as B4.

**Errors found**

| # | What | Found by | Fixed |
|---|---|---|---|
| 1 | Mode 4 fault 7 of multi-mode TEP has no usable window; it made four mode-4 fits NaN | A learned baseline crashed | Yes; mode 4 redone for every method (§7.4, §15 row 20) |
| 2 | VTaC faults sized on a missing or flat calm stretch: 12 test cases carried no real fault | Reading the run-log warnings (§15 rule 20) | Yes; VTaC cases and its three runs redone (§7.4, §15 row 21) |

**Improve:** nothing is changed and rerun on these data (§15 row 4). What the outcomes suggest, to be talked through before any new run: at equal measured false blame B4 is still ahead on wearables, so the loss sits in the score, not only in the limit, and the case for steps 2 to 5 around another detector (E3, with B4 as the detector) is now central; the ICU noise and healthy-blame gap may be what E0 showed in the ICU (wrong blames that come with the alarm itself), not checked yet.

**Next:** stop for review with Pushkar (one stage per go). E2 and E8 wait for his go.

**Bug-fix rerun of E1, frozen method** (2026-12-23 and 24; §15 rows 22 and 23)

- **Why.** Two number bugs found after E1 change results, so by the stop rule of §13 everything that used them is redone with the frozen method: VOUCH and B1 to B4 on DSADS, REALDISP and VTaC; B1 to B4 on the plant (VOUCH there has no joint relation, so the fix cannot touch it: one stored plant fold was reproduced exactly, 3,280 cases); B7 on all four sets (it reads the shared scaler); the VTaC cases rebuilt. B5 and B6 read neither and stay as run (B5's error SD on the plant: smallest 0.30, median 4.0, never near the floor).
- **Commands:** `e1.py <data> <vouch|classic>`, `e1.py <data> b7` (B7 alone, merged into the learned files), `e1.py vtac learned`, `icu_cases.py --vtac`, then `e1_fixed_test.py` (→ `caf/results/e1/e1_fixed.txt`, `outcomes_fixed.txt`). The first files stay in `data/proc/e1/bad_sd_floor/`, the first tables in `e1.txt` and `outcomes.txt`. Commit 3dcab29.

Net right at equal measured false blame = the promise, after the fix:

| Data (promise) | Unseen worlds | VOUCH | B1 | B2 | B3 | B4 | B5 | B6 | B7 |
|---|---|---|---|---|---|---|---|---|---|
| Multi-mode TEP (0.10) | 28 | **0.333** | 0.144 | 0.011 | 0.094 | 0.052 | 0.010 | 0.000 | 0.043 |
| DSADS (0.125) | 8 | 0.556 | 0.384 | 0.424 | 0.517 | **0.636** | 0.245 | 0.128 | 0.578 |
| REALDISP (0.10) | 17 | 0.681 | 0.417 | 0.420 | 0.519 | **0.741** | 0.190 | 0.153 | 0.663 |
| VTaC (0.10) | 71 | 0.503 | 0.448 | 0.087 | 0.497 | 0.510 | – | – | **0.517** |

| Field | VOUCH minus best baseline, 95% interval | One-sided p | Field passes? |
|---|---|---|---|
| Plant | +0.189 [+0.039, +0.267] against B1 | 0.0035 | yes |
| Wearables | -0.067 [-0.087, -0.054] against B4 | 1.0000 | no |
| ICU | -0.013 [-0.119, +0.098] against B7 | 0.5702 | no |

At the promised limit after the fix, VOUCH false blame / net right without stuck: plant 0.057 / 0.241, DSADS 0.003 / 0.309, REALDISP 0.022 / 0.625, VTaC 0.115 / 0.506.

**Pass line met? No**, one field of three, as before. The plant row is unchanged; DSADS VOUCH at its promised limit rises from 0.236 to 0.309 (the blown-up limits of folds 0 and 5 are gone) and REALDISP B1 from a blown-up limit to 0.414; in the ICU the best baseline is now B7 and VOUCH falls from +0.020 to -0.013. **The paper reports E1 as it ran and this rerun next to it, and names both bugs.**

**Level 1 (§9.5, set on 2026-12-29): no pass, 1 of 3** (plant +0.189; wearables -0.067 and ICU -0.013 below). The line above is the pass line written before the run, now level 3.

**Errors found:** §15 rows 22 and 23 (fixed before this rerun).

**Improve → round 2:** VOUCH-2 is built on development data only (§7.5) and tested once as E1R on three new sets.

### E1R. Who names the broken sensor best, with VOUCH-2, on data nobody has looked at?

- **Why.** E1 failed and was then studied case by case; VOUCH-2 was built from what that showed (§5.10). Its claim has to be tested on data that played no part: the three sets of §7.5.
- **Exact test, written down on 2026-12-24 before the tag `freeze-2` and before any of these data were opened** (`caf/exp/e1r.py`, `caf/exp/e1r_test.py`): the E1 test unchanged (`caf/exp/e1_test.py` is imported, only the data names change). Per dataset, net right on one broken sensor, medium and large faults, stuck faults left out, at equal measured false blame equal to the promise, 0.10 on all three sets. VOUCH-2 (`caf/recipe.py`, `V2`): exact version (every fit agrees) on Luo and the hydraulic rig, the split version on VitalDB. Against the best of B1 to B7 at that point (learned ones averaged over 3 seeds), chosen on the same data. Paired, 95% interval from 10,000 resamples of worlds (Luo: people; VitalDB: cases; hydraulic: the 36 worlds). A field passes if the interval is above 0; **E1R passes in at least two of three fields.** One-sided p of E1R = the second smallest of the three field p-values. Shown next to it, and leading the text: net right and false blame at the promised limit.
- **Settings:** as §7.5. Learned baselines: seeds 0, 1, 2. VitalDB: the training and validation cases give the fit and the limit, split in half in a fixed random order (seed 0); test cases are the unseen worlds.
- **Where it runs:** VitalDB entirely on this machine (its 1,515 waveform slices are kept here; fetching them again would load the VitalDB server); Luo and the hydraulic rig: VOUCH and B1 to B4 here, the learned baselines on GitHub runners (CPU, `.github/workflows/e1r.yml`, at the `freeze-2` commit only, data downloaded from the source and checked against its checksum, outcome files only as artifacts). Same code and package versions on both.
- **Forecast (Claude, written before the run):** a pass on the plant (the hydraulic rig is real and its relations are strong) and on wearables (VOUCH-2 led B4 by 0.01 to 0.02 on DSADS and REALDISP in development, but 27 people give a tighter limit and B4 gains too); the ICU a tie (development intervals were ±0.15). So a pass in two fields is possible but not likely to be clear.
- **What follows from each outcome:** pass → VOUCH-2 is the method of the paper, E1 and its rerun are reported as the first, failed test; no pass → the paper reports both failures and the plant result, and claims only what passed.

**Run card E1R** (2026-12-24)

- **Commits and commands:** method, test and runners at `freeze-2` = dc6678e (pushed with its tag before any of these data were opened); VitalDB runner 98aab70 (leaves out the one event without data, as §7.5 said, before VitalDB was run). `icu_cases.py --vitaldb`; `e1r.py <hydraulic|luo|vitaldb>` with vouch and classic here and vitaldb learned here (GPU); hydraulic and Luo learned on GitHub runs 51442497789 (6 jobs, 24 min) and 51442518100 (10 jobs, 21 to 37 min each), CPU, data fetched from UCI and figshare and checked against their checksums; then `e1r_test.py` (→ `caf/results/e1r/e1r.txt`). Written after the test, description only: `e1r_outcomes.py` (→ `caf/results/e1r/outcomes.txt`).
- **Seeds:** learned baselines 0, 1, 2; VitalDB split 0; resamples 0. **Time:** about two hours in all. The fault cases built on GitHub and here are the same (case counts per fold agree; the test checks them).
- **Warnings (rule 20):** none in the hydraulic and Luo logs; in VitalDB only the three known ones of missing channels (`caf/fields/icu.py`, B2), as in VTaC.

Net right at equal measured false blame = the promise 0.10 (one broken sensor, medium and large faults, stuck left out; learned baselines: mean of 3 seeds):

| Data | Unseen worlds | VOUCH-2 | B1 | B2 | B3 | B4 | B5 | B6 | B7 |
|---|---|---|---|---|---|---|---|---|---|
| Hydraulic rig | 36 | 0.708 | 0.628 | 0.016 | 0.679 | **0.792** | 0.478 | 0.243 | 0.581 |
| Luo 2020 | 30 | **0.658** | 0.412 | 0.367 | 0.457 | 0.571 | 0.286 | 0.194 | 0.523 |
| VitalDB | 101 | **0.472** | 0.408 | 0.084 | 0.470 | 0.421 | – | – | 0.288 |

| Field | VOUCH-2 minus best baseline, 95% interval | One-sided p | Field passes? |
|---|---|---|---|
| Plant | -0.084 [-0.113, -0.041] against B4 | 0.9997 | no: B4 is better |
| Wearables | +0.087 [-0.078, +0.168] against B4 | 0.2632 | no |
| ICU | +0.002 [-0.090, +0.084] against B3 | 0.4090 | no: a tie |

At the promised limit, VOUCH-2 false blame / net right without stuck: hydraulic 0.000 / 0.684, Luo 0.070 / 0.386, VitalDB 0.109 / 0.485.

**Pass line met? No: no field of three.** One-sided p of E1R = 0.409 (the second smallest of the three). **The forecast was wrong** (it expected a pass on the plant and on wearables). By the rules of §7.4 nothing is changed and run again on these data.

**Level 1 (§9.5, set on 2026-12-29): PASS, 2 of 3 fields** (wearables +0.087, ICU +0.002; plant -0.084 below). The line above is the pass line written before the run, now level 3.

How the cases end at the promised limit (exactly right / nobody named / a healthy sensor named; `caf/results/e1r/outcomes.txt`):

| Data | Faults | VOUCH-2 | Best baseline |
|---|---|---|---|
| Hydraulic | one broken, all kinds | 0.70 / 0.30 / 0.00 | B4 0.79 / 0.20 / 0.01 |
| Hydraulic | two broken, all kinds | 0.04 / 0.23 / 0.00 | B4 0.00 / 0.60 / 0.00 |
| Luo | one broken, all kinds | 0.45 / 0.50 / 0.04 | B4 0.46 / 0.52 / 0.02 |
| Luo | two broken, all kinds | 0.09 / 0.28 / 0.03 | B4 0.00 / 0.50 / 0.01 |
| VitalDB | one broken, all kinds | 0.57 / 0.38 / 0.05 | B3 0.41 / 0.57 / 0.02 |
| VitalDB | two broken, all kinds | 0.24 / 0.23 / 0.02 | B3 0.00 / 0.37 / 0.02 |

- **[FLAG] Plant.** On the real rig B4 is ahead by a clear margin. VOUCH-2's limit there is far too careful: false blame 0.000 at a promise of 0.10, and it names nobody in 30% of faults against B4's 20%. This is the cost of added evidence on the plant that development already showed (§5.10, [FLAG]).
- **[FLAG] Wearables.** The point lead is large (+0.087 on 30 new people) but the interval reaches -0.078: the gain depends on the person. At the promised limit VOUCH-2 and B4 are the same (0.45 and 0.46 exactly right).
- **What holds on all three new sets:** VOUCH-2 names two broken sensors exactly where the best baseline never does (0.04, 0.09, 0.24 against 0.00), and its false blame stays within the promise up to sampling (VitalDB 0.109, interval 0.054 to 0.173).

**Errors found:** none in the run.

**Next:** stop for the joint re-analysis with Pushkar. E2 waits for his go; E8 has to move to the new sets first.

### E1R-2. VOUCH-3 on the same locked test sets (written down on 2026-12-24, before any round-3 sweep)

- **Why.** E1R failed; round 3 changes the method on development data only (§5.11). The three sets of §7.5 stay locked: nothing of them is opened, plotted or analysed between E1R and this run.
- **Exact test:** the E1R test unchanged (`caf/exp/e1r_test.py` and through it `caf/exp/e1_test.py`; promise 0.10; a field passes if the 95% interval of VOUCH minus the best of B1 to B7 at equal measured false blame is above 0; E1R-2 passes in at least two of three fields; one-sided p = the second smallest field p).
- **Only VOUCH runs again.** The baselines' E1R outcome files are reused unchanged: the cases are drawn from fixed seeds, and the test stops if any case differs. VOUCH-3 from `recipe.V3`, frozen at the tag `freeze-3`; the runner refuses to start without it.
- **Not run (2026-12-24):** round 3 kept no change, so VOUCH-3 would be VOUCH-2 and E1R-2 would repeat E1R exactly (§5.11, rule 6).
- **[FLAG] Second use of these sets.** Their E1R numbers are known. The paper reports E1 (first sets), E1R and E1R-2 side by side and names E1R-2 as a second use of the E1R sets; the choice of VOUCH-3 rests only on the rule of §5.11.
- **Round 4 (2026-12-25).** If §5.13 keeps a change, VOUCH-3 = VOUCH-2 plus that change and this run happens once, with the same test. The copy numbers of the locked sets are computed by the same code inside the run (`caf/exp/icu_copy.py` for the VitalDB cases; the wearable and plant fields compute their own).
- **Round 4 result (2026-12-25): R4-A is kept** (§5.13), so this run happens once: VOUCH-3 = `recipe.V3` at the tag `freeze-3`, the test unchanged. The copy numbers are computed inside the run: `caf/exp/icu_copy.py vitaldb` adds them to E1R's VitalDB case file and checks that nothing else in it changes; Luo and the hydraulic rig compute their own (`caf/exp/e1r2.py`, `get`). All three run here; only VOUCH runs, as in E1R.
- **Forecast (Claude, written before the run):** no pass. On development data R4-A moved Δ by +0.015 to +0.055 per set; added to E1R's intervals, the plant stays below B4 (-0.084 [-0.113, -0.041] at E1R) and the intervals of wearables (+0.087 [-0.078, +0.168]) and the ICU (+0.002 [-0.090, +0.084]) still reach below 0. Wearables is the field most likely to pass. Expected change of VOUCH minus the best baseline against E1R: +0.02 to +0.05 per field.

**Run card E1R-2** (2026-12-25)

- **Commit and commands:** method, test and runners at `freeze-3` = f90afb5 (pushed with its tag before any locked set was opened). `icu_copy.py vitaldb` (490 records, 8,414 alarm cases, 169 s with 4 workers; its check that nothing else in the case file changes passed); `e1r2.py vitaldb` (1 fold, 4 s), `e1r2.py hydraulic` (6 folds, 45 to 156 s each), `e1r2.py luo` (10 folds, 146 to 702 s each), all here on the CPU; then `e1r2_test.py` (→ `caf/results/e1r2/e1r2.txt`). Only VOUCH-3 ran; the baselines are E1R's outcome files, and every fold's cases equal E1R's (the runner checks the cases, fault names and worlds against both baseline files). The copy kind was in use on all three sets: a part whose kind the field does not compute stops the run. Nothing else was computed on these sets.
- **Seeds:** as E1R (the cases come from E1R's fixed seeds; resamples 0). **Time:** about half an hour in all.
- **Warnings (rule 20):** none in the hydraulic and Luo logs; in VitalDB only the known one of missing channels (`caf/fields/icu.py`, the median of a calm stretch without data), as in E1R.

Net right at equal measured false blame = the promise 0.10 (one broken sensor, medium and large faults, stuck left out; the baselines' numbers are E1R's):

| Data | Unseen worlds | VOUCH-3 | B1 | B2 | B3 | B4 | B5 | B6 | B7 |
|---|---|---|---|---|---|---|---|---|---|
| Hydraulic rig | 36 | **0.795** | 0.628 | 0.016 | 0.679 | 0.792 | 0.478 | 0.243 | 0.581 |
| Luo 2020 | 30 | **0.714** | 0.412 | 0.367 | 0.457 | 0.571 | 0.286 | 0.194 | 0.523 |
| VitalDB | 101 | **0.509** | 0.408 | 0.084 | 0.470 | 0.421 | – | – | 0.288 |

VOUCH-2 at E1R: 0.708, 0.658 and 0.472.

| Field | VOUCH-3 minus best baseline, 95% interval | One-sided p | Field passes? |
|---|---|---|---|
| Plant | +0.003 [-0.032, +0.049] against B4 | 0.4359 | no: a tie |
| Wearables | +0.143 [-0.022, +0.232] against B4 | 0.0443 | no: the interval reaches below 0 |
| ICU | +0.040 [-0.060, +0.106] against B3 | 0.2040 | no |

At the promised limit, VOUCH-3 false blame / net right without stuck: hydraulic 0.028 / 0.773, Luo 0.070 / 0.473, VitalDB 0.089 / 0.496 (VOUCH-2 at E1R: hydraulic 0.000 / 0.684, Luo 0.070 / 0.386, VitalDB 0.109 / 0.485).

**Pass line met? No: no field of three.** One-sided p of E1R-2 = 0.204 (the second smallest of the three). The forecast held for the verdict and for the field most likely to pass (wearables), but VOUCH minus the best baseline rose by more than it said on the plant (+0.087) and on wearables (+0.056), and as it said on the ICU (+0.038). By the rules of §7.4 nothing is changed and run again on these data.

**Level 1 (§9.5, set on 2026-12-29): PASS, 3 of 3 fields** (plant +0.003, a tie that passes; wearables +0.143, ICU +0.040). The line above is the pass line written before the run, now level 3.

- [FLAG] **Wearables: no pass, by the rule.** The point lead is large (+0.143 on 30 new people) and p = 0.044, but the interval reaches -0.022. The paper reports a failed field, not a "nearly significant" one.
- [FLAG] **Where the gain comes from on these sets is not known.** On development data all of R4-A's gain is replay, and it costs every other fault (§5.13, report 1). Splitting E1R-2 by fault kind would be an analysis of the locked sets, which Pushkar has ruled out; it is not done, and the paper can state the development split only.
- [FLAG] **Second use of these sets**, as written before the run: E1, E1R and E1R-2 are reported side by side, and VOUCH-3 was chosen on development data only (§5.13). Any further use of these sets is Pushkar's call.
- [FLAG] **These numbers are this machine's** (found after the run, on development data; §5.13, report 4). The copy search of Luo 2020 and VitalDB runs on float32 dot products, where the CPU's BLAS kernel settles near ties; another kernel moved DSADS and REALDISP by at most 0.0001 of net right, so Luo and VitalDB may move as little on another machine. The hydraulic rig is searched in float64.
- **What holds:** VOUCH-3 names more faults right than VOUCH-2 on all three sets, at equal false blame (above) and at the promised limit (+0.089, +0.087, +0.011 net right without stuck), and its false blame at the promised limit stays within the promise on all three (0.028, 0.070, 0.089). The plant moves from a clear loss against B4 to a tie.

**Errors found:** none in the run; the one crash it could have hit was fixed before it (§15, row 25).

**Next:** stop before E2, for the joint re-analysis with Pushkar. Reports 3 and 4 of §5.13 finish on development data.

### E1R-3. VOUCH-3 with round 5's two changes on the same locked test sets (written down on 2026-12-29, before the run)

> **In plain words.** Pushkar asked on 2026-12-29 ("run the e1 and R5C and R5J combi is on test set") to run E1 on the three locked test sets with round 5's two changes together: the copy check as a branch of its own (R5C, every field) and the ICU's joint relation fitted on windows (R5J, ICU only). Neither change passed round 5's rule on development data, so this run tests a method the rule did not choose. VOUCH-3 runs again beside it on the same cases and the same machine, so the two can be compared directly. Fifth use of these sets.

- **Why.** Pushkar's word, after round 5's VOUCH line (§5.14). R5C passed rules 1 to 4 (+0.0168 over VOUCH-3; all seven leave-one-out pools) and failed rule 8 (D̄ without replay +0.0701 against VOUCH-2's +0.0889). R5J added +0.0056 (rule 1 needs +0.010). Their combination exists only in the ICU (sweep r5's "R5J+R5C": CinC +0.079 and VTaC +0.090 against the best baseline, VOUCH-3 +0.071 and +0.049); rule 3 of §5.11 never tested it, since R5J was not kept.
- **Method, "the combination":** `recipe.V3` with `branch=("copy",)` in every field, and in the ICU the joint relation fitted on windows (`joint_rows = "window"`): exactly sweep r5's arms "R5C copy branch" (plant, wearables) and "R5J+R5C" (ICU) (`caf/exp/e1r3.py`, `arms`). `caf/tests/test_e1r3.py` checks this against `caf/exp/dev2.py`, and a smoke run of the runner on development VTaC repeats sweep r5's file bit for bit. Not named VOUCH-4: no rule chose it (§5.14, "Both").
- **Two arms in one run, on the same cases:** "VOUCH" = the combination; "V3 check" = VOUCH-3 again, which should repeat E1R-2's outcome files (counted, not a stop: GitHub's CPU kernel may differ from this machine's, §5.13 report 4, §5.14).
- **Exact test: E1R's, unchanged** (`caf/exp/e1r3_test.py`, through it `caf/exp/e1r_test.py` and `caf/exp/e1_test.py`): net right at equal measured false blame = the promise 0.10 (one broken sensor, medium and large faults, stuck left out) against the best of B1 to B7, whose numbers are E1R's outcome files; every fold's cases are checked equal to E1R's before anything is scored; 95% intervals from 10,000 resamples of worlds.
- **Pass line, level 1 (§9.5), decides:** a field passes if the combination minus the best baseline is at least 0, read from the unrounded number; E1R-3 passes in at least two of three fields. **Level 2, shown:** false blame at the promised limit against 0.10, per set. **Level 3, shown:** the line written before E1R (the interval above 0) and the one-sided p.
- **Also shown, not deciding:** the combination minus VOUCH-3 ("V3 check") per field, each at equal measured false blame on its own curve, paired over worlds, with its 95% interval; false blame at the promised limit of both; whether "V3 check" repeats E1R-2.
- **Not computed:** anything per fault kind, rule 8's "without replay" included (Pushkar: the locked sets are not analysed); no plot, no look at single cases.
- **Where:** the hydraulic rig and Luo 2020 on GitHub CPU (`.github/workflows/e1r3.yml`: one job per fold, data from their sources with checksums, artifacts = outcome files and logs only, kept 7 days), because round 5's runs hold this machine's memory; VitalDB here (E1R-2's case file with copy numbers, `data/proc/vitaldb/e1r_cases_copy.pkl`; one fold). The runner refuses to start without the tag `e1r3` (this commit, pushed before any locked set is opened); on GitHub the commit must carry it.
- **[FLAG] Fifth use of these sets, with a method the development rule rejected.** Their E1R, E1R-2, E3R and E8R numbers are known. If the combination were adopted because it does better here, the locked sets would have chosen the method; the paper would have to say so, and E1R-2 (VOUCH-3, chosen on development data only) stays the clean result. Which method the paper names is Pushkar's decision after this run.
- **[FLAG] Two machines.** E1R-2 ran here; this run's hydraulic and Luo arms run on GitHub. The comparison with VOUCH-3 uses "V3 check" from the same job, so it is on one machine; the comparison with the baselines is as in E1R, whose classic baselines ran on GitHub and learned ones here.
- **Forecast (Claude, written before the run):** level 1 passes, 3 of 3. The combination minus VOUCH-3: plant +0.01 to +0.05 (on development data R5C gained most on the plant, +0.054 on multi-mode TEP and +0.011 on TEP, through a lower limit for faults nobody replayed), wearables 0.00 to +0.02 (development +0.005 to +0.017), ICU 0.00 to +0.04 (CinC +0.008, VTaC +0.041). So against the best baseline about plant +0.01 to +0.05, wearables +0.14 to +0.16, ICU +0.04 to +0.08. Level 3: whether wearables' interval clears 0 is a coin toss; plant and ICU do not clear it. False blame at the promised limit rises a little with the lower limit: VitalDB 0.08 to 0.11 (VOUCH-3 0.089), at risk of passing 0.10. "V3 check" repeats E1R-2 on the hydraulic rig; on Luo a few folds may differ in the fourth decimal.

**Run card E1R-3** (2026-12-29)

- **Commit and commands:** runners, test and workflow at the tag `e1r3` = a61ed72 (pushed before any locked set was opened). `e1r3.py vitaldb --procs 1` here (1 fold, 3 s; the cases equal E1R's classic and learned files); the hydraulic rig and Luo 2020 on GitHub (`.github/workflows/e1r3.yml`, runs 52580301503 and 52580316103, one job per fold: rig 41 to 105 s, Luo 252 to 521 s per fold); then `e1r3_test.py` here (50 s; every fold's cases equal E1R's classic and learned files) → `caf/results/e1r3/e1r3.txt`. Only the combination and VOUCH-3 ran; the baselines are E1R's outcome files. Nothing else was computed on these sets.
- **Machines:** GitHub's runners differ: OpenBLAS kernel Haswell on 3 of 16 jobs (rig folds 0 and 1, Luo fold 5; AMD EPYC 7763) and SkylakeX on 13 (AMD EPYC 9V45 or 9V74, Intel Xeon 8370C); VitalDB on this machine. **Seeds:** as E1R (the cases come from E1R's fixed seeds; resamples 0).
- **Warnings (rule 20):** none in the GitHub logs; in VitalDB only the known one of missing channels (`caf/fields/icu.py`, line 66, 233 times), as in E1R and E1R-2.

Net right at equal measured false blame = the promise 0.10 (one broken sensor, medium and large faults, stuck left out; the baselines' numbers are E1R's):

| Data | Unseen worlds | Combination | VOUCH-3 (V3 check) | B1 | B2 | B3 | B4 | B5 | B6 | B7 |
|---|---|---|---|---|---|---|---|---|---|---|
| Hydraulic rig | 36 | **0.794** | 0.795 | 0.628 | 0.016 | 0.679 | 0.792 | 0.478 | 0.243 | 0.581 |
| Luo 2020 | 30 | **0.737** | 0.714 | 0.412 | 0.367 | 0.457 | 0.571 | 0.286 | 0.194 | 0.523 |
| VitalDB | 101 | **0.538** | 0.509 | 0.408 | 0.084 | 0.470 | 0.421 | – | – | 0.288 |

| Field | Combination minus best baseline, 95% interval | One-sided p | Level 1 (decides) | Level 3 (line written before E1R) |
|---|---|---|---|---|
| Plant | +0.003 [-0.032, +0.050] against B4 | 0.4560 | pass (+0.0026, a tie) | no |
| Wearables | +0.166 [+0.009, +0.248] against B4 | 0.0206 | pass | **pass** |
| ICU | +0.068 [+0.004, +0.141] against B3 | 0.0206 | pass | **pass** |

**Level 1 (§9.5): PASS, 3 of 3 fields.** Level 3: pass in 2 of 3 fields (wearables, ICU); one-sided p of E1R-3 = 0.021 (the second smallest of the three). Level 2: at the promised limit the combination's false blame is 0.000 on the rig, 0.070 [0.000, 0.159] on Luo and 0.099 [0.045, 0.158] on VitalDB, within the promise on all three; net right without stuck there 0.774, 0.477 and 0.536 (VOUCH-3 at E1R-2: 0.773, 0.473, 0.496).

The combination minus VOUCH-3, on the same cases and the same machine (shown, not deciding):

| Field | Difference at equal measured false blame, 95% interval | One-sided p | False blame at the promised limit, combination / VOUCH-3 |
|---|---|---|---|
| Plant | -0.000 [-0.011, +0.017] | 0.6137 | 0.000 / 0.028 |
| Wearables | +0.023 [-0.007, +0.070] | 0.1568 | 0.070 / 0.070 |
| ICU | +0.029 [+0.001, +0.104] | 0.0219 | 0.099 / 0.089 |

**"V3 check" repeats E1R-2:** VitalDB bit for bit; on GitHub every outcome and false-blame table of the version the test reads is equal on all 16 folds, except 2 detection delays of 28 × 1,063 on Luo fold 2, which no number of the test uses; the cut values differ in their last digits (largest relative difference 2.0e-12 on the rig, 4.0e-4 on Luo, the float32 copy search of §5.13 report 4); in the version "plus", which the test does not read, 3 of 317,660 outcome codes differ on Luo. So the comparison with VOUCH-3 above is a comparison with E1R-2's numbers.

- **Forecast against the result:** level 1, 3 of 3, held. The combination minus VOUCH-3: plant forecast +0.01 to +0.05, result -0.000 (missed: no gain on the rig, unlike multi-mode TEP); wearables 0.00 to +0.02, result +0.023 (just above); ICU 0.00 to +0.04, result +0.029. Level 3: wearables' coin toss came up pass, and the ICU passed against the forecast. VitalDB's false blame at the limit 0.099, inside the forecast 0.08 to 0.11 and at the promise. "V3 check" was forecast bit for bit on the rig: its outcomes are, its cut values are not (last digits).
- [FLAG] **The line written before E1R passes for the first time on the locked sets (2 of 3), with a method no development rule chose and on the fifth use of these sets.** E1R-2 (VOUCH-3, chosen on development data only) stays the result that needs no such note: level 1, 3 of 3; level 3, 0 of 3. If the paper names the combination, it says that it was run on these sets after round 5's rule had rejected it, and reports E1R, E1R-2 and E1R-3 side by side.
- [FLAG] **Where the gain over VOUCH-3 sits:** only the ICU's difference has an interval above 0 (+0.029 [+0.001, +0.104]); wearables +0.023 reaches below 0; on the rig the two are equal. Splitting it by fault kind would be an analysis of the locked sets (Pushkar's rule); not done.
- [FLAG] **VitalDB's false blame at the promised limit is 0.099**, at the promise (interval up to 0.158; VOUCH-3 0.089). The lower limit of the copy branch costs false blame there, as on development VTaC (+0.022 for R5C alone, +0.003 with R5J, §5.14).

**Errors found:** one in the test, not in a number. Its check that "V3 check" repeats E1R-2 compared the cut values bit for bit, so a CPU's last digits counted as a difference ("0 of 10" and "0 of 6" folds); fixed to compare the outcome tables the test reads and to show the largest difference of the cut values, and the test run again (§15, row 32). No number of the test changes.

**Decision (2026-12-30, Pushkar):** VOUCH-3 stays the method of the paper; R5C and R5J are not adopted, and no further work on E1 or E2 is done. E1R-2 stays E1's locked result; E1R-3 is reported as a variant tried on the fifth use of these sets, with the [FLAG]s above. E3 and E3R are unaffected (their arms around a detector use neither change). Round 5's E3 line is still running (§5.14).

### E2. Faults we did not make

| Data | Task | What counts as right | What counts as false blame |
|---|---|---|---|
| HuGaDB | Name the broken gyroscopes out of six, per recording (182 mixed files, 11 people) | Exactly the listed ones; also per sensor | A listed-healthy sensor is blamed |
| REALDISP | React to units placed by the user or wrongly on purpose | Share of recordings with any blame, against the ideal recordings of the same people. Which unit cannot be scored (§7.2) | Blame in the ideal-placement recordings |
| LBNL | 8 sensor-bias cases against 12 equipment faults of a kind never trained on | Blame on the biased sensor | Any blame during an equipment fault |
| 3W | Real well events, with naturally frozen signals | The frozen signal | Blame on a live sensor during a real event |

- **Also:** HuGaDB without the plain clipping check, to see whether more than the obvious symptom is found. The 283 recordings with all six broken should end as "can't tell".
- **Pass.** Better than the best baseline on HuGaDB and on LBNL. **From 2026-12-29 (§9.5): VOUCH minus the best baseline at least 0 on both.**
- **[FLAG]** Half of LBNL's sensor faults sit on outdoor temperature, which looks like a boundary sensor. But the mixed-air temperature does depend on it. Decide before opening: it counts as a boundary sensor only if no measured signal depends on it.
- **Exact test, written down on 2026-12-22 before any E2 run** (`caf/exp/e2.py`, `caf/exp/e2_test.py`). A run is a whole recording (HuGaDB, REALDISP two-minute runs) or a day (LBNL); a unit is named if its score passes the cut anywhere in the run, as for false blame everywhere else.
  - *HuGaDB:* a world is a person; the 11 people with mixed recordings are tested one at a time, with fit, scales and limit from the healthy recordings of the 12 other people who have any. RIGHT = at least one listed-corrupted unit named and no listed-healthy one (cells the authors left empty count for neither); EXACT = exactly the listed units. False blame = share of the person's healthy recordings with any unit named (two of the 11 have none and add to RIGHT only). Also shown: per unit, and the 283 six-of-six recordings.
  - *LBNL:* three folds, one kind of equipment fault left out (four cases) with the healthy year and the other eight cases as training worlds. RIGHT on a supply-air bias day = only the supply-air temperature named; false blame = share of days of a held-out equipment case with any blame; only days with at least 12 usable hours count. Each bias case is scored by all three folds and averaged.
  - *Both:* share RIGHT at measured false blame 0.10, VOUCH (exact) against the best of B1 to B7 (learned: mean of 3 seeds), 95% interval from 10,000 resamples (HuGaDB: people; LBNL: equipment cases and bias cases). E2 passes if both intervals are above 0; one-sided p of E2 = the larger of the two.
  - *REALDISP:* VOUCH and B1 to B4 only, share of two-minute runs with a blame in self-placed and mutual recordings against the ideal ones of the same person, at the promised limit 0.10. No pass line.
- **Changes forced by the data, found before scoring (§7.4):** the four outdoor-air bias files of LBNL are identical to each other and carry no trace of a bias, so LBNL keeps only its four supply-air bias cases. **3W is left out of E2**: its run definitions were never written before the freeze, and its only "right answer" (a frozen signal) would be defined by a rule close to our own stuck check. It is first in the cut order of §13.

**Written down on 2026-12-26, before any E2 run** (Pushkar's go "start e2"; `caf/exp/e2.py`, `caf/exp/e2_test.py`, `caf/bench_fresh.py`):

- **Method: VOUCH-3** (`recipe.V3`, tag `freeze-3`; the method files are unchanged since the tag): HuGaDB `V3["hugadb"]` (the wearable settings with up to three sensors at once, as `recipe.HUGADB`), LBNL `V3["plant"]`, REALDISP `V3["wearables"]`. The test of 2026-12-22 is unchanged; "VOUCH (exact)" there is VOUCH-3's exact version. The runner refuses to start without the tags `freeze-1` and `freeze-3`. The kernel fix of §5.13 is not made: VOUCH-3 runs as frozen.
- **Copy numbers, computed inside the run** by the code of sweep r4a and E1R-2 (`caf/fields/copycheck.py`). REALDISP: through the wearable field (`Imu.copy`), every recording file searched in itself. LBNL: "copy" added to the plant field's kinds, every sensor against its own past in the day. HuGaDB builds its own field, so the same check is written for it (`HugadbBench._copies`): the accelerometer and the gyroscope of every unit against the recording's own past, a kind of its own with floor 0.02, out of the joint relation, exactly as `Imu.field` does. A VOUCH-3 run whose field lacks the kind stops. Tested on made-up data only (`caf/tests/test_e2.py`: an exact replay of one gyroscope reaches the cap; nothing else repeats).
- **VOUCH-2 shown, not tested:** `recipe.V2` on the same benches without copy numbers. It shows what the copy check does to faults that nobody replayed, which report 4 of §5.13 warns about. It is never the best baseline.
- **Baselines:** B1 to B7 as written on 2026-12-22, on benches without copy numbers (as in E1, E1R and E1R-2).
- **[FLAG] REALDISP is development data since §7.5:** its ideal recordings helped choose VOUCH-2 and VOUCH-3. Its self-placed and mutual recordings were never loaded. Its rows stay description, as written.
- **[FLAG] One machine:** every E2 run is on this computer. Where a HuGaDB or REALDISP recording is long, its copy search runs on float32, and this machine's OpenBLAS kernel settles near ties (§5.13, report 4); another machine may move those numbers a little. LBNL's days are searched in float64.
- **Forecast (Claude, written before the run): no pass.**
  - HuGaDB: VOUCH-3 ahead of the best baseline, because a corrupted gyroscope breaks the check that gravity turns the way the gyroscope says, which no baseline has. Whether the interval clears 0 over 11 people is open.
  - LBNL: a tie or a loss. An unseen equipment fault in the coil changes the supply-air temperature's relations as its bias does, and with one sensor at a time VOUCH must blame someone or no one.
  - VOUCH-3 minus VOUCH-2: 0 to -0.05 on LBNL (healthy copy evidence lifts the limit), within ±0.03 on HuGaDB.

**Run card E2** (2026-12-26)

- **Commits and commands:** definitions 9da86b7 (before any run); the scorer's seed fix 3033301 and the fixes of errors 1 and 2 below 61804b6, all before any E2 number was read. `caf/exp/e2.py <hugadb|lbnl|realdisp> <vouch|vouch2|classic>` (VOUCH-3, VOUCH-2, B1 to B4; 3 or 4 workers) and `e2.py <hugadb|lbnl> learned --procs 2` (B5 to B7, on the RTX 4060), all here; LBNL's VOUCH-3, VOUCH-2 and B1 to B4 ran after the fixes. Then `caf/exp/e2_test.py` (→ `caf/results/e2/e2.txt`). Logs in `logs/e2/` (not in git).
- **Seeds:** learned baselines 0, 1, 2; B7's training faults 0; resamples 0. **Time:** VOUCH and B1 to B4 1 to 15 minutes per set (the copy search: REALDISP 15, LBNL 10, HuGaDB 1); the learned baselines 105 minutes on HuGaDB, 27 on LBNL.
- **Warnings (rule 20):** only in the first LBNL baseline run (error 2); none in any other log.

Share right at measured false blame 0.10 (learned: mean of 3 seeds):

| Data | VOUCH-3 | VOUCH-2 | B1 | B2 | B3 | B4 | B5 | B6 | B7 |
|---|---|---|---|---|---|---|---|---|---|
| HuGaDB (11 people) | 0.014 | 0.014 | 0.019 | 0.004 | 0.079 | 0.051 | 0.039 | 0.045 | **0.183** |
| LBNL (4 bias cases, 12 equipment cases) | 0.004 | 0.004 | 0.007 | 0.000 | **0.047** | 0.038 | 0.000 | 0.000 | 0.002 |

| Data | VOUCH-3 minus best baseline, 95% interval | One-sided p | Passes? |
|---|---|---|---|
| HuGaDB | -0.170 [-0.334, +0.018] against B7 | 0.9454 | no |
| LBNL | -0.043 [-0.095, -0.010] against B3 | 0.9989 | no: a loss |

HuGaDB at the promised limit 0.10, per recording (right, exact) and per gyroscope (share of the listed-corrupted and of the listed-healthy ones named):

| Method | False blame | Right | Exact | Corrupted named | Listed-healthy named | Six-of-six with nobody named |
|---|---|---|---|---|---|---|
| VOUCH-3 | 0.031 | 0.004 | 0.000 | 0.002 | 0.034 | 0.986 |
| VOUCH-2 | 0.031 | 0.004 | 0.000 | 0.002 | 0.034 | 0.986 |
| B1 | 0.011 | 0.011 | 0.000 | 0.006 | 0.004 | 0.986 |
| B2 | 0.023 | 0.004 | 0.000 | 0.002 | 0.002 | 0.973 |
| B3 | 0.040 | 0.007 | 0.000 | 0.004 | 0.000 | 0.904 |
| B4 | 0.123 | 0.058 | 0.000 | 0.031 | 0.022 | 0.904 |
| B5 | 0.041 | 0.030 | 0.000 | 0.232 | 0.109 | 0.945 |
| B6 | 0.007 | 0.009 | 0.000 | 0.118 | 0.062 | 1.000 |
| B7 | 0.047 | 0.095 | 0.000 | 0.077 | 0.025 | 0.932 |

LBNL at the promised limit: no method names any sensor on any counted day (false blame and right 0.000 for all nine).

REALDISP (description; development data since §7.5), share of two-minute runs with a blame at the promised limit:

| Method | Ideal | Self-placed | Mutual |
|---|---|---|---|
| VOUCH-3 | 0.038 | 0.578 | 0.152 |
| VOUCH-2 | 0.042 | 0.570 | 0.148 |
| B1 | 0.037 | 0.563 | 1.000 |
| B2 | 0.046 | 0.211 | 0.287 |
| B3 | 0.042 | 0.499 | 0.504 |
| B4 | 0.044 | 0.404 | 0.278 |

**Pass line met? No.** E2 main test: no pass (HuGaDB no, LBNL no); one-sided p of E2 = 0.9989 (the larger of the two). The forecast held for the verdict, for LBNL (a loss) and for VOUCH-3 minus VOUCH-2 (0.000 on both); it failed for HuGaDB, where VOUCH-3 is not ahead and B7 is. By the rules of §7.4 nothing is changed and run again on these data.

**Level 1 (§9.5, set on 2026-12-29): no pass, 0 of 2** (HuGaDB -0.170, LBNL -0.043). The line above is the pass line written before the run, now level 3.

- [FLAG] **The second half of C1 fails.** "Also on faults we did not create" (§0.2) cannot be claimed: on both sets whose faults nobody added, VOUCH-3 names almost none of them at 10% false blame and is below the best baseline, clearly so on LBNL.
- [FLAG] **VOUCH-3 barely reacts to HuGaDB's corrupted gyroscopes.** At the promised limit it names 0.002 of the listed-corrupted gyroscopes and 0.034 of the listed-healthy ones, so a named gyroscope is more often a healthy one. B5 (an autoencoder per sensor) names 0.232 of the corrupted ones (0.109 of the healthy), and B7, trained on added faults, is best at equal false blame (0.183). What the listed corruption looks like was not examined: that would make HuGaDB development data, which is Pushkar's call.
- [FLAG] **LBNL's supply-air bias is almost invisible to every method:** none reaches 0.05 right at 10% false blame, and at the promised limit nobody names anything. A likely reason, not examined: the temperature loop drives the biased reading back to its setpoint, so the reading itself looks normal and the fault shows in the valve and the zones. B3 and B4, which read all sensors at once, do best (0.047, 0.038).
- [FLAG] **The copy check does nothing here.** VOUCH-3 and VOUCH-2 agree to three decimals in every HuGaDB and LBNL row (their scores differ in every fold, but neither names these faults), and REALDISP moves by at most 0.008: no replay, so no gain, and no visible cost.
- **What holds:** VOUCH-3's false blame at the promised limit stays within the promise (HuGaDB 0.031, LBNL 0.000, REALDISP's ideal recordings 0.038), but it holds by naming almost nothing.
- **REALDISP:** VOUCH-3 blames 0.578 of the two-minute runs with self-placed units and 0.152 of those with units placed wrongly on purpose, against 0.038 with ideal placement; B1 blames every run of the second kind (1.000).

**Errors found:**

| # | What | Found by | Fixed? |
|---|---|---|---|
| 1 | The LBNL bench asked for `damper_stuck_100_annual.csv`; the archive holds that case (214 days, §7.4) as `damper_stuck_100_annual_short.csv` | the crash of the first LBNL VOUCH runs, before any output | yes (61804b6); no LBNL output existed |
| 2 | `linear.few` floored variances at 1e-300, which is 0 in float32. LBNL's moments are float32 and six of its inputs never move in the training worlds, so the partner selection divided by zero and its NaN changed the partners in 108 of the 216 target fits of every fold (one fit on all training worlds and one per world left out; coefficients off by up to 395) | RuntimeWarnings in the first LBNL baseline log (rule 20), before any E2 number was read; then the selection repeated in float64 on the training worlds only (`few` of VOUCH and B2) | yes (61804b6): an input whose variance is not positive is never a partner. Afterwards every LBNL relation has the partners of float64 (coefficients within 2·10⁻⁹). The output is bit-identical wherever the old code did not divide by zero (`caf/tests/test_few_float32.py`), and none of the other 696 saved logs shows that division, so no earlier number changes. LBNL's VOUCH-3, VOUCH-2 and B1 to B4 ran again; the old outputs are kept apart in `data/proc/e2/bad_lbnl_float32_few/` and used nowhere (§15, row 27) |
| 3 | The scorer's rows at the promised limit showed the learned baselines' seed 0 only (the test itself was already the mean of 3 seeds) | reading the scorer during the run | yes (3033301), before any score |
| 4 | The bullet written before the run says the method files are unchanged since `freeze-3`; fix 2 changed `caf/fields/linear.py` | writing this card | stated here; fix 2 changes no earlier number |

**Next:** stop for review with Pushkar (one stage per go). E8 must move to the new sets.

**E2 diagnosis: where VOUCH-3 loses the faults nobody added** (Pushkar's go of 2026-12-26, after the proposal in chat; written down before it ran; `caf/exp/diag_e2.py`, `caf/exp/diag_e2_test.py` → `caf/results/e2/diag_e2.txt`)

- **Status of the data:** HuGaDB and LBNL are examined here, after E2 and on its outputs. E2 stays as it ran. What these two sets count as from now on is Pushkar's to decide later. 3W stays closed (never opened for scoring); the locked sets of §7.5 are not read. Nothing here changes the method; there is no pass line.
- **Expected causes, written before looking:**
  - *H1, HuGaDB, the limit:* the accelerometers reach only 2 g (§7.4), so healthy feet sit at full scale while walking and running; VOUCH's inside checks (range, flat top) fire on that, those healthy peaks set the limit, and no broken gyroscope clears it. **Yes** if most of the healthy left-out peaks at or above the promised limit have their largest evidence in the inside kind at a foot unit, with range or flat top as its largest check, and the foot accelerometers sit at full scale in a clear share of healthy windows.
  - *H2, HuGaDB, the features:* VOUCH sees a gyroscope through its motion energy and the turn check only, so a corruption that keeps the energy is invisible. **Yes** if the best of a few raw-signal statistics of the gyroscope separates listed-broken from listed-healthy gyroscopes clearly better (AUC higher by 0.10 or more) than the best of VOUCH's own numbers for that unit.
  - *H3, HuGaDB, the labels:* some listed-broken gyroscopes look healthy, or are broken only part of the time. **Yes** if at most half of the listed-broken gyroscopes lie outside the healthy range (0.5% to 99.5%, same unit and activity) of any statistic; the same share is shown for the listed-healthy gyroscopes of the same recordings.
  - *H4, LBNL, the control loop:* the supply-air temperature's relations may use the setpoints and commands as partners; the controller holds the biased reading at its setpoint, so its relation stays intact and the bias shows in the valve and the zones. **Yes** if its relations use a loop signal (setpoint or valve command) as a partner in every fold, and its relation error on bias days stays inside the healthy range while other relations move more.
  - *H5, LBNL, the limit:* the worlds that set the limit are equipment faults, real changes larger than a 2 to 4 °F bias. **Yes** if on most bias days the supply-air temperature's VOUCH-3 score stays below the promised limit, which the left-out equipment-fault worlds set.
- **Stage ladder on the real labels** (`caf/diag.py`, as §5.12; the unit is the run, a recording or a day, as in the E2 test; cuts at measured false blame 0.10): seen (an alarm of `caf/diag.py` or VOUCH-3 fires), the unit that stands out is a listed-broken one, the gate lets a listed-broken unit score, its score clears the cut, right with one fit, right with every fit (the E2 number), right at the promised limit. Unseen = no probe sees it (the alarms, VOUCH-3, B1 to B7). First check: the diagnosis's VOUCH-3 equals E2's outcome files.
- **Baselines:** B5 rerun with seed 0 on all 11 HuGaDB folds, keeping the error of every signal: which signal (accelerometer or gyroscope, which axis) carries its blame of a broken unit. B7 reads VOUCH's own numbers plus estimator residuals, so its catches are crossed with the H2 statistics, from E2's files. B3 and B4 (LBNL, from E2's files): the supply-air temperature's rank and share of the day's blame on bias days against equipment days; they read the 12 sensors only, no setpoint or command, unlike VOUCH's relations.

**E2 diagnosis results** (2026-12-26; written down at 37353dc; `caf/exp/diag_e2.py <hugadb|lbnl|stats|b5>`, then `caf/exp/diag_e2_test.py` → `caf/results/e2/diag_e2.txt`; every fold's VOUCH-3 equals E2's outcome files, which the runner checks; the B5 rerun equals E2's B5 seed 0 exactly)

| Stage (measured false blame at most 0.10 unless noted) | HuGaDB (182 mixed recordings) | LBNL (bias days) |
|---|---|---|
| Seen by VOUCH-3 or its alarms | 0.128 | 0.054 |
| The unit that stands out is a broken one (no cut) | 0.436 | 0.116 |
| The gate lets a broken unit score (no cut) | 0.614 | 0.557 |
| A broken unit clears VOUCH-3's cut | 0.015 | 0.004 |
| Right, one fit | 0.012 | 0.015 |
| Right, every fit (the E2 test's rule) | 0.015 | 0.004 |
| Right at the promised limit | 0.004 | 0.000 |
| Unseen by every probe (alarms, VOUCH-3, B1 to B7) | 0.555 | 0.836 |

| Expected cause | Verdict by the written rule | What the numbers say |
|---|---|---|
| H1, HuGaDB, the limit | no | 44 of 1,636 healthy left-out recordings reach the promised limit; 80% of them through the between relations, at the left foot (55%) and left thigh (36%); the inside ones are all spike checks. Feet do sit at full scale (median 5.8% of the samples, 52% of the recordings at least 5%), but that does not set the limit through range or flat top |
| H2, HuGaDB, the features | no | best raw statistic (gyroscope saturation) 0.595 against VOUCH's best number 0.657 (the accelerometer's mean y, which mostly says where the unit sits: 0.594 within each position). Nothing separates listed-broken from listed-healthy gyroscopes well |
| H3, HuGaDB, the labels | no | 71% of the listed-broken gyroscopes lie outside the healthy range of some statistic, but so do 56% of the listed-healthy gyroscopes of the same recordings |
| H4, LBNL, the control loop | no | the valve command is a partner of the supply-air temperature in every fold, but its relation does move on bias days (median error 0.349 against 0.106 on healthy days, the largest of the 12 sensors); the reading minus its setpoint moves with the bias (-2.53, -1.15, +1.23, +2.39 °F for biases of -4, -2, +2, +4, against +0.43 in the healthy year), so the loop does not hide it |
| H5, LBNL, the limit | yes, for another reason | the promised limit is infinite in every fold: K = 8 training worlds in each fold, and the limit of T1 needs 1/(K+1) ≤ 0.10, so K ≥ 9 |

- [FLAG] **E2's LBNL design cannot reach its promise.** With 8 training worlds per fold the promised limit at 0.10 is infinite for every method, so E2's LBNL rows at the promised limit say nothing; its test at measured false blame 0.10 stands. Written down on 2026-12-22 without checking the number of worlds against the promise; DSADS got its promise of 0.125 for exactly this reason (7 worlds, §7.4).
- [FLAG] **HuGaDB's labels do not mark broken and healthy gyroscopes apart well.** In mixed recordings 18% of the gyroscopes listed as healthy are saturated in at least 1% of their samples and 18% vary more than 99% of the same unit in healthy recordings, against 0.0% and 1.2% in healthy recordings (listed-broken: 33% and 37%). The listed-broken gyroscopes sit mostly on the right leg (336 of 487). E2's RIGHT counts a blame of such a "healthy" gyroscope as wrong.
- **VOUCH-3 misses even the clearly broken ones, before any decision step.** For saturated listed-broken gyroscopes (159) its scaled errors barely pass the healthy scale (between 1.02, inside 1.09, against 0.71 and 0.89 for units of healthy recordings; 1 = the healthy 99% scale), and 0.6% clear the limit; saturated gyroscopes listed as healthy clear it 17% of the time. A gyroscope reaches VOUCH only through its motion energy and the turn check, and one clipped at its range keeps a plausible energy.
- **B5 and B7 see the damage in the raw waveform.** Every listed-broken unit that B5 names (178 of 487) is named through its gyroscope's own error (axes x 76, y 23, z 79); they are the grossly broken ones (median axis SD 19.3 rad/s against 0.493, saturation 18% against 0%). B5 also names 102 listed-healthy units. B7 names 39 of 487 (2 of its 3 seeds), the same kind (SD 18, saturation 16%).
- **LBNL: every method is nearly blind; B4 points at the supply-air temperature most often** (47% of bias days against 31% of equipment days; B3 24% / 21%; VOUCH-3 11% / 9%). The bias shows in the reading minus its setpoint, but the equipment faults move that difference far more (-4.32 to +13.55 °F), and neither of the supply-air temperature's relations uses its setpoint.
- **What it points to, for the joint review (nothing changed):** on HuGaDB, a check of each sensor's raw waveform (clipping, wild variance), which VOUCH does not have; on LBNL, a relation of a controlled reading with its own setpoint; and both sets are weak tests as built (LBNL's promise is out of reach, HuGaDB's labels are noisy).
- **Added after the first tables were read** (description, no rule): the position confound of H2, the label check, the table of saturated gyroscopes, and the reason for LBNL's infinite limit. The written rules were not changed.

**Errors found:**

| # | What | Found by | Fixed? |
|---|---|---|---|
| 1 | The B5 rerun took the raw largest window; E2's B5 zeroes windows nobody may judge and holds the score for 2 more windows, so the first rerun agreed with E2 at a correlation of 0.029 | the rerun's own comparison with E2 | yes: it repeats `bench.Method._s` and equals E2 exactly; the first files are kept apart in `data/proc/diag_e2/bad_b5_unheld/` |
| 2 | The first diagnosis run lacked the alarms' left-out peaks, which their cut grids need | writing the tables | yes: added and run again before any table was read |
| 3 | E2's LBNL has 8 training worlds per fold, too few for a promise of 0.10 (K ≥ 9) | this diagnosis | open: E2 stays as it ran; what to do is Pushkar's call (§15, row 28) |
| 4 | H2's first comparison mixes unit positions, and the labels sit mostly on the right leg | reading the first tables | shown within each position too |

**Next:** stop for review with Pushkar (one stage per go).

### E3. Other detectors with our steps

- **Do.** Take the errors of PCA, GDN, the autoencoder (B5) and our old critic. Run each with its own threshold, and with steps 2 to 5 of VOUCH around it.
- **Pass.** In at least three of four, false blame in unseen worlds falls to α while net right does not drop. **From 2026-12-29 (§9.5): per detector, the mean of VOUCH around it minus it alone at least 0, in at least three of four;** false blame at the limit (rule (a)) is level 2, and rule (b)'s tolerance of -0.020 no longer passes.
- **Why it matters.** If our own relations turn out average, this is the contribution that remains.
- **Exact test, written down on 2026-12-27 before any E3 run** (Pushkar's go "start e3"; `caf/fields/detector.py`, `caf/exp/e3.py`, `caf/exp/e3_test.py` → `caf/results/e3/e3.txt`):
  - *Detectors:* B3 (PCA), B4 (regression, remove and re-test), B5 (autoencoder per signal), B6 (GDN). **B4 takes the place of "our old critic"**: the critic was dropped as a contribution on 2026-12-15 because it did not beat plain regression, its code serves only the old pipeline, and E1's card named B4 as the detector E3 needs (B3 or B4 was the best baseline in 9 of the 11 field comparisons of E1, E1R, E1R-2 and E2).
  - *Data:* as E1 (DSADS, REALDISP, VTaC, multi-mode TEP; development data since §7.5), the same cases as E1 (checked against E1's outcome files): one broken sensor, medium and large faults, stuck left out; promises as E1 (DSADS 0.125, the others 0.10). B5 and B6 do not run on VTaC, whose bench keeps no raw samples (as in E1).
  - *Step 1 replaced (§5.8):* a detector gives errors and, for every sensor, what that sensor alone can do to them. B3: the residual Φz of the standardized features (Φ its residual projector), sensor patterns = the columns of Φ for that sensor's features. B4: Φ^½z with Φ the inverse covariance, patterns = the columns of Φ^½ for that sensor's features, so a sensor's leftover is exactly B4's index after removing that sensor. B5, B6: their own error per signal before they take each sensor's largest (mean per window), one-sided, every signal belonging to its sensor; for GDN, which forecasts a signal from its neighbours, this keeps only a fault's effect on its own signals, as GDN itself does when it names a sensor.
  - *Three arms per detector, sharing the same fits:* (1) **alone, own threshold**: its own score and decision; B3 and B4 their 99% control limit (score above 1), B5 and B6 the 99% quantile of their score over the healthy windows of the training worlds (pooled, every world the same weight); (2) **alone, world-wise limit**: the same score with the limit from left-out peaks, as every baseline had in E1 (step 5 only); (3) **VOUCH around it**: steps 2 to 5 with VOUCH-3's settings for the field (scales from left-out errors pooled at 0.99, explaining set with gate, clear and recheck, evidence added over windows 1, 4 and 8, the wait, the limit at which every fit must agree; ICU: split, as VOUCH); the copy kind is not used, it is a step-1 relation.
  - *Fits:* B3 and B4 one per world left out, VOUCH's exact rule, so T1 holds. B5 and B6 (seed 0) one per left-out group of training worlds, E1's 4 groups for the learned baselines (one per world would take about 20 GPU-hours); their scales come from the errors of each fit's own worlds. With groups T1 is not proved here; E3 measures it.
  - *Pass, per detector:* (a) the false blame of VOUCH around it at the promised limit is not above the promise beyond its 95% interval (10,000 resamples of worlds) in any dataset; (b) at equal measured false blame equal to the promise, its net right minus that of the detector alone, averaged over the detector's datasets (each the same weight), is at least -0.020 (the tolerance of §5.11). **E3 passes** if (a) and (b) hold for at least 3 of the 4 detectors.
  - *Shown:* every arm's false blame and net right at its own operating point; the paired differences per dataset with their intervals; VOUCH-3 with its own relations on the same cases (sweep r4a), for scale.
  - *Forecast (Claude, written before the run):* alone at their own threshold all four blame far more often than promised (0.3 to 1.0), because a 99% window limit is not a limit per run or per world; VOUCH around each brings false blame to the promise, so (a) holds for all four. For (b), B3 and B4 about equal (-0.03 to +0.03), since the explaining step repeats their own remove-and-retest and adds the gate; B5 and B6 gain (+0.02 to +0.10), since alone they only take the sensor with the largest error. E3 passes, 3 or 4 of 4, with B4 the doubtful one.

**Run card E3** (2026-12-27)

- **Commits and commands:** test written down at 22441c4, code at 6c2f619, two fixes during the run at 5cdfce5 (errors 1 and 2 below), none before a number changed. `caf/exp/e3.py <dsads|realdisp|vtac|plant> <linear|learned>`, then `caf/exp/e3_test.py` (→ `caf/results/e3/e3.txt`). B3 and B4 on GitHub (`dev2.yml`, what = e3linear; runs 52028799749, 52028810399, 52028821093), except DSADS fold 0 and VTaC, which ran here; B5 and B6 all here on the RTX 4060 (a GitHub run of half the multi-mode TEP folds on CPU, 52040558186, was cancelled before any fold finished, so that every learned fold comes from one machine). Every fold holds E1's cases (`e3_test.py` checks all of them against E1's files), and in every learned fold the per-signal errors gave back the detector's own score exactly.
- **Fits per fold:** B3 and B4 29 (DSADS), 137 (REALDISP), 354 (VTaC, split), 232 to 277 (multi-mode TEP, by the number of training faults); B5 and B6 5 each. **Seeds:** learned 0; resamples 0. **Time:** B3, B4 under 4 minutes per fold on GitHub; B5, B6 about 9 to 12 minutes per fold here, three or two at a time (about 4 hours in all).
- **Warnings (rule 20):** only E1's known one for missing ICU channels (`caf/fields/icu.py`); none in any other log.
- **Seen before the other folds ran:** the scorer was tried on DSADS fold 0 (one person) while the other folds were still to run; nothing was changed after it.

Net right at equal measured false blame equal to the promise (one broken sensor, medium and large faults, stuck left out), the detector alone → VOUCH around it, the difference with its 95% interval (10,000 resamples of worlds):

| Detector | DSADS (0.125) | REALDISP | VTaC | Multi-mode TEP | Mean difference |
|---|---|---|---|---|---|
| B3 PCA | 0.517 → 0.646 (+0.129 [+0.069, +0.181]) | 0.519 → 0.705 (+0.186 [+0.102, +0.243]) | 0.529 → 0.559 (+0.030 [-0.125, +0.119]) | 0.094 → 0.207 (+0.113 [+0.017, +0.171]) | **+0.115** |
| B4 regression | 0.636 → 0.683 (+0.047 [-0.011, +0.083]) | 0.741 → 0.741 (-0.000 [-0.067, +0.029]) | 0.542 → 0.581 (+0.039 [-0.050, +0.105]) | 0.052 → 0.209 (+0.157 [+0.010, +0.269]) | **+0.061** |
| B5 autoencoder | 0.248 → 0.296 (+0.049 [+0.036, +0.070]) | 0.191 → 0.265 (+0.074 [+0.064, +0.088]) | – | 0.010 → 0.073 (+0.063 [+0.035, +0.076]) | **+0.062** |
| B6 GDN | 0.133 → 0.189 (+0.057 [+0.024, +0.087]) | 0.170 → 0.211 (+0.042 [+0.030, +0.050]) | – | 0.000 → 0.072 (+0.072 [+0.057, +0.087]) | **+0.057** |
| VOUCH-3, its own relations | 0.671 | 0.776 | 0.566 | 0.421 | |

*Corrected by round 5's step 0a (§5.14; the boundary rule for linear detectors only):* on multi-mode TEP, B5 0.010 → 0.059 (+0.049) and B6 0.000 → 0.076 (+0.076); mean differences B5 **+0.057**, B6 **+0.058** (intervals not recomputed). The verdict stays: pass, 4 of 4.

False blame / net right at each arm's own operating point (VOUCH around it: at the promised limit, with the 95% interval of its false blame):

| Detector, data | Alone, its own threshold | Alone, world-wise limit (E1) | VOUCH around it, promised limit |
|---|---|---|---|
| B3, DSADS | 0.008 / 0.381 | 0.005 / 0.345 | 0.000 [0.000, 0.000] / 0.134 |
| B3, REALDISP | 0.019 / 0.440 | 0.042 / 0.470 | 0.038 [0.010, 0.072] / 0.456 |
| B3, VTaC | 0.038 / 0.338 | 0.094 / 0.526 | 0.096 [0.039, 0.165] / 0.553 |
| B3, Multi-mode TEP | 0.077 / 0.083 | 0.079 / 0.075 | 0.018 [0.002, 0.045] / 0.113 |
| B4, DSADS | 0.030 / 0.549 | 0.003 / 0.382 | 0.000 [0.000, 0.000] / 0.145 |
| B4, REALDISP | 0.017 / 0.628 | 0.044 / 0.710 | 0.040 [0.012, 0.077] / 0.589 |
| B4, VTaC | 0.010 / 0.341 | 0.106 / 0.549 | 0.086 [0.038, 0.144] / 0.579 |
| B4, Multi-mode TEP | 0.155 / 0.117 | 0.079 / 0.039 | 0.063 [0.011, 0.136] / 0.148 |
| B5, DSADS | 0.101 / 0.249 | 0.003 / 0.125 | 0.000 [0.000, 0.000] / 0.153 |
| B5, REALDISP | 0.139 / 0.196 | 0.053 / 0.166 | 0.031 [0.005, 0.065] / 0.228 |
| B5, Multi-mode TEP | 0.286 / 0.063 | 0.050 / 0.002 | 0.021 [0.000, 0.064] / 0.046 |
| B6, DSADS | 0.062 / 0.122 | 0.000 / 0.104 | 0.003 [0.000, 0.008] / 0.056 |
| B6, REALDISP | 0.099 / 0.171 | 0.042 / 0.167 | 0.008 [0.000, 0.024] / 0.183 |
| B6, Multi-mode TEP | 0.142 / -0.001 | 0.074 / -0.001 | 0.000 [0.000, 0.000] / 0.029 |

**Pass line met? Yes: 4 of 4 detectors.** All four keep false blame at the promised limit within the promise on every set, and gain at equal false blame (B3 +0.115, B4 +0.061, B5 +0.062, B6 +0.057). The forecast held for the verdict and for (a); for (b) B5 and B6 gained as it said, while B3 and B4 gained more than it said (it expected -0.03 to +0.03). It was wrong about the detectors alone: B3 and B4 at their own threshold mostly stay within the promise already (their 99% control limit together with the wait is strict); only B5 on REALDISP and multi-mode TEP, and B4 and B6 on multi-mode TEP, blame more than promised (B6 on REALDISP sits at 0.099).

**Level 1 (§9.5, set on 2026-12-29): PASS, 4 of 4** (the mean gain is above 0 for every detector). The line above is the pass line written before the run, now level 3.

- [FLAG] **Development data, and the steps were chosen on them.** E1's sets have been development data since §7.5, and VOUCH-2's and VOUCH-3's settings (scales pooled at 0.99, evidence added, gate and recheck) were chosen on them (§5.10 to §5.13). E3 shows that the steps carry over to other detectors on these sets; it is not a test on unseen data. The paper says so, and a run on untouched data (3W, or a further use of the locked sets) is Pushkar's call.
- [FLAG] **At the promised limit the exact rule costs B3 and B4 on wearables.** With 7 or 16 training people, the limit at which every fit must agree is high: on DSADS VOUCH around B3 or B4 names 0.134 and 0.145 against 0.345 and 0.382 for the detector alone with E1's world-wise limit, on REALDISP around B4 0.589 against 0.710 (B6 on DSADS 0.056 against 0.104). That world-wise limit has no proof (Barber et al. show it can fail); here it stayed within the promise except for B4 on VTaC (0.106). Elsewhere VOUCH around the detector names as much or more at the limit too: on VTaC, multi-mode TEP, and for B5 on both wearable sets. The gain of the pass line is at equal false blame.
- **Which step helps is not shown here.** Steps 2 to 5 come as one block (scales from left-out worlds, the explaining set with its gate, evidence over windows 1, 4 and 8, the limit); E5 removes parts one at a time, on development data.
- **B5 and B6 used fits by groups of worlds**, so T1 is not proved for them; their measured false blame stays within the promise all the same.
- **VOUCH-3 with its own relations, for scale:** ahead of every wrapped detector on REALDISP and multi-mode TEP (by 0.2 on the plant), level with VOUCH around B4 on DSADS and VTaC. Its copy kind and its own relations are not in the wrapped versions.

**Errors found:**

| # | What | Found by | Fixed? |
|---|---|---|---|
| 1 | ICU batches carry no `ok` mask; the detector field assumed one, so the first VTaC run stopped at once | the crash, before any output | yes (5cdfce5): mask only where a batch has one; the same lesson as §15 row 25 |
| 2 | `fresh.frozen()` asked git once per file; on Windows each call costs about 60 ms, so loading DSADS here took 9 of a fold's 10 minutes (GitHub was 13 to 20 times faster) | timing the smoke runs, then a profile | yes (5cdfce5): a found tag is remembered; no number changes |
| 3 | The scorer compared a run's folds with all of E1's folds and with all of sweep r4a's | trying it on the smoke fold | yes, before any full score: each fold is compared with the same fold |

**Next:** stop for review with Pushkar (one stage per go). E8 next, once its move to the new sets is written down; the improvements of the E2 diagnosis wait for Pushkar.

### E3R. E3 on the locked round-2 test sets (written down on 2026-12-27, before any of them was read for it)

- **Why.** E3 passed on development data, on which VOUCH's steps were chosen. Pushkar asked for the same run on the three sets of §7.5 ("run e3 on these datasets"), which chose nothing.
- **[FLAG] Third use of these sets** (E1R, E1R-2, now E3R), at Pushkar's request. Their VOUCH and baseline numbers are known from E1R and E1R-2. E3R asks a question that neither answered (each detector with and without VOUCH's steps), and nothing in VOUCH, in the detectors or in E3's test was changed after E1R-2. Nothing else of these sets is looked at: no split by fault kind, no diagnosis.
- **Exact test:** E3's, unchanged (§10, E3: detectors B3 to B6, three arms on the same fits, B3 and B4 one fit per world left out, B5 and B6 by E1R's 4 groups of training worlds, seed 0, VOUCH-3's settings without the copy kind, the same pass line), on Luo 2020 (10 folds), the hydraulic rig (6 folds) and VitalDB (split, 1 fold), with E1R's benches and cases (`caf/exp/e1r.py`; every fold checked against E1R's outcome files); promise 0.10 everywhere. B5 and B6 do not run on VitalDB (no raw samples, as in E1R).
- **Code:** `caf/exp/e3.py` and `caf/exp/e3_test.py --locked`, extended only by these three benches. The tag `e3r` marks the code before any of the sets is read; the runner refuses to start if `caf/` differs from it. No trial run on these sets: Luo goes through the wearable bench, the rig through the plant bench and VitalDB through the ICU bench, the paths E3 ran on E1's sets, and the new lines are tested on made-up data only. All runs here (B5 and B6 on the RTX 4060). One run; no second run because a number looks bad.
- **Shown for scale:** VOUCH-3 with its own relations on the same cases (E1R-2's outcome files).
- **Forecast (Claude, written before the run):** (a) holds for all four, as the exact and split rules held their promise on these sets in E1R-2 (0.028, 0.070, 0.089). (b) gains smaller than on development data: B3, B5 and B6 +0.02 to +0.08; B4 between -0.04 and +0.03, since it was already the best baseline here (0.792 on the rig, 0.571 on Luo). E3R passes, 3 of 4.

**Run card E3R** (2026-12-27)

- **Commit and commands:** code and test at c3dcc83, tag `e3r` (pushed before any of these sets was read for E3R); the runner checked the tag and that `caf/` was unchanged. `caf/exp/e3.py <hydraulic|vitaldb|luo> <linear|learned>`, all here (B3 and B4 on the CPU, B5 and B6 on the RTX 4060), then `caf/exp/e3_test.py --locked` (→ `caf/results/e3/e3r.txt`). Every fold holds E1R's cases, and in every learned fold the per-signal errors gave back the detector's own score.
- **Fits per fold:** B3 and B4 466 (rig), 379 (Luo), 150 (VitalDB, split); B5 and B6 5 each. **Seeds:** learned 0; resamples 0. **Time:** B3 and B4 162 s (rig), 1,147 s (Luo), 9 s (VitalDB); B5 and B6 2,453 s (rig), 2,877 s (Luo).
- **Warnings (rule 20):** only E1R's known one for missing ICU channels; none in any other log.
- **Nothing else of these sets was computed or looked at.**

Net right at equal measured false blame 0.10 (one broken sensor, medium and large faults, stuck left out), the detector alone → VOUCH around it, the difference with its 95% interval (10,000 resamples of worlds):

| Detector | Luo 2020 | Hydraulic rig | VitalDB | Mean difference |
|---|---|---|---|---|
| B3 PCA | 0.457 → 0.460 (+0.003 [-0.120, +0.163]) | 0.679 → 0.757 (+0.078 [-0.031, +0.184]) | 0.429 → 0.436 (+0.007 [-0.062, +0.114]) | **+0.029** (passes) |
| B4 regression | 0.571 → 0.434 (-0.137 [-0.190, +0.085]) | 0.792 → 0.766 (-0.026 [-0.049, +0.017]) | 0.429 → 0.401 (-0.027 [-0.156, +0.070]) | **-0.064** (fails (b)) |
| B5 autoencoder | 0.286 → 0.310 (+0.024 [-0.002, +0.081]) | 0.485 → 0.611 (+0.126 [+0.085, +0.175]) | – | **+0.075** (passes) |
| B6 GDN | 0.215 → 0.257 (+0.042 [-0.092, +0.124]) | 0.188 → 0.227 (+0.039 [+0.013, +0.076]) | – | **+0.040** (passes) |
| VOUCH-3, its own relations (E1R-2) | 0.714 | 0.795 | 0.509 | |

False blame / net right at each arm's own operating point (VOUCH around it: at the promised limit, with the 95% interval of its false blame):

| Detector, data | Alone, its own threshold | Alone, world-wise limit (E1R) | VOUCH around it, promised limit |
|---|---|---|---|
| B3, Luo 2020 | 0.100 / 0.448 | 0.070 / 0.331 | 0.053 [0.011, 0.110] / 0.331 |
| B3, Hydraulic rig | 0.000 / 0.466 | 0.106 / 0.653 | 0.033 [0.000, 0.094] / 0.642 |
| B3, VitalDB | 0.010 / 0.219 | 0.124 / 0.465 | 0.124 [0.064, 0.193] / 0.467 |
| B4, Luo 2020 | 0.079 / 0.505 | 0.070 / 0.392 | 0.063 [0.020, 0.121] / 0.379 |
| B4, Hydraulic rig | 0.011 / 0.752 | 0.083 / 0.785 | 0.006 [0.000, 0.017] / 0.688 |
| B4, VitalDB | 0.094 / 0.434 | 0.149 / 0.466 | 0.124 [0.064, 0.188] / 0.446 |
| B5, Luo 2020 | 0.163 / 0.307 | 0.075 / 0.224 | 0.074 [0.014, 0.153] / 0.285 |
| B5, Hydraulic rig | 0.083 / 0.465 | 0.078 / 0.454 | 0.028 [0.000, 0.083] / 0.564 |
| B6, Luo 2020 | 0.075 / 0.188 | 0.075 / 0.189 | 0.064 [0.000, 0.148] / 0.132 |
| B6, Hydraulic rig | 0.078 / 0.206 | 0.111 / 0.189 | 0.000 [0.000, 0.000] / 0.129 |

**Pass line met? Yes: 3 of 4 detectors** (B3, B5, B6; B4 fails (b), -0.064). The forecast held for the verdict, for (a) and for B3, B5 and B6 (B3 +0.029, B5 +0.075, B6 +0.040, inside +0.02 to +0.08); B4 fell below the range it gave (-0.04 to +0.03).

**Level 1 (§9.5, set on 2026-12-29): PASS, 3 of 4** (B4 -0.064 below). The line above is the pass line written before the run, now level 3.

- [FLAG] **On VitalDB, false blame at the promised limit is above the promise** for VOUCH around B3 and B4 (0.124 and 0.124, intervals [0.064, 0.193] and [0.064, 0.188]). Rule (a) holds only because the intervals reach below 0.10. The detectors alone with E1R's world-wise limit are as high or higher (0.124, 0.149); VOUCH-3 with its own relations kept 0.089 there in E1R-2.
- [FLAG] **Around the strongest detector the steps cost.** VOUCH around B4 loses on all three sets (Luo -0.137 [-0.190, +0.085], rig -0.026, VitalDB -0.027); on development data it gained +0.061, its intervals crossing 0 on three of four sets. Every one of these intervals reaches above 0 too, so the loss itself is not sure either.
- **The gains are mostly smaller than on development data (B5's is a little larger), and only two are sure:** B5 on the rig +0.126 [+0.085, +0.175] and B6 on the rig +0.039 [+0.013, +0.076]; every other interval reaches below 0.
- **VOUCH-3 with its own relations names more than any wrapped detector on all three sets** (0.714, 0.795, 0.509; the best wrapped ones 0.460, 0.766, 0.436).
- **What it means for the paper:** on data that chose nothing, VOUCH's steps help the weaker detectors (B3, B5, B6) and not the strongest (B4). The fallback claim of §9.4 holds in 3 of 4 detectors, with most intervals crossing 0; the paper reports E3 and E3R side by side.

**Errors found:**

| # | What | Found by | Fixed? |
|---|---|---|---|
| 1 | The first Luo run of B5 and B6 with three workers would have run out of memory (1.8 GB free while they loaded, with the rig's two still running) | watching memory | stopped before any fold was written; run again with two workers after the rig (its log kept as `logs/e3r/stopped_luo_learned_memory.log`) |
| 2 | `e3r.txt` carried E3's header line | reading the result | yes, after the run; scored again, the numbers are identical |

**Next:** stop for review with Pushkar (one stage per go). E8 next, once its move to the new sets is written down.

### E4. When does the promise hold? (written down on 2026-12-30, before any code or run; Pushkar's go)

> **In plain words.** VOUCH promises that, in a new world of the same kind as the training worlds, a healthy sensor is blamed in at most a share α of the runs. E4 checks this promise where it should hold (fewer training worlds; the usual new person, new process fault, new alarm record) and shows what happens where it is not promised (a new operating mode of the plant, new activities of a person). Development data only; the locked sets, HuGaDB, LBNL and 3W are not used.

- **Method:** VOUCH-3 (`recipe.V3`, the field's settings, the copy numbers on as in round 5's "V3 check", `dev2.get(copy=True)`). No baseline: E4 checks a promise, not a ranking.
- **Measure:** measured false blame = share of a test world's healthy runs in which any sensor is blamed at the promised limit (`bench.run`'s "false": the run's peak score above the cut), mean over the test worlds (each world the same weight). Shown at α = 0.05, 0.10, 0.125, 0.20; **tested at each set's promise** (DSADS, PAMAP2, TEP, CinC 0.125; REALDISP, multi-mode TEP, VTaC 0.10). The number of independent test worlds is shown next to every number. Interval: 95%, 10,000 resamples of test worlds (seed 0).
- **(a) Number of training worlds K.** In every fold of round 5's folds, K of the fold's training worlds are drawn at random (3 draws, seed `[4, set, part, fold, K, draw]`), VOUCH-3 is fitted on them alone (scales, relations, standardisation and limit), and the fold's own test worlds are scored. K = 5, 10, 20 where fewer than the fold's training worlds, and K = all (the fold as in round 5). DSADS and PAMAP2 (7 training people): 5, all; REALDISP (16) and TEP (16): 5, 10, all; multi-mode TEP (21 to 23 training faults per fold): 5, 10, 20, all. ICU (split: the first half fits, the second sets the limit): 2K records drawn, K = 5, 10, 20, 50, 100 limit-setting records where fewer than the fold's, and all (CinC 118, VTaC 353 per fold). T1 gives a finite limit only if 1/(K+1) ≤ α: at K = 5 only α = 0.20 has one; where the limit is infinite nobody is blamed, and that is shown, not tested.
- **(b) Kind of newness.** Same kind (tested): a new person (DSADS, REALDISP, PAMAP2), a new process fault (TEP, multi-mode TEP), a new alarm record (CinC, VTaC): the folds of (a) at K = all. Not the same kind (described only): **new mode**, multi-mode TEP: the fit of each mode and fold (K = all) scores the healthy runs of the same fold's test faults in each of the other four modes, standardised by the fitted mode's normal running; **new activity**, DSADS: fitted on activities 1 to 12 of the 7 training people (sitting to running on the treadmill), scored on the left-out person's activities 1 to 12 (a new person) and 13 to 19 (stepper, cross trainer, cycling, rowing, jumping, basketball: a new person and new activities).
- **(c) One fit against every fit.** In every fit of (a) outside the ICU, the same healthy runs are also scored by the single fit on all K worlds ("one") at the same limit, next to VOUCH's rule that every left-out fit must agree ("all", the one T1 covers). The ICU has one fit by design (split).
- **Pass line (the card's own; §9.5's level 1 compares with a method and does not apply to a promise):** E4 passes if, for every set and every K whose limit at the set's promise is finite, the measured false blame of "all" is not above the promise beyond its 95% interval (the interval's lower end ≤ α). Shown, not tested: other α, the "one" rule of (c), new mode and new activity, the share of infinite limits, the height of the limit.
- **Repeat check:** at K = all, every fold must give back the false-blame outcomes of round 5's "V3 check" at the four α exactly (`data/proc/dev2/<set>_r5_*`); where a fold ran on another kind of GitHub CPU, a difference is counted and shown, not a stop (§5.13). The new-mode fit at K = all is the same check: adding other modes' runs to the plant object must change nothing of the fitted mode's own outcomes.
- **Where:** `caf/exp/e4.py` (one job per fold), scored by `caf/exp/e4_test.py` → `caf/results/e4/e4.txt`. DSADS, REALDISP and multi-mode TEP on GitHub (`dev2.yml`, what = `e4`; multi-mode TEP downloads all five modes for the new-mode part); PAMAP2, TEP (Dataverse blocks GitHub), CinC and VTaC here. Outcomes in `data/proc/e4/`.
- **Forecast (Claude, written before the run):** (a) passes everywhere with a finite limit; measured false blame falls below α as K grows (the limit is conservative at small K: one world's peak sets it), and at K = 10 on REALDISP and TEP it is close to α. (c) "one" blames more often than "all", by 0.01 to 0.05, and is above the promise on some wearable sets. (b) A new mode breaks the promise clearly (false blame 0.3 or more: the plant's operating point moves every relation); new activities raise false blame above 0.125 on DSADS but less (0.15 to 0.35), since the between relations of the body hold across movements better than the plant's across modes.

**Run card E4** (2026-12-30)

- **Commits and commands:** written down at f1e663c, code at 6ef789c (`caf/exp/e4.py`, `caf/tests/test_e4.py`, what = `e4` in `dev2.yml`). `e4.py <dsads, realdisp> k` on GitHub (runs 52702309572, 52702315479; one job per fold); `e4.py <pamap2, tep, cinc, vtac, plant> k` and `e4.py dsads act` here; `e4_test.py` → `caf/results/e4/e4.txt`. Every fold of round 5 is present (DSADS 8, REALDISP 17, multi-mode TEP 25, PAMAP2 8, TEP 5, CinC 5, VTaC 1; DSADS new activity 8).
- **Deviation from "Where":** multi-mode TEP ran here, not on GitHub: a fold took 325 s here (four at a time), less than downloading five modes per GitHub job; `dev2.yml`'s plant option for E4 stays unused.
- **Repeat check:** at K = all every fold gives back round 5's "V3 check" false-blame outcomes at the four α exactly (69 of 69 folds; the GitHub folds checked here against the local round-5 files), on multi-mode TEP with the other modes' runs added to the plant object, so adding them changed nothing.
- **Time:** ICU 5 s per fold; PAMAP2 10 s; DSADS 50 to 103 s and REALDISP up to 17 min in all on GitHub; TEP 97 to 131 s; multi-mode TEP 318 to 329 s; DSADS new activity about 75 s. **Seeds:** draws `[4, set, part, fold, K, draw]`; resamples 0. **Warnings (rule 20):** only E1's known one for missing ICU channels (`caf/fields/icu.py`); none in any other log.

**(a) and (c).** Measured false blame of the healthy runs of the test worlds at each set's promise [95%, resamples of test worlds]; "all" is VOUCH's rule (the ICU: its one split fit), "one" the single fit on all K worlds; ∞ = the limit is infinite (1/(K+1) > α), nobody is blamed:

| Set (promise) | Test worlds | K = 5 | K = 10 | K = 20 | K = 50 | K = 100 | K = all: "all" | K = all: "one" |
|---|---|---|---|---|---|---|---|---|
| DSADS (0.125) | 8 | ∞ | – | – | – | – | 0.000 [0.000, 0.000] (K = 7) | 0.003 [0.000, 0.008] |
| PAMAP2 (0.125) | 8 | ∞ | – | – | – | – | 0.004 [0.000, 0.011] (K = 7) | 0.004 [0.000, 0.011] |
| REALDISP (0.10) | 17 | ∞ | 0.013 [0.002, 0.029] | – | – | – | 0.038 [0.012, 0.070] (K = 16) | 0.044 [0.016, 0.077] |
| TEP (0.125) | 20 | ∞ | 0.032 [0.000, 0.075] | – | – | – | 0.010 [0.000, 0.030] (K = 16) | 0.110 [0.005, 0.235] |
| Multi-mode TEP (0.10) | 139 | ∞ | 0.017 [0.004, 0.032] | 0.037 [0.016, 0.064] | – | – | 0.040 [0.014, 0.070] (K = 21 to 23) | 0.074 [0.038, 0.115] |
| CinC (0.125) | 294 | ∞ | 0.109 [0.084, 0.135] | 0.076 [0.057, 0.096] | 0.111 [0.084, 0.141] | 0.113 [0.085, 0.145] | 0.116 [0.082, 0.153] (K = 118) | (split) |
| VTaC (0.10) | 71 | ∞ | 0.054 [0.029, 0.082] | 0.008 [0.000, 0.019] | 0.093 [0.050, 0.144] | 0.094 [0.048, 0.147] | 0.106 [0.050, 0.171] (K = 353) | (split) |

"One" at K = 10 and 20: REALDISP 0.015; TEP 0.092; multi-mode TEP 0.060 and 0.086 (`caf/results/e4/e4.txt`, with every α).

**Pass line met? Yes: PASS, 19 of 19** tested (set, K) pairs within the promise; every K whose limit is finite at the set's promise is among them.

**(b) Kind of newness (described only)**, false blame at the promise, rule "all":

| Newness | Same kind | Not the same kind |
|---|---|---|
| New mode, multi-mode TEP (0.10) | the fitted mode's own test faults 0.027 to 0.056 per mode (0.040 over all) | the other four modes: 0.000 to 0.062 per pair, 0.011 [0.005, 0.018] over 556 (fitted mode, test fault) pairs |
| New activity, DSADS (0.125) | activities 1 to 12 of the new person: 0.013 [0.000, 0.039] | activities 13 to 19: 0.015 [0.000, 0.044] |

*Added after the run (scratch check, the same files):* at α = 0.20 the difference is large: new mode 0.215 [0.186, 0.246] against 0.076 [0.043, 0.113] in the fitted mode; new activities 0.331 [0.235, 0.426] against 0.056 [0.013, 0.108].

**Forecast against result.** (a) Passes everywhere: right. "False blame falls below α as K grows, close to α at K = 10": wrong in direction: small K gives the *lowest* false blame (the limit is the largest left-out peak, so it is careful), and false blame rises towards α as K grows (REALDISP 0.013 → 0.038; multi-mode TEP 0.017 → 0.037 → 0.040). (c) "One" blames more than "all": right on the plants (TEP 0.110 against 0.010; multi-mode TEP 0.074 against 0.040), nearly equal on wearables (+0.000 to +0.006); "above the promise on some wearable sets": wrong, on none. (b) "A new mode breaks the promise clearly (0.3 or more)": wrong at the promise (0.011); "new activities 0.15 to 0.35": wrong at the promise (0.015), right only at α = 0.20 (0.331).

- [FLAG] **Few training worlds make VOUCH silent, not wrong.** With K = 5 the limit is infinite at every α ≤ 0.125 (T1 needs 1/(K+1) ≤ α), so VOUCH blames nobody; at K = 7 and α = 0.125 (DSADS, PAMAP2, exactly 1/(K+1)) the limit is the largest left-out peak and false blame is 0.000 and 0.004. The promise holds, but the method is at its most careful. The paper states the smallest K for each α (K ≥ 1/α − 1) as a requirement, not a footnote.
- [FLAG] **At the promise, a new mode or new activities do not raise false blame, because the limit is high, not because VOUCH knows the world changed.** At α = 0.20 both break clearly (0.215 and 0.331, against 0.076 and 0.056; added after the run). The promise is for worlds of the same kind (T1's exchangeability); it does not carry over to a new kind of world, and the paper must say so plainly. What does hold at the promise: a new mode moves every relation at once, and VOUCH then names nobody rather than a healthy sensor.
- [FLAG] **The agreement rule matters on the plants.** On TEP the single fit blames a healthy sensor eleven times as often as VOUCH's rule (0.110 [0.005, 0.235] against 0.010), and its interval reaches above the promise. This is one ablation the paper can show in one line: the promise comes from requiring every left-out fit to agree.
- [FLAG] **The ICU at loose α:** VTaC at α = 0.20 measures 0.248 [0.163, 0.342] and at K = 100, α = 0.125, 0.156 [0.096, 0.224] (scratch check, added after the run). Both intervals reach below α, so neither breaks the card's own line, but the split ICU fit sits nearest the edge, as in E8 (0.104 at 0.10).

**Errors found:** none in a number. The scorer computes the repeat check here for the GitHub folds (GitHub has no round-5 files); that was part of the written check.

**Next:** stop for review with Pushkar.

### E4L. E4 on the locked round-2 test sets (written down on 2026-12-30, before any of them is read for it; Pushkar's go)

> **In plain words.** E4 passed on the seven development sets, but those are the sets VOUCH was designed on. E4L checks the same promise once on the three locked sets (Luo 2020, the hydraulic rig, VitalDB), which VOUCH-3 never saw while it was built. Sixth use of these sets. VOUCH-3 is fixed (Appendix B, 2026-12-29), so nothing seen here can change the method.

- **Method, measure, interval:** as E4: VOUCH-3 (`recipe.V3`, the copy numbers on, E1R-2's benches through `e1r2.get`), measured false blame of the healthy runs of the test worlds, mean over test worlds, 95% interval from 10,000 resamples of test worlds (seed 0). The promise on all three sets is 0.10 (E1R's).
- **(a) Number of training worlds K:** as E4, in every fold of E1R (Luo 10 folds of 27 training people, the rig 6 folds of 30 training worlds, VitalDB 1 fold of 299 training records). Luo and the rig: K = 5, 10, 20, all; VitalDB (split): 2K records drawn, K = 5, 10, 20, 50, 100, all. Draws: 3, seed `[4, set, 0, fold, K, draw]` with the set's index after E4's seven. At α = 0.10, K = 5 has no finite limit (1/(K+1) > α): shown, not tested.
- **(c) One fit against every fit:** as E4, outside the ICU. Shown, not tested.
- **Not done here:** (b) (no locked set has a new mode or new activities), any breakdown by fault kind or person, any α other than the four of `bench.ALPHAS`, any check after the run. The table and the verdict are reported as they come out.
- **Pass line:** E4's: E4L passes if, for every set and every K whose limit at 0.10 is finite, the lower end of the 95% interval of "all" (VitalDB: its one split fit) is ≤ 0.10.
- **Repeat check:** at K = all every fold must give back E1R-3's "V3 check" false-blame outcomes at the four α (`data/proc/e1r3/<set>_vouch_0_<fold>.pkl`); Luo and the rig ran on GitHub for E1R-3, so a difference is counted and shown, not a stop (§5.13).
- **Where:** here, `caf/exp/e4.py <luo, hydraulic, vitaldb> k`, refused unless the tag `e4l` exists; scored by `caf/exp/e4_test.py --locked` → `caf/results/e4/e4l.txt`. Outcomes in `data/proc/e4/`. One run; no second run because a number looks bad.
- **Forecast (Claude, written before the run):** passes on all three sets at every tested K. As in E4, false blame rises towards 0.10 as K grows; VitalDB is nearest the edge (its split fit and E3R's 0.124 around B3 and B4 point there), the rig lowest. "One" blames more than "all" on the rig, as on the development plants, and about the same on Luo.

**Run card E4L** (2026-12-30)

- **Commits and commands:** written down at afbdcfb, code at 0468518 (tag `e4l`). `e4.py vitaldb k`, `e4.py hydraulic k --procs 6`, `e4.py luo k --procs 4`, all here; `e4_test.py --locked` → `caf/results/e4/e4l.txt`. Every fold of E1R is present (Luo 10, the rig 6, VitalDB 1).
- **Repeat check:** at K = all every fold gives back E1R-3's "V3 check" false-blame outcomes at the four α exactly (17 of 17 folds; Luo's and the rig's E1R-3 folds ran on GitHub, and still nothing differs). The run log calls it "repeat of round 5": a label left from E4, the file compared is E1R-3's.
- **Time:** VitalDB 3 s; the rig 383 to 423 s per fold (six at a time); Luo 51 to 460 s (four at a time, the first four beside the rig). **Seeds:** draws `[4, set, 0, fold, K, draw]`, the set's index after E4's seven; resamples 0. **Warnings (rule 20):** only E1's known one for missing ICU channels (`caf/fields/icu.py`, VitalDB); none on Luo or the rig.

**(a) and (c).** Measured false blame of the healthy runs of the test worlds at the promise 0.10 [95%, resamples of test worlds]; "all" is VOUCH's rule (VitalDB: its one split fit), "one" the single fit on all K worlds; ∞ = the limit is infinite, nobody is blamed:

| Set (promise) | Test worlds | K = 5 | K = 10 | K = 20 | K = 50 | K = 100 | K = all: "all" | K = all: "one" |
|---|---|---|---|---|---|---|---|---|
| Luo 2020 (0.10) | 30 | ∞ | 0.035 [0.002, 0.077] | 0.052 [0.002, 0.132] | – | – | 0.070 [0.000, 0.159] (K = 27) | 0.070 [0.000, 0.159] |
| Hydraulic rig (0.10) | 36 | ∞ | 0.037 [0.000, 0.083] | 0.007 [0.000, 0.022] | – | – | 0.028 [0.000, 0.083] (K = 30) | 0.033 [0.000, 0.094] |
| VitalDB (0.10) | 101 | ∞ | 0.068 [0.041, 0.097] | 0.041 [0.021, 0.063] | 0.068 [0.035, 0.104] | 0.102 [0.056, 0.155] | 0.089 [0.040, 0.149] (K = 150) | (split) |

"One" at K = 10 and 20: Luo 0.035 and 0.061; the rig 0.119 [0.039, 0.213] and 0.028 (`caf/results/e4/e4l.txt`, with every α of `bench.ALPHAS`).

**Pass line met? Yes: PASS, 11 of 11** tested (set, K) pairs within the promise; every K whose limit is finite at 0.10 is among them.

**Forecast against result.** Passes on all three sets at every tested K: right. False blame rises towards 0.10 as K grows: right on Luo (0.035 → 0.052 → 0.070), wrong on the rig (0.037, 0.007, 0.028) and mixed on VitalDB (0.068, 0.041, 0.068, 0.102, 0.089). VitalDB nearest the edge and the rig lowest: right. "One" blames more than "all" on the rig and about the same on Luo: right (the rig at K = 10: 0.119 against 0.037; Luo equal at K = all).

- [FLAG] **The pass line can only find a breach, not confirm the promise.** It tests the interval's lower end, and with 30 test worlds on Luo the interval runs to 0.159. E4 and E4L show that no tested (set, K) breaks the promise clearly; they do not show that every one keeps it. The paper reports the point and the upper end next to the verdict, and says which of the two the test is.
- [FLAG] **The ICU is the weak point, now on two sets.** VitalDB at K = 100 measures 0.102, above 0.10 as a number (its interval reaches 0.056, so it passes), and in the scorer's standard row at α = 0.20 its K = all fit measures 0.287; VTaC was 0.248 there in E4. The split fit's promise is tested only at 0.10, and the paper says so. No further look was taken: the card rules out any check after the run.
- [FLAG] **The agreement rule matters on an unseen plant too.** On the rig at K = 10 the single fit blames a healthy sensor 0.119 [0.039, 0.213] of the time against 0.037 for VOUCH's rule: the TEP result of E4, repeated on data VOUCH was not built on.

**Errors found:** none.

**Next:** stop for review with Pushkar.

### E5. Which parts matter? (written down on 2026-12-30, before any code or run; Pushkar's go)

> **In plain words.** VOUCH-3 has many parts. E5 takes them out one at a time on the seven development sets and measures what each adds, on the same faults. A part that adds nothing is named in the paper as adding nothing on these sets. VOUCH-3 itself does not change in E5 (Appendix B, 2026-12-29): dropping a part would make a new method, which needs Pushkar's go after E5.

*The card as first sketched (2026-12-20):* remove one part at a time, on development data only: scale by worlds (use normal running instead), gate, inside checks, between relations, joint relation, boundary rule, longer windows, waiting, pairs. Also fewer sensors (2 of 5, 3 of 5, ...), and the warm-up per recording for wearables. A part that does not help is removed from the paper and named.

- **Method:** VOUCH-3 ("V3": `recipe.V3`, the copy numbers on, as round 5's "V3 check") and VOUCH-3 with one part removed, all arms of a fold in one run on the same cases (`caf/exp/dev2.py <set> e5`, round 5's folds and benches). Development data only: DSADS, REALDISP, PAMAP2, TEP, multi-mode TEP, CinC, VTaC.
- **Measure:** E1's: net right at equal measured false blame = the set's promise (DSADS, PAMAP2, TEP, CinC 0.125; REALDISP, multi-mode TEP, VTaC 0.10), one broken sensor, large faults, stuck left out, VOUCH's rule "all" (ICU: its split fit). **Δ(part, set) = V3 minus V3 without the part.** For pairs and recheck, whose job is two broken sensors, the measure is the same on the cases with two broken sensors, counting only cases where both and only both are named (the one-sensor Δ is shown beside it). Paired 95% interval, 10,000 resamples of test worlds (seed 0); a part's mean over the sets where it exists, each set the same weight (resampling the worlds of every set at once).
- **Parts, and how each is removed:**

| Part | Removed by | Wearables | Plant | ICU |
|---|---|---|---|---|
| Scale by worlds (§5.2) | scales, gate, part scales and healthy tails from each training world's errors under the fit that saw it (normal running), not the fit without it (`Options.insample`, new; off = VOUCH-3 exactly) | yes | yes | – (no refit: each patient is its own reference) |
| Gate (§5.3) | `gate=False` | yes | yes | yes |
| Inside checks | wearables, ICU: kind `inside`; plant: `floor` and `shape` | yes | yes | yes |
| Between relations | wearables, plant: kind `between`; ICU: `timing` | yes | yes | yes |
| Joint relation | kind `joint` | yes | – | yes |
| The plant's spread relations (§15: −0.023 on TEP, "they must earn their place in E5") | the between kind with its level relations only (`spread = False` on the plant field, new; on = VOUCH-3 exactly) | – | yes | – |
| Copy check (VOUCH-3's part) | kind `copy`, which gives VOUCH-2: round 4's arms "V2 check" and "R4A copy" of the same run (`data/proc/dev2/<set>_r4a_*`, the same cases), no new run | yes | yes | yes |
| Boundary sensors' rule (§5.3) | `boundary=False` | – (no boundary sensors) | yes | – |
| Longer windows | `windows=(1,)` | yes | yes | – (one window) |
| Waiting | `wait=0` | yes | yes | – (no wait) |
| Pairs | `smax=1` | yes | – (single sensors only) | yes |
| Recheck | `recheck=False` | yes | – | yes |
| Pooled scales (VOUCH-2's I2) | `shape="world"` | yes | yes | yes |
| Evidence sum (VOUCH-2's I3) | `combine="max"` | yes | yes | yes |
| Agreement of the left-out fits | the rule "one" (one fit on all K worlds) of V3's own run | yes | yes | – (split) |

- *Changed before any code or run (same day):* the spread relations added, as §15 asks; the boundary forecast corrected, since §15's +0.246 on TEP had been overlooked.
- **Fewer sensors (DSADS, described only):** V3 on every subset of 2, 3 and 4 of the 5 IMUs (10, 10 and 5 subsets), each a bench of its own with E1's case rules and seed (`caf/exp/e5.py`); its cases differ from the five-IMU bench's, so it is not paired. Shown: net right at equal measured false blame per number of IMUs (mean, smallest and largest over the subsets), next to V3 with all five.
- **Not done, and why:** the warm-up per recording is not a part of VOUCH-3 but a new one, so by the chat-first rule it needs its own design talk before any code; named as not done. The clear gate is inside "gate"; the contrast score was dropped in E0.
- **Line (the card's own; §9.5's level 1 applied to a part):** a part **helps** if its mean Δ over the sets where it exists is above 0, however small; **no effect** if it is 0; **hurts** if below 0. Shown, not judged: Δ per set and per field, the intervals, each arm's measured false blame at the promised limit, and the one-sensor Δ of pairs and recheck.
- **Repeat check:** V3 must give back round 5's "V3 check" outcomes on every fold (code, null, delay, false; meta and fault kinds equal); on wearables run on GitHub a difference is counted and shown, not a stop (the CPU kernel, §5.13).
- **Where:** multi-mode TEP, DSADS and REALDISP on GitHub (`dev2.yml`, what = `e5`); TEP (Dataverse blocks GitHub, one fold at a time), PAMAP2, CinC, VTaC and the fewer-sensors runs here. Scored by `caf/exp/e5_test.py` → `caf/results/e5/e5.txt`. One run; no second run because a number looks bad.
- **Forecast (Claude, written before the run):** the relations carry the most: removing the between relations costs most on the plants (+0.15 or more), removing the inside checks most in the ICU; on wearables the joint relation covers much of what the between relations see, so each alone costs less (+0.02 to +0.10). Scale by worlds helps clearly on the plants (§15 had +0.141 on TEP) and less on wearables. Pooled scales and the evidence sum help on most sets, as in round 2; the copy check by about +0.01 to +0.02, as in round 4. The gate, waiting and longer windows help a little (0 to +0.05). The agreement rule helps on the plants, little on wearables (E4). Pairs and recheck help on two broken sensors and cost a little on one. The boundary rule helps on the plants (§15: +0.246 on TEP). The spread relations cost a little, as in §15 (−0.023 on TEP). Fewer IMUs lower net right steadily; with two, naming rests on the inside checks.

**Run card E5** (2026-12-31)

- **Commits and commands:** written down at 2eb8a4a (dc01edd and 918d96b before any code), code at 5dd2c26, scorer at 6e4c5bd before any result, runner at fd6d2f7 and e94503f (deviation 2), `dev2.yml` on ubuntu-24.04 at 6cd084f. Here: `dev2.py <dsads, pamap2, cinc, vtac> e5` (all arms of a fold in one run, as written; CinC and VTaC once more for their warnings, deviation 4), `dev2.py <realdisp, tep> e5` (one arm at a time) and `e5.py` (25 subsets × 8 folds). On GitHub: `dev2.py plant e5` (run 52843865010, 13 jobs at e94503f). Scored by `e5_test.py` → `caf/results/e5/e5.txt`. Every fold is present: DSADS 8, REALDISP 17, PAMAP2 8, TEP 5, multi-mode TEP 25, CinC 5, VTaC 1; fewer IMUs 25 of 25 subsets.
- **Repeat check:** V3 gives back round 5's "V3 check" exactly on 52 of 69 folds (every fold of PAMAP2, TEP, multi-mode TEP, CinC and VTaC; DSADS 3, REALDISP 5). The other 17 ran here while round 5 ran them on GitHub (deviation 1; the CPU kernel, §5.13): the cases are equal on every fold; at most 36 of about 64,000 codes per fold differ on DSADS (28 levels × cases) and at most 7 of 30,000 to 91,000 on REALDISP; 2 false-blame outcomes differ (DSADS folds 4 and 5); the largest relative cut difference is 1.4e-2. Round 4's cases equal E5's on every set, so the copy check's Δ (round 4's arms "V2 check" and "R4A copy") is on E5's faults.
- **Time:** CinC 2 to 3 s per fold, VTaC 5 to 7 s; PAMAP2 265 to 641 s; DSADS 724 to 1,446 s; REALDISP 628 to 1,575 s (two at a time); TEP 1,725 to 2,283 s (one at a time); multi-mode TEP 500 to 1,262 s per fold on GitHub, two folds per job, after 55 to 136 min of download from the source in each job; fewer IMUs 98 to 474 s per job. **Seeds:** round 5's benches and folds; resamples 0. **Warnings (rule 20):** only the known All-NaN slice at `caf/fields/icu.py` line 66, the calm-stretch median of a missing channel (CinC 1,003, VTaC 446 times, `logs/e5_icu.log`); none on the other sets, here or in the 13 GitHub jobs.
- **Deviations from the card:**
  1. *Where.* DSADS and REALDISP ran here, not on GitHub: no GitHub runner took a job from 18:09 to 23:11 UTC on 30 Dec, and six runs were cancelled before they started (52809840041, 52809845697, 52809850775 on ubuntu-22.04 at 5dd2c26; 52815940250, 52815946311, 52815953799 on ubuntu-24.04 at 6cd084f).
  2. *All arms of a fold in one run.* On TEP that held 13.8 GB and paged, and REALDISP needed 5.1 GB per worker. The runner now runs one arm at a time on the fold's cases, made once (fd6d2f7, e94503f); `merge` refuses an arm that saw other cases. Each change gives files bit-identical to all arms at once (CinC, VTaC and PAMAP2 fold 0). REALDISP, TEP and multi-mode TEP ran with it.
  3. *Stopped and crashed runs.* REALDISP was stopped twice before any fold finished, and TEP's first fold 0 after 2 h 50 min (both for memory). The fewer-IMU run crashed out of memory (`_ArrayMemoryError`) after 197 of 200 files; the 3 missing jobs ran alone (§15, mistake 33). Nothing was scored before a restart.
  4. *Warnings hidden on the first ICU run.* The first CinC and VTaC run passed its output through `grep -v RuntimeWarning`, against rule 20. Both ran once more with the whole log before the scores were read; all 6 files are byte-identical to the first run's (§15, mistake 34).
  5. *A partial count seen early.* While the plant was still running, the scorer was crash-tested on the folds then present (the plant left out), and the start of its last line was seen: "E5: 11 of 15". Nothing changed after it: the last code commit (e94503f) is 1 h 45 min older than that test.

**VOUCH-3.** Net right at equal measured false blame = the promise (E1's measure: large faults, stuck left out; two broken sensors count only when both and only both are named):

| Set | DSADS | REALDISP | PAMAP2 | TEP | multi-mode TEP | CinC | VTaC |
|---|---|---|---|---|---|---|---|
| VOUCH-3, one broken | 0.672 | 0.776 | 0.680 | 0.508 | 0.421 | 0.468 | 0.566 |
| VOUCH-3, two broken (both and only both named) | 0.143 | 0.187 | 0.163 | – | – | 0.290 | 0.338 |

**Δ per part** = VOUCH-3 minus VOUCH-3 without the part [95%, 10,000 resamples of test worlds]. The line judges the mean over the sets where the part exists, each set the same weight; pairs and recheck are judged on two broken sensors, and their Δ on one broken sensor is shown:

| Part removed | Mean Δ over its sets [95%] | Line | DSADS (wearables) | REALDISP (wearables) | PAMAP2 (wearables) | TEP (plant) | multi-mode TEP (plant) | CinC (ICU) | VTaC (ICU) |
|---|---|---|---|---|---|---|---|---|---|
| scale by worlds | −0.006 [−0.015, +0.007] | **hurts** | −0.022 [−0.033, −0.007] | −0.010 [−0.018, +0.003] | −0.007 [−0.017, +0.015] | +0.024 [−0.010, +0.068] | −0.014 [−0.046, +0.019] | – | – |
| gate | −0.004 [−0.015, +0.027] | **hurts** | −0.006 [−0.013, +0.000] | −0.005 [−0.008, −0.000] | −0.004 [−0.016, +0.007] | +0.007 [−0.063, +0.186] | +0.044 [−0.004, +0.125] | −0.028 [−0.047, −0.001] | −0.034 [−0.048, +0.027] |
| inside checks | +0.111 [+0.087, +0.131] | **helps** | +0.007 [−0.008, +0.021] | +0.013 [−0.008, +0.036] | +0.112 [+0.058, +0.178] | +0.287 [+0.239, +0.327] | +0.219 [+0.123, +0.302] | +0.028 [−0.005, +0.049] | +0.109 [−0.009, +0.162] |
| between relations | +0.004 [−0.027, +0.026] | **helps** | +0.039 [+0.021, +0.060] | +0.012 [+0.002, +0.025] | −0.044 [−0.156, +0.019] | +0.041 [−0.016, +0.069] | −0.013 [−0.179, +0.064] | +0.016 [−0.016, +0.030] | −0.022 [−0.143, +0.039] |
| joint relation | +0.080 [+0.052, +0.093] | **helps** | +0.043 [+0.033, +0.058] | +0.037 [+0.026, +0.051] | +0.035 [−0.011, +0.047] | – | – | +0.080 [+0.033, +0.105] | +0.208 [+0.084, +0.264] |
| copy check | +0.037 [+0.015, +0.062] | **helps** | +0.027 [+0.021, +0.043] | +0.015 [+0.010, +0.029] | +0.055 [+0.011, +0.121] | +0.055 [−0.033, +0.102] | +0.027 [−0.060, +0.077] | +0.049 [+0.009, +0.067] | +0.033 [−0.058, +0.156] |
| boundary rule | +0.108 [+0.017, +0.227] | **helps** | – | – | – | +0.063 [−0.013, +0.289] | +0.153 [+0.012, +0.289] | – | – |
| spread relations | −0.029 [−0.097, +0.020] | **hurts** | – | – | – | −0.015 [−0.044, +0.008] | −0.043 [−0.177, +0.054] | – | – |
| longer windows | +0.029 [−0.009, +0.063] | **helps** | −0.007 [−0.022, +0.007] | +0.015 [+0.003, +0.029] | +0.042 [+0.011, +0.091] | +0.055 [−0.054, +0.185] | +0.038 [−0.126, +0.116] | – | – |
| waiting | +0.037 [+0.015, +0.050] | **helps** | +0.028 [+0.002, +0.042] | +0.028 [+0.004, +0.051] | +0.029 [−0.047, +0.049] | +0.049 [+0.008, +0.070] | +0.051 [−0.009, +0.113] | – | – |
| pairs (two broken) | +0.139 [+0.121, +0.161] | **helps** | +0.088 [+0.076, +0.098] | +0.115 [+0.103, +0.130] | +0.090 [+0.067, +0.119] | – | – | +0.208 [+0.150, +0.250] | +0.193 [+0.129, +0.286] |
| pairs (one broken; shown) | −0.016 [−0.029, −0.005] | – | −0.011 [−0.023, −0.001] | −0.005 [−0.011, +0.004] | −0.007 [−0.018, +0.012] | – | – | −0.019 [−0.042, −0.002] | −0.039 [−0.099, +0.006] |
| recheck (two broken) | +0.068 [+0.054, +0.082] | **helps** | +0.025 [+0.018, +0.033] | +0.049 [+0.040, +0.057] | +0.034 [+0.022, +0.047] | – | – | +0.100 [+0.069, +0.129] | +0.135 [+0.071, +0.193] |
| recheck (one broken; shown) | −0.003 [−0.013, −0.002] | – | −0.000 [−0.001, −0.000] | −0.002 [−0.005, −0.000] | −0.002 [−0.005, +0.000] | – | – | −0.006 [−0.010, −0.002] | −0.005 [−0.055, +0.000] |
| pooled scales | +0.010 [−0.006, +0.029] | **helps** | −0.016 [−0.030, −0.002] | −0.001 [−0.014, +0.011] | −0.024 [−0.045, +0.001] | +0.010 [−0.041, +0.081] | +0.020 [−0.036, +0.076] | +0.035 [+0.001, +0.051] | +0.048 [+0.003, +0.160] |
| evidence sum | +0.036 [+0.000, +0.054] | **helps** | +0.062 [+0.050, +0.078] | +0.049 [+0.036, +0.067] | +0.068 [−0.007, +0.096] | −0.011 [−0.098, +0.057] | −0.035 [−0.190, +0.040] | +0.036 [−0.012, +0.059] | +0.082 [−0.071, +0.170] |
| agreement of the left-out fits | +0.004 [−0.015, +0.036] | **helps** | −0.011 [−0.021, −0.002] | +0.004 [−0.002, +0.013] | +0.006 [−0.004, +0.038] | −0.009 [−0.083, +0.112] | +0.031 [−0.029, +0.118] | – | – |

**Measured false blame at the promised limit minus the promise** (level 2, shown; the limit comes from left-out peaks in every arm):

| Arm | DSADS | REALDISP | PAMAP2 | TEP | multi-mode TEP | CinC | VTaC |
|---|---|---|---|---|---|---|---|
| VOUCH-3 | −0.125 | −0.062 | −0.121 | −0.115 | −0.061 | −0.009 | +0.006 |
| no scale by worlds | −0.125 | −0.064 | −0.121 | −0.090 | −0.061 | – | – |
| no gate | −0.125 | −0.062 | −0.125 | −0.090 | −0.054 | −0.013 | +0.003 |
| no inside checks | −0.125 | −0.073 | −0.125 | −0.070 | −0.066 | −0.020 | +0.060 |
| no between relations | −0.125 | −0.059 | −0.121 | −0.060 | −0.036 | −0.003 | +0.002 |
| no joint relation | −0.125 | −0.071 | −0.121 | – | – | −0.013 | +0.026 |
| no copy check (VOUCH-2, round 4's run) | −0.125 | −0.058 | −0.121 | −0.125 | −0.095 | −0.020 | +0.016 |
| no boundary rule | – | – | – | −0.075 | −0.095 | – | – |
| no spread relations | – | – | – | −0.110 | −0.082 | – | – |
| no longer windows | −0.125 | −0.074 | −0.125 | −0.100 | −0.091 | – | – |
| no waiting | −0.122 | −0.059 | −0.125 | −0.120 | −0.068 | – | – |
| no pairs | −0.125 | −0.067 | −0.125 | – | – | −0.020 | −0.007 |
| no recheck | −0.125 | −0.062 | −0.121 | – | – | −0.009 | +0.006 |
| no pooled scales | −0.122 | −0.077 | −0.125 | −0.105 | −0.055 | +0.008 | +0.015 |
| no evidence sum | −0.125 | −0.061 | −0.121 | −0.105 | −0.062 | −0.026 | +0.015 |
| no agreement (VOUCH-3's rule "one") | −0.122 | −0.056 | −0.121 | −0.015 | −0.027 | – | – |

**Fewer IMUs (DSADS, described only).** VOUCH-3's net right at equal measured false blame 0.125. Each subset is a bench of its own with its own cases, so the rows are not paired, and fewer IMUs leave fewer sensors to choose from:

| IMUs | Subsets | Mean | Smallest (IMUs) | Largest (IMUs) |
|---|---|---|---|---|
| 2 | 10 | 0.586 | 0.554 (torso, left leg) | 0.643 (right leg, left leg) |
| 3 | 10 | 0.665 | 0.643 (torso, right arm, right leg) | 0.706 (torso, right leg, left leg) |
| 4 | 5 | 0.663 | 0.642 (torso, right arm, left arm, left leg) | 0.680 (right arm, left arm, right leg, left leg) |
| 5 (E5's VOUCH-3) | 1 | 0.672 | – | – |

**Line: 12 of 15 parts help.** Helps: inside checks, between relations, joint relation, copy check, boundary rule, longer windows, waiting, pooled scales, evidence sum, agreement of the left-out fits, pairs, recheck. No effect: none. Hurts: scale by worlds, gate, spread relations.

**Forecast against result.** "The relations carry the most": right, but not the ones forecast. The inside checks carry the most on the plants (TEP +0.287, multi-mode TEP +0.219), not the between relations (+0.041, −0.013), and in the ICU the joint relation more than the inside checks (CinC +0.080 against +0.028, VTaC +0.208 against +0.109): both wrong. On wearables the joint relation's +0.035 to +0.043: right; the between relations' +0.039, +0.012 and −0.044: two of three below +0.02. Scale by worlds clearly helping the plants: wrong (TEP +0.024, multi-mode TEP −0.014; wearables −0.022 to −0.007). Pooled scales and the evidence sum helping on most sets: right (4 and 5 of 7 sets above 0). The copy check at +0.01 to +0.02: too low (+0.037, above 0 on all seven sets). The gate, waiting and longer windows helping a little: right for waiting (+0.037) and longer windows (+0.029), wrong for the gate (−0.004). The agreement rule helping the plants and little on wearables: little on wearables, right (−0.011 to +0.006); the plants mixed (TEP −0.009, multi-mode TEP +0.031). Pairs and recheck helping on two broken sensors and costing a little on one: right (+0.139 and +0.068; −0.016 and −0.003). The boundary rule helping the plants: right (+0.108; TEP +0.063, below §15's +0.246). The spread relations costing a little: right (−0.029; TEP −0.015, near §15's −0.023). Fewer IMUs lowering net right steadily: wrong (2 IMUs 0.586, 3 IMUs 0.665, 4 IMUs 0.663, all 5 0.672); that two IMUs rest on the inside checks was not measured.

- [FLAG] **The between relations add almost nothing next to the other parts.** +0.004 [−0.027, +0.026] over seven sets, while the inside checks (+0.111) and the joint relation (+0.080) carry the naming. Taking out one part at a time hides what two parts share: on wearables and in the ICU the joint relation sees much of what the between relations see, so neither Δ is the worth of relations between sensors as a whole. On the plant, which has no joint relation, the between relations give TEP +0.041 [−0.016, +0.069] and multi-mode TEP −0.013 [−0.179, +0.064]. The paper cannot say that the between relations drive the naming. An arm without both the between and the joint relations was not in the card; it needs Pushkar's go.
- [FLAG] **E5 does not support §5.2's "core of the method" for the left-out scales.** §5.2 rests Step 2 on §15's +0.141 on TEP, measured against relations learned from normal running only. E5's arm is narrower: the relations are still learned across the training worlds and the limit still comes from left-out peaks; only the scales come from the fit that saw each world. That costs nothing measurable: −0.006 [−0.015, +0.007] over five sets, and DSADS does better without them (−0.022 [−0.033, −0.007]). So whatever Step 2 adds on these sets does not come from its left-out scales; E5 did not test learning across worlds or the left-out limit. §5.2 now gives E5's number beside §15's; how the paper frames Step 2 is Pushkar's call.
- [FLAG] **Seven of the fifteen verdicts lie within noise.** The intervals of scale by worlds, the gate, the between relations, the spread relations, longer windows, pooled scales and the agreement rule contain 0, and the evidence sum's starts at +0.000. The line is level 1 (§9.5: any mean above 0 helps), so the verdicts stand as written, and the paper gives every interval beside them. Clearly above 0: the inside checks, the joint relation, the copy check, the boundary rule, waiting, and pairs and recheck on two broken sensors. No part is clearly below 0.
- [FLAG] **Some parts help one field and cost another.** The gate costs CinC −0.028 [−0.047, −0.001] and points the other way on multi-mode TEP (+0.044 [−0.004, +0.125]); pooled scales cost DSADS −0.016 [−0.030, −0.002] and help CinC (+0.035 [+0.001, +0.051]) and VTaC (+0.048 [+0.003, +0.160]); the evidence sum helps DSADS and REALDISP (+0.062, +0.049, both intervals above 0) and points down on the plants (−0.011, −0.035). A mean over sets hides this. Parts switched per field would be a new method chosen on development data, and would need fresh data to be believed.
- [FLAG] **The ICU's limit sits at or above the promise on VTaC.** VOUCH-3 measures 0.106 at the promised 0.10 (level 2); without the inside checks 0.160, without the joint relation 0.126; CinC without pooled scales 0.133 against 0.125. This adds to the flag of E4 and E4L: the split fit is the weak point of the promise.

**Errors found:** none in a number. One in the process: the first ICU run hid its warnings (deviation 4). One in the plan: §5.1 still said the wearable warm-up is tested in E5; corrected to match the card.

**Next:** stop for review with Pushkar. VOUCH-3 does not change in E5 (Appendix B, 2026-12-29); dropping a part that hurts, or testing the between and joint relations together, is his decision.

### E5X. Relations between sensors as a whole (written down on 2026-12-31, before any code or run; Pushkar's go)

> **In plain words.** In E5 the between relations added almost nothing (+0.004). But on wearables and in the ICU the joint relation also looks across sensors, so when only one of the two is taken out, the other can cover for it. E5X takes both out together, so that only each sensor's own checks are left (the inside checks and the copy check). The difference is what looking across sensors is worth to VOUCH-3, which is the question of the paper. Development data only; VOUCH-3 does not change.

- **Arm:** "no relations between sensors": VOUCH-3 with the kinds `between` (ICU: `timing`) and `joint` removed together, so that the kinds `inside` and `copy` are left (`dev2.cross`; variant set `e5x` of `caf/exp/dev2.py`: round 5's folds and benches, the copy numbers on, as in E5). The plant has no joint relation, so there the arm is E5's "no between relations", whose files exist: no new run on TEP and multi-mode TEP.
- **Measure:** E5's. Δ = VOUCH-3 minus the arm: net right at equal measured false blame = the promise, one broken sensor, large faults, stuck left out, VOUCH's rule "all" (ICU: its split fit). VOUCH-3 is E5's "V3" of the same folds, so the arm must make E5's cases: the scorer compares worlds, cases and fault kinds with E5's files and stops if any differs. Paired 95% interval from 10,000 resamples of test worlds (seed 0, drawn as in E5, so the plant's two values are E5's); the mean over the seven sets, each set the same weight.
- **Line (E5's):** the relations between sensors **help** if the mean Δ over the seven sets is above 0, have **no effect** at 0, **hurt** below 0. Shown, not judged: Δ per set; Δ on two broken sensors on the five sets that have such cases (both and only both named); beside each of the five sets, the sum of E5's two single Δs (between relations + joint relation), since a Δ above that sum means each kind covers for the other; the arm's measured false blame at the promised limit.
- **Where:** here, `dev2.py <cinc, vtac, pamap2, dsads, realdisp> e5x`, outcomes in `data/proc/dev2/<set>_e5x_*`; scored by `caf/exp/e5_test.py --cross` → `caf/results/e5/e5x.txt`. One run; no second run because a number looks bad.
- **Forecast (Claude, written before the run):** they help, by more than either kind alone. Wearables +0.05 to +0.15 per set: their inside checks already see bias, gain, drift and noise through the length of gravity and the gyroscope's turn, and only a misplaced IMU is seen by relations alone. The ICU more: CinC +0.10 to +0.25, VTaC +0.20 to +0.40 (E5's joint relation carried the ICU, +0.080 and +0.208). With the plant's +0.041 and −0.013 from E5, a mean of +0.08 to +0.18 over the seven sets. On at least four of the five sets Δ is above the sum of E5's two single Δs.
- [FLAG] **Two of the seven values are known before the run** (the plant's, from E5), and the arm was proposed after E5's result. The line is E5's own and the arm is fixed here, before any code; the paper says that E5X was added after E5.

**Run card E5X** (2026-12-31)

- **Commits and commands:** written down at 2e44072, code at 13b8340 (`dev2.cross`, variant set `e5x`, `e5_test.py --cross`; the same commit carries the tag `e5l` of E5L). Here: `dev2.py <cinc, vtac> e5x --procs 1`, `dev2.py <pamap2, dsads> e5x --procs 2`, `dev2.py realdisp e5x --procs 3` and `dev2.py realdisp e5x --procs 5 --folds 12,13,14,15,16` (deviation 1); `e5_test.py --cross` → `caf/results/e5/e5x.txt`. Every fold is present (DSADS 8, REALDISP 17, PAMAP2 8, CinC 5, VTaC 1) and the arm's cases equal E5's on every set; on the plant the arm is E5's own files (TEP 5, multi-mode TEP 25).
- **Time:** CinC 1 s per fold, VTaC 3 s; PAMAP2 104 to 322 s; DSADS 182 to 233 s; REALDISP 131 to 984 s (up to eight folds at a time). **Seeds:** round 5's benches and folds; resamples 0, drawn as in E5, so the plant's two values are E5's to the last digit. **Warnings (rule 20):** only the known All-NaN slice at `caf/fields/icu.py` line 66 (CinC 1,003 and VTaC 446 times, as in E5); none on DSADS, PAMAP2 or REALDISP (`logs/e5x_*.log`).
- **Deviation from the card:**
  1. *REALDISP's fold 13 ran twice.* To finish earlier, a second process took folds 12 to 16 when the first had finished two of its seventeen folds. The first then skipped folds 12, 14, 15 and 16, whose files existed, but it started fold 13 about three seconds before the second wrote it (13:09). Both runs are the same code on the same machine and the same cases (3,234 each time); the later write replaced the earlier one. No result had been read.

**Result.** Δ = VOUCH-3 minus VOUCH-3 without its relations between sensors [95%, resamples of test worlds], net right at equal measured false blame = the promise; the plant's arm is E5's "no between relations":

| Set | DSADS | REALDISP | PAMAP2 | TEP | multi-mode TEP | CinC | VTaC |
|---|---|---|---|---|---|---|---|
| Δ: relations between sensors removed (one broken) | +0.153 [+0.132, +0.178] | +0.190 [+0.171, +0.210] | +0.074 [−0.069, +0.156] | +0.041 [−0.016, +0.069] | −0.013 [−0.179, +0.064] | +0.107 [+0.058, +0.139] | +0.246 [+0.097, +0.328] |
| E5's single Δs: between + joint = sum | +0.039 + +0.043 = +0.082 | +0.012 + +0.037 = +0.049 | −0.044 + +0.035 = −0.009 | – (no joint relation) | – (no joint relation) | +0.016 + +0.080 = +0.096 | −0.022 + +0.208 = +0.186 |
| Δ on two broken sensors (shown) | +0.019 [+0.013, +0.026] | +0.027 [+0.020, +0.035] | −0.015 [−0.040, +0.000] | – | – | +0.086 [+0.039, +0.121] | +0.194 [+0.090, +0.298] |
| the arm's false blame at the limit minus the promise | −0.125 | −0.068 | −0.121 | −0.060 | −0.036 | +0.004 | +0.007 |

**Line: the relations between sensors help**, +0.114 [+0.077, +0.138] over the seven sets (on two broken sensors, shown: +0.062 [+0.038, +0.084] over five). Removing both kinds together costs more than the sum of removing each alone on 5 of 5 sets.

**Forecast against result.** More than either kind alone: right (above the sum on 5 of 5 sets). Wearables +0.05 to +0.15 per set: right for PAMAP2 (+0.074), too low for DSADS (+0.153) and REALDISP (+0.190): the inside checks cover for the relations less than I said. CinC +0.10 to +0.25 (+0.107) and VTaC +0.20 to +0.40 (+0.246): right. A mean of +0.08 to +0.18: right (+0.114).

- [FLAG] **The relations between sensors name the broken sensor on wearables and in the ICU, as a family.** Together they add +0.107 to +0.246 on four of the five sets with a joint relation, against +0.004 (between) and +0.080 (joint) alone over their sets in E5. On REALDISP the pair is worth +0.190 against +0.012 and +0.037 alone. The paper can say that looking across sensors is what names the broken sensor there, and must say that two kinds which overlap carry it: E5's one-at-a-time table understates both.
- [FLAG] **Not on the development plants.** TEP +0.041 [−0.016, +0.069] and multi-mode TEP −0.013 [−0.179, +0.064]: there the inside checks carry the naming (+0.287, +0.219 in E5). E5L's rig is the opposite case (§10, E5L), so no single sentence covers plants.
- [FLAG] **Two broken sensors gain little from the relations on wearables** (DSADS +0.019, REALDISP +0.027, PAMAP2 −0.015 [−0.040, +0.000]), against the ICU's +0.086 and +0.194. A likely reason, not tested: with two IMUs broken, each one's relations pass through the other. PAMAP2's one-sensor interval also reaches below 0 (+0.074 [−0.069, +0.156]).

**Errors found:** none in a number. One in the process: REALDISP's fold 13 ran twice (deviation 1).

**Next:** E5L (below), then stop for review with Pushkar.

### E5L. E5 on the locked round-2 test sets (written down on 2026-12-31, before any of them is read for it; Pushkar's go)

> **In plain words.** E5 and E5X measure what each part of VOUCH-3 adds on the seven development sets, the sets VOUCH-3 was built on, where a part can look useful by chance. E5L measures the same parts once on the three locked sets (Luo 2020, the hydraulic rig, VitalDB). Seventh use of these sets. VOUCH-3 is fixed (Appendix B, 2026-12-29): nothing seen here changes the method or E5's verdicts.

- **Method:** VOUCH-3 ("V3": `recipe.V3`, the copy numbers on, E1R-2's benches through `e1r2.get`) and VOUCH-3 with one part removed, one arm at a time on the fold's cases made once (E5's runner pieces `dev2.Cases` and `dev2.merge`), in every fold of E1R (Luo 10, the rig 6, VitalDB 1). The arms are E5's for the set's field (`dev2.E5`), removed as in E5's table, with three differences: (1) the copy check is an arm of this run, VOUCH-3 without the kind `copy` (= VOUCH-2's options, `recipe.V2`), since round 4's run, which E5 used, does not exist on these sets; (2) no boundary rule: the rig has no boundary sensors (`caf/bench_hyd.py`), so `boundary=False` would change nothing; (3) E5X's arm on Luo and VitalDB (on the rig it is "no between relations"). Arms: Luo 14 (V3 and 13 removed), the rig 11, VitalDB 11. Agreement: V3's own rule "one" (Luo, the rig), as in E5.
- **Measure:** E5's, at the promise of all three sets, 0.10 (E1R's): Δ = V3 minus V3 without the part, net right at equal measured false blame, one broken sensor, large faults, stuck left out; pairs and recheck judged on two broken sensors (Luo, VitalDB), both and only both named. Paired 95% interval from 10,000 resamples of test worlds (seed 0, the sets drawn in the order Luo, rig, VitalDB); a part's mean over the locked sets where it exists, each set the same weight.
- **Line (E5's):** a part **helps** if its mean Δ over the locked sets where it exists is above 0, has **no effect** at 0, **hurts** below 0. Shown, not judged: Δ per set, the measured false blame of every arm at the promised limit, and for each part whether its verdict is the same as in E5 (E5X for the relations between sensors).
- **Repeat checks:** V3 must give back E1R-3's "V3 check" outcomes (code, null, delay, false) on every fold, and the copy check's arm E1R's VOUCH-2 outcomes (`data/proc/e1r3/` and `data/proc/e1r/`, `<set>_vouch_0_<fold>.pkl`); the cases must equal both files' or the scorer stops. A difference in outcomes is counted and shown, not a stop (another CPU, §5.13; for VOUCH-2 also any change of its code since the tag `freeze-2`).
- **Not done here:** fewer sensors (described only, on DSADS in E5), the warm-up, any breakdown by fault kind, person, record or world, any α other than the promise in the tables, any check after the run. The tables and the line are reported as they come out.
- **Where:** Luo and the rig on GitHub (`.github/workflows/e5l.yml`, one job per fold, the data from their sources with checksums, as in E1R-3), VitalDB here; `caf/exp/e5l.py <luo|hydraulic|vitaldb>`, refused unless the tag `e5l` exists. Scored here by `caf/exp/e5_test.py --locked` → `caf/results/e5/e5l.txt`. Outcomes in `data/proc/e5l/`. One run; no second run because a number looks bad.
- **Forecast (Claude, written before the run):** the parts that clearly helped on development data help here too: the inside checks (most on the rig, +0.15 to +0.30, as on TEP), the joint relation (VitalDB +0.05 to +0.20, Luo +0.02 to +0.05), waiting, pairs and recheck on two broken sensors, and E5X's relations between sensors. The copy check repeats E1R-2 against E1R, so it is known in advance: about +0.087 on the rig, +0.056 on Luo, +0.038 on VitalDB (§10, E1R-2). The parts within noise on development data (scale by worlds, the gate, the between relations, the spread relations, longer windows, pooled scales, the evidence sum, agreement) land within ±0.03 per set, their signs as by chance. E5L: 10 to 13 of 15 parts help; the same verdict as E5 (E5X) for 10 to 12 of 15.
- [FLAG] **Seventh use of these sets** (E1R, E1R-2, E1R-3, E3R, E8R, E4L, now E5L), at Pushkar's request. Their VOUCH-3 numbers are known (E1R-2, E1R-3's "V3 check"), and so is the copy check's worth (E1R-2 against E1R). A part that helps here and not on development data, or the reverse, is reported as such; it does not choose VOUCH-3's parts.

**Run card E5L** (2026-12-31)

- **Commits and commands:** written down at 2e44072, code at 13b8340 (tag `e5l`: `caf/exp/e5l.py`, `e5_test.py --locked`, `.github/workflows/e5l.yml`), pushed before any locked set was opened for it. `e5l.py vitaldb --procs 1` here (1 fold, 3 s); the rig and Luo 2020 on GitHub (runs 52920812154 and 52920807999, one job per fold: the rig 173 to 295 s, Luo 617 to 1,124 s per fold; the data from their sources, checksums OK, the code tests passed in every job: 86, 2 skipped); `e5_test.py --locked` here → `caf/results/e5/e5l.txt`. Every fold of E1R is present (Luo 10, the rig 6, VitalDB 1). Only E5L's arms ran; nothing else was computed on these sets.
- **Repeat checks:** V3 gives back E1R-3's "V3 check" outcomes exactly on 17 of 17 folds, and the copy check's arm gives back E1R's VOUCH-2 exactly on 17 of 17 folds; the cases equal both files' on every fold. The GitHub jobs ran on five kinds of CPU (AMD EPYC 7763, 9V74 and 9V45; Intel Xeon 6975P-C and Platinum 8573C; OpenBLAS kernels Haswell and SkylakeX), and still no outcome differs.
- **Seeds:** E1R's cases; resamples 0, the sets drawn in the order Luo, rig, VitalDB. **Warnings (rule 20):** only the known All-NaN slice at `caf/fields/icu.py` line 66 on VitalDB (233 times, as in E1R-3); none in the 16 GitHub logs.

**VOUCH-3.** Net right at equal measured false blame = the promise 0.10 (E1R's measure):

| Set | Luo 2020 (wearables) | hydraulic rig (plant) | VitalDB (ICU) |
|---|---|---|---|
| VOUCH-3, one broken | 0.714 | 0.795 | 0.509 |
| VOUCH-3, two broken (both and only both named) | 0.205 | – | 0.266 |

**Δ per part** = VOUCH-3 minus VOUCH-3 without the part [95%, 10,000 resamples of test worlds]; the line judges the mean over the locked sets where the part exists, each set the same weight; pairs and recheck are judged on two broken sensors. "E5's line" is E5's verdict on the development sets (E5X's for the relations between sensors):

| Part removed | Mean Δ over its sets [95%] | Line | E5's line | Luo 2020 (wearables) | hydraulic rig (plant) | VitalDB (ICU) |
|---|---|---|---|---|---|---|
| scale by worlds | +0.038 [−0.018, +0.065] | **helps** | hurts | +0.086 [−0.025, +0.137] | −0.009 [−0.020, +0.007] | – |
| gate | −0.003 [−0.028, +0.005] | **hurts** | hurts | +0.011 [−0.011, +0.025] | −0.006 [−0.015, +0.008] | −0.016 [−0.078, +0.010] |
| inside checks | +0.069 [+0.035, +0.091] | **helps** | helps | +0.103 [+0.072, +0.117] | +0.017 [−0.018, +0.066] | +0.086 [+0.007, +0.135] |
| between relations | +0.111 [+0.041, +0.142] | **helps** | helps | +0.045 [−0.157, +0.101] | +0.290 [+0.255, +0.338] | −0.001 [−0.075, +0.055] |
| joint relation | +0.099 [+0.039, +0.123] | **helps** | helps | +0.059 [−0.019, +0.098] | – | +0.138 [+0.061, +0.179] |
| copy check | +0.060 [+0.033, +0.084] | **helps** | helps | +0.056 [+0.011, +0.093] | +0.087 [+0.063, +0.112] | +0.037 [−0.037, +0.081] |
| spread relations | +0.011 [−0.018, +0.041] | **helps** | hurts | – | +0.011 [−0.018, +0.041] | – |
| longer windows | +0.024 [−0.048, +0.059] | **helps** | helps | +0.056 [−0.084, +0.127] | −0.008 [−0.039, +0.010] | – |
| waiting | +0.038 [−0.020, +0.064] | **helps** | helps | +0.077 [−0.044, +0.124] | −0.001 [−0.013, +0.021] | – |
| pairs (two broken) | +0.154 [+0.106, +0.186] | **helps** | helps | +0.107 [+0.062, +0.127] | – | +0.201 [+0.118, +0.266] |
| pairs (one broken; shown) | −0.003 [−0.033, +0.013] | – | – | −0.005 [−0.011, +0.009] | – | −0.002 [−0.062, +0.026] |
| recheck (two broken) | +0.086 [+0.053, +0.113] | **helps** | helps | +0.046 [+0.024, +0.060] | – | +0.127 [+0.064, +0.179] |
| recheck (one broken; shown) | +0.001 [−0.021, +0.007] | – | – | −0.000 [−0.004, +0.000] | – | +0.002 [−0.040, +0.015] |
| pooled scales | +0.023 [−0.014, +0.036] | **helps** | helps | +0.045 [−0.007, +0.058] | −0.007 [−0.023, +0.010] | +0.032 [−0.041, +0.080] |
| evidence sum | +0.051 [−0.025, +0.083] | **helps** | helps | +0.131 [−0.042, +0.189] | −0.061 [−0.079, −0.018] | +0.082 [−0.037, +0.148] |
| agreement of the left-out fits | −0.003 [−0.021, +0.026] | **hurts** | helps | +0.016 [−0.015, +0.066] | −0.021 [−0.037, +0.004] | – |
| relations between sensors | +0.187 [+0.063, +0.234] | **helps** | helps | +0.127 [−0.223, +0.214] | +0.290 [+0.255, +0.338] | +0.146 [+0.060, +0.228] |

**Measured false blame at the promised limit minus the promise** (level 2, shown; the limit comes from left-out peaks in every arm):

| Arm | Luo 2020 (wearables) | hydraulic rig (plant) | VitalDB (ICU) |
|---|---|---|---|
| VOUCH-3 | −0.030 | −0.072 | −0.011 |
| no scale by worlds | −0.030 | −0.100 | – |
| no gate | −0.030 | −0.072 | −0.011 |
| no inside checks | −0.030 | −0.094 | −0.016 |
| no between relations | −0.030 | −0.044 | −0.001 |
| no joint relation | −0.030 | – | +0.029 |
| no copy check (VOUCH-2) | −0.030 | −0.100 | +0.009 |
| no spread relations | – | −0.100 | – |
| no longer windows | −0.030 | −0.061 | – |
| no waiting | −0.030 | −0.072 | – |
| no pairs | −0.030 | – | +0.009 |
| no recheck | −0.030 | – | −0.001 |
| no pooled scales | −0.030 | −0.100 | +0.019 |
| no evidence sum | −0.030 | −0.044 | +0.014 |
| no agreement (VOUCH-3's rule "one") | −0.030 | −0.067 | – |
| no relations between sensors (E5X's arm) | −0.052 | −0.044 | −0.001 |

**Line: 13 of 15 parts help** on the locked sets. Helps: scale by worlds, inside checks, between relations, joint relation, copy check, spread relations, longer windows, waiting, pooled scales, evidence sum, relations between sensors, pairs, recheck. No effect: none. Hurts: gate, agreement of the left-out fits. **The same verdict as E5 (E5X) for 12 of 15**; not the same: scale by worlds (helps here, hurts in E5), spread relations (helps here, hurts in E5), agreement of the left-out fits (hurts here, helps in E5). All three lie within noise in both runs (E5: −0.006 [−0.015, +0.007], −0.029 [−0.097, +0.020], +0.004 [−0.015, +0.036]; E5L above).

**Forecast against result.** The parts that clearly helped on development data help here too: right for every one (the inside checks +0.069, the joint relation +0.099, waiting +0.038, pairs +0.154 and recheck +0.086 on two broken sensors, the relations between sensors +0.187). The inside checks most on the rig (+0.15 to +0.30, as on TEP): wrong, the rig +0.017 [−0.018, +0.066] (Luo +0.103, VitalDB +0.086). The joint relation: VitalDB +0.05 to +0.20, right (+0.138); Luo +0.02 to +0.05, just above (+0.059). The copy check, known in advance: right (the rig +0.087, Luo +0.056, VitalDB +0.037), and its arm repeats E1R's VOUCH-2 exactly. The parts within noise on development data within ±0.03 per set: wrong for most; only the gate, the spread relations and agreement stayed there. On the rig the between relations add +0.290 [+0.255, +0.338] and the evidence sum −0.061 [−0.079, −0.018]; on Luo scale by worlds +0.086, waiting +0.077, longer windows +0.056, pooled scales +0.045 and the evidence sum +0.131; on VitalDB the evidence sum +0.082 and pooled scales +0.032. 10 to 13 of 15 help: right (13). The same verdict for 10 to 12 of 15: right (12).

- [FLAG] **On the rig the between relations name the faults, not the inside checks:** +0.290 [+0.255, +0.338] against +0.017 [−0.018, +0.066]. On TEP it was the reverse (+0.041 against +0.287, E5). Which kind carries a plant depends on the plant, its sensors and its faults; E5L may not ask why (no breakdown by fault kind on these sets). The paper reports both plants and generalises neither.
- [FLAG] **The relations between sensors, as a family, help on all three locked sets:** +0.187 [+0.063, +0.234] (Luo +0.127, the rig +0.290, VitalDB +0.146), more than on the development sets (+0.114, E5X). With E5X this is the paper's best evidence for its main idea: on 9 of 10 sets (all but multi-mode TEP) looking across sensors adds to what each sensor's own checks find. Luo's interval runs from −0.223 to +0.214, so there the gain depends on the person.
- [FLAG] **Luo's intervals are wide for many parts** (between relations [−0.157, +0.101], the evidence sum [−0.042, +0.189], longer windows [−0.084, +0.127]): resamples of 30 test people swing far. The cause is not looked for: these sets are not split by person.
- [FLAG] **The evidence sum costs the rig −0.061 [−0.079, −0.018]**, the only per-set interval of E5L wholly below 0; on the development plants it also pointed down (TEP −0.011, multi-mode TEP −0.035) while it helps wearables and the ICU. A part chosen per field would be a new method chosen after the result, and is not made here.
- [FLAG] **VitalDB at the limit:** VOUCH-3 measures 0.089 at the promised 0.10, but several arms pass the promise as a number (no joint relation 0.129, no pooled scales 0.119, no evidence sum 0.114, no copy check and no pairs 0.109). As on VTaC in E5, the ICU's split fit is the one whose promise depends on the parts.
- [FLAG] **Seventh use of these sets.** The three verdicts that differ from E5 are noise in both runs; E5 and E5L are reported side by side, and E5L does not choose VOUCH-3's parts.

**Errors found:** none.

**Next:** stop for review with Pushkar. VOUCH-3 does not change (Appendix B, 2026-12-29). E6 and E7 have no go yet.

### E6. How small, how fast, and two at once? (written down on 2026-12-31, before any code or run; Pushkar's go)

> **In plain words.** E1 to E5 used medium and large faults. E6 asks where VOUCH-3 stops seeing a fault: bias, drift and noise from the smallest published size to the largest, on one sensor, against the best classic method on the same cases. It also measures how long VOUCH-3 takes to name a fault, and whether it names both sensors when two break, at the same time or one after the other. Development data only; VOUCH-3 does not change.

*The card as first sketched (2026-12-20):* bias, drift and noise over the full published ranges; two broken sensors, at the same time and one after the other. Report the smallest size named half of the time, per sensor type; the delay; the share of pairs named completely. Forecast: small bias (1 to 4σ) and weak noise (0.5σ) stay mostly invisible.

- **Sets:** E1's development sets with a level to shift: DSADS and REALDISP (wearables), multi-mode TEP (plant); round 5's folds and benches (`dev2.get`, the copy numbers on). VTaC is not used: its faults are the ICU's artifacts (F11 to F13), whose sizes are the published ones rather than a level, and it has one decision per alarm, so there is no delay to measure.
- **(a) How small.** One broken sensor; one fault kind and one size per case, the published formulas of §7.3. Bias and drift: δ = 1, 2, 3, 4, 5, 6, 8 and 10σ (F1, F2; the drift reaches δ over 60 s on wearables and 8 h on the plant, as in E1); noise: k = 0.5, 1, 1.5, 2 and 3 (F4); the sign and the fault's seed drawn as in E1, then the size set to the grid value (`faults.draw(..., at=)`, new; without it every draw is as before). Sensor types: wearables, the accelerometer or the gyroscope of one IMU; the plant, a continuous sensor, a boundary sensor (the seven of §5.3) or an analyser (held between readings, §7.3 rule 9). Every sensor of the set, in every test run of the fold, starting where E1's faults start (wearables 31 to 51 s into a run, the plant 4, 8 or 12 h after the process fault). New case seeds: `[0, 61, fold]` (wearables), `[0, 61, mode, fold]` (plant).
- **Methods in (a):** VOUCH-3 ("V3": `recipe.V3`, rule "all") and B1 to B4 (§8.1, as in E1), on the same cases in one run. Not B5 to B7: they are retrained on every fold (about nine hours in E1), and none of them was the best on any of these sets in E1 (multi-mode TEP B1, DSADS and REALDISP B4).
- **Measure and line (level 1, §9.5):** E1's: net right at equal measured false blame = the set's promise (DSADS 0.125, REALDISP and multi-mode TEP 0.10), over all of the set's (a) cases, each kind and size the same number of cases. Δ = VOUCH-3 minus the best of B1 to B4 of that set; paired 95% interval from 10,000 resamples of test worlds (seed 0). **E6 passes if Δ ≥ 0 on at least two of the three sets.** Shown, not judged: Δ per kind and size band (bias and drift 1 to 3σ small, 4 to 6σ medium, 8 and 10σ large; noise 0.5 and 1 small, 1.5 to 3 medium and large); per set, kind, size and sensor type, VOUCH-3's net right at its own promised limit, and **the smallest size named half of the time** (net right ≥ 0.5 at that size and every larger one; "none" if no size of the grid).
- **(b) How fast (shown):** in the (a) cases VOUCH-3 names right at its promised limit, the time from the fault's start to the first blame: median and 90th percentile per set, kind and size band, in seconds (wearables, windows of 2.56 s) and hours (plant).
- **(c) Two at once (shown, wearables only):** two sensors broken, large faults from E1's menu without stuck, on two IMUs; the second starts at the same window as the first, or 8 windows (20 s) later. One case per IMU, partner and run of the fold, both variants on the same runs. **Named completely:** both and only both broken IMUs are named together in some window from the second start up to the end of E1's horizon after it (or the run's end), before any healthy IMU is named from the first start on; net of the same count on the healthy run (E1's placebo), at VOUCH-3's promised limit. Not on the plant: VOUCH-3 names single sensors there (`smax = 1`, §5.7).
- **Repeat check:** V3's false-blame outcomes on the clean runs must equal round 5's "V3 check" of the same fold (the same benches, fit and clean runs); a fold run on another kind of CPU is counted and shown, not a stop (§5.13).
- **Where:** DSADS and REALDISP on GitHub (`dev2.yml`, what = `e6`, one job per fold), multi-mode TEP here (each GitHub job spent 55 to 136 min on its download in E5); `caf/exp/e6.py <data>`, outcomes in `data/proc/e6/`; scored by `caf/exp/e6_test.py` → `caf/results/e6/e6.txt`. One run; no second run because a number looks bad.
- **Forecast (Claude, written before the run):** (a) passes, 3 of 3: VOUCH-3 at least ties B4 on the wearables and leads B1 clearly on the plant, the lead largest at medium sizes and near 0 at small ones, where every method is near 0. Small bias (1 to 3σ) and weak noise (k = 0.5) stay mostly invisible, as first sketched. Smallest size named half of the time: wearables, bias 3 to 5σ and noise k = 1 to 1.5 (the accelerometer's bias earlier than the gyroscope's, through gravity's length), drift one size later than bias; the plant, bias 5 to 8σ on continuous sensors, later or none on analysers and boundary sensors, drift 8 to 10σ or none (it reaches its size only at the end of the 8 h horizon). (b) Median delay at large sizes 5 to 15 s on wearables and 2 to 4 h on the plant (VOUCH-3 waits two windows before it blames, §5.7); small sizes slower. (c) Named completely 0.15 to 0.35 at the same start; the same or less when the second starts 20 s later.
- [FLAG] **B5 to B7 are not rerun.** The level-1 line compares with the best of B1 to B4 only. In E1 B7 came within 0.06 to 0.08 of B4 on the wearables, and it was trained on added faults; at small sizes it might do better, and E6 cannot say.

**Run card E6** (2026-12-31)

- **Commits and commands:** written down at a5f5760, code at b2c8f93 (`caf/exp/e6.py`, `caf/exp/e6_test.py`, `faults.draw(..., at=)`, `caf/tests/test_e6.py`, what = `e6` in `dev2.yml`). DSADS and REALDISP on GitHub (`dev2.yml`, runs 52935262468 and 52935266817, one job per fold; 102 tests passed in every job); multi-mode TEP here, `e6.py plant --procs 4` and `e6.py plant --procs 1 --folds 24,23` (deviations 1 and 2); `e6_test.py` → `caf/results/e6/e6.txt`. Every fold is present (DSADS 8, REALDISP 17, multi-mode TEP 25).
- **Repeat check:** V3's false-blame outcomes on the clean runs equal round 5's "V3 check" on 50 of 50 folds, the 25 GitHub folds included (seven kinds of CPU).
- **Time:** DSADS 398 to 755 s per fold and REALDISP 407 to 2,207 s on GitHub (9,660 and 4,536 to 13,608 one-sensor cases, 214 to 646 pair cases per fold); multi-mode TEP 1,052 to 1,417 s per fold here (13,776 to 20,664 cases). **Seeds:** cases `[0, 61, fold]` and `[0, 61, mode, fold]`, pairs `[0, 62, fold]`; resamples 0. **Warnings (rule 20):** none in any log (25 GitHub logs, both plant logs).
- **Deviations from the card:**
  1. *The plant run was stopped once.* With five workers this machine had 0.7 GB free and was paging (other programs held about 15 GB). The run was stopped after six minutes, before any fold was written, and started again with four workers (`logs/e6_plant_stopped_5procs.log`).
  2. *A second plant process.* To finish earlier, jobs 24 and 23 (mode 6, folds 4 and 3) ran in a second process with one worker; the first skipped both, whose files existed by then. No fold ran twice.

**(a) Level 1.** Net right at equal measured false blame = the promise, over all of a set's one-sensor cases (bias, drift and noise at every size; each kind and size the same number of cases):

| Set (promise) | Test worlds | VOUCH-3 | B1 | B2 | B3 | B4 | VOUCH-3 minus the best of B1 to B4 [95%] | Level 1 |
|---|---|---|---|---|---|---|---|---|
| DSADS (0.125) | 8 | 0.691 | 0.360 | 0.408 | 0.516 | **0.750** | −0.059 [−0.086, −0.041] against B4 | does not pass |
| REALDISP (0.10) | 17 | 0.846 | 0.361 | 0.421 | 0.462 | **0.850** | −0.004 [−0.027, +0.021] against B4 | does not pass |
| multi-mode TEP (0.10) | 28 | 0.070 | 0.043 | 0.007 | **0.047** | 0.023 | +0.023 [−0.054, +0.097] against B3 | **passes** |

**Pass line met? No: no pass, 1 of 3 sets.** VOUCH-3 loses to B4 on DSADS (−0.059, the interval wholly below 0) and on REALDISP by −0.004 (a tie within the interval, a loss as a number, so "close" in §9.5's words); it leads on multi-mode TEP, where every method names few of these faults.

**(a) Shown:** VOUCH-3 minus the set's best of B1 to B4 per kind and size band (bias and drift: small 1 to 3σ, medium 4 to 6σ, large 8 and 10σ; noise: small k = 0.5 and 1, medium and large k = 1.5 to 3), at equal measured false blame = the promise [95%]:

| Set (against) | bias small | bias medium | bias large | drift small | drift medium | drift large | noise small | noise medium and large |
|---|---|---|---|---|---|---|---|---|
| DSADS (B4) | −0.031 [−0.054, −0.019] | −0.059 [−0.073, −0.042] | −0.045 [−0.065, −0.029] | −0.031 [−0.049, −0.022] | −0.073 [−0.099, −0.051] | −0.084 [−0.107, −0.060] | −0.074 [−0.153, −0.044] | −0.084 [−0.163, −0.037] |
| REALDISP (B4) | +0.006 [−0.013, +0.027] | +0.007 [−0.010, +0.022] | +0.004 [−0.009, +0.013] | −0.010 [−0.036, +0.019] | −0.001 [−0.023, +0.024] | +0.003 [−0.014, +0.021] | −0.042 [−0.099, +0.014] | −0.006 [−0.041, +0.031] |
| multi-mode TEP (B3) | −0.003 [−0.035, +0.017] | −0.041 [−0.149, +0.045] | −0.096 [−0.227, +0.053] | −0.001 [−0.013, +0.004] | −0.024 [−0.091, +0.018] | −0.076 [−0.182, +0.021] | +0.036 [+0.005, +0.070] | +0.318 [+0.077, +0.534] |

**The smallest size named half of the time** (VOUCH-3's net right at its own promised limit ≥ 0.5 at that size and every larger one; the whole curves in `caf/results/e6/e6.txt`):

| Set | Sensor type | Bias (σ) | Drift (σ) | Noise (k) |
|---|---|---|---|---|
| DSADS | accelerometer | 1 | 2 | none |
| DSADS | gyroscope | none | none | none |
| REALDISP | accelerometer | 1 | 1 | 0.5 |
| REALDISP | gyroscope | 2 | 3 | 1 |
| multi-mode TEP | continuous | none | none | none |
| multi-mode TEP | boundary | none | none | none |
| multi-mode TEP | analyser | none | none | none |

**(b) How fast:** time from the fault's start to VOUCH-3's first blame in the cases it names right at its promised limit, median / 90th percentile (cases):

| Set | bias small | bias medium | bias large | drift small | drift medium | drift large | noise small | noise medium and large |
|---|---|---|---|---|---|---|---|---|
| DSADS | 5.1 / 17.9 s (3854) | 5.1 / 7.7 s (5586) | 5.1 / 5.1 s (3824) | 30.7 / 51.2 s (3342) | 25.6 / 43.5 s (5351) | 20.5 / 30.7 s (3769) | none named | 23.0 / 38.4 s (40) |
| REALDISP | 7.7 / 30.7 s (17447) | 5.1 / 23.0 s (20222) | 5.1 / 17.9 s (14224) | 25.6 / 48.6 s (15011) | 17.9 / 41.0 s (18579) | 15.4 / 38.4 s (13399) | 15.4 / 43.5 s (8659) | 12.8 / 35.8 s (17723) |
| multi-mode TEP | 6.0 / 7.0 h (60) | 6.0 / 7.0 h (226) | 6.0 / 7.0 h (479) | 5.0 / 7.0 h (29) | 7.0 / 7.0 h (68) | 6.0 / 7.0 h (117) | 6.0 / 7.0 h (261) | 6.0 / 7.0 h (6321) |

**(c) Two at once (wearables):** VOUCH-3's share named completely at its promised limit, net of the healthy runs:

| Set | Same start [95%] | Second 20 s later [95%] |
|---|---|---|
| DSADS | 0.163 [0.150, 0.179] (1829 cases) | 0.158 [0.144, 0.175] (1829 cases) |
| REALDISP | 0.453 [0.434, 0.475] (3682 cases) | 0.432 [0.413, 0.454] (3682 cases) |

**Forecast against result.** (a) Passes 3 of 3: wrong, 1 of 3. VOUCH-3 at least ties B4 on the wearables: wrong on DSADS (−0.059, and below 0 in every size band), a loss by −0.004 on REALDISP. It leads B1 clearly on the plant: wrong, B3 is the best there (0.047) and the lead is +0.023 with every method below 0.08. Small bias and weak noise stay mostly invisible: wrong for the accelerometer (named at 1σ on both wearable sets: 0.51 on DSADS, 0.87 on REALDISP) and for REALDISP's noise (0.61 at k = 0.5); right for DSADS's gyroscope and noise and for the plant, where nothing reaches 0.5 at any size. Smallest sizes on wearables, bias 3 to 5σ: wrong (the accelerometer 1σ, REALDISP's gyroscope 2σ, DSADS's gyroscope none); the accelerometer before the gyroscope, and drift one size after bias: right except REALDISP's accelerometer (1σ for both). The plant, bias 5 to 8σ on continuous sensors: wrong, none. (b) 5 to 15 s at large sizes on wearables: right for bias (5.1 s, the two windows VOUCH-3 waits), above for drift (15.4 and 20.5 s) and noise (12.8 and 23.0 s); 2 to 4 h on the plant: wrong, 6 h. (c) 0.15 to 0.35 at the same start: right on DSADS (0.163), above on REALDISP (0.453); the same or less when the second starts 20 s later: right (0.158, 0.432).

- [FLAG] **On faults that shift a level or add noise, B4 is as good as VOUCH-3 or better.** B4 (Kullaa's regression with remove and re-test) beats VOUCH-3 on DSADS in every size band of bias, drift and noise, and ties it on REALDISP. On E1's whole menu VOUCH-3 leads B4 on the same DSADS benches (0.672 in E5 against B4's 0.636 in E1); since it trails on these three kinds, its lead there comes from the other kinds of the menu (gain, spikes, clipping, loss, replay, a misplaced IMU), which E6 did not measure one by one. The paper cannot claim that VOUCH-3 names small level faults better than the classic methods; it can claim what E1 to E5 measured.
- [FLAG] **On multi-mode TEP no method names these faults.** At VOUCH-3's promised limit, bias and drift up to 10σ are named in at most 2 of 100 cases, noise in at most 25 of 100 (k = 3, continuous sensors), and at equal false blame VOUCH-3 reaches 0.070 against B3's 0.047. A likely reason, not tested: the process faults, the plant's worlds, move the sensors by more than ten normal-running SDs, so a level shift of that size looks like a world. Most of the plant's E1 and E5 numbers (VOUCH-3 0.421 in E5) must then come from the other fault kinds of the menu. When the plant does name, it names late (median 6 h of the 8 h horizon).
- [FLAG] **DSADS at its promised limit names the accelerometer only.** The gyroscope's bias and drift reach at most 0.04 and noise at most 0.01 at any size, while REALDISP's gyroscope is named from 2σ and its noise from k = 1; at equal measured false blame VOUCH-3 reaches 0.691 on DSADS, so many more cases are named below the limit. DSADS's limit at α = 0.125 is the largest healthy peak of all seven left-out people (K = 7 makes 1/(K+1) = α, §10, E4); REALDISP's at 0.10, with 16 people, lies below its largest. A likely reason, not tested: one person's highest healthy peak sets DSADS's limit, and the gyroscope's evidence stays under it.
- [FLAG] **Two broken sensors one after the other are named about as often as at the same time** (−0.005 on DSADS, −0.021 on REALDISP). REALDISP names both completely in 0.453 of the pairs, DSADS in 0.163, the same order as their single-sensor curves at the limit.
- [FLAG] **A level-1 fail, reported as it is.** VOUCH-3 does not change after E6 (Appendix B, 2026-12-29), and nothing is run again on these data. The paper reports E6 beside E1 to E5 as where VOUCH-3's naming is weaker than the best classic method.

**Errors found:** none in a number. In the process: the plant run was stopped once for memory (deviation 1).

**Next:** stop for review with Pushkar. E7 has no go yet.

### E6L. E6 on the locked round-2 test sets (written down on 2026-12-31, before any of them is read for it; Pushkar's go)

> **In plain words.** On the development sets E6 found that on bias, drift and noise B4 names the broken sensor as well as VOUCH-3 or better. E6L asks E6's question once on the locked sets that have a level to shift: Luo 2020 (wearables) and the hydraulic rig (plant). Eighth use of these sets. Only the numbers written here are computed, each over all of a set's cases: no split by fault kind, size or sensor type (Pushkar's rule for these sets), so E6's size curves are not made here. VOUCH-3 does not change.

- **Sets:** Luo 2020 (6 IMUs, 30 people, E1R's 10 folds of 3 test people) and the hydraulic rig (14 sensors, 36 worlds, E1R's 6 folds), with E1R's benches and the copy numbers (`e1r2.get`, as in E1R-2, E1R-3 and E5L). VitalDB is not used, for E6's reason for VTaC: it is the same bench (`VtacBench`), whose faults are the ICU's artifacts (F11 to F13), with one decision per event.
- **(a) How small:** E6's cases on these benches. One broken sensor, one kind and size per case: bias and drift δ = 1, 2, 3, 4, 5, 6, 8 and 10σ, noise k = 0.5, 1, 1.5, 2 and 3 (`faults.draw(..., at=)`). Luo: the accelerometer or the gyroscope of one IMU, every IMU and every run of the fold's three test people, from window 12 to 20 of the run (31 to 51 s) for 60 s, as E1R. The rig: every sensor (all continuous: no boundary sensors, no analysers, `caf/bench_hyd.py`) in every test run, from E1R's start cycle of the run (2, 8, 12, 18, 22 or 28, in turn) to the run's end, drift ramp 8 cycles, as E1R. Case seeds `[0, 61, fold]`, one stream per fold.
- **Methods:** VOUCH-3 ("V3": `recipe.V3`, rule "all") and B1 to B4 on the same cases in one run, as in E6. Not B5 to B7, as in E6; in E1R none of them was the best on these two sets (Luo B4 0.571, B7 0.523; the rig B4 0.792, B7 0.581).
- **Measure and line (E6's, level 1):** net right at equal measured false blame = the promise 0.10 (E1R's), over all of a set's (a) cases; Δ = VOUCH-3 minus the best of B1 to B4 of that set; paired 95% interval from 10,000 resamples of test worlds (seed 0, the sets drawn in the order Luo, rig). **E6L passes if Δ ≥ 0 on at least two sets**, here both.
- **Shown, not judged (each over all of a set's cases):** every method's net right at equal measured false blame; VOUCH-3's net right at its own promised limit; (b) the time from the fault's start to VOUCH-3's first blame in the cases it names right at that limit, median and 90th percentile (Luo in seconds, the rig in minutes: a window is one 60 s cycle); (c) Luo only, E6's two at once: two IMUs broken with large faults of E1's menu without stuck, the second at the same window as the first or 8 windows (20 s) later, and the share named completely at VOUCH-3's promised limit, net of the healthy runs (seeds `[0, 62, fold]`).
- **Not done here:** Δ per kind or size band, the size curves, the smallest size named half of the time, any split by sensor type, person, world or record, any case looked at, any α other than the promise. The outcome files keep every case; nothing beyond this card is computed from them.
- **Repeat check:** VOUCH-3's false-blame outcomes on the clean runs, and the worlds, must equal E1R-3's "V3 check" of the same fold (`data/proc/e1r3/<set>_vouch_0_<fold>.pkl`: the same benches, fit and clean runs); a difference is counted and shown, not a stop (another CPU, §5.13).
- **Where:** both sets on GitHub (`.github/workflows/e6l.yml`, one job per fold, the data from their sources with checksums, as in E5L); `caf/exp/e6l.py <luo|hydraulic>`, refused unless the tag `e6l` exists; outcomes in `data/proc/e6l/`; scored here by `caf/exp/e6_test.py --locked` → `caf/results/e6/e6l.txt`. One run; no second run because a number looks bad.
- **Forecast (Claude, written before the run):** no pass, 1 of 2. Luo passes: on E1R's menu VOUCH-3 leads B4 by +0.143 (0.714 against 0.571), where on DSADS it led by +0.036 and E6 then gave −0.059; Luo's Δ between −0.02 and +0.10, VOUCH-3 0.55 to 0.85. The rig does not: on E1R's menu VOUCH-3 and B4 tie (0.795 against 0.792), and on these faults B4 does relatively better; the rig's Δ between −0.06 and +0.02, VOUCH-3 0.40 to 0.80. Every method names far more on the rig than on multi-mode TEP: the rig's σ is the SD over the training worlds' runs, so 1σ is a large shift within one run. (b) Median delay: Luo 5 to 15 s, the rig 2 to 4 min (VOUCH-3 waits two windows). (c) Luo, named completely 0.15 to 0.35 at the same start, the same or up to 0.03 less 20 s later.
- [FLAG] **Eighth use of these sets** (E1R, E1R-2, E1R-3, E3R, E8R, E4L, E5L, now E6L), at Pushkar's request. VOUCH-3 does not change, and nothing in E6L chooses anything; E6 and E6L are reported side by side.

**Run card E6L** (2026-12-31)

- **Commits and commands:** written down at c6f97f0, code at f3e7cb0 (tag `e6l`: `caf/exp/e6l.py`, `e6.tested` for a fold of several test people, `e6_test.py --locked`, `caf/tests/test_e6l.py`, `.github/workflows/e6l.yml`), pushed before any locked set was opened for it. Before the tag, on made-up data only: `e6.tested` leaves E6's one-person cases unchanged (every case of `imu_cases` and `imu_pairs` equal to those of the code that ran E6), and the whole job ran on a made-up rig and a made-up fold of three people. Both sets on GitHub (runs 52974892803 for Luo and 52974904613 for the rig, one job per fold; the data from their sources, checksums OK; the code tests passed in every job: 97, 2 skipped); `e6_test.py --locked` here → `caf/results/e6/e6l.txt`. Every fold of E1R is present (Luo 10, the rig 6). Only E6L's cases ran; nothing else was computed on these sets.
- **Repeat check:** VOUCH-3's false-blame outcomes on the clean runs and the worlds equal E1R-3's "V3 check" on 16 of 16 folds. The jobs ran on five kinds of CPU (AMD EPYC 7763, 9V74 and 9V45; Intel Xeon 6975P-C and Platinum 8573C; OpenBLAS kernels Haswell and SkylakeX).
- **Time and cases:** Luo 482 to 911 s per fold (4,536 to 5,040 one-sensor cases and 210 to 238 pair cases per fold), the rig 116 to 270 s per fold (1,764 to 2,940 cases). **Seeds:** cases `[0, 61, fold]`, pairs `[0, 62, fold]`; resamples 0, the sets drawn in the order Luo, rig. **Warnings (rule 20):** none in the 16 run logs.
- **Deviations from the card:** none.

**(a) Level 1.** Net right at equal measured false blame = the promise 0.10, over all of a set's one-sensor cases (bias, drift and noise at every size):

| Set | Test worlds | Cases | VOUCH-3 | B1 | B2 | B3 | B4 | VOUCH-3 minus the best of B1 to B4 [95%] | Level 1 |
|---|---|---|---|---|---|---|---|---|---|
| Luo 2020 | 30 | 48384 | 0.645 | 0.363 | 0.350 | 0.425 | **0.633** | +0.012 [−0.169, +0.145] against B4 | **passes** |
| hydraulic rig | 36 | 14112 | 0.811 | 0.722 | 0.018 | 0.764 | **0.969** | −0.158 [−0.182, −0.124] against B4 | does not pass |

**Pass line met? No: no pass, 1 of 2 sets.** VOUCH-3 ties B4 on Luo (+0.012, a pass as a number, the interval from −0.169 to +0.145) and loses to it on the rig (−0.158, the interval wholly below 0).

**Shown** (each over all of a set's cases): VOUCH-3's net right at its own promised limit; (b) the time from the fault's start to its first blame in the cases it names right at that limit; (c) the share of two broken IMUs named completely at that limit, net of the healthy runs:

| Set | VOUCH-3 at its promised limit | (b) median / 90th percentile (cases) | (c) same start [95%] | (c) second 20 s later [95%] |
|---|---|---|---|---|
| Luo 2020 | 0.369 | 7.7 / 35.8 s (18382) | 0.222 [0.196, 0.250] (1121 cases) | 0.223 [0.195, 0.251] (1121 cases) |
| hydraulic rig | 0.778 | 2.0 / 5.0 min (10760) | – | – |

**Forecast against result.** No pass, 1 of 2: right. Luo passes: right, +0.012 (forecast −0.02 to +0.10), VOUCH-3 0.645 (0.55 to 0.85). The rig does not pass: right, but by far more than said: −0.158 against −0.06 to +0.02; VOUCH-3 0.811, just above 0.40 to 0.80, and B4 0.969. Every method names far more on the rig than on multi-mode TEP: right for VOUCH-3, B1, B3 and B4 (0.722 to 0.969, against at most 0.070 there), wrong for B2, which names almost none (0.018; 0.016 on E1R's menu). (b) Luo 5 to 15 s: right (7.7 s); the rig 2 to 4 min: right (2.0 min, the two windows VOUCH-3 waits). (c) 0.15 to 0.35 at the same start: right (0.222); the same or up to 0.03 less 20 s later: right (0.223).

- [FLAG] **On the rig B4 names these faults far better than VOUCH-3:** 0.969 against 0.811, −0.158 [−0.182, −0.124], while on E1R's whole menu the two tie (0.795 against 0.792, E1R-2). As on DSADS in E6, VOUCH-3's standing on E1R's menu then most likely rests on the other kinds of that menu; E6L may not split these sets by kind, so it cannot say which.
- [FLAG] **Luo's pass is a tie.** +0.012, with an interval from −0.169 to +0.145: resamples of 30 test people swing far, as in E5L. Level 1 counts it as a pass; it is no evidence that VOUCH-3 names these faults better than B4 there. On E1R's whole menu VOUCH-3 led B4 on Luo by +0.143 (0.714 against 0.571).
- [FLAG] **E6 and E6L together: where bias, drift and noise are named at all, VOUCH-3 at best ties B4.** Of the five sets, VOUCH-3 is at least as good as the best of B1 to B4 on two, both within noise (multi-mode TEP +0.023, where every method stays below 0.08; Luo +0.012); B4 is ahead on DSADS (−0.059) and the rig (−0.158), and REALDISP is a tie (−0.004). The paper cannot claim that VOUCH-3 names level faults better than Kullaa's regression with remove and re-test; on these faults B4 is the method to beat.
- [FLAG] **At its own promised limit VOUCH-3 names much less on Luo:** 0.369, against 0.645 at equal measured false blame. The limit keeps the promise with room to spare there (measured false blame 0.070 against 0.10, E4L and E5L), and many of these faults score just under it; on the rig the two are close (0.778 against 0.811).
- [FLAG] **Eighth use of these sets.** VOUCH-3 does not change after E6L, nothing is run again on these data, and E6 and E6L are reported side by side.

**Errors found:** none.

**Next:** stop for review with Pushkar. E7 has no go yet.

### E7. Real changes on one sensor (written down on 2026-12-31, before any code or run; Pushkar's go)

> **In plain words.** Sometimes the world changes in a way that only one sensor sees: one limb starts a new activity, a process fault moves one gauge, a true alarm shows in one channel. The count rule (B2: one sensor's relations broken = a fault) calls such a change a broken sensor. E7 finds these changes in the development data from the labels and the raw numbers alone, then asks how often VOUCH-3 and B2 blame a sensor there at the same measured false blame, and whether VOUCH-3 still names real faults at least as well. T3 says that no method can catch more than α/π of a fault that looks exactly like a change found in a share π of healthy runs; E7 measures π. VOUCH-3 does not change.

*The card as first sketched (2026-12-20):*

- **Why.** This is where "one sensor = fault" fails, and where no method can win completely (T3).
- **Do.** Find real changes that move one sensor only: activities of one limb (REALDISP, DSADS), the 24 known cases of PAMAP2 (development), plant faults that a single gauge sees, real alarms visible in one channel.
- **Report.** How often VOUCH and the count rule blame the sensor. An estimate of π, the share of worlds with such a change, and the ceiling α/π next to the measured hit rate.
- **Pass.** Fewer blames than the count rule, at no lower net right. **From 2026-12-29 (§9.5): no more blames than the count rule, at net right at least as high.**

*Written down on 2026-12-31:*

- **Sets:** the development sets whose healthy runs hold real changes, with round 5's folds and benches (`dev2.get`, the copy numbers on). Wearables: PAMAP2 (8 people, 3 IMUs), DSADS (8, 5) and REALDISP (17, 9), whose healthy runs are two-minute stretches of a person's recording, so some cross from one activity to the next (DSADS's activities were recorded apart and are joined in a fixed order, `fresh.dsads`). Plant: multi-mode TEP, whose every healthy run starts at its process fault (§7.4), so every healthy run is a real change. ICU: VTaC, whose every healthy run is a true alarm (one decision on the 16 s before it). 3W is not used (no new datasets).
- **A real change and its start.** *Wearables:* a window's label is the activity of at least 80% of its samples, else none (REALDISP's 0 and PAMAP2's transient activities are none). A change is at least 8 windows of one activity A followed, after at most 8 windows without a label, by at least 8 windows of another activity B, all inside one healthy run; its start is the first window after A, its horizon E1's 24 windows (cut at the run's end). *Plant:* every healthy run, from its first judged window (the hour from 1 to 2 h after the onset) for E1's 8 h, before a trip. *ICU:* every true alarm, its one decision.
- **Which sensors a change moves (the raw numbers only, before either method is run).** A sensor moves if a number of its own shifts at the change by more than it shifts at a share q of comparable moments without a change, q = 1 − 0.05/M for a set of M sensors, so that a change that moves nothing shows a sensor moved by chance about 5% of the time (PAMAP2 0.983, DSADS 0.990, REALDISP 0.994, multi-mode TEP 0.9988, VTaC 0.9875). *Wearables:* an IMU's five between numbers (`imu.features`: mean acceleration on each axis, log motion energy of acceleration and of rotation), each in units of its spread inside activities (the median distance of a window's number from the median of its stretch of one activity, over the set); the shift is the largest change of a number's median from A's last 8 windows to B's first 8; comparable moments are two neighbouring 8-window blocks inside one stretch of one activity, over the set's people; one threshold per IMU. *Plant:* each of the 41 sensors, the largest distance of its hourly mean in the horizon from its median in the mode's normal running, in units of the spread of those hourly means; comparable moments are the first and the second 8 hours of every run's normal stretch before its process fault, in the same mode. *ICU:* each channel present at the alarm, the largest distance of one of its seven inside numbers (amplitude, fast power, slow drift, flat share, rail share, level, largest peak) from the median of its own calm stretch, in units of the stretch's spread (at least the field's smallest spread, 0.05); comparable moments are every calm window against the other six of its stretch, over all of VTaC's true alarms. **A one-sensor change** moves exactly one sensor (wearables: every IMU with at least 4 judged windows in both blocks, else the change is not used; ICU: at least two channels present).
- **Methods:** VOUCH-3 ("V3": `recipe.V3`, rule "all"; ICU split, rule "one") and B2, the count rule (§8.1; `bench.Method`, wait 2; ICU groups of five, wait 0, as in E1), fitted as in round 5 and E1 on the same folds; only the healthy runs are scored, no fault is added.
- **Numbers and line (level 1, §9.5: E7 passes when both of its numbers do).** (1) **Blamed at one-sensor changes:** the share of one-sensor changes with a blame of any sensor in their horizon, per world, averaged over the worlds that have one, at equal measured false blame = the set's promise (PAMAP2 and DSADS 0.125, REALDISP, multi-mode TEP and VTaC 0.10): each method's cuts (`bench.cut_grid`, as E1) are ordered by their measured false blame on all of the fold's healthy runs, and the share is read where that false blame equals the promise (linear between cuts, the fewest blamed at a tie). Δ1 = B2 minus VOUCH-3, so Δ1 ≥ 0 means VOUCH-3 blames no more. (2) **Net right:** E1's number from the outcome files already there, round 5's VOUCH-3 ("V3 check", `data/proc/dev2/<set>_r5_*`) and the classic run's B2 (`data/proc/e1/<set>_classic_*`; PAMAP2 `data/proc/dev2/pamap2_classic_*`): one broken sensor, medium and large faults without stuck, at equal measured false blame = the promise (`e1_test.at_equal`). Δ2 = VOUCH-3 minus B2. A set counts only with at least 10 one-sensor changes; fields as in E1 (wearables: PAMAP2, DSADS and REALDISP weighted by their people). **E7 passes if Δ1 ≥ 0 and Δ2 ≥ 0, each the mean over the fields that count.** Paired 95% intervals from 10,000 resamples of test worlds within each set (seed 0), shown.
- **Shown, not judged:** per set the changes found and how many sensors each moved (0, 1, 2, 3 or more); the share of one-sensor changes where the moved sensor itself is named (the count rule's mistake: calling the change a broken sensor); the share blamed at changes that move two or more sensors (where the count rule says "world"); both numbers at each method's own promised limit; **π**, the share of healthy runs that hold a one-sensor change (per world, averaged over worlds, as false blame), and the share of worlds with one; T3's ceiling min(1, α/π) next to the shares blamed (a fault whose data looked exactly like these changes would be blamed as often) and next to E1's net right on the faults of the menu that look most like a one-sensor change (a misplaced IMU, a replayed stretch; the plant a replayed stretch).
- **Not done here:** faults made to look exactly like a recorded change (T3's best test), other baselines, any α other than the promise.
- **Repeat check:** V3's and B2's false-blame outcomes on the healthy runs must equal round 5's "V3 check" and the classic run's "B2 count rule" of the same fold (the same benches, fits and runs); a difference is counted and shown, not a stop (another CPU, §5.13).
- **Where:** DSADS and REALDISP on GitHub (`dev2.yml`, what = `e7`, one job per fold); PAMAP2, multi-mode TEP and VTaC here; `caf/exp/e7.py <set>`, outcomes in `data/proc/e7/`; scored by `caf/exp/e7_test.py` → `caf/results/e7/e7.txt`. One run; no second run because a number looks bad.
- **Forecast (Claude, written before the run):** E7 passes, both numbers. (2) is close to certain: B2 named far less than VOUCH-3 on E1's menu (E1, round 5), Δ2 between +0.15 and +0.45. (1) is the real test: Δ1 between −0.05 and +0.15, VOUCH-3 blaming 0.05 to 0.20 of the one-sensor changes and B2 0.10 to 0.30; both methods learn their relations over every activity and process fault of the training worlds, so a change to a seen activity breaks few relations for either, and VOUCH-3's scale by worlds and inside checks should spare more of them. One-sensor changes: PAMAP2 10 to 25 (the old count was 24 of 77, with other windows and thresholds, §2 G2), DSADS 10 to 25, REALDISP 15 to 40, multi-mode TEP 20 to 80 of its about 560 healthy runs, VTaC 10 to 40 of its 137 true alarms. π below 0.10 on the wearables (the ceiling α/π is then 1 and T3 does not bind), 0.03 to 0.15 on the plant, 0.07 to 0.30 in the ICU, the only field where the ceiling may fall below 1.
- [FLAG] **The rule that finds the changes is ours.** No dataset labels "moves one sensor"; the rule counts sensors whose own numbers shift more than at moments without a change, and other numbers or another q would find other changes. It is fixed here, before either method is run, and reads no number of either method.
- [FLAG] **DSADS's changes are joins** of two recordings made apart, not a person changing activity; PAMAP2's and REALDISP's are real transitions.
- [FLAG] **Development data.** VOUCH-3's settings were chosen on these sets (§7.5), so E7 is development evidence for C3.

**Run card E7** (2026-12-31)

- **Commits and commands:** written down at 382b396, code at 5160d7e (`caf/exp/e7.py`, the scorer `caf/exp/e7_test.py`, `caf/tests/test_e7.py`, what = `e7` in `dev2.yml`). Before the code commit, as a check of the code on the development sets only, the change finder alone was run on the five sets (no method fitted); the run found the same changes. DSADS and REALDISP on GitHub (`dev2.yml`, runs 52997343960 and 52997357132, one job per fold; the code tests passed in every job: 110); here VTaC (`e7.py vtac`) and PAMAP2's fold 0 first, as a check on real data (both kept), then `e7.py pamap2` (the other seven folds) and `e7.py plant --procs 4`; `e7_test.py` → `caf/results/e7/e7.txt`. Every fold is present (PAMAP2 8, DSADS 8, REALDISP 17, multi-mode TEP 25, VTaC 1); no fold ran twice.
- **Repeat check:** B2's false-blame outcomes on the healthy runs equal the classic run's "B2 count rule" on 59 of 59 folds; V3's equal round 5's "V3 check" on 55 of 59. On the other four (DSADS folds 0, 4 and 6, REALDISP fold 13, all on GitHub: Xeon Platinum 8573C and 8370C, EPYC 7763) one entry of 1,288 or 1,008 (cuts × healthy runs) differs, the cut grids within 0.75% of round 5's: the CPU kernel (§5.13); folds on the same kinds of CPU elsewhere repeat exactly. The GitHub jobs ran on seven kinds of CPU (Intel Xeon Platinum 8573C and 8370C, Xeon 6975P-C and 6973P-C; AMD EPYC 9V74, 7763 and 9V45; OpenBLAS kernels SkylakeX and Haswell).
- **Time:** PAMAP2 5 to 154 s per fold, VTaC 29 s, multi-mode TEP 73 to 95 s (four workers) here; DSADS 61 to 101 s and REALDISP 171 to 325 s on GitHub. **Seeds:** none drawn in the runs (no fault is added); resamples 0. **Warnings (rule 20):** VTaC 444 × "All-NaN slice" (`icu.py`, a channel missing from an alarm, as in E1R and E8) and 6 + 6 in B2's fit (`classic.py`, "All-NaN slice" and "Mean of empty slice": a relation with no value in any training world gets an infinite scale and never counts; B2's outcomes equal E1's classic run); none in the other logs (25 GitHub logs, the plant's and PAMAP2's).
- **Deviations from the card:** none.

**Changes found** (labels and raw numbers alone, before either method):

| Set | Changes | Sensors moved: 0 | 1 | 2 | 3 or more | One-sensor changes (worlds with one) | Counts |
|---|---|---|---|---|---|---|---|
| PAMAP2 | 14 | 10 | 2 | 2 | 0 | 2 (2 of 8) | no |
| DSADS | 96 | 24 | 12 | 10 | 50 | 12 (7 of 8) | yes |
| REALDISP | 72 | 1 | 1 | 1 | 69 | 1 (1 of 17) | no |
| multi-mode TEP | 556 | 178 | 91 | 41 | 246 | 91 (18 of 28) | yes |
| VTaC | 137 | 107 | 19 | 11 | 0 | 19 (16 of 71) | yes |

**Level 1.** (1) The share of one-sensor changes blamed and (2) net right on E1's menu, both at equal measured false blame = the promise; VOUCH-3 against the count rule B2 [95%]:

| Set (promise) | One-sensor changes | (1) blamed: VOUCH-3 | B2 | B2 minus VOUCH-3 | (2) net right: VOUCH-3 | B2 | VOUCH-3 minus B2 |
|---|---|---|---|---|---|---|---|
| DSADS (0.125) | 12 | 0.095 | 0.095 | +0.000 [−0.083, +0.000] | 0.671 | 0.424 | +0.247 [+0.223, +0.269] |
| multi-mode TEP (0.10) | 91 | 0.000 | 0.033 | +0.033 [+0.000, +0.078] | 0.421 | 0.011 | +0.411 [+0.237, +0.529] |
| VTaC (0.10) | 19 | 0.105 | 0.156 | +0.051 [−0.244, +0.250] | 0.566 | 0.087 | +0.479 [+0.325, +0.567] |
| PAMAP2 (0.125), does not count | 2 | 0.000 | 0.000 | – | 0.680 | 0.486 | – |
| REALDISP (0.10), does not count | 1 | 0.000 | 0.000 | – | 0.776 | 0.420 | – |
| **Mean over the three fields** | 122 | | | **+0.028 [−0.077, +0.096]** | | | **+0.379 [+0.308, +0.433]** |

**Pass line met? Yes: PASS, both numbers.** Δ1 = +0.028 ≥ 0: at the same measured false blame VOUCH-3 blames no more of the real one-sensor changes than the count rule (DSADS a tie at 0.095, multi-mode TEP 0.000 against 0.033, VTaC 0.105 against 0.156); Δ2 = +0.379 ≥ 0: it names faults far better on every set. Each field is one set here (wearables: DSADS alone, since PAMAP2 and REALDISP do not count).

**Shown** (VOUCH-3 / B2): the share of one-sensor changes where the moved sensor itself is named; the share blamed of the changes that move two or more sensors (where the count rule says "world"); at each method's promised limit its false blame, the share of one-sensor changes blamed and net right; π, the share of healthy runs with a one-sensor change, and T3's ceiling min(1, α/π); E1's net right on the faults of the menu that look most like a one-sensor change, at equal measured false blame:

| Set | Moved sensor named | Two or more moved, blamed (changes) | At the limit: false blame | blamed | net right | π (worlds with one) | Ceiling | Look-alike faults, net right |
|---|---|---|---|---|---|---|---|---|
| DSADS | 0.095 / 0.000 | 0.061 / 0.072 (60) | 0.000 / 0.000 | 0.000 / 0.000 | 0.403 / 0.354 | 0.033 (7 of 8) | 1.000 | misplaced 0.119 / 0.035, replay 1.000 / 0.261 |
| multi-mode TEP | 0.000 / 0.016 | 0.000 / 0.009 (287) | 0.039 / 0.054 | 0.000 / 0.021 | 0.249 / 0.009 | 0.163 (18 of 28) | 0.612 | replay 0.973 / 0.000 |
| VTaC | 0.105 / 0.156 | 0.400 / 0.000 (11) | 0.106 / 0.123 | 0.125 / 0.156 | 0.578 / 0.077 | 0.153 (16 of 71) | 0.655 | – |
| PAMAP2 | 0.000 / 0.000 | 0.000 / 0.443 (2) | 0.004 / 0.004 | 0.000 / 0.000 | 0.415 / 0.279 | 0.009 (2 of 8) | 1.000 | misplaced 0.094 / 0.004, replay 1.000 / 0.169 |
| REALDISP | 0.000 / 0.000 | 0.078 / 0.013 (70) | 0.038 / 0.046 | 0.000 / 0.000 | 0.740 / 0.401 | 0.002 (1 of 17) | 1.000 | misplaced 0.079 / 0.018, replay 1.000 / 0.231 |

**Forecast against result.** E7 passes, both numbers: right. (2) Δ2 between +0.15 and +0.45: right on DSADS (+0.247) and the plant (+0.411), above on VTaC (+0.479); the mean +0.379. (1) Δ1 between −0.05 and +0.15: right (+0.028). VOUCH-3 blaming 0.05 to 0.20 of the one-sensor changes: right on DSADS (0.095) and VTaC (0.105), below on the plant (0.000); B2 0.10 to 0.30: right on VTaC (0.156), below on DSADS (0.095) and the plant (0.033). The counts: DSADS (12) and VTaC (19) right; PAMAP2 (2) and REALDISP (1) far below, so neither counts; multi-mode TEP above (91 of 556). π below 0.10 on the wearables: right (0.002 to 0.033); 0.03 to 0.15 on the plant: just above (0.163); 0.07 to 0.30 in the ICU: right (0.153); the ICU the only field where the ceiling falls below 1: wrong, the plant's does too (0.612).

- [FLAG] **Number 2 carries the pass; number 1 is a near-tie.** Δ1 = +0.028 [−0.077, +0.096]: DSADS ties exactly (0.095 each), multi-mode TEP +0.033 [+0.000, +0.078], VTaC +0.051 [−0.244, +0.250] on 19 alarms. Level 1 counts it as a pass; it is no evidence that VOUCH-3 blames such changes less often than the count rule in general.
- [FLAG] **The count rule hardly blames real one-sensor changes either.** At equal measured false blame B2 blames 0.033 of the plant's one-sensor process faults and 0.095 and 0.156 of DSADS's joins and VTaC's one-channel alarms; at its promised limit 0.000 to 0.156. With the same relations and the same world-wise limit as VOUCH-3 (§8.3, rule 2), "one sensor moves = fault" costs little false blame on these sets. The paper can say that VOUCH-3 blames no more of these changes than the count rule while naming faults far better (+0.247 to +0.479); it cannot say that VOUCH-3 repairs a large failure of the count rule.
- [FLAG] **When VOUCH-3 blames a one-sensor change, it names the sensor that moved** (DSADS 0.095 of 0.095, VTaC 0.105 of 0.105): the count rule's mistake, which B2 makes in the ICU too (0.156). On DSADS B2 blames as often but never names the IMU that moved (0.000).
- [FLAG] **Where two or more sensors move, VOUCH-3 blames more than the count rule in the ICU:** 0.400 against 0.000 of VTaC's 11 true alarms that move two channels (the count rule calls them the world by design), and 0.078 against 0.013 on REALDISP; on DSADS and the plant the two are close (0.061 against 0.072; 0.000 against 0.009). Shown, not judged; the paper reports it.
- [FLAG] **T3's ceiling binds on the plant and in the ICU.** π = 0.163 and 0.153 give a ceiling of 0.612 and 0.655: a fault whose data look exactly like one of these process faults or alarms can be caught at most that often by any method at α = 0.10. On the wearables π is at most 0.033 and the ceiling is 1. The faults of E1's menu that look most like such a change split: VOUCH-3 names a replay almost always (1.000 on DSADS, 0.973 on the plant) through its copy check, the kind of other information §6.3 names, while a misplaced IMU stays mostly unnamed (0.079 to 0.119).
- [FLAG] **Two of the five sets do not count, and §2's G2 number came from another rule.** With E7's rule PAMAP2 has 2 one-sensor changes of 14 (most of its activity changes sit behind transients longer than 20 s) and REALDISP 1 of 72 (69 move three IMUs or more), so the wearables rest on DSADS's 12, which are joins of recordings made apart. G2's "24 of 77" on PAMAP2 used overlapping windows, other thresholds and changes across transients of any length (`caf/exp/second_cue.py`); G2 now gives both.

**Errors found:** none. The four folds where V3 differs from round 5 by one entry are the CPU kernel (repeat check above).

**Next:** stop for review with Pushkar. E7 on the locked sets has no go.

### E7L. E7 on the locked round-2 test sets (written down on 2026-12-31, before any of them is read for it; Pushkar's go)

> **In plain words.** On the development sets E7 found that, at the same measured false blame, VOUCH-3 blames no more of the real changes that move one sensor than the count rule B2, and names faults far better. E7L asks E7's question once on the three locked sets, whose healthy runs hold labelled real changes: a new walking surface (Luo 2020), a step of the valve (the hydraulic rig), a rhythm onset (VitalDB). Ninth use of these sets. E7's rules are kept; the one change is the length of the rig's blocks, since its valve levels are too short for E7's. Only the numbers written here are computed, each over all of a set's changes: no split by surface, valve level, rhythm, sensor, person, world or record, and no change is looked at. VOUCH-3 does not change.

- **Sets:** Luo 2020 (6 IMUs, 30 people, E1R's 10 folds of 3 test people), the hydraulic rig (14 sensors, 36 worlds, 48 runs, E1R's 6 folds) and VitalDB (4 channels, 120 test events of 101 cases, E1R's one fold), with E1R's benches and the copy numbers (`e1r2.get`, as in E1R-2, E1R-3, E5L and E6L).
- **A real change and its start.** *Luo:* E7's wearables rule unchanged; a window's label is the walking surface of its trial (Luo et al. 2020, Table 3, as in E8R; the calibration trials 1 to 3 are none), and no window spans two trials (§7.5). *The rig:* a step of the valve condition (`profile.txt`; inside a run only the valve changes, §7.5): at least 5 cycles of one valve level followed directly by at least 5 cycles of another, inside one healthy run; its start is the first window of the new level (window t covers cycle t + 1 of the run, as in E8R), its horizon E1R's 8 cycles, cut at the run's end. *VitalDB:* E7's ICU rule unchanged: every event is a rhythm onset (§7.5), its one decision.
- **Which sensors a change moves (the raw numbers only, before either method is run),** q = 1 − 0.05/M as in E7 (Luo 0.9917, the rig 0.9964, VitalDB 0.9875). *Luo:* E7's wearables rule: an IMU's five between numbers, blocks of 8 windows, the spread inside stretches of one surface, the null of two neighbouring 8-window blocks inside one stretch, over all 30 people. *The rig:* the same rule on each sensor's mean over its cycle (E7's plant rule also uses means), with **blocks of 5 cycles**: a valve level lasts 10 cycles (§7.5), so two blocks of 8 never fit inside one level and E7's null cannot be formed, while two blocks of 5 fill one; the spread and the null come from all 48 runs. *VitalDB:* E7's ICU rule: each present channel's seven inside numbers against its own calm stretch; the null is every calm window against the rest of its stretch, over all of VitalDB's events. **A one-sensor change** moves exactly one sensor (Luo: every IMU with at least 4 judged windows in both blocks, else the change is not used; the rig: the same, with blocks of 5; VitalDB: at least two channels present).
- **Methods:** VOUCH-3 ("V3": `recipe.V3`, rule "all"; VitalDB split, rule "one") and B2, the count rule (`bench.Method`, wait 2; VitalDB groups of five, wait 0), fitted as in E1R-2 and E1R on the same folds; only the healthy runs are scored, no fault is added.
- **Numbers and line (E7's, level 1).** (1) **Blamed at one-sensor changes:** E7's share, at equal measured false blame = the promise 0.10 (E1R's); Δ1 = B2 minus VOUCH-3. (2) **Net right:** E1R's number from the files already there, E1R-2's VOUCH-3 (`data/proc/e1r2/<set>_vouch_0_*`) and E1R's B2 (`data/proc/e1r/<set>_classic_0_*`), at equal measured false blame = 0.10 (`e1_test.at_equal`; E1R-2's table: the rig 0.795 against 0.016, Luo 0.714 against 0.367, VitalDB 0.509 against 0.084); Δ2 = VOUCH-3 minus B2. A set counts only with at least 10 one-sensor changes; each field is one set (wearables Luo, plant the rig, ICU VitalDB). **E7L passes if Δ1 ≥ 0 and Δ2 ≥ 0, each the mean over the fields that count.** Paired 95% intervals from 10,000 resamples of test worlds within each set (seed 0, the sets drawn in the order Luo, rig, VitalDB), shown.
- **Shown, not judged (each over all of a set's changes):** the changes found and how many sensors each moved (0, 1, 2, 3 or more); the share of one-sensor changes where the moved sensor itself is named; the share blamed at changes that move two or more sensors; both numbers at each method's own promised limit; π, the share of healthy runs that hold a one-sensor change (per world, averaged over worlds), the worlds that have one, and T3's ceiling min(1, α/π).
- **Not done here:** E7's net right on the faults of the menu that look most like such a change (a split of E1R's menu by fault kind, which Pushkar's rule for these sets rules out); any split by surface, valve level, rhythm, sensor, person, world or record; any change or case looked at; other baselines; any α other than the promise. The outcome files keep every change; nothing beyond this card is computed from them.
- **Repeat check:** V3's and B2's false-blame outcomes on the healthy runs, and the worlds, must equal those of E1R-2's VOUCH-3 and E1R's "B2 count rule" of the same fold (the files number 2 reads: the same benches, fits and healthy runs); a difference is counted and shown, not a stop (another CPU, §5.13).
- **Where:** Luo on GitHub (`.github/workflows/e7l.yml`, one job per fold, the data from its source with its checksum, as in E6L); the rig and VitalDB here (VitalDB's case file is our own and stays here, as in E1R-2 and E8R); `caf/exp/e7l.py <luo|hydraulic|vitaldb>`, refused unless the tag `e7l` exists; outcomes in `data/proc/e7l/`; scored here by `caf/exp/e7_test.py --locked` → `caf/results/e7/e7l.txt`. Before the tag the code runs on made-up data only. One run; no second run because a number looks bad.
- **Forecast (Claude, written before the run):** E7L passes, both numbers. (2) is known before the run and positive on every set (the rig +0.779, Luo +0.347, VitalDB +0.425), so it passes whichever sets count. (1) is the test: Δ1 between −0.05 and +0.10, VOUCH-3 and B2 each blaming 0.00 to 0.20 of the one-sensor changes. Counts: Luo's trials are short (192 two-minute runs for 30 people with 57 trials each, E1R: about 14 s or 5 windows a trial), so E7's 8 windows of one surface on each side are met only where flat ground (trials 4 to 9) meets cobblestone (10 to 15), at most once per person and only inside a run: Luo 5 to 25 changes and at most 5 one-sensor, so it does not count. The rig 140 to 170 changes (three valve steps in each run of 41 cycles); a valve step moves pressures and flow together, so most move two or more sensors; 10 to 40 one-sensor, so it counts. VitalDB 120 events; as in VTaC most move no channel; 10 to 30 one-sensor, so it counts. π: the rig 0.15 to 0.60 (ceiling 0.17 to 0.67), VitalDB 0.08 to 0.25 (ceiling 0.40 to 1), Luo below 0.05.
- [FLAG] **Ninth use of these sets** (E1R, E1R-2, E1R-3, E3R, E8R, E4L, E5L, E6L, now E7L), at Pushkar's request. VOUCH-3 does not change, nothing in E7L chooses anything, and E7 and E7L are reported side by side.
- [FLAG] **The rig's blocks are not E7's.** Blocks of 5 cycles in place of 8, set from the labels' structure (valve levels of 10 cycles, §7.5) before any signal of the rig is read for E7L; with E7's blocks the rule has no comparable moments on the rig.
- [FLAG] **Luo's changes are joins of trials recorded apart,** as DSADS's: each trial is its own recording (§7.5), and E7's rule is kept although it is likely to find too few of them; choosing shorter blocks for Luo would choose the rule on a locked set.

**Run card E7L** (2026-12-31)

- **Commits and commands:** written down at cd6ca4b, code at d1cc923 (tag `e7l`: `caf/exp/e7l.py`; in `caf/exp/e7.py` the block length and the labels as arguments and the fit as `methods_on_changes`, with E7's VTaC job repeated exactly and `e7.txt` unchanged; `e7_test.py --locked`; `caf/tests/test_e7l.py`; `.github/workflows/e7l.yml`), pushed before any locked set was opened for it. Before the tag, on made-up data only: the whole job ran on a made-up rig and a made-up fold of Luo people (the planted sensor found at every change), and the scorer's number (2) gave E1R-2's table from its files (0.795 / 0.016, 0.714 / 0.367, 0.509 / 0.084). Luo on GitHub (run 53014706668, one job per fold; the data from its source, checksum OK; the code tests passed in every job: 110, 2 skipped); here the rig (`e7l.py hydraulic --procs 3`) and VitalDB (`e7l.py vitaldb`); `e7_test.py --locked` → `caf/results/e7/e7l.txt`. Every fold is present (Luo 10, the rig 6, VitalDB 1); no fold ran twice. Only the healthy runs were scored; nothing else was computed on these sets.
- **Repeat check:** V3's false-blame outcomes on the healthy runs and the worlds equal E1R-2's on 17 of 17 folds, and B2's equal E1R's "B2 count rule" on 17 of 17, Luo's on GitHub as well. The Luo jobs ran on four kinds of CPU (AMD EPYC 7763, 9V74 and 9V45; Intel Xeon Platinum 8573C; OpenBLAS kernels SkylakeX and Haswell).
- **Time:** Luo 154 to 291 s per fold on GitHub (5 to 7 min per job with the download); here the rig 34 to 43 s per fold (three workers) and VitalDB 7 s. **Seeds:** none drawn in the runs (no fault is added); resamples 0. **Warnings (rule 20):** none in the 10 Luo logs or the rig's; VitalDB 231 × "All-NaN slice" (`icu.py`, a channel missing from an event, as in E1R-2) and 6 + 6 in B2's fit (`classic.py`, as in E7); none in the scorer.
- **Deviations from the card:** none. The rig does not count, so it is not drawn in the resamples (as in E7, only the sets that count are).

**Changes found** (labels and raw numbers alone, before either method):

| Set | Changes | Sensors moved: 0 | 1 | 2 | 3 or more | One-sensor changes (worlds with one) | Counts |
|---|---|---|---|---|---|---|---|
| Luo 2020 | 190 | 5 | 77 | 97 | 11 | 77 (22 of 30) | yes |
| hydraulic rig | 108 | 108 | 0 | 0 | 0 | 0 (0 of 36) | no |
| VitalDB | 120 | 102 | 14 | 3 | 1 | 14 (14 of 101) | yes |

**Level 1.** (1) The share of one-sensor changes blamed and (2) net right on E1R's menu, both at equal measured false blame = the promise; VOUCH-3 against the count rule B2 [95%]:

| Set (promise) | One-sensor changes | (1) blamed: VOUCH-3 | B2 | B2 minus VOUCH-3 | (2) net right: VOUCH-3 | B2 | VOUCH-3 minus B2 |
|---|---|---|---|---|---|---|---|
| Luo 2020 (0.10) | 77 | 0.064 | 0.070 | +0.007 [+0.000, +0.071] | 0.714 | 0.367 | +0.347 [+0.112, +0.420] |
| VitalDB (0.10) | 14 | 0.481 | 0.071 | −0.410 [−0.667, −0.140] | 0.509 | 0.084 | +0.425 [+0.311, +0.505] |
| hydraulic rig (0.10), does not count | 0 | – | – | – | 0.795 | 0.016 | – |
| **Mean over the two fields** | 91 | | | **−0.201 [−0.323, −0.060]** | | | **+0.386 [+0.247, +0.442]** |

**Pass line met? No: no pass.** Number 2 passes: Δ2 = +0.386 ≥ 0, VOUCH-3 names faults far better than the count rule on both sets that count (Luo +0.347, VitalDB +0.425). Number 1 fails: Δ1 = −0.201 < 0. On Luo the two blame the real one-IMU changes about as often (0.064 against 0.070, +0.007 [+0.000, +0.071]); on VitalDB VOUCH-3 blames 0.481 of the 14 rhythm onsets that move one channel and the count rule 0.071 (−0.410 [−0.667, −0.140], the interval wholly below 0). Each field is one set; the rig does not count (no valve step moves one sensor).

**Shown** (VOUCH-3 / B2): the share of one-sensor changes where the moved sensor itself is named; the share blamed of the changes that move two or more sensors; at each method's promised limit its false blame, the share of one-sensor changes blamed and net right; π, the share of healthy runs with a one-sensor change, and T3's ceiling min(1, α/π):

| Set | Moved sensor named | Two or more moved, blamed (changes) | At the limit: false blame | blamed | net right | π (worlds with one) | Ceiling |
|---|---|---|---|---|---|---|---|
| Luo 2020 | 0.000 / 0.000 | 0.057 / 0.082 (108) | 0.070 / 0.086 | 0.064 / 0.064 | 0.473 / 0.333 | 0.210 (22 of 30) | 0.477 |
| VitalDB | 0.481 / 0.071 | 0.500 / 0.000 (4) | 0.089 / 0.099 | 0.429 / 0.071 | 0.496 / 0.073 | 0.134 (14 of 101) | 0.748 |
| hydraulic rig | – | – (0) | 0.028 / 0.056 | – | 0.773 / 0.016 | 0.000 (0 of 36) | 1.000 |

**Forecast against result.** E7L passes, both numbers: wrong, number 1 fails. (2) known before the run and positive: right (Luo +0.347, VitalDB +0.425; the rig does not count). (1) Δ1 between −0.05 and +0.10: right on Luo (+0.007), wrong on VitalDB (−0.410), the mean −0.201. VOUCH-3 and B2 each blaming 0.00 to 0.20 of the one-sensor changes: right for B2 (0.070 and 0.071) and for VOUCH-3 on Luo (0.064), wrong for VOUCH-3 on VitalDB (0.481). Counts: Luo wrong (190 changes and 77 one-sensor, so it counts; the forecast came from the average length of a trial); the rig wrong (108 changes, and none moves any sensor, so it does not count); VitalDB right (102 of 120 move no channel, 14 one-sensor, it counts). π: Luo wrong (0.210, ceiling 0.477), the rig wrong (0.000), VitalDB right (0.134, ceiling 0.748).

- [FLAG] **E7L fails on number 1, from VitalDB alone.** At equal measured false blame VOUCH-3 blames 0.481 of VitalDB's 14 one-channel rhythm onsets and the count rule 0.071, and every blame of VOUCH-3 there names the channel that moved (0.481): the count rule's mistake, made here by VOUCH-3. At its promised limit it blames 0.429 of them (B2 0.071). On Luo the two tie and neither names the IMU that moved (0.000 each). VitalDB's interval rests on 14 events in 14 cases.
- [FLAG] **In the ICU the count rule blames little because it names little.** B2 names 0.084 of E1R's faults on VitalDB at equal false blame (0.073 at its limit), VOUCH-3 0.509 (0.496). What lets VOUCH-3 name these faults also lets it blame real changes that one channel shows; why is not tested here (it would need a split of these sets). In the ICU the two numbers pull apart, and level 1 asks for both.
- [FLAG] **E7 and E7L together: VOUCH-3 blames real one-sensor changes no more than the count rule on the wearables and the plant, not in the ICU.** At equal false blame: DSADS 0.095 each and Luo 0.064 against 0.070; multi-mode TEP 0.000 against 0.033; VTaC 0.105 against 0.156 but VitalDB 0.481 against 0.071; and where two or more channels move VOUCH-3 blames far more in both ICU sets (VTaC 0.400 against 0.000 on 11 alarms, VitalDB 0.500 against 0.000 on 4 events). The paper reports the ICU as where VOUCH-3 takes real changes for faults more often than the count rule.
- [FLAG] **On the rig no valve step moves any sensor by the card's rule.** All 108 steps stay below every sensor's threshold (blocks of 5 cycles, q = 0.9964), so the rig does not count and its π is 0.000. A likely reason, not tested: the comparable moments include the first valve level of most runs, which follows the change of cooler, accumulator or pump at the run's start (§7.5), so the threshold may carry that change's settling. E7's plant evidence stays multi-mode TEP's (development).
- [FLAG] **T3's ceiling binds on the wearables too.** Luo's π = 0.210 (22 of 30 people have a run with a one-IMU change) gives a ceiling of 0.477 at α = 0.10, where the development wearables had π at most 0.033 and a ceiling of 1; VitalDB's π = 0.134 gives 0.748.
- [FLAG] **Ninth use of these sets.** VOUCH-3 does not change after E7L, nothing is run again on these data, and E7 and E7L are reported side by side.

**Errors found:** none in the run or the code. The changes to `caf/exp/e7.py` for E7L repeat E7 exactly (its VTaC job and `e7.txt`).

**Next:** stop for review with Pushkar.

### E8. Do trust weights help the task?

- **Do.** One frozen classifier per sensor (activities; alarm true or false), or one model on all sensors with repaired inputs (plant fault type). Faults start and **end** inside the run. One and two broken sensors.
- **Compare.** W1 to W9.
- **Report.** Task score while a sensor is broken, after it has recovered, and with no fault at all. Share of the possible gain. Trust wrongly taken against α. Speed of dropping and of giving back.
- **Pass.** Better than equal weights during faults in at least two fields (interval above 0), at most 0.5 points lost without faults, trust wrongly taken within α. **From 2026-12-29 (§9.5): W8 minus W1 while broken at least 0 in at least two fields;** the loss without faults and the trust wrongly taken are level 2.
- **Exact test, written down on 2026-12-22 before any E8 run** (`caf/exp/e8.py`, `caf/exp/e8_test.py`). Trust settings and w_min frozen in `caf/recipe.py`; trust from the smallest of the left-out scores (ICU: the split fit), limit at the dataset's promise. Task score: macro-F1 over the classes present, pooled over a field's windows (activities; plant: normal running and the 28 process faults); ICU: the CinC 2015 score over alarms. Phases: broken (medium and large faults, one and two broken pooled), after recovery, no fault. W8 against W1 in points, 95% interval from 10,000 resamples of worlds (people; patient records; process faults pooled over modes). One-sided p of E8 = the second smallest of the three field p-values. Trust wrongly taken is measured on runs without faults; in the ICU on true alarms only, because the promise is about true-alarm records (false alarms shown apart).
  - *Wearables:* DSADS and REALDISP as E0 on PAMAP2: one classifier per IMU on 26 window features, Sagha's validation person left out of training, four large faults per IMU and run plus one small and one pair, faults of 60 s inside a two-minute run.
  - *ICU (VTaC):* one classifier per channel on its beat rate and seven inside numbers against the calm stretch; trained on the training alarms (true and false), Sagha on the validation alarms, tested on the test alarms. Faults are added to false alarms too (`icu_cases.py --vtac --all`). A missing channel has no say under any rule.
  - *Plant (multi-mode TEP):* **one classifier per sensor** on its hourly level and spread (this hour and the last) and its inside checks, predicting normal running or one of the 28 process faults; one model per mode, trained on the first 12 runs of every fault, tested on the last 4 with sensor faults of 8 h that start 4, 8 or 12 h after the process fault. The plan allowed one model on repaired inputs instead; per-sensor classifiers keep every field on the frozen weight rules, with no new method code after the freeze. VOUCH for trust: fit on the training runs of all 28 faults, limit from left-out faults.
- **Code tests on development data only** (PAMAP2; CinC 2015 in a random split): the code runs end to end. The plant part was started on mode 1 but stopped before it ended, so it is not yet tested. On PAMAP2, one fold: W8 +11.0 points while broken, +0.0 without faults. [FLAG] On CinC, trust wrongly taken on true alarms was 0.155 against a promise of 0.10 (about 44 test records): a risk for the side condition of E8 in the ICU.
- **With VOUCH-3, written down on 2026-12-27 before any E8 run** (Pushkar chose both this run and E8R below): the exact test of 2026-12-22 unchanged, with VOUCH-3 (`recipe.V3`, tag `freeze-3`) giving the trust in place of VOUCH-1, with its copy numbers on every bench (wearables `Imu.copy`; plant "copy" in the field's kinds; ICU `e1_cases_copy.pkl` for the fit and, for the test alarms, `e8_cases_copy.pkl`: the cases of `icu_cases.py --vtac --all` with the copy numbers of `icu_copy.py vtac8`). The classifiers' inputs do not change (`Icu.flat` and the plant's features read no copy number). Tested again on development data first (PAMAP2 fold 0, CinC in E8's random split, multi-mode TEP mode 1).
  - [FLAG] **Development data.** These four sets have been development data since §7.5, and VOUCH-2's and VOUCH-3's scores were chosen on them (the trust settings and w_min were not). E8 here is development evidence for C2, not a clean main test; E8R below is the clean one.
  - *Forecast (Claude, written before the run):* wearables pass (W8 minus W1 while broken +4 to +12 points, as E0 gave +11 on PAMAP2); the plant passes (+2 to +8); the ICU does not (0 to +3, interval across 0); without faults W8 loses less than 0.5 points; trust wrongly taken within the promise on wearables and the plant, at risk in the ICU (CinC gave 0.155 in the code test). E8 passes two fields; whether its side conditions hold is a coin toss because of the ICU.

**Run card E8 (with VOUCH-3)** (2026-12-27)

- **Commits and commands:** written down at 0be5d76; code at 3993c32 (DSADS, REALDISP and the plant modes 2, 3, 5 and 6 on GitHub, `dev2.yml` what = e8, runs 52116845598, 52116854639, 52122464679), the fix of E8R's error 1 at 056414d (VTaC here, after the fix only), the fix of error 2 below at adb7ec0 (mode 4 on GitHub, run 52135695302). `caf/exp/icu_cases.py --vtac --all` (5,037 alarms, 90,673 cases, 70 min) and `caf/exp/icu_copy.py vtac8` (19 min) for the VTaC cases; then `caf/exp/e8_test.py` (→ `caf/results/e8/e8.txt`).
- **Which runs the two fixes touch:** error 1 touches only a feature column with a missing value; the wearables have none, and the plant's classifier features have none in any of the six modes (checked: 0 missing, 0 infinite), so the plant modes run before the fix stand. Error 2 touches only a mode with a fault that has no usable window; of the six modes only mode 4 has one (fault 7, checked), so modes 2, 3, 5 and 6 stand.
- **Code tests on development data first:** PAMAP2 fold 0, CinC in E8's random split, multi-mode TEP mode 1 (81 min); after the fix CinC again.
- **Warnings (rule 20):** VTaC 10,822 × "All-NaN slice", from the calm-stretch median of a channel missing from an alarm (such a channel has no say under any rule); 8 + 8 zero-norm divisions inside `wfdb.processing` while the cases were built, as in the earlier case builds (`logs/r2_vtac_cases.log`); mode 4's two warnings ("Mean of empty slice", "Degrees of freedom <= 0") only in the job that stopped on fault 7. None in the other runs.

Task score while a sensor is broken, W8 (trust weights) minus W1 (equal weights) in points, 95% interval from 10,000 resamples of worlds (wearables: DSADS and REALDISP weighted by their people):

| Field | W8 minus W1 while broken | W8 minus W1 without faults | Sets | Others while broken: W7 removal / W6+W8 / W9 known |
|---|---|---|---|---|
| wearables | +6.5 [+6.0, +7.2] | +0.0 [+0.0, +0.0] | DSADS 8 worlds, trust wrongly taken 0.000 (promise 0.125), REALDISP 17 worlds, trust wrongly taken 0.026 (promise 0.1) | DSADS +9.7 / +17.0 / +16.4; REALDISP +5.3 / +5.3 / +5.6 |
| plant | +0.7 [+0.4, +0.9] | +0.0 [-0.0, +0.0] | multi-mode TEP 28 worlds, trust wrongly taken 0.007 (promise 0.1) | multi-mode TEP +0.6 / +2.0 / +2.7 |
| icu | +4.5 [+2.9, +6.2] | -0.3 [-1.5, +1.2] | VTaC 226 worlds, trust wrongly taken 0.104 (promise 0.1) | VTaC +5.9 / +5.9 / +7.9 |

**Pass line met? No.** All 3 fields gain while a sensor is broken (intervals above 0) and W8 loses at most 0.5 points without faults in every field, but one side condition fails: **trust wrongly taken from healthy sensors on VTaC's true alarms is 0.104, against a promise of 0.1** (on false alarms 0.184, shown apart, as written). One-sided p of E8 = 0.0001, but the pass needs the side conditions too.

**Level 1 (§9.5, set on 2026-12-29): PASS, 3 of 3 fields** (+6.5, +0.7, +4.5 points); VTaC's trust wrongly taken, 0.104 against 0.10, is level 2. The line above is the pass line written before the run, now level 3.

- [FLAG] **Development data**, as written before the run: these four sets have been development data since §7.5 and VOUCH-2's and VOUCH-3's scores were chosen on them (not the trust settings). E8R is the clean test of C2, and it passed.
- [FLAG] **The miss is 0.104 against 0.10, on one test split** (226 patient records; measured on their true alarms). The side condition is a point check as written, so E8 does not pass; nothing is changed or run again because of it. The per-record trust lost is not saved, so no interval is claimed. The forecast called this side condition a coin toss (the CinC code test gave 0.155). In both ICU sets the trust wrongly taken sits near the promise (0.104 here, 0.089 on VitalDB in E8R), so in the ICU this side condition can go either way; the paper says so.
- **Forecast against the result:** wearables held (+6.5, forecast +4 to +12); the plant passed but by much less than said (+0.7, forecast +2 to +8); the ICU passed where the forecast said it would not (+4.5, forecast 0 to +3). That forecast rested on the CinC code test, run while the ICU classifiers saw only zeros (E8R, error 1).
- **Share of the possible gain** (W8 against W9, which knows the broken sensor, while broken): DSADS +9.1 of +16.4 (55%), REALDISP +5.3 of +5.6 (95%), VTaC +4.5 of +7.9 (57%), multi-mode TEP +0.7 of +2.7 (26%). The plant has little to gain: one or two broken of 41 per-sensor classifiers barely move the vote.
- **Trust weights do about as well as removal** (W7, the same VOUCH-3 scores) everywhere, as in E8R. Training the classifiers with broken inputs as well (W6+W8) is the stronger lever on DSADS (+17.0 against +9.1) and goes past W9; on REALDISP it costs 2.8 points after recovery.
- The ICU has one decision per alarm, so its "after recovery" phase is empty (0.000 in the table).

**Errors found:**

| # | What | Found by | Fixed? |
|---|---|---|---|
| 1 | E8's ICU classifiers saw only zeros (E8R, error 1) | E8R | yes (056414d); VTaC run after the fix only |
| 2 | E8's plant listed every fault as a world, including a fault with no usable window (mode 4, fault 7); since E1's fix the field stops on such a world, so mode 4 stopped | the crash of mode 4 on GitHub, before any number | yes (adb7ec0): such a fault is no world, as in E1 (`bench_fresh.no_window`); only mode 4 has one |

**Next:** stop for review with Pushkar (one stage per go).
- **The three main tests together (§9.3):** one-sided p of E1 = the second smallest of its three field p-values (it needs two of three fields), of E2 = the larger of HuGaDB and LBNL, of E8 as above; Holm over the three.
- **What is possible at all** (PAMAP2 development data, three IMUs, broken one known):

| Case | Equal | Weight 0.25 | Removed | Certainty weights |
|---|---|---|---|---|
| No fault, a healthy sensor is treated this way | 0.834 | 0.826 | 0.806 | 0.841 |
| One broken, all fault kinds | 0.790 | **0.814** | 0.806 | 0.777 |
| One broken, harmful kinds (stuck, mimic, rotation, bias, drift) | 0.764 | 0.809 | 0.806 | 0.739 |
| Two broken, harmful kinds | 0.576 | – | 0.687 | – |

- **Reading.** Lowering the weight beats removal. Mild faults (gain, noise, hold, spikes) hardly hurt, and removing the sensor then costs 1.7 points. One wrong removal costs 2.8 points. With one broken sensor out of three the whole game is worth about 2.4 points, so do not expect a big number. Two broken sensors are where it counts.

### E8R. E8 on the locked round-2 test sets (written down on 2026-12-27, before any of them was read for it)

- **Why.** E8's own sets have been development data since §7.5. Pushkar chose both runs.
- **[FLAG] Fourth use of these sets** (E1R, E1R-2, E3R, now E8R), at Pushkar's request. Their VOUCH numbers are known; the tasks below are new. They were chosen from the data's documentation and from the labels of the training side only (VitalDB: 145 of the 370 training and validation events are ventricular; the test events were not counted).
- **Tasks, one classifier per sensor as in E8:**
  - *Luo 2020 (wearables):* walking surface, 9 classes, from Table 3 of Luo et al. 2020 (trial 4 to 9 flat even, 10 to 15 cobblestone, even 16 to 26 upstairs, odd 17 to 27 downstairs, even 28 to 38 slope up, odd 29 to 39 slope down, even 40 to 50 bank left, odd 41 to 51 bank right, 52 to 57 grass; calibration trials 1 to 3 are not scored). One classifier per IMU on E8's 26 window features; E1R's 10 folds of 3 people; Sagha's validation person one training person, left out of the classifiers' training; faults as E8 on wearables (four large per IMU and run, one small, one pair; inside a two-minute run).
  - *Hydraulic rig (plant):* valve condition per cycle, 4 classes (100, 90, 80, 73%; `profile.txt`), the label that changes inside a world. One classifier per sensor on its level and spread (this cycle and the last) and inside checks, as E8 on the plant; E1R's 6 folds; Sagha on the last run of every training world (as E8's plant); faults from cycle 4, 8 or 12 of a run (in turn) for 8 cycles, then gone, on runs with at least 12 cycles left after the start; menu as E8's plant (two large per sensor and run, one small, one pair).
  - *VitalDB (ICU):* ventricular rhythm at the event (VT or patterned ventricular ectopy) against every other rhythm. Chosen because ventricular rhythms are the dangerous class, as in VTaC's task. One classifier per channel on the beat rate and seven inside numbers against the calm stretch, as E8 in the ICU; trained on the training events, Sagha on the validation events, tested on the test events; faults are E1R's cases inside the window, with their copy numbers (E1R-2's case file). Task score macro-F1 over the two classes (the CinC score is for alarms). A missing channel has no say.
- **Everything else as E8's exact test:** the rules W1 to W9; VOUCH-3 for trust (split in the ICU), limit at the promise 0.10; phases broken, after recovery and no fault; W8 against W1 with 95% intervals from 10,000 resamples of worlds (people, the rig's worlds, patient records); a field passes if W8 minus W1 while broken has its interval above 0; E8R passes if at least two fields pass, W8 loses at most 0.5 points without faults in every field, and trust wrongly taken is within the promise. One-sided p = the second smallest field p.
- **Code:** `caf/exp/e8.py <luo|hydraulic|vitaldb>`, `caf/exp/e8_test.py --locked` (→ `caf/results/e8/e8r.txt`); the tag `e8r` before any of the sets is read for it; the runner refuses to start if `caf/` differs from it. No trial run on these sets: the new code is tested on made-up data, and the Luo part also on DSADS in folds of two people.
- **Forecast (Claude, written before the run):** wearables pass (+3 to +10 points while broken); the plant passes (+2 to +8); the ICU does not (0 to +4); side conditions met on wearables and the plant, at risk in the ICU. E8R passes two fields; the side conditions decide it.

**Run card E8R** (2026-12-27)

- **Commits and commands:** tasks and code written down at 0be5d76 and 3993c32, tag `e8r` before any of the sets was read for E8R; `caf/exp/e8.py <vitaldb|luo|hydraulic>`, all here (classifiers and VOUCH-3 on this machine; the learned parts are the small per-sensor classifiers of E8), then `caf/exp/e8_test.py --locked` (→ `caf/results/e8/e8r.txt`). After error 1 below: tag `e8r-2` at 056414d, VitalDB and the rig run again (the rig's 6 folds came back identical to the first run, bit for bit; Luo was not run again, since its features are cleaned of missing values by `feats()` before anything else).
- **Seeds:** classifiers k (wearables), 0 (plant, ICU); W6's faults 31, 43; resamples 0. **Time:** VitalDB 22 s (again 12 s), Luo 2,291 s, the rig 404 s (again 316 s).
- **Warnings (rule 20):** only E1R's known one for missing ICU channels.

Task score while a sensor is broken (medium and large faults, one and two broken), W8 (trust weights) minus W1 (equal weights) in points, 95% interval from 10,000 resamples of worlds:

| Field | W8 minus W1 while broken | W8 minus W1 without faults | Trust wrongly taken (promise 0.10) | Others while broken: W7 removal / W6 trained with faults / W6+W8 / W9 knowing the broken sensor |
|---|---|---|---|---|
| Wearables: Luo 2020, walking surface (30 worlds) | +9.3 [+8.2, +10.5] | +0.2 [-0.1, +0.6] | 0.058 | +9.5 / +10.1 / +10.7 / +10.8 |
| Plant: hydraulic rig, valve condition (36 worlds) | +12.4 [+7.5, +17.9] | -0.1 [-0.3, +0.1] | 0.031 | +13.5 / +8.4 / +12.5 / +15.5 |
| ICU: VitalDB, ventricular rhythm (101 worlds) | +3.7 [+1.4, +6.1] | +0.4 [-3.2, +4.0] | 0.089 | +4.5 / +3.9 / +6.2 / +4.5 |

**Pass line met? Yes: 3 of 3 fields, side conditions met; one-sided p of E8R = 0.0001.** The forecast held for wearables and the side conditions, underestimated the plant (it said +2 to +8) and was wrong about the ICU, which passes.

**Level 1 (§9.5, set on 2026-12-29): PASS, 3 of 3 fields** (+9.3, +12.4, +3.7 points). The line above is the pass line written before the run, now level 3.

- [FLAG] **The ICU result comes from a fix made after the first scoring.** The first scoring (2 of 3 fields, still a pass) had every rule give the same ICU score: E8's classifiers had seen only zeros there (error 1). The bug was found on that sign and diagnosed and fixed on CinC (development data) only; the fix changes nothing where no feature is missing (a test, and the rig's identical rerun). Both scorings are kept (`data/proc/e8r/bad_nan_heads/`); the paper reports the corrected one and says so.
- [FLAG] **Fourth use of these sets**, at Pushkar's request; the tasks were chosen from documentation and training labels only.
- **Trust weights do about as well as removing the blamed sensor** (W7), which uses the same VOUCH-3 scores, and less than training the classifiers with broken inputs and trust together (W6+W8) on wearables and in the ICU. Knowing the broken sensor (W9) bounds only what weighting fixed classifiers can gain: W6+W8 also retrains the classifiers and goes past it in the ICU.
- **No cost without faults:** within 0.5 points everywhere; trust wrongly taken from healthy sensors stays within the promise in all three fields.
- The ICU has one decision per event, so its "after recovery" phase is empty.

**Errors found:**

| # | What | Found by | Fixed? |
|---|---|---|---|
| 1 | E8's classifiers standardised each feature with the plain mean and SD. Every ICU feature column has a missing value somewhere (a channel absent from an alarm), so its mean was NaN and every standardised input became 0: the ICU classifiers learned nothing and every rule gave the same answer (in E8 on VTaC too; on CinC all 32 columns) | all E8R rules giving the same ICU score; then CinC (development) | yes (056414d): a column with a missing value uses the values it has; a column without one is computed exactly as before. VitalDB and VTaC run again; the rig run again and identical; the first files kept apart |

**Next:** stop for review with Pushkar (E8's own run: §10, E8).

---

## 11. Paper outline

> **In plain words.** Seven pages plus two for references. One question, one method, one promise, three fields.

**Working title:** *Sensor or World? Naming Broken Sensors with a False-Blame Promise in Unseen Worlds*

| § | Content | Pages |
|---|---|---|
| 1 | Introduction. The ICU example: a loose ECG lead looks like a stopped heart, but the pulse goes on. Three gaps, three claims | 1.0 |
| 2 | Related work. Sensor vs world; detectors under shift; reliability weights; guarantees | 0.6 |
| 3 | Problem. World, run, blame, promise | 0.5 |
| 4 | VOUCH. Six steps, one figure, the loop | 1.75 |
| 5 | Theory. T1 to T4, proofs in two or three lines each | 0.75 |
| 6 | Experiments. E1, E2, E8 in the main text; E3, E4, E7 short; E5, E6 in the supplement | 2.0 |
| 7 | Limits and conclusion | 0.4 |

| Figure / table | Shows | From |
|---|---|---|
| Fig. 1 | One broken sensor and one real change, and what each does to the relations | example data |
| Fig. 2 | The method in one picture | §5 |
| Fig. 3 | Net right against false blame, three fields, all methods | E1 |
| Fig. 4 | Left: promise against measured false blame. Right: task score against time while a sensor breaks and recovers | E4, E8 |
| Table 1 | Main comparison at equal false blame | E1 |
| Table 2 | Faults we did not make | E2 |
| Table 3 | Other detectors with our steps; parts removed | E3, E5 |

**Supplement** (if the call allows it, check): all per-fault tables, full proofs, fault formulas, dataset cards, settings.

**IJCAI's rules on AI** (read 2026-12-19): the authors write the first text themselves; AI may polish it; experiments run by AI are named in a Use of AI statement. So **Pushkar writes the first draft of every section**, starting on 25 December with the introduction.

---

## 12. Risks

> **In plain words.** What is most likely to go wrong, and what we do then.

| # | Risk | How likely | What we do | If it happens anyway |
|---|---|---|---|---|
| 1 | The fresh plant data fall below the bar (development: 0.40 and 0.32 with the exact promise) | Medium | Nothing more to tune after the freeze | Report it. Bias and drift on the plant are weak already |
| 2 | A classic baseline names as well as we do. **True on development data in two fields:** the lead is +0.011 over PCA in the ICU and +0.052 over regression on wearables, both intervals include 0. At the promised limit B7 is slightly ahead of VOUCH on wearables (0.39 against 0.37) | High | **Came true in E1 (22 Dec): B4 ahead on wearables, -0.069 [-0.090, -0.055], a tie in the ICU** | The contribution becomes steps 2 to 5 around any detector (E3), plus the promise and the ceiling |
| 3 | Too few people for a tight promise in wearables | Certain for DSADS | REALDISP has 17 people | State 0.125 for DSADS; no general claim from it |
| 4 | The fresh data behave differently | Medium | Freeze, one run, no repairs | Report it. If two fields fail, no main claim |
| 5 | Real faults look different from added ones | Medium | E2 uses four sets with faults we did not make | Say which kinds are missed |
| 6 | Training with broken inputs (W6) gains as much as trust weights | High on fault kinds it has seen | Test on kinds it has not seen; also combine both | Say so; claim the combination |
| 7 | Somebody publishes the same idea | Medium (Klymenko, October 2026) | Search again on 2 January | Cite, sharpen the difference |
| 8 | Time: 15 days to the abstract | High | Cut order in §13 | Fewer datasets, never fewer checks |
| 9 | Disk: 18 GB free | Low | Keep only the processed arrays | Use the GitHub runners |
| 10 | HuGaDB's authors do not allow use | Low | Ask now | REALDISP and LBNL carry E2 |

---

## 13. Stages and dates

> **In plain words.** Four stages. Nothing fresh is opened before the code is frozen. If we are late, we drop datasets and extras in a fixed order, never the checks.

**Official dates** (IJCAI-27 site, read 2026-12-19): abstract **4 January 2027**, full paper **11 January 2027**, anywhere on earth. Seven pages plus two for references.

| Stage | Work | Target | Ends with |
|---|---|---|---|
| **1. Build and freeze** | See the list below | 24 Dec | The freeze commit, or a stop. **Done 22 Dec: `freeze-1` = 56daa82** |
| **2. Main runs** | E1, E2, E8 on fresh data | 30 Dec | Main tests decided. **22 Dec: freeze pushed to GitHub; every fresh file opened and checked; pipeline tested on plant mode 1. E1 run: no pass (plant only)** |
| **3. Why and where** | E3, E4, E6, E7; E5 on development data. On 2 January: search again for new papers | 3 Jan | All tables filled |
| **4. Paper** | Abstract 4 Jan; paper, supplement, code release 11 Jan | 11 Jan | Submission |

**Stage 1 in order**
1. Rewrite `caf/vouch.py`: new score, sets up to three, channels and window lengths, limit with every fit, split version, trust. Tests for T1 to T4. **Done: `caf/core.py`, `caf/recipe.py`, `caf/fields/`.**
2. `caf/data/faults.py`: the menu of §7.3, checked against SensorFault-Bench. **Done.**
3. Development loaders to one common format. TEP without the hours after a plant trip. **Done.**
4. Baselines B1 to B7 and W2 to W6, each port checked against its original on GitHub. **Done. GDN, the autoencoder and the fault menu match their originals.**
5. E0 with method and baselines, then decide the open settings. **Done, passed (§10). Round 2 after the code review: done, passed again.**
6. Loaders for the fresh data, by the rule of §7.4. Write down worlds, relations, boundary sensors, seeds. **Done: `caf/data/fresh.py`, §7.4.**
7. Delete the drafts that are no longer used (`caf/twolevel.py`, its test; move what is useful of `caf/data/hwfaults.py` into `faults.py`). **Done.**
8. Freeze: commit, tag `freeze-1`, commit id written here: **56daa82** (tag set 2026-12-22 on Pushkar's go; the loaders of `caf/data/fresh.py` open the fresh data only from now on).

**Stop rules**
- E0 fails in one field: go on, and report that field as it is.
- E0 fails in two fields: stop and think again before any fresh data are opened.
- After the freeze, a bug that changes results means: fix it, say so in the paper, rerun everything that used it.

**Cut order if late:** 3W, B8 to B10, the blend of real and predicted values, warm-up, REALDISP's role in E8, triples. **Never cut:** the freeze, B1 to B7, the exact promise, the placebo, LBNL and HuGaDB.

**What only Pushkar can do**
- Approve each stage and each download.
- Write the first text (§11).
- Ask the HuGaDB authors about licence and use.
- Open the submission account; confirm the author list.
- The old request for the SWaT and WADI water-plant data (iTrust): welcome if it arrives before the freeze, not needed.

---

## 14. Code, data and rules of the house

> **In plain words.** Where things are, how to run them, and what we never do.

**Environment** (checked 2026-12-20): Python 3.10.9 in `.venv`, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, torch 2.14.1 with CUDA, wfdb, pandas, matplotlib, pytest. RTX 4060 laptop, 8 GB. Since 2026-12-20 also `h5py` (multi-mode TEP) and `pyarrow` (3W).

```
D:\ijcai\
  IJCAI27_PLAN.md        this plan, the only one
  caf\
    core.py              steps 2 to 6
    recipe.py            the frozen settings
    fields\              step 1, one file per field
    bench.py             one protocol for every method
    weights.py           trust weights and W1 to W9
    data\                loaders, fresh.py (locked), faults.py (published menu)
    baselines\           classic.py (B1 to B4), learned.py (B5 to B7)
    exp\pre\             checks made before Stage 1 (done)
    exp\e0.py ... e8.py  one script per experiment
    checks\              recompute the numbers in this plan
    tests\               pytest
    results\             pre, e0 ... e8; older runs stay as they are
  data\                  raw and processed data        never in git
  external\              other people's code, read only never in git
  papers\                PDFs                          never in git
  archive\               the first two versions of the paper
```

**In `external/`** (commit): SensorFault-Bench f8f99f5 · mvts-ano-eval ad93985 · GDN 9853899 · TranAD 7ffb98d · divad 47a0893 · CANDI 28c9679 · telemetry-triage 3d9d4c9 · QMF fe6c4c6 · PDF 8648674 · QuoVadisTAD 8e2de5a · VTaC e53fe20. All are shallow clones of public repositories and can be rebuilt with `git clone`.

**Old checkers** in `caf/checks/` compare with the old plan. Run them on commit `e60d048`. The checker for this file is `caf\checks\verify_plan.py`.

**Commands that work today**

```powershell
.venv\Scripts\python -I caf\exp\pre\theory.py
```
```powershell
.venv\Scripts\python -I caf\exp\pre\tep_score.py
```
```powershell
.venv\Scripts\python -I caf\exp\pre\weight_gain.py
```
```powershell
.venv\Scripts\python -I caf\checks\verify_plan.py
```
```powershell
.venv\Scripts\python -m pytest caf\tests -q
```

**Downloads** (approved by Pushkar 2026-12-20; deleted from this computer when all experiments are done)

| Data | Size | From | State |
|---|---|---|---|
| DSADS | 171 MB | UCI, dataset 256 | here |
| HuGaDB v1 | 163 MB | the authors' Dropbox link in their repository | here |
| REALDISP | 2.7 GB | UCI, dataset 305 | here |
| LBNL SDAHU | 608 MB | faultdetection.lbl.gov | here |
| 3W 2.0.0, real wells | 968 MB | github.com/petrobras/3W | here |
| VTaC, annotated part | about 4.5 GB | PhysioNet, vtac 1.1, `caf/data/get_vtac.py` | running, resumes |
| Multi-mode TEP | about 4 GB read, less stored | DTU Data 13385936, `caf/data/get_mmtep.py` | running, resumes |

18 GB are free. Unpack one dataset at a time, keep the processed arrays, remove the unpacked text.

**Rules**
1. **Fresh data stay closed** until the freeze.
2. **Downloaded files are untrusted.** Each in its own folder; Python on them with `-I`.
3. **Other people's code runs only on GitHub runners**, never on this computer. Reading it here is fine. It is not edited, except for documented porting patches.
4. **No dataset and no processed data go into the public repository.** The runners download them themselves.
5. Passwords, tokens and `kaggle.json` are Pushkar's. One Kaggle account only.
6. Definitions are committed before a run. Every run has its command, seed and commit in §17.
7. Nothing is pushed unless Pushkar asks.
8. Do not overload the computer: at most 6 worker processes.
9. One plan file. No second plan.

---

## 15. What the old runs taught us

> **In plain words.** A month of runs showed what does not work, and why. This table is the reason the new method looks the way it does. Full run cards are in git at `e60d048`, result files are still in `caf/results/`.

| Old run | Question | Result | Lesson |
|---|---|---|---|
| X1, X2 | Is the first theory right on made-up data? | Yes; the pipeline test caught nine design errors | Always test code on data with known answers first (E0) |
| X3 (PAMAP2) | Does fault-aware fusion beat simple flags? | −0.001 [−0.026, +0.014] after changes; +0.017 [+0.003, +0.030] with a broken sensor in calm stretches | Accuracy has little room with three sensors |
| X4 | Does a method without fault labels win on new fault kinds? | PAMAP2 −4.0 points; CinC +11.7, but only through loose ECG leads | Show every fault kind, never one average |
| X5 | How many sensors are needed to name the broken one? | 1: none. 2: 45%, a coin flip. 3: 83% | Naming needs at least three witnesses, or an inside check |
| X6 (CinC) | Does it help the ICU decision? | +0.37 [−1.86, +2.63]; same decision on 731 of 750 | A better sensor judgement rarely flips the final decision |
| X7 | Physical or task-level agreement? | Physical is about 2 times (PAMAP2) and 4 to 6 times (CinC) better | Build relations on physics, not on class labels |
| X8 (TEP) | Sensor fault or plant fault? | Almost no false blame, but it found only 7% of faults, and it had seen the plant faults in training | A silent method looks safe. Always show hits next to false blame |
| X9 (sleep) | Can we see a fault that hits all sensors alike? | No: 0.500 against 0.938 for the same signal on one sensor | Some faults are invisible; say "can't tell" (T2) |
| X10 | Is there one law for the delay? | Met on 2 of 4 datasets | Dropped |
| X11 | Which parts helped? | Judging each sensor before fusing: +0.079. The time decoder: no | Keep per-sensor judgement, drop the decoder |
| X12 | Do the promises hold on new people? | No: 2.6 to 83 times the bound on PAMAP2 | The promise must be about **worlds**, not windows |
| X13 | How fragile is it? | A 50 ms clock lag between sensors doubles false alarms | Relations must survive small time shifts |
| X14 (heart rate) | Better than a robust Kalman filter? | No: 17.6 against 15.0 bpm | Dropped |
| Kill test | Does our learned critic beat plain regression? | +0.021 (p = 0.15) on PAMAP2, −0.029 on TEP. No method stayed quiet in new conditions: 11 to 280 times the bound | The learned critic is not the contribution. Unseen worlds are the open problem |
| Baseline code | Can we trust published numbers? | TranAD's F1 falls from 0.95 to 0.06–0.29 without point adjustment. GDN's demo picks its threshold on test labels | Rerun everything under one protocol (§8.3) |
| Direction A | One sensor moves = fault? | Already published. Combining critic and regression gave −0.003 and −0.001 | Look where that rule fails (G2) |
| Deciding check (PAMAP2) | Can checks inside one IMU tell a real change from a fault? | Real one-sensor changes blamed: 100% down to 21%. Replay and rotation stay invisible | Two kinds of relations: between and inside |
| **Failure study** (TEP, ICU) | Why did blame by relations fail there, and what fixes it? | TEP 0.008 → 0.327 net right; ICU 0.194 → 0.387; false blame inside the promise | The recipe of §5 |

**What the failure study showed, in numbers** (development data; steps marked * were designed after seeing earlier results):

| Finding | Effect on net right |
|---|---|
| Relations learned across worlds instead of normal running (TEP) | +0.141 [+0.098, +0.183] |
| Boundary rule* (TEP) | +0.246 [+0.200, +0.288] |
| Noise floor as inside check* (TEP) | +0.065 [+0.052, +0.082] |
| Waiting two windows (TEP) | +0.032 [+0.014, +0.051] |
| Spread relations (TEP) | −0.023 [−0.041, −0.007], so they must earn their place in E5; there they did not: −0.029 [−0.097, +0.020] on the plants (§10, E5) |
| Two separate channels* (ICU) | +0.032 [+0.016, +0.049] |
| Inside checks over heart rate alone (ICU) | +0.161 [+0.139, +0.184] |
| By fault, TEP: stuck / bias 10, 6, 3 SD / drift / noise | 1.00 / 0.41, 0.26, 0.09 / 0.17 / 0.04 |

**Mistakes not to repeat**

| # | Mistake | Rule now |
|---|---|---|
| 1 | TEP files repeat the last value after a plant trip (fault 6 always, fault 18 in 42 of 50 training and 49 of 50 test runs, 12 and 13 sometimes). All TEP results before 2026-12-19 used those hours | Drop them. Look for frozen stretches in every new dataset |
| 2 | Credit without a placebo: 40% of the critic's and 61% of the regression's hits on PAMAP2 also appeared with no fault | Net right, always |
| 3 | A detector trained on the very plant faults it was tested on | The test world touches nothing |
| 4 | Failed tests were repeated on the same data with a fix | Fresh data, one run |
| 5 | Stuck faults flatter the average | Report without them |
| 6 | The first neural encoder normalised every window (`caf/models/nets.py:22`) and so could not see a wrong gain | Relations work on raw units |
| 7 | Overlapping windows counted as separate evidence; certainty of 0.99 was wrong 10 to 18% of the time | Trust is not a probability |
| 8 | The limit came from left-out fits, the test used one fit on all worlds | Every fit must agree (§5.4) |
| 9 | The old score blamed somebody when many sensors moved together | A gate in front of the score (§5.3) |
| 10 | Claude's forecasts were often wrong (more worlds would fix TEP; a one-way heartbeat rule would fix the ICU) | Write the forecast down before the run, test it, report it |
| 11 | A script once emptied this plan file | Build in a temporary file, then swap |
| 12 | Faults were added to plant analysers at every 3-minute sample, although they update every 6 or 15 minutes. The spike check then found our own fingerprint: 0.48 instead of 0.32 net right | A fault respects how the sensor reports (§7.3, rule 9). When a check finds a fault it cannot see in principle, stop and look |
| 13 | The ICU checks had no signal level, so bias scored 0.000 for every method and the comparison said nothing about it | Look at every fault kind for all methods before comparing them |
| 14 | A matching checksum was taken as proof of a sound file. The published mode 2 file of multi-mode TEP is damaged at its source, and the automatic retry would have stopped at the same spot every time | Test the content too: damaged index, rows of zeros. One bad piece must not block the rest |
| 15 | Trust weights were scored with one fit on all people, while T4 holds only for the smallest of the left-out scores (found in the review of 2026-12-21, like 16 to 19) | Score as the claim says; one fit only as a comparison row |
| 16 | The T2 check in simulation still used the dropped contrast score | The check runs the method's own code |
| 17 | On wearables, fault sizes and the learned baselines' input scale were computed with the held-out person too | Statistics from the training people of each fold (§8.3, rule 9) |
| 18 | The plant autoencoder and GDN learned from, and were judged on, the zero-filled hours after a trip, while VOUCH skipped them | Every method skips windows nobody may judge (§8.3, rule 8) |
| 19 | Windows with a missing IMU were dropped in learning but judged in new runs | One rule for learning, limits and new runs |
| 20 | A plant world with no usable window (mode 4, fault 7: every run trips within an hour) entered the pooled fit and made it NaN in four folds, silently; found only when a learned baseline crashed on it (E1, after the freeze) | An empty world stops the run; every RuntimeWarning in a run log is read before its results |
| 21 | ICU faults sized on a calm stretch with no data or a flat line: 12 test cases carried no real fault (VTaC, E1, after the freeze; found by rule 20) | A fault needs a size reference that exists and moves; the builder stops otherwise |
| 22 | A feature that never moved in the training worlds got SD 1e-9: VOUCH's joint relation (`caf/fields/linear.py`) and the shared scaler of B1 to B4 and B7 (`caf/baselines/classic.py`). One healthy reading then counted as 1e8 SDs and set the limit (DSADS VOUCH: limits 5.6e7 and 2.3e8 in folds 0 and 5; REALDISP B1: 3.9e8 in 16 of 17 folds). Found after E1, by reading the limits fold by fold | Every SD has a floor: the feature's resolution (a share of samples moves one sample at a time), else 1e-3 of the median SD of its type. Tests. E1 redone with the frozen method wherever the fix changes a number (§10, E1, bug-fix rerun) |
| 23 | ICU level and peak on a calm stretch made of gaps: the gaps are filled with the median, so the stretch is flat and its SD 1e-9; levels up to 8e10 in 61 VTaC windows (57 false alarms, which E8 uses, and 4 true alarms), and in CinC 2015 | Level and peak are missing where more than 20% of the calm stretch is missing, the rule every other inside number follows; VTaC and CinC cases rebuilt (2 windows above 1e3 remain, real offsets on a calm stretch that moves) |
| 24 | First VOUCH-2 sweep: the evidence of a score far outside the healthy range underflowed (exp to 0, log of 0 = infinite). Found by a RuntimeWarning in the log (rule 20), before any number of that sweep was read | Evidence computed in logs; a test; the sweep deleted and redone |
| 25 | Code that only the locked run executes had never met an edge case: the copy check crashed on an ICU event with no channel at all, which VitalDB has (round 4; found by reading the code before E1R-2, §5.13) | Every path that only a locked run reaches gets a synthetic test of its edge cases before the run |
| 26 | Two GitHub runs of the same code disagreed: the copy check's float32 search lets the CPU's BLAS kernel settle near ties, so VOUCH-3's numbers on wearables depend on the machine (round 4, report 4; found because every diagnosis fold is checked against the sweep it repeats, §5.13) | Every run that repeats another is checked bit for bit, across machines too; a float32 step that picks a best match settles near ties exactly, or the machine is stated |
| 27 | Code that only the fresh run executes met two things it had never seen (E2): a file name that the archive spells differently (a crash), and float32 moments with inputs that never move, where a floor of 1e-300 is 0, so the partner selection divided by zero and changed half of LBNL's relations. Found by the crash and by RuntimeWarnings in the log (rule 20), before any E2 number was read | Floors are written for the number type they meet; a fix of shared code is shown bit-identical wherever the old code did not fail, and every saved log is searched for the failure, so no earlier number changes unseen |
| 28 | A test whose promise its own design cannot reach: E2's LBNL leaves 8 training worlds per fold, and the limit of T1 at 0.10 needs 9, so the promised limit was infinite for every method; written down and run without checking the number of worlds against the promise (found in the E2 diagnosis) | When a test is written down, every fold's number of worlds is checked against its promise (K ≥ 1/α - 1), or the promise is changed before the run |
| 29 | A code test that passed without testing anything: E8's ICU classifiers saw only zeros (the mean of a column with any missing value is NaN), so every rule gave the same answer, and the code test of 2026-12-22 printed no table that would show it. Found only when all E8R rules agreed | A code test also checks that the rules it compares can differ (here: different predictions), and missing values are handled by every standardisation |
| 30 | A rule fixed in one place but not where a second experiment builds its own list: E1's "a fault with no usable window is no world" lives in `MmTepBench.worlds`, while E8's plant made its own list of worlds from all faults, so mode 4 stopped on GitHub (before any number) | An experiment takes its worlds from the bench (`worlds`, `dropped`), never from the raw list; a code test runs every mode or part, not one |
| 31 | A rule inherited from the host method without checking what the plugged-in part produces: E3's wrapper gave B5's and B6's own per-signal errors the boundary rule of VOUCH's between relations, so on the plant 7 of 41 sensors could never be named by them (found by Codex, 2026-12-28) | When a part is plugged into VOUCH, each rule of the host (boundary, one-sidedness, scales, refits) is checked against the kind of evidence the part gives |
| 32 | A repeat check that compared floating cut values bit for bit: E1R-3's "V3 check" has the same outcomes as E1R-2 on every fold, but GitHub's CPUs change the last digits of the cuts, so the test printed "0 of 10" equal (found by reading the files, before the card was written) | A check that a run repeats another compares the outcomes the test reads, and shows the largest difference of the cut values beside them |
| 33 | A memory guard that checked free memory once, at the start: two TEP folds at once grow past the commit limit later, and four folds of round 5 crashed with `_ArrayMemoryError` (nothing was written for them) | Folds whose memory grows run one at a time on this machine; a crashed fold is run again alone, and the runner skips the folds that exist |
| 34 | A run whose warnings were filtered from the screen: E5's first CinC and VTaC run passed its output through `grep -v RuntimeWarning`, so rule 20 could not be met until both ran again (files byte-identical; only the known All-NaN slice) | A run writes its whole output to a log file; a filter reads a copy of the log, never the run's own output |

---

## 16. Reviewer attacks

> **In plain words.** What a critical reviewer will say first, and where our answer is.

| # | Attack | Answer | Where |
|---|---|---|---|
| 1 | "Alippi 2013, Dunia & Qin 1998 and LaRosa 2022 already did this." | They asked the question. None controls false blame in conditions never seen, and their rules blame real one-sensor changes. We run them | §4, E1, E7 |
| 2 | "The guarantee is textbook conformal prediction." | Yes, and we say so. New is what it is applied to, the two-layer proof with every fit agreeing, and the ceiling α/π | §6 |
| 3 | "Exchangeable worlds is a strong assumption." | It is stated, tested, and broken on purpose in E4. No promise for new modes or hospitals | §2, E4 |
| 4 | "Your promise is loose: 12.5% with 8 people." | Yes. It is arithmetic, 1/(K+1). REALDISP gives 6%, the ICU far less | §6.1 |
| 5 | "You tuned on the test data." | Development and fresh data are separate; the freeze has a public commit id | §7.4, §13 |
| 6 | "Your faults are artificial, made to fit your method." | Every formula is from a published paper and checked against a public benchmark's code; so are the sizes, except two durations. Plus four datasets with faults we did not make | §7.3, E2 |
| 7 | "Stuck sensors are trivial." | Left out of the headline average | §7.3 |
| 8 | "Weak baselines." | Classic, learned, supervised and the closest new paper; same limit and same tuning for all | §8 |
| 9 | "You get credit by luck." | Placebo runs are subtracted | §9.1 |
| 10 | "A silent method never blames anybody." | Net right and false blame always appear together, with the whole curve | E1 |
| 11 | "'Can't tell' hides failures." | Its rate is reported, for faults and for real changes | §9.1 |
| 12 | "Too few independent samples." | Error bars over worlds; the table in §9.3 says what can be shown | §9.3 |
| 13 | "Your industrial data are simulated." | True for TEP and LBNL. 3W is 40 real wells. LBNL has a controller acting on the broken sensor | §7.2 |
| 14 | "The weighting gain is tiny." | With one broken sensor it can only be small: we print the upper limit next to it. The point is that healthy sensors keep their vote | E8 |
| 15 | "Linear relations are too simple." | Any predictor can be plugged in | E3 |
| 16 | "You changed the pass line after seeing the results." | Yes, on 2026-12-29, by Pushkar's decision. Both are reported: level 1 (VOUCH at least as good as the method it is compared with) and the interval test written before each run, with its result | §9.5 |

---

## 17. Run log

> **In plain words.** One line per run. A number without a line here does not go into the paper.

| Date | Run | Command | Commit | Data | Result in one line |
|---|---|---|---|---|---|
| 2026-12-20 | Theory in simulation | `caf\exp\pre\theory.py` | with this plan | none | T1 to T4 hold (§6.5) |
| 2026-12-20 | New score and exact promise | `caf\exp\pre\tep_score.py` (149 s) | with this plan | TEP, development | Gate fixes most false blame on shared changes; the exact promise costs 0.066 net right |
| 2026-12-20 | What weights can gain | `caf\exp\pre\weight_gain.py` | with this plan | PAMAP2, development | At most +2.4 points with one broken sensor |
| 2026-12-20 | Ports against the original code | GitHub runner, `stage1_ports.yml`, run 50606134372 | 301a264 | none | Fault menu, autoencoder and GDN agree with their originals |
| 2026-12-20 | E0, three fields | `e0.py`, `e0_shared.py`, `e0_stop.py`, `e0_learned.py` | 48052b1 | TEP, PAMAP2, CinC, development | Passes the stop rule in three of three fields; clear win only on the plant |
| 2026-12-20 | E0, trust weights | `e0_trust.py` | 48052b1 | PAMAP2, development | +11.8 points with one broken sensor, +14.5 with two |
| 2026-12-21 | E0 round 2, candidates | `e0.py <field> upgrade --tag _u1`, `icu_cases.py` | 28b64b8 | TEP, PAMAP2, CinC, development | Recheck kept; jump check and quality indices dropped |
| 2026-12-21 | E0 round 2, final | `e0.py <field> <upgrade, classic or learned> --tag _f`, `e0_sane.py`, `e0_trust.py`, then `e0_stop.py`, `e0_learned.py`, `e0_outcomes.py` | be0a322 | TEP, PAMAP2, CinC, development | Passes the stop rule again; numbers in §10 replace those of round 1 |
| 2026-12-22 | Freeze | `git tag -a freeze-1 56daa82` | 56daa82 | none | Method, recipe and fresh-data definitions fixed; nothing fresh scored before this |
| 2026-12-22 | Stage 2, step 1: file check | `caf\checks\fresh_open.py` | this commit | all fresh data, opened only | 7,034 files open; data rules added to §7.4 (3 HuGaDB and 3 REALDISP files left out, 40 wells in 3W) |
| 2026-12-22 | Stage 2, step 1: pipeline test | `caf\exp\stage2_smoke.py run --learned` (7 min) | this commit | multi-mode TEP mode 1, not a test mode | Runs end to end for VOUCH and B1 to B7; numbers are not results |
| 2026-12-22 | E1, bug found and fixed during the run | `e1.py plant learned` crashed on mode 4; checks in this session | this commit | multi-mode TEP mode 4 | Fault 7 of mode 4 has no usable window; it made the mode-4 fits of VOUCH and B1 to B4 NaN in 4 of 5 folds. Fixed (§7.4, §15 mistake 20); mode 4 redone for every method |
| 2026-12-22 | E1, second bug found and fixed during the run | warnings of `e1_rest2.log` read under rule 20; `icu_cases.py --vtac`, then `e1.py vtac vouch, classic, learned` | this commit | VTaC | 12 of 2,465 test cases had a fault of size NaN or about 0 on a channel without calm data. Fixed (§7.4, §15 mistake 21); VTaC cases and its E1 runs redone |
| 2026-12-22 | E1 | `e1.py` (all data and methods), `e1_test.py`, `main_tests.py`; `e1_outcomes.py` after the test | this commit | multi-mode TEP modes 2 to 6, DSADS, REALDISP, VTaC, fresh | **No pass**: plant +0.189 [+0.039, +0.267], wearables -0.069 [-0.090, -0.055], ICU +0.020 [-0.126, +0.176]; p(E1) 0.426 |
| 2026-12-23 | E1 bug-fix rerun, frozen method | `icu_cases.py --vtac`; `e1.py` with vouch, classic and b7, `e1.py vtac learned`; `e1_fixed_test.py` | 3dcab29 | DSADS, REALDISP, VTaC, multi-mode TEP | **No pass**, as before: plant +0.189 [+0.039, +0.267], wearables -0.067 [-0.087, -0.054], ICU -0.013 [-0.119, +0.098] (§10, E1) |
| 2026-12-24 | Round 2 development sweeps | `dev2.py <data> <s1, s2, s3, s4, s5, joint or classic>`, `dev2_test.py` | ef67c39, d5bfc18 | PAMAP2, TEP, CinC, DSADS, REALDISP, VTaC, multi-mode TEP (all development) | VOUCH-2 = I2 + I3 in every field; I4, I5, I6 left out (§5.10). Not results |
| 2026-12-24 | E1R | `icu_cases.py --vitaldb`; `e1r.py` (here and on GitHub runs 51442497789, 51442518100); `e1r_test.py`; `e1r_outcomes.py` after the test | dc6678e (freeze-2), 98aab70 | Luo 2020, VitalDB, hydraulic rig (round-2 test sets) | **No pass** (0 of 3): plant -0.084 [-0.113, -0.041], wearables +0.087 [-0.078, +0.168], ICU +0.002 [-0.090, +0.084]; p(E1R) 0.409 |
| 2026-12-24 | Round 3 development sweeps | `dev2.py <data> r3a`, `r3b` (here and on GitHub, `dev2.yml`); `r3_select.py` | 2502a7d (rule written before), this commit | the seven development sets | No candidate kept: M1 kind -0.029, M1 hmp -0.015, M2 reliab -0.027, M3 quality +0.003, M4 cusum -0.022, M5 -0.040; VOUCH-2 stays (§5.11) |
| 2026-12-24 | Round 4, step 1: failure diagnosis | `diag4.py <data>` (here and on GitHub runs 51610839636, 51610855180, `dev2.yml` what = diag4); `diag4_test.py` | 12c2f3f (written before), 948852d | the seven development sets | Unseen by every probe 0.20 / 0.43 / 0.34 (wearables / plant / ICU); decision steps together 0.065 to 0.116; agreement -0.006 to +0.063 at equal false blame; no proved rule beats VOUCH at the limit (§5.12) |
| 2026-12-25 | Round 4, step 2: written down | none | this commit | none | R4-A (copy of own past) and R4-B (scales by context) defined with the rule of §5.11 before any code or sweep (§5.13) |
| 2026-12-25 | Round 4, step 2: sweep and rule | `dev2.py <data> r4a` (here and on GitHub runs 51759033991, 51759043386, 51759053421, `dev2.yml`); `r4_select.py` | 1347eff (written before), 7068173, this commit | the seven development sets | R4-A kept: D̄ +0.037, worst field +0.0325; R4-B +0.003, not kept; without replay R4-A -0.038 (§5.13). VOUCH-3 = VOUCH-2 + copy, tag `freeze-3` |
| 2026-12-25 | E1R-2 | `icu_copy.py vitaldb`; `e1r2.py <vitaldb, hydraulic, luo>`; `e1r2_test.py` | f90afb5 (freeze-3) | Luo 2020, VitalDB, hydraulic rig (round-2 test sets, second use) | **No pass** (0 of 3): Plant +0.003 [-0.032, +0.049], wearables +0.143 [-0.022, +0.232], ICU +0.040 [-0.060, +0.106]; VOUCH-3 ahead of VOUCH-2 on all three |
| 2026-12-25 | Round 4, report 3: stress tests | `icu_copy.py cinc --stress`; `r4_stress.py <pamap2, tep, cinc>`, then `r4_stress.py table` | 7068173 with the empty-batch fix of f90afb5 | PAMAP2, TEP, CinC 2015 (development) | Exact copies found 0.902 to 1.000; with fresh noise TEP 0.281, PAMAP2 0.880, CinC 0.870 (§5.13) |
| 2026-12-25 | Round 4, report 4: diagnosis of VOUCH-3 | `diag4.py <data> --v3` (here and on GitHub runs 51783940964, 51783945892, 51783950552, `dev2.yml` what = diag4v3); `diag4_test.py --v3`; `caf/checks/copy_kernel.py` (its first run lost its output to an open .npz on Windows, rerun) | 47446a6, this commit | the seven development sets | The gain is replay (right at the limit 0.00–0.57 → 0.78–1.00); on the plant every other kind loses at detection; agreement costs as before; [FLAG] the wearables' copy search depends on the BLAS kernel, no rule number moves (§5.13) |
| 2026-12-26 | E2: written down | none | this commit | none | VOUCH-3 on HuGaDB, LBNL, REALDISP with the test of 2026-12-22; copy numbers inside the run (HuGaDB's written for its bench); VOUCH-2 shown (§10, E2) |
| 2026-12-26 | E2 | `e2.py <hugadb, lbnl, realdisp> <vouch, vouch2, classic, learned>` (LBNL again after the fixes); `e2_test.py` | 9da86b7 (written before), 3033301, 61804b6 | HuGaDB, LBNL (fresh); REALDISP self-placed and mutual | **No pass**: HuGaDB -0.170 [-0.334, +0.018] against B7, LBNL -0.043 [-0.095, -0.010] against B3; p 0.9989. Two bugs fixed before any score (§15, row 27) |
| 2026-12-26 | E2 diagnosis: written down | none | this commit | none | H1 to H5, the stage ladder on the real labels and the baseline questions, before it ran (§10, E2) |
| 2026-12-26 | E2 diagnosis | `diag_e2.py <hugadb, lbnl, stats, b5>` (B5 again after error 1); `diag_e2_test.py` | 37353dc (written before), this commit | HuGaDB, LBNL | H1 to H4 no; H5 yes because the LBNL limit is infinite (K = 8 < 9); HuGaDB's listed-healthy gyroscopes often look broken; VOUCH-3 barely sees saturated gyroscopes, B5 catches them in the raw waveform |
| 2026-12-27 | E3: written down | none | this commit | none | Detectors, arms, fits, pass line and forecast, before any E3 run (§10, E3) |
| 2026-12-27 | E3 | `e3.py <dsads, realdisp, vtac, plant> <linear, learned>` (linear on GitHub runs 52028799749, 52028810399, 52028821093, except DSADS fold 0 and VTaC); `e3_test.py` | 22441c4 (written before), 6c2f619, 5cdfce5 | DSADS, REALDISP, VTaC, multi-mode TEP (development) | **Pass, 4 of 4**: false blame within the promise everywhere; at equal false blame B3 +0.115, B4 +0.061, B5 +0.062, B6 +0.057 |
| 2026-12-27 | E3R: written down | none | this commit | none | E3's test on Luo 2020, the hydraulic rig and VitalDB (third use, Pushkar's request), before any of them is read for it (§10, E3R) |
| 2026-12-27 | E3R | `e3.py <hydraulic, vitaldb, luo> <linear, learned>` (Luo's learned run again with two workers, error 1); `e3_test.py --locked` | c3dcc83 (tag e3r) | Luo 2020, hydraulic rig, VitalDB (locked round-2 sets, third use) | **Pass, 3 of 4**: B3 +0.029, B5 +0.075, B6 +0.040, B4 -0.064 (fails); false blame at the limit within the promise by the rule, VitalDB 0.124 around B3 and B4 |
| 2026-12-27 | E8 and E8R: written down | none | this commit | none | E8 with VOUCH-3 on E1's sets; E8R's tasks on Luo (surface), the rig (valve) and VitalDB (ventricular rhythm), before any E8 run (§10, E8, E8R) |
| 2026-12-27 | E8R | `e8.py <vitaldb, luo, hydraulic>`; after the fix of error 1 VitalDB and the rig again; `e8_test.py --locked` | 3993c32 (tag e8r), 056414d (tag e8r-2) | Luo 2020, hydraulic rig, VitalDB (locked, fourth use) | **Pass, 3 of 3**: W8 minus W1 while broken +9.3, +12.4, +3.7 points; first scoring before the fix 2 of 3 (ICU degenerate) |
| 2026-12-27 | E8 (with VOUCH-3) | `icu_cases.py --vtac --all`, `icu_copy.py vtac8`; `e8.py <dsads, realdisp, plant>` on GitHub (52116845598, 52116854639, 52122464679; mode 4 again in 52135695302 after error 2), `e8.py vtac` here after the fix of E8R's error 1; `e8_test.py` | 0be5d76 (written before), 3993c32, 056414d, adb7ec0 | DSADS, REALDISP, VTaC, multi-mode TEP (development) | **No pass**: 3 of 3 fields gain while broken (+6.5, +0.7, +4.5 points), VTaC's trust wrongly taken 0.104 against 0.10 |
| 2026-12-29 | Pass lines in three levels: rescored | none (the numbers of §10) | this commit | none | Level 1 of §9.5: E1 1 of 3 after its bug fix (2 of 3 as first run), E1R 2 of 3, E1R-2 3 of 3, E2 0 of 2, E3 4 of 4, E3R 3 of 4, E8 3 of 3, E8R 3 of 3 |
| 2026-12-29 | E1R-3: written down | none | a61ed72 (tag e1r3) | none | VOUCH-3 + R5C (+ R5J in the ICU) and VOUCH-3 beside it on the locked sets, before any of them is read for it (§10, E1R-3) |
| 2026-12-29 | E1R-3 | `e1r3.py vitaldb` here; `e1r3.py <hydraulic, luo>` on GitHub (52580301503, 52580316103); `e1r3_test.py` | a61ed72 (tag e1r3) | Luo 2020, VitalDB, hydraulic rig (round-2 test sets, fifth use) | **Level 1 passes, 3 of 3**: plant +0.003 [-0.032, +0.050], wearables +0.166 [+0.009, +0.248], ICU +0.068 [+0.004, +0.141]; level 3 2 of 3; against VOUCH-3 -0.000, +0.023, +0.029 |
| 2026-12-30 | Round 5 | `e3.py <7 sets> <linear, learned> --r5` (GitHub and here), `dev2.py r5` (GitHub); `e3_r5_test.py`, `r5_select.py`, `plant_kernel.py` | this commit | the seven development sets | Nothing kept: E3 line fails rule (iv), 2 of 4 detectors add to the checks alone; R5J +0.006, R5C fails rule 8; E3 with step 0a 4 of 4 |
| 2026-12-30 | E4: written down | none | this commit | none | E4's definitions, pass line and forecast before any code or run (§10, E4) |
| 2026-12-30 | E4 | `e4.py <dsads, realdisp> k` on GitHub (52702309572, 52702315479); `e4.py <pamap2, tep, cinc, vtac, plant> k`, `e4.py dsads act` here; `e4_test.py` | f1e663c (written before), 6ef789c | the seven development sets | **Pass, 19 of 19**; repeat of round 5 69 of 69 folds; new mode 0.011, new activities 0.015 at the promise |
| 2026-12-30 | E4L: written down | none | afbdcfb (tag e4l on the code, 0468518) | none | E4's (a) and (c) on the locked sets, pass line and forecast before any of them is read for it (§10, E4L) |
| 2026-12-30 | E4L | `e4.py <vitaldb, hydraulic, luo> k` here; `e4_test.py --locked` | afbdcfb (written before), 0468518 (tag e4l) | Luo 2020, hydraulic rig, VitalDB (locked, sixth use) | **Pass, 11 of 11**; repeat of E1R-3 17 of 17 folds |
| 2026-12-30 | E5: written down | none | 2eb8a4a (dc01edd, 918d96b before any code) | none | E5's parts, measure, line and forecast before any code or run (§10, E5) |
| 2026-12-31 | E5 | `dev2.py <dsads, realdisp, pamap2, tep, cinc, vtac> e5` and `e5.py` here; `dev2.py plant e5` on GitHub (52843865010); `e5_test.py` | 2eb8a4a (written before), 5dd2c26, 6e4c5bd (scorer), fd6d2f7 and e94503f (runner) | the seven development sets | **12 of 15 parts help**; hurt: scale by worlds −0.006, gate −0.004, spread relations −0.029; repeat of round 5 exact on 52 of 69 folds, 17 within the CPU kernel; fewer IMUs 25 of 25 subsets |
| 2026-12-31 | E5X and E5L: written down | none | 2e44072 | none | E5X's arm (relations between sensors as a whole) and E5L (E5 with E5X's arm on the locked sets), measure, line and forecast before any code or run (§10, E5X and E5L) |
| 2026-12-31 | E5X | `dev2.py <cinc, vtac, pamap2, dsads, realdisp> e5x` here; `e5_test.py --cross` | 2e44072 (written before), 13b8340 | the five development sets with a joint relation (the plant from E5's files) | **The relations between sensors help**, +0.114 [+0.077, +0.138] over seven sets; above the sum of the two single Δs on 5 of 5; REALDISP's fold 13 ran twice (same code, machine and cases) |
| 2026-12-31 | E5L | `e5l.py vitaldb` here; `e5l.py <hydraulic, luo>` on GitHub (52920812154, 52920807999); `e5_test.py --locked` | 2e44072 (written before), 13b8340 (tag e5l) | Luo 2020, hydraulic rig, VitalDB (locked, seventh use) | **13 of 15 parts help**; the same verdict as E5 for 12 of 15; repeat of E1R-3 and of E1R's VOUCH-2 17 of 17 folds |
| 2026-12-31 | E6: written down | none | a5f5760 | none | E6's sets, fault sizes, methods, measure, line and forecast before any code or run (§10, E6) |
| 2026-12-31 | E6 | `dev2.py`'s what = `e6` on GitHub (52935262468, 52935266817) for DSADS and REALDISP; `e6.py plant` here; `e6_test.py` | a5f5760 (written before), b2c8f93 | DSADS, REALDISP, multi-mode TEP (development) | **No pass, 1 of 3**: DSADS −0.059, REALDISP −0.004, multi-mode TEP +0.023 against the best of B1 to B4; repeat of round 5 50 of 50 folds |
| 2026-12-31 | E6L: written down | none | c6f97f0 | none | E6 on the locked sets with a level to shift (Luo 2020, the hydraulic rig): cases, methods, measure, line, what is shown and forecast before any code or run (§10, E6L) |
| 2026-12-31 | E6L | `e6l.py <luo, hydraulic>` on GitHub (52974892803, 52974904613); `e6_test.py --locked` | c6f97f0 (written before), f3e7cb0 (tag e6l) | Luo 2020, hydraulic rig (locked, eighth use) | **No pass, 1 of 2**: Luo +0.012, the rig −0.158 against B4; repeat of E1R-3 16 of 16 folds |
| 2026-12-31 | E7: written down | none | 382b396 | none | E7's sets, the rule that finds real one-sensor changes, methods, the two numbers, line, what is shown and forecast before any code or run (§10, E7) |
| 2026-12-31 | E7 | `dev2.py`'s what = `e7` on GitHub (52997343960, 52997357132) for DSADS and REALDISP; `e7.py <vtac, pamap2, plant>` here; `e7_test.py` | 382b396 (written before), 5160d7e | PAMAP2, DSADS, REALDISP, multi-mode TEP, VTaC (development) | **PASS, both numbers**: Δ1 +0.028, Δ2 +0.379 against the count rule B2; repeat of round 5 55 of 59 folds (B2 59 of 59) |
| 2026-12-31 | E7L: written down | none | cd6ca4b | none | E7 once on the three locked sets (Luo 2020, the hydraulic rig, VitalDB; ninth use): the changes, the rule for the sensors each one moves (on the rig blocks of 5 cycles), methods, the two numbers, line, what is shown and forecast before any code or run (§10, E7L) |
| 2026-12-31 | E7L | `e7l.py luo` on GitHub (53014706668); `e7l.py <hydraulic, vitaldb>` here; `e7_test.py --locked` | cd6ca4b (written before), d1cc923 (tag e7l) | Luo 2020, hydraulic rig, VitalDB (locked, ninth use) | **No pass**: Δ1 −0.201 (Luo +0.007, VitalDB −0.410), Δ2 +0.386 against the count rule B2; the rig does not count; repeat of E1R-2 and E1R 17 of 17 folds (B2 17 of 17) |

**Template for a run card** (goes under its experiment in §10):

```
Run card E_: date, commit, command, seeds, time
Forecast (written before the run):
Result table:
Pass line met? yes / no
Errors found:   # | what | found by | fixed?
Improve:
Next:
```

---

## Appendix A. Short history

| Version | Idea | Why it ended |
|---|---|---|
| v1, BRD (`archive/v1_brd_edaic_sp500/`) | Slow down updates when signal quality is low | Circular main number, code and paper disagreed, not new |
| v2, MELD (`archive/v2_meld_directionA/`) | The same for emotion in dialogue | No lasting state to track, weak video signal |
| v3, ERASE (plan at `e60d048`) | Sensors as an error-correcting code, a learned critic as the check | Accuracy claims failed, the critic did not beat regression |
| v4, two-level blame (2026-12-19) | Checks inside the sensor first | Replaced the same day after the failure study |
| **v5, VOUCH** | Relations that survive a change of world | Current |

What survived from v1: lowering a sensor's say when there is evidence against it. It is now step 6, with a limit and a promise.

## Appendix B. Decision log

The full log up to 2026-12-19 is in git at `e60d048`. Decisions that still bind us:

| Date | Decision | By |
|---|---|---|
| 2026-11-29 | One plan file | Pushkar |
| 2026-12-07 | GitHub runners may be used freely; no datasets in the public repository | Pushkar |
| 2026-12-08 | Base papers: Dunia & Qin 1998, Kullaa 2011. GDN as the learned competitor | Pushkar |
| 2026-12-15 | The claim "learned critic beats regression" is dropped | result |
| 2026-12-19 | A method paper, not an evaluation-only paper; experiments may be redone from scratch | Pushkar |
| 2026-12-19 | All three fields stay; DSADS is added | Pushkar |
| 2026-12-19 | Failure study before any rewrite; method renamed VOUCH | Pushkar |
| 2026-12-20 | Dynamic weighting becomes part of the method (step 6, E8) | Pushkar |
| 2026-12-20 | New plan structure approved; upgrade section removed; "do improvements where you see fit" | Pushkar |
| 2026-12-20 | Added faults must follow published formulas | Pushkar |
| 2026-12-20 | Exact promise (every fit agrees) is the headline version | Claude, shown in §5 |
| 2026-12-20 | Ratio score with the clear gate replaces the contrast score; joint relation added; pairs kept (E0) | Claude, shown in §5.3 and §10 |
| 2026-12-20 | 3W oil wells added (real plant data); HuGaDB used for real faults only, not for a promise | Claude, shown in §7.2 |
| 2026-12-20 | The bar of E0 is measured on medium and large faults, because the published menu also has very small ones | Claude, shown in §10 |
| 2026-12-20 | Datasets may be downloaded to this computer and used on the repository's runners; they are deleted from this computer when all experiments are done | Pushkar |
| 2026-12-20 | HuGaDB may be used | Pushkar |
| 2026-12-21 | Codex's review is used where it holds: five fixes, the recheck; the jump check and quality indices tried and dropped | Pushkar asked, Claude decided, shown in §10 |
| 2026-12-21 | Net right at the promised limit is the headline number; the curve is for comparing methods (§9.1) | Claude, from the review |
| 2026-12-22 | Freeze at 56daa82 (tag `freeze-1`) | Pushkar |
| 2026-12-25 | Round 4, step 2: R4-A (copy check) and R4-B (scales by context), judged by the rule of §5.11; Codex's U1, U4 and U5-A not taken | Claude proposed in chat, Pushkar approved |
| 2026-12-25 | Round 4 result: R4-A kept by the rule of §5.11, so VOUCH-3 = VOUCH-2 + the copy check (tag `freeze-3`) and E1R-2 runs once; R4-B dropped | rule (§5.13) |
| 2026-12-25 | E1R-2: no pass (0 of 3 fields), as forecast; nothing is changed and run again on these sets (§7.4) | result |
| 2026-12-25 | Report 4: the copy search on wearables depends on the CPU's BLAS kernel; `diag4_test.py` checks DSADS and REALDISP by the cases and the rule's two numbers (to 5·10⁻⁴) instead of bit for bit; VOUCH-3 is not changed without Pushkar's go | found in the check (§5.13) |
| 2026-12-26 | E2 runs with VOUCH-3 as frozen (no kernel fix); VOUCH-2 is shown beside it; HuGaDB gets the copy check written for its own bench | Pushkar's go ("start e2"), definitions by Claude (§10, E2) |
| 2026-12-26 | E2: no pass (HuGaDB and LBNL below the best baseline); nothing is changed and run again on these sets; whether to study why is Pushkar's call | result (§10, E2) |
| 2026-12-26 | Study E2's misses on HuGaDB and LBNL (no method change); their status is left to Pushkar for later; 3W stays closed | Pushkar's go, plan by Claude (§10, E2) |
| 2026-12-26 | E2 diagnosis read: H1 to H4 rejected by their written rules, H5 holds through the infinite limit of LBNL; nothing is changed; the open points (raw-waveform check, setpoint relations, LBNL's world count, HuGaDB's labels) go to the joint review | result (§10, E2) |
| 2026-12-27 | E3 before E8; the improvements of the E2 diagnosis wait for Pushkar | Pushkar |
| 2026-12-27 | E3: B4 in place of the old critic; B5 and B6 with group fits | Claude, written down before the run (§10, E3) |
| 2026-12-27 | E3 passes (4 of 4): the paper may say that VOUCH's steps carry over to other detectors, on development data; nothing is changed | result (§10, E3) |
| 2026-12-27 | E3 on the three locked round-2 sets (E3R), a third use of them | Pushkar |
| 2026-12-27 | E3R passes (3 of 4; B4 fails): the steps carry over to the weaker detectors on untouched data, not to the strongest; nothing is changed | result (§10, E3R) |
| 2026-12-27 | E8 runs both on its own sets (development) and on the locked round-2 sets (E8R, a fourth use) | Pushkar |
| 2026-12-27 | E8R tasks: Luo walking surface, the rig's valve condition, VitalDB ventricular rhythm | Claude, written down before the run (§10, E8R) |
| 2026-12-27 | E8R passes, 3 of 3 fields, after the fix of the ICU classifiers' inputs (a bug, so fixed and run again by the house rule; both scorings kept) | result (§10, E8R) |
| 2026-12-27 | E8's plant: a fault with no usable window is no world, as in E1 (mode 4, fault 7); a bug, fixed before any number | bug fix (§10, E8, error 2) |
| 2026-12-27 | E8 does not pass on its own sets: all 3 fields gain, but VTaC's trust wrongly taken (0.104) is above the promise; nothing is changed or run again | result (§10, E8) |
| 2026-12-29 | Round 5: fix E3's boundary rule for B5 and B6, correct four test measures, try VOUCH's checks inside E3's wrapper, the ICU joint relation on windows and the copy kind as its own branch, on development data only (§5.14) | Pushkar's go, after Claude's and Codex's reviews |
| 2026-12-29 | Pass lines in three levels (§9.5): an experiment passes when VOUCH is at least as good as the method it is compared with, however small the lead; a loss is close or a fail, never a pass, and the size of close is Pushkar's to set; intervals, p-values and side conditions are shown as levels 2 and 3; set after E1 to E8 had run, their earlier verdicts kept | Pushkar |
| 2026-12-29 | E1R-3: VOUCH-3 with R5C and R5J together on the locked sets (fifth use), VOUCH-3 again beside it on the same cases; written down before the run (§10) | Pushkar ("run the e1 and R5C and R5J combi is on test set") |
| 2026-12-29 | E1R-3 passes level 1, 3 of 3 (level 3, 2 of 3); against VOUCH-3 it gains on the ICU only (+0.029, interval above 0). Which method the paper names waits for Pushkar | result (§10, E1R-3) |
| 2026-12-30 | VOUCH-3 stays the method of the paper; R5C and R5J are not adopted; no further improvement work on E1 or E2. E1R-3 is reported as a variant (§10, E1R-3) | Pushkar ("i will skip the imrpovemnt for e1 adn e2 / keep vouch 3") |
| 2026-12-30 | Round 5: nothing kept by its rules; VOUCH-3 and E3's wrapper stay; E3 with step 0a passes 4 of 4 (§5.14) | result (§5.14) |
| 2026-12-30 | E4 on the seven development sets as written in §10 (K training worlds, kind of newness, one fit against every fit), finished without a stop for review | Pushkar ("start e4 , i am allowing you , i want you to finsihe e4 , dont wait for my approval") |
| 2026-12-30 | E4 passes, 19 of 19 (set, K) pairs within the promise; a new mode or new activities stay within it at the promise and break it at α = 0.20 (§10, E4) | result (§10, E4) |
| 2026-12-30 | E4L: E4's (a) and (c) once on the locked round-2 sets (sixth use), as written in §10; nothing analysed beyond the pass line | Pushkar ("Yes, run it", to the narrow E4 on the locked sets) |
| 2026-12-30 | E4L passes, 11 of 11 (set, K) pairs within the promise on the locked round-2 sets (§10, E4L) | result (§10, E4L) |
| 2026-12-30 | E5 on the seven development sets as written in §10 (one part of VOUCH-3 removed at a time; fewer IMUs on DSADS), in parallel here and on GitHub; the warm-up left for a design talk | Pushkar ("start e5 , do in parallel") |
| 2026-12-31 | E5: 12 of 15 parts of VOUCH-3 help on the development sets; scale by worlds, the gate and the spread relations hurt (−0.006, −0.004, −0.029), and the between relations add +0.004. VOUCH-3 does not change in E5; dropping a part is Pushkar's decision (§10, E5) | result (§10, E5) |
| 2026-12-31 | E5X: VOUCH-3 without its relations between sensors (between and joint together) on the development sets, and E5L: E5 with E5X's arm once on the locked round-2 sets (seventh use), both as written in §10; VOUCH-3 does not change | Pushkar ("omplete Claude's proposed additional cross-sensor ablation on development data", "run the the e5 on locked set") |
| 2026-12-31 | E5X: the relations between sensors help as a family, +0.114 [+0.077, +0.138] over the seven development sets, more than the between and joint kinds alone added together on 5 of 5 sets; E5L: 13 of 15 parts help on the locked sets, the same verdict as E5 for 12 of 15; VOUCH-3 does not change (§10, E5X and E5L) | result (§10, E5X and E5L) |
| 2026-12-31 | E6 on the development sets as written in §10 (fault sizes over the published ranges against B1 to B4, the delay, two broken at once and one after the other) | Pushkar ("Start E6") |
| 2026-12-31 | E6: no pass, 1 of 3 sets; on bias, drift and noise B4 is as good as VOUCH-3 or better on the wearables, and no method names them on multi-mode TEP. VOUCH-3 does not change (§10, E6) | result (§10, E6) |
| 2026-12-31 | E6L: E6 once on the locked round-2 sets with a level to shift (Luo 2020, the hydraulic rig; eighth use), as written in §10; only the numbers of the card, each over all of a set's cases; VitalDB not used (E6's reason for VTaC); VOUCH-3 does not change | Pushkar ("do e6 on lock sets") |
| 2026-12-31 | E6L: no pass, 1 of 2 sets; Luo a tie with B4 (+0.012), the rig −0.158 against B4: on bias, drift and noise B4 is as good as VOUCH-3 or better on the locked sets too. VOUCH-3 does not change (§10, E6L) | result (§10, E6L) |
| 2026-12-31 | E7 on the development sets as written in §10 (real changes that move one sensor, found from the labels and raw numbers alone; VOUCH-3 against the count rule B2); VOUCH-3 does not change | Pushkar ("Start E7") |
| 2026-12-31 | E7: passes, both numbers; at equal false blame VOUCH-3 blames no more real one-sensor changes than the count rule (+0.028, a near-tie) and names faults far better (+0.379); the count rule hardly blames these changes either. VOUCH-3 does not change (§10, E7) | result (§10, E7) |
| 2026-12-31 | E7L: E7 once on the three locked round-2 sets (Luo 2020, the hydraulic rig, VitalDB; ninth use), as written in §10; E7's rules, with blocks of 5 cycles on the rig (its valve levels last 10 cycles); only the numbers of the card, each over all of a set's changes; no split of E1R's menu by fault kind; VOUCH-3 does not change | Pushkar ("run e7 on locked set") |
| 2026-12-31 | E7L: no pass; number 2 passes (+0.386), number 1 fails (−0.201): on VitalDB VOUCH-3 blames 0.481 of the real one-channel rhythm onsets against the count rule's 0.071, on Luo 2020 the two tie; the rig does not count. VOUCH-3 does not change (§10, E7L) | result (§10, E7L) |

## Appendix C. Sources

**Checked on 2026-12-20** against OpenAlex, Crossref or arXiv (title, first author, year):

- *Sensor or world:* [Dunia & Qin 1998](https://doi.org/10.1016/S0967-0661(98)00027-6) · [Dunia et al. 1996](https://doi.org/10.1002/aic.690421011) · [Alcala & Qin 2009](https://doi.org/10.1016/j.automatica.2009.02.027) · [He et al. 2012](https://doi.org/10.1016/j.jprocont.2012.05.010) · [Kullaa 2011](https://doi.org/10.1016/j.ymssp.2011.05.017) · [Kullaa 2013](https://doi.org/10.1016/j.ymssp.2013.05.007) · [Alippi et al. 2013](https://doi.org/10.1109/TNNLS.2013.2253491) · [Alippi et al. 2014](https://doi.org/10.1109/TNNLS.2014.2303651) · [LaRosa et al. 2022](https://doi.org/10.1109/LSP.2022.3193903) · [Zhang et al. 2021](https://doi.org/10.3390/s21030822) · [Darvishi et al. 2023](https://doi.org/10.1109/JSEN.2022.3227713) · [Suhr et al. 2026](https://arxiv.org/abs/2601.23026) · [Klymenko 2026](https://arxiv.org/abs/2610.18904) · [Wang et al. 2026](https://doi.org/10.3390/s26154986) · [Kulinski et al. 2020](https://arxiv.org/abs/2107.06929)
- *Detectors:* [GDN](https://arxiv.org/abs/2106.06947) · [TranAD](https://arxiv.org/abs/2201.07284) · [Garg et al. 2021](https://doi.org/10.1109/TNNLS.2021.3105827) · [Sarfraz et al. 2024](https://arxiv.org/abs/2405.02678) · [DIVAD](https://arxiv.org/abs/2503.23060) · [CANDI](https://arxiv.org/abs/2604.01845)
- *Weights and robust training:* [QMF](https://arxiv.org/abs/2306.02050) · [PDF](https://arxiv.org/abs/2406.04802) · [AEMRL](https://doi.org/10.24963/ijcai.2026/128) · [Sagha et al. 2013](https://doi.org/10.1016/j.patrec.2013.02.014) · [Centaur](https://arxiv.org/abs/2303.04636) · [Brandt et al. 2025](https://neurips.cc/virtual/2025/poster/119529)
- *Guarantees:* [Dunn et al. 2022](https://doi.org/10.1080/01621459.2022.2060112) · [Lee et al. 2023](https://arxiv.org/abs/2306.06342) · [Barber et al. 2021](https://doi.org/10.1214/20-AOS1965) · [Duchi et al. 2024](https://arxiv.org/abs/2403.16336) · [Angelopoulos et al. 2022](https://arxiv.org/abs/2208.02814) · [Cohen et al. 2024](https://arxiv.org/abs/2401.11974)
- *Diagnosis in AI:* [Reiter 1987](https://doi.org/10.1016/0004-3702(87)90062-2) · [de Kleer & Williams 1987](https://doi.org/10.1016/0004-3702(87)90063-4)
- *Fault formulas:* [Balaban et al. 2009](https://doi.org/10.1109/JSEN.2009.2030284) · [Ni et al. 2009](https://doi.org/10.1145/1525856.1525863) · [Sharma et al. 2010](https://doi.org/10.1145/1754414.1754419) · [SensorFault-Bench 2026](https://arxiv.org/abs/2605.10822) and [its code](https://github.com/awindmann/SensorFault-Bench) · [DSN 2024, IMU faults](https://doi.org/10.1109/DSN58291.2024.00040) · [Mo & Sinopoli 2009](https://doi.org/10.1109/ALLERTON.2009.5394956) · [Li et al. 2009](https://doi.org/10.1186/1475-925X-8-13) · [Paliakaitė et al. 2021](https://doi.org/10.1016/j.bspc.2021.102421)
- *Data:* [PAMAP2](https://doi.org/10.1109/ISWC.2012.13) · [DSADS](https://doi.org/10.1016/j.patcog.2010.04.019) · [HuGaDB](https://arxiv.org/abs/1705.08506) and [its repository](https://github.com/romanchereshnev/HuGaDB) · [REALDISP](https://archive.ics.uci.edu/dataset/305) ([Banos et al. 2014](https://doi.org/10.3390/s140609995)) · [CinC 2015](https://doi.org/10.1088/0967-3334/37/8/E5) · [VTaC](https://physionet.org/content/vtac/) · [TEP, Rieth 2017](https://doi.org/10.7910/DVN/6C3JR1) · [Multi-mode TEP, Reinartz et al. 2021](https://doi.org/10.1016/j.compchemeng.2021.107281) ([data](https://data.dtu.dk/articles/dataset/Tennessee_Eastman_Reference_Data_for_Fault-Detection_and_Decision_Support_Systems/13385936)) · [LBNL air handler](https://faultdetection.lbl.gov/dataset/simulated-sd-ahu/) ([Granderson et al. 2020](https://doi.org/10.1038/s41597-020-0398-6)) · [3W 2.0.0](https://arxiv.org/abs/2507.01048)

- *Round 4 (checked on 2026-12-25):* [Yeh et al. 2016](https://doi.org/10.1109/icdm.2016.0179) · [Zhu et al. 2017](https://doi.org/10.1109/icdm.2017.79) · [Lowe 2004](https://doi.org/10.1023/b:visi.0000029664.99615.94) · [Vovk et al. 2005](https://doi.org/10.1007/b106715) · [Lei et al. 2018](https://doi.org/10.1080/01621459.2017.1307116)

**Not confirmed by those services, check before the bibliography:** Moody, Muldrow & Mark 1984 (cited on the [noise stress test page](https://physionet.org/content/nstdb/)); Simon 2010, ProDiMES ([NASA report, read](https://ntrs.nasa.gov/api/citations/20100005639/downloads/20100005639.pdf); OpenAlex lists a 2013 edition).

**Read at the source for a formula or a theorem:** Balaban (fault models, Table 6), Sharma (§4), SensorFault-Bench (Definitions 3 to 10, Tables 7 to 10), Brandt (§3.1, appendix), DSN 2024 (§III), Sagha (§4.2.4), Simon (Tables 1 and 4), Li 2009 (artifact models), Paliakaitė (§2, §3, Figs. 7 to 9), Barber (Theorems 1 and 3), Lee (Theorems 1 and 5), Duchi (Algorithm 1, Theorem 1), Angelopoulos (Theorem 1), Cohen (Theorem 1), Alippi 2013 (decision rule), Klymenko (main text, code). **Cited but not opened:** Mo & Sinopoli 2009, He 2012, Kullaa 2013, Darvishi 2023 (the PDF link did not work), Reiter 1987, de Kleer & Williams 1987. They must be read before the paper cites them for more than the idea.
