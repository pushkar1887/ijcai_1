# IJCAI-27 Plan: Sensor or World? Syndrome Decoding for Multimodal Streams

Prepared 2026-11-29 (revised the same day). **This is the single plan file.** Code lives in `caf/` and old material in `archive/`.

**How to read this file.** Each main section opens with an **In plain words** box: short sentences, no jargon, for anyone. The technical version follows, for reviewers and for implementation. Every technical term is defined in §1, in simple and in precise language.

| § | Contents |
|---|---|
| 0 | Summary: the idea in plain words, the thesis, contributions, status |
| 1 | Key terms (plain and technical definitions) |
| 2 | Problem statement and assumptions |
| 3 | Literature: best part and gap of each line of work |
| 4 | Novelty: what others did first, and what is ours |
| 5 | Method: ERASE v3 (including where the Kalman filter lives) |
| 6 | Theory: results, proofs, numerical checks |
| 7 | Datasets from four fields (with a short sensor primer) |
| 8 | Baselines |
| 9 | Evaluation protocol |
| **10** | **Experiments: what, why, where, how, expected results, what it means for us, time and compute** |
| 11 | Paper scope and outline |
| 12 | Risks |
| 13 | Timeline and go/no-go gates |
| 14 | Environment, code and data layout |
| 15 | Scorecard history |
| 16 | Reviewer attacks answered in advance |
| A–C | Appendices: diagnosis of the earlier work, decision log, sources |
| **U** | **Upgrade of 2026-12-08: the problem, our errors, the gaps, the new plan and the kill test. Read first; it supersedes §0–§16 where they conflict** |

---

## U. Upgrade (2026-12-08): problems, errors, gaps, and the new plan

**Why this section exists.** On 2026-12-08 Pushkar judged the earlier plan and runs not good enough: not air-tight, not a correct research path. The audit is `review/upgradation_doc.md`; Claude reviewed it in chat the same day. Pushkar approved four points:
1. the decisive kill test (Stage K) runs before any baseline reproduction;
2. base papers are Dunia & Qin 1998 and Kullaa 2011, with GDN as the learned competitor (WoLF is not the base);
3. Pushkar requests SWaT/WADI from iTrust, as real "faked sensor vs real change" data;
4. Pushkar puts the Dunia & Qin 1998 and Kullaa 2011 PDFs into Drive.

Scope of the first go: Stages 0, K, 1 and 2, then stop and re-analyse together. §0–§16 stay as the record of what was done.

### U.1 The problem

When a multimodal stream changes, did a sensor break or did the world change? A good system blames the right sensor when a sensor breaks, and stays silent when the world really changes, including changes it never saw in training. Downstream accuracy is secondary.

### U.2 What our results actually show (first-round results only)

| # | Claim | Experiments | First-round result | Status |
|---|---|---|---|---|
| 1 | Beats gated-fused HMM and Recon-FD on corrupted-changing accuracy | X3, X6, X8, X11-A1 | PAMAP2 vs flags-only −0.001 [−0.026, +0.014]; CinC +0.37 [−1.86, +2.63], same decision on 731/750; TEP 0.000 | **Failed everywhere** |
| 2 | Label-free beats supervised on unseen faults | X4 | PAMAP2 set B −0.040 [−0.069, −0.012]; CinC +11.7, carried by lead-off (the supervised model inverts) | Not supported |
| 3 | Sensor alarms with ARL ≥ e^h | X3, X12 | PAMAP2 critic / z / Kalman 2.6× / 11.6× / 83.5× the bound; TEP 0.0×; Sleep-EDF 0.7× | Holds only under exchangeability |
| 4 | Selective risk (LTT) | X12 | Unit splits 84 / 28 / 84 violations of 200 (limit 20) | Same |
| 5 | Delay law in band on ≥ 3 of 4 datasets | X10 | 2 of 4; Spearman 0.61 | Failed (X10-R1 is exploratory) |
| 6 | Ladder: M = 1 blind, M = 2 detects, M ≥ 3 isolates | X5, X8, X9, X6 | PAMAP2 0.00 / 0.45 / 0.83; TEP M ≥ 3 0.97–0.99 (M = 2 0.69, registered ≤ 0.6 fails); Sleep-EDF mimics 0.486 / 0.855; CinC M = 3 isolation 0.16 | Holds qualitatively on 3 fields |
| 7 | Codeword errors undetectable | X9 | 0.500 vs 0.938 in a paired control | Holds (true by construction) |
| 8 | Physical > task parity | X7 | ~2× on PAMAP2 (predicted ≥ 3×); 4–6× on CinC pulse mimics | Direction holds, smaller than predicted |
| 9 | Sensor fault vs world change (the title question) | X8-5, X8-6 | False gauge blame in process faults 0.0001 per group-hour vs PCA 0.44–0.53; unseen faults 0.0016 vs Recon-FD 0.125 | **Promising but not evidence yet** (U.3 item 11) |
| 10 | E6 beats WoLF on heart rate | X14 | 17.62 vs 14.95 bpm | Failed (X14-R1 is exploratory) |
| 11 | Clinical headline | X6 | Score 63.3 | 18 points below the CinC 2015 real-time winner (81.39) |

**Reading.** Every claim that the method improves a downstream number failed in its first round. The claims about the structure of the problem held at least qualitatively: the ladder, the codeword wall, physical > task, and staying quiet on real change. The evidence points to a paper on when and how a system can tell a broken sensor from a changed world, not a method paper about accuracy.

### U.3 Errors and issues in our own programme

| # | Issue | Evidence | Consequence | Fix |
|---|---|---|---|---|
| 1 | No published competitor was run | Recon-FD is a 3-layer MLP on four summary statistics per signal (`caf/models/train.py:215-219`); the critic sees raw waveforms | Strawman baseline. Even so, the pairwise version tied the critic on PAMAP2 (X11-A8 +0.002 [−0.017, +0.033]) | GDN, Dunia–Qin, same-encoder regression (Stage K, Stage 3) |
| 2 | Seven "must" baselines never run | QMF/PDF, TMC, χ² innovation test, GOS bank on CinC, e-detector on the fused stream, robust GRU/TCN, MSP/energy | §8 not honoured | U.5: run what the new claim needs; the rest goes to related work |
| 3 | Three papers in one | Theory T1–T4 and P5–P9, a 7-block method, a 5-field benchmark; 15 experiments + 6 re-runs, 1 seed each (5 promised) | No single claim is defended well | One claim; ≥ 3 seeds |
| 4 | The accuracy metric has no headroom | One silent fault among 3 IMUs costs flags-only 2.45 points; head validation accuracy 0.62–0.75 | Accuracy gains are unmeasurable | Accuracy goes to the appendix |
| 5 | "Corrupted-changing" measures an artefact | The annotated onset leads behaviour by ~5 s; a memoryless PoE scores 0.461 vs ERASE 0.425; removing the HMM gains +3.7 (X11-A5) | The headline cell rewards the wrong thing | Dropped as a headline metric |
| 6 | Most of the theory is known | T1 = Fawzi et al. 2014 / Mishra et al.; T3c = triplex voting; P5 = NCE Theorem 1 with product-of-marginals noise; T3d = Lorden / Fellouris et al. 2018 with KL renamed Lautum | Overclaimed novelty | Theory cut to U.6 item 4 |
| 7 | Guarantees mis-stated | Conformal p-values against one fixed calibration subject do not form a test martingale. With M per-sensor CUSUMs the system ARL is e^h/M. "Anytime-valid" is the wrong word for an ARL bound; the right statement is P(false alarm by t) ≤ t·e^−h. ESS tempering (1−ρ)/(1+ρ) is an AR(1) heuristic with no validity guarantee | Wrong statements in the paper | U.6 item 5 |
| 8 | X12-R1's "≥ 22 units" was reported as a finding | It is arithmetic: ln 0.1 / ln 0.9 = 21.85 (Claude's error) | Inflated result | Stated as a design constraint |
| 9 | Saturated beliefs | 86.6% of PAMAP2 windows at ≥ 0.99, 10.3% of those wrong (TEP 18.4%); the product over sensors has no tempering (`caf/decode/erase.py:176`); windows overlap 50% (256/128), so evidence is double-counted | Overconfident decoder | One ω fitted on validation (Stage 5) |
| 10 | The critic's blind spots are built in | Gain, drift and noise score AUROC 0.51–0.69; TEP detection 7%; 72% of injected CinC faults missed. **New:** the encoder applies GroupNorm right after the first convolution (`caf/models/nets.py:22`), so it is close to invariant to a per-window gain and partly to an offset | Gain and drift cannot be fixed by more training | Copula/marginal composition (U.6 item 4b); partial-sensor negatives (Stage 5) |
| 11 | X8-5 was overstated | 0.0001 false blames per group-hour comes with 7% detection (§0.4, X8 row). Recon-FD, GOS and z also sit at 0.0054–0.0072 on the same runs. The 0.44 comes from plain contribution plots, which Dunia & Qin 1998 already improved on. **Also:** the X8 critic and Recon-FD were trained on runs that include process faults (`caf/exp/x08_tep.py:322-323`), so X8-5's silence was on regimes they had seen; only X8-6's three faults were unseen. Claude's chat review of 2026-12-08 got this wrong, and the audit was right | A silent detector wins trivially | Stage K trains TEP models on fault-free runs only and compares at matched false blame |
| 12 | Forking paths | X3-R1, X4-R1, X10-R1, X12-R1, X13-R1 and X14-R1 re-ran failed criteria on the same data; X6-v1 was redesigned after seeing fold-0 test records | R1 results cannot be headline evidence | Exploratory appendix only |
| 13 | Statistics | n = 8 with a percentile bootstrap (anti-conservative); 1 seed; no Holm correction; CinC has no patient IDs, so a patient may sit in both train and test | Intervals too narrow; possible leakage | Exact sign-flip tests, ≥ 3 seeds, Holm, a stated leakage caveat |
| 14 | Fault realism | Mostly synthetic faults. TEP faults injected open-loop, which is **optimistic for us**: in a closed loop the controller acts on the bad reading and the other sensors follow, so a sensor fault looks more like a process change. CinC has no channel-level truth; PAMAP2's natural faults are NaN dropouts | Detection numbers are upper bounds | SWaT/WADI attacks (if access arrives); CinC true vs false alarms |
| 15 | Venue labels unreliable | SensorFault-Bench is NeurIPS 2026. Jensen et al., MCCF, Universality of e-detectors, online selective conformal and Abrardo et al. are preprints | Citation errors | Published-only selection (U.5) |
| 16 | Heart rate is neither new nor competitive | Li, Mark & Clifford 2008 did quality-weighted Kalman fusion of heart rate. Our PPG-DaLiA MAE is 14.95–17.62 bpm; the audit quotes BeliefPPG at 3.57 bpm (unverified) | A weak application anchors the paper | Appendix at most |
| 17 | The audit's proposed fix "online conformal within a recording" contradicts the claim | It tests exchangeability of the score stream, and the score shifts with the regime (X12-2 on TEP) | It would alarm on the very changes we claim to ignore | Recording-level calibration instead (U.6 item 5) |

**Worth keeping:**
- the registration discipline: criteria committed before runs, error tables, `caf/checks/`, the leakage fixes;
- the direction of the TEP change-blindness result;
- the ladder on three fields, and the codeword control;
- all data and infrastructure: 5 datasets, subject splits, injectors, cached models and the GitHub Actions runner.

### U.4 The gap in prior work

**What is known.**
- **Estimate each sensor from the others.** *(Corrected 2026-12-19: LaRosa et al. 2022 do this with CNN predictors; see "Closest papers read".)* Separating sensor faults from real change this way exists, but only as linear, single-modality, residual-based methods: Chow & Willsky 1984; Dunia, Qin, Edgar & McAvoy 1996; Dunia & Qin 1998; Kullaa 2011; Darvishi et al. 2021.
- **Learned per-sensor attribution.** GDN (AAAI 2021) scores forecast residuals, which also move when the regime moves.
- **Per-sample modality weighting.** QMF, PDF and TMC have no isolation and no memory.
- **Benchmarks.** SensorFault-Bench excludes process changes.
- **Robust filtering.** WoLF (ICML 2024, §5) down-weights real state changes.

**Open questions.**
- Can a consistency test learned from normal data alone stay silent through regime changes it never saw?
- Can it isolate the faulty sensor under known conditions on M?
- Can it control false blame?
- Which faults can such a test see at all?

### U.5 Papers (published only)

- **Base papers.**
  - Dunia & Qin 1998 (Control Eng. Practice, joint diagnosis of process and sensor faults).
  - Kullaa 2011 (MSSP; sensor fault vs structural change vs environmental effects).
  - Lineage: Chow & Willsky 1984 → Dunia et al. 1996 → Dunia & Qin 1998 → Kullaa 2011.
- **Main learned competitor.** GDN (Deng & Hooi, AAAI 2021, `d-ailin/GDN`).
- **Run:**
  - PCA reconstruction (Dunia & Qin; Alcala & Qin 2009);
  - same-encoder regression, homoscedastic (Kullaa-style) and heteroscedastic;
  - GDN;
  - TranAD (PVLDB 2022) with its per-sensor diagnosis;
  - a per-sensor CUSUM (Page 1954);
  - Recon-FD, kept and labelled as ours.
- **Quoted, not re-run.**
  - CinC 2015 winners: Plešinger 81.39 (real-time), Fallet 85.04 (retrospective).
  - Li, Mark & Clifford 2008.
- **Related work only:**
  - robust filtering and heart rate: WoLF, BeliefPPG, Robust BOCPD;
  - multimodal fusion and weighting: QMF, PDF, TMC, AEMRL;
  - multivariate anomaly detection: OmniAnomaly, InterFusion, MSCRED;
  - sequential testing and theory: E-detectors, LTT, NCE, Fawzi, Mishra, Fellouris;
  - benchmark: SensorFault-Bench;
  - cross-modal: Yang et al. (CVPR 2021), Feng et al. (CVPR 2023), COCOA, FOCAL.
- **Dropped.**
  - The off-topic papers listed in the audit's §6.
  - The preprints MCCF, Abrardo et al., Universality of e-detectors and online selective conformal.
  - Jensen et al. get one line as concurrent work.
- **To acquire.** ~~Dunia & Qin 1998 and Kullaa 2011~~ (received and read 2026-12-19); Li-Mark-Clifford 2008, Yang 2021, Feng 2023, Plešinger 2016 and Au-Yeung 2019.

### U.6 What changes

1. **Headline.** Sensor-fault attribution that stays silent on real change.
2. **Metrics.**
   - FB: false blame per sensor-hour during real changes.
   - ID (isolated detection): the share of fault episodes whose first alarm is on the faulty sensor alone.
   - Delay.
   - Methods are compared at matched FB, plus the full ID-vs-FB curve over thresholds for every method and dataset. Deployable numbers use thresholds from validation only. No point-adjust scoring.
3. **Held-out regimes.**
   - PAMAP2: leave whole activities out.
   - TEP: train on fault-free runs only, so all 20 process faults are unseen; add unseen operating modes if a multi-mode TEP set is usable.
   - CinC: true alarms count as real change.
   - SWaT: actuator attacks count as real change.
4. **Theory, cut to four items.**
   - (a) The density-ratio statistic is the likelihood-ratio test against an independent replay. A residual norm matches it only when the conditionals are homoscedastic Gaussians.
   - (b) **Copula vs marginal.** A test that sees only the dependence between sensors is blind to strictly increasing per-sensor distortions (gain, offset). A test that sees only each sensor's own distribution is blind to independent replays with matched marginals (mimics). So both are needed, and flags + critic is that composition.
   - (c) The isolation conditions, stated as the stochastic, learned version of Fawzi et al. 2014 and Mishra et al.
   - (d) Corrected guarantee statements.
5. **Guarantee.**
   - Calibrate h on whole held-out clean recordings, using the maximum CUSUM over a horizon T. Then P(any false alarm within T on a new recording) ≤ α, if recordings are exchangeable.
   - α can be no smaller than 1/(n_cal + 1); on PAMAP2 that is 1/8.
   - Report the empirical ARL, and drop "anytime-valid".
6. **Statistics.**
   - At least 3 seeds.
   - Exact sign-flip tests over subjects (2⁸ patterns at n = 8), or Monte Carlo sign-flips over runs.
   - Holm within each registered family.
   - Only first-round results in the headline.
7. **Demoted to the appendix:** heart rate (X14), the CinC challenge score, Sleep-EDF, selective risk (X12), all R1 runs, and the delay law (one remark citing Lorden 1971 and Fellouris et al. 2018). **Removed:** the coding dictionary.
8. **Fallback if Stage K fails.** An evaluation paper on what separates sensor faults from real change, built on the copula/marginal result, the ladder and the frontier comparisons.

### U.7 Redoing our experiments the better way (Stage 3 onward, after the joint re-analysis)

| Old | What was wrong | Redo |
|---|---|---|
| X3, X11 (PAMAP2 table, ablations) | Accuracy cells, onset artefact, 1 seed, Recon-FD strawman | Stage 3 protocol: leave-activities-out, FB/ID curve, all baselines, 3 seeds |
| X8 (TEP) | Models trained with process faults; 7% detection; contribution-plot baseline | Fault-free-only training; Dunia–Qin; GDN; matched FB |
| X4 (unseen faults) | Pooled set B dominated by lead-off; the supervised model inverts | Per-family results; tested families kept out of any negative design |
| X5, X9 (ladder, codeword) | 1 seed | Re-run on the Stage 3 protocol, 3 seeds |
| X6, X10-11 (CinC) | Score 18 points below the winners; no patient IDs | True alarms = real change, artefact false alarms = sensor problems; the challenge score quoted, not headlined |
| X12 (guarantees) | Fixed-calibration conformal; window-level LTT | Recording-level calibration; empirical ARL |
| X7 (parity) | ~2× vs a predicted ≥ 3× | Appendix |
| X10, X13, X14 | Re-runs; known results | Appendix |

### U.8 Stages and time

| Stage | What | Working days |
|---|---|---|
| 0 | `external/` (gitignored) with one environment per repo and pinned commits. Pushkar sends the iTrust request and puts the two PDFs into Drive | 0.5 |
| K | Kill test (registered below) | 3 |
| 1 | Paper-vs-code audit: GDN, TranAD (Dunia–Qin has no official code; it is implemented from the paper's equations and checked against the PDF) | 0.75 |
| 2 | Smoke reproduction of GDN and TranAD on their own demo data, on GitHub Actions CPU (registered before running) | 0.75 |
| — | **Stop: joint re-analysis with Pushkar; framing locked** | — |
| 3 | Full protocol: all methods; TEP, PAMAP2, CinC; 3 seeds; ID-vs-FB curves | 3 |
| 5 | One registered fix round: partial-sensor negatives, recording-level h, ω | 2 |
| 6 | Re-run the Stage 3 protocol unchanged | 1.5 |
| S | SWaT, if access arrives | +2 |
| 7 | Write 7 pages | 6 |

**Deadline.** No official IJCAI-27 call was found on 2026-12-08. Trackers give 4 Jan 2027 (myhuiban) and 15 Jan 2027 (OpenCurious, projected from the previous cycle).

**Ground rules:**
- a run card for every number;
- baseline code is never edited except for documented porting patches;
- one environment per repo;
- reproduction tolerance fixed before running;
- criteria committed before runs;
- re-runs of failed criteria labelled exploratory;
- third-party code runs only on GitHub Actions runners, never on Pushkar's machine, and no data is committed.

### Stage K. Kill test: learned density ratio vs regression (registered 2026-12-08, before any run)

**Question.** Does the learned density-ratio consistency test (the critic) beat a regression consistency test built on the same encoder at blaming the right sensor while staying silent through real changes never seen in training? Two regressions are tested: homoscedastic (Kullaa-style) and heteroscedastic.

**Scores.** One score per window and sensor. All are trained on clean data from seen regimes only.

| # | Score | Definition |
|---|---|---|
| 1 | Critic (all partners) | −T_m(x_m, x_−m), the existing critic and `train_critic` recipe (20 epochs) |
| 2 | Critic (pairwise min), secondary | Minimum over partners j of the conformal log e-value of −T(x_m, x_j) |
| 3 | Regression, homoscedastic | The same per-sensor encoders (flatten pooling); the partners' embeddings are averaged over available partners, and a per-target MLP (128 → 256 → C·L) predicts x_m. Loss: MSE. Score: mean over signals and samples of (x − x̂)²/s²_c, with s²_c the per-signal residual variance on the training windows |
| 4 | Regression, heteroscedastic | The same network with a log-variance head. Trained with β-NLL (β = 0.5; Seitzer et al., ICLR 2022). Score: mean Gaussian NLL |
| 5 | Recon-FD | Unchanged (summary-statistics MLP) |
| 6 | PCA reconstruction (Dunia & Qin 1998; Alcala & Qin 2009) | PCA keeping 90% of variance, on window features. PAMAP2: the 24 Recon-FD features per IMU. TEP: window means and SDs. Score: the reconstruction-based contribution of the sensor's group |
| 7 | GOS-ARX (TEP only) | Unchanged |

**Training recipe.**
- Regressions use the shared ±2-sample roll only. A per-sensor gain augmentation would make their target unpredictable, so the critic keeps its own recipe.
- All networks: AdamW at 1e-3, batch 256, 20 epochs, and the same partner dropout as the critic.
- Seeds 0, 1 and 2 affect training only. Fault schedules are identical across seeds and methods.

**Same downstream for every score.**
1. A plain conformal log e-value (κ = 0.5) against clean calibration windows from seen regimes.
2. A per-sensor CUSUM, G = max(0, G + le), reset after each alarm.
3. The threshold h swept over 120 log-spaced values from 0.5 to 2000. Tempering is not applied: it is a constant rescaling, and the h sweep absorbs it.
4. No flags, heads or HMM.
5. Where a sensor is erased (> 20% NaN), it gives no evidence. For PCA and Recon-FD, any window with an erased sensor gives no evidence, because they cannot drop a partner.

**Data.**

*PAMAP2.*
- LOSO over subjects 101–108, with validation and calibration on the next subject (as in X3).
- Three activity folds:
  - A = {lying, walking, cycling, vacuum cleaning};
  - B = {sitting, running, ascending stairs, ironing};
  - C = {standing, Nordic walking, descending stairs, rope jumping}.
- In each fold, normalisation, training and calibration use only windows labelled with one of the other 8 activities.
- Test: the whole clean test stream, plus 10 faulted copies. The faults follow the X3 schedules: 7 families, ~20% coverage, 10–120 s bursts, half within ±10 s of a real change, one IMU at a time.
- 8 × 3 × 3 = 72 fits.

*TEP.*
- Train on fault-free training runs 1–40 and calibrate on fault-free runs 41–50, so all 20 process faults are unseen.
- Test: X8's test set (50 fault-free runs + 10 per process fault = 250 runs).
- 2 sensor-fault schedules per run, using X8's `draw_fault` (bias, drift, stuck, precision).
- 3 seeds.

**Metrics.**
- **FB:** alarm events per sensor-hour on clean streams, counted in windows of an unseen regime. PAMAP2: windows labelled with a held-out activity. TEP: windows after the onset in process-fault runs.
- **ID (isolated detection):** the share of injected episodes whose first alarm (on any sensor) inside the episode is on the faulty sensor alone. Plain detection is also reported.
- **Matched budgets.** b is the nominal bound for h = log 1000: PAMAP2 2.81 events per IMU-hour (X3), TEP 0.005 per group-hour (X8). The nine budgets are f = b × 10^(i/4), i = 0…8, i.e. 1× to 100× b. For each budget, each method gets h*(f) = the smallest grid h at which its pooled FB, and its FB at every larger h, is ≤ f. This compares ranking power at equal false blame (like reading TPR at a fixed FPR); it is not a deployable threshold.
- **Primary statistic:** the mean over the nine budgets of ID at h*(f).

**Amended before the first full run (2026-12-08), after the 2-epoch smoke run** (PAMAP2 subject 101, fold B; TEP 44 runs). Evidence accumulates steadily in held-out activities. As a result, at the single budget b no method reached FB ≤ b within h ≤ 60, and a single-budget comparison would have compared methods at different false blame. Two changes follow:
- the h grid now extends to 2000;
- the primary statistic averages over the nine budgets instead of using b alone.

No full-run number had been seen.

**Primary tests (Holm over the two, α = 0.05).**
- **K-1 (PAMAP2).** The difference in the primary statistic, critic minus heteroscedastic regression. Per-subject means over seeds, activity folds and schedules. Exact one-sided sign-flip test over the 8 subjects.
- **K-2 (TEP).** The same difference, with the 250 test runs as units (means over seeds and schedules). Monte Carlo sign-flip test with 100,000 draws.

**Decision rule.** "A learned density ratio beats regression" survives if K-1 or K-2 rejects after Holm **and** the critic's mean ID on that dataset is at least the homoscedastic regression's. Otherwise the framing becomes the evaluation paper (U.6 item 8).

**Secondary predictions (reported either way).**
- **K-3 (mechanism).** On PAMAP2, at each method's h* for the 10× budget, the ratio FB(unseen activities) / FB(seen activities) is larger for both regressions than for the critic.
- **K-4 (copula/marginal).** Per-family ID, averaged over the nine budgets: the critic's exceeds the heteroscedastic regression's on mimic and rotation, and is below it on gain and drift. On TEP, the heteroscedastic regression's exceeds the critic's on bias and drift.
- **K-5.** On TEP, the critic's primary statistic is at least PCA reconstruction's.
- **K-6.** Pairwise min vs all partners: reported only.

**Outputs.**
- `caf/exp/kill_test.py`; per-fit results in `caf/results/kill/`; summary in `caf/results/kill/summary.txt`.
- One ID-vs-FB curve per dataset.
- Checker `caf/checks/verify_kill.py`; tests `caf/tests/test_kill.py`.

**Expected compute.** About 2 GPU-hours on the RTX 4060 for PAMAP2 (no heads), and under 1 hour for TEP.

### Stage 0 status: done 2026-12-08

| Repo | Commit (date) | Licence | Size | Stack | Data shipped | Entry point |
|---|---|---|---|---|---|---|
| GDN, `d-ailin/GDN` | `9853899` (2021-11-21) | MIT | 2 MB | Python ≥ 3.6, torch 1.5.1, torch-geometric 1.5.0, CUDA 10.2 | MSL demo subset only (27 features, 1,565 train and 2,049 test rows) | `run.sh` → `main.py` |
| TranAD, `imperial-qore/TranAD` | `7ffb98d` (2023-09-13) | BSD-3 | 796 MB | Python 3.7/3.8, torch 1.8.1, dgl | SMD, SMAP/MSL, a small SWaT subset (`series.json`), NAB, UCR, MBA, MSDS, synthetic | `main.py --model --dataset --retrain` |

- Clones live in `external/`, which is git-ignored. They are read locally and run only on GitHub Actions.
- Dunia & Qin has no official code. It is implemented as PCA reconstruction (`fit_pca` and `pca_stats` in `caf/exp/x08_tep.py`), to be checked against the PDF when it arrives. *(Checked 2026-12-19: equations match; component selection differs.)*
- Pending with Pushkar: the iTrust SWaT/WADI request. (Dunia & Qin and Kullaa PDFs received 2026-12-19.)

### Stage 1 status: paper-vs-code cards, done 2026-12-08

**GDN** (paper read in its arXiv HTML version, §1–4.6 verbatim).

| # | Item | Paper | Code | Consequence |
|---|---|---|---|---|
| 1 | Score normalisation | Eq. 12: median and IQR of each sensor's error "across time ticks"; the split is not named | Median and IQR of the **test** errors themselves (`evaluate.py:52`, `get_err_median_and_iqr(test_predict, test_gt)`) | Test-set statistics enter every score (transductive) |
| 2 | Threshold | Max of the smoothed score over **validation** data (§3.6, §4.3) | `run.sh` sets `report='best'`: 400 thresholds searched against the **test labels** (`evaluate.py` `get_best_performance_data`, `util/data.py:28`). The `val` option follows the paper, but scales validation and test scores with different statistics | The default printed F1 is an oracle-threshold F1 |
| 3 | Point-adjust | Not used | Not used | Fine |
| 4 | Smoothing | "Simple moving average", window not stated | Mean of the current and 3 previous steps (`evaluate.py:63-65`) | Minor |
| 5 | Validation split | Not described | A random contiguous 20% slice of training (`main.py` `get_loaders`; `val_ratio` 0.2 in `run.sh`) | Minor |
| 6 | Hyperparameters | Up to 50 epochs, patience 10, w = 5; SWaT dim 64, top-k 15; WADI 128 and 30 | `run.sh`: 30 epochs, patience 15 (`train.py:49`), dim 64, top-k 5, batch 32, seed 5 | Demo settings differ from the paper's |
| 7 | Attribution | Qualitative case study only (§4.7–4.8 not read verbatim) | Per-sensor scores; no localisation metric | GDN's attribution has never been measured: Stage 3 measures it |

Paper headline (Table 2): SWaT P 99.35, R 68.12, F1 0.81; WADI P 97.50, R 40.19, F1 0.57.

**TranAD** (VLDB PDF converted with `pdftotext`; tables are garbled by the two-column layout, so the values below are the rows as extracted).

| # | Item | Paper | Code | Consequence |
|---|---|---|---|---|
| 1 | Which data | SMD = machine-1-1, 2-1, 3-2 and 3-7; MSL "non-trivial sequences" | One entity per dataset: SMD machine-1-1, MSL C-1, SMAP P-1, UCR 136, one NAB file (`main.py:32-36`) | The default runs are not the paper's table |
| 2 | Point-adjust | Not mentioned | Applied to every F1 (`src/pot.py:148`, `pot_eval` → `adjust_predicts`) | Inflates F1 (Kim et al., AAAI 2022) |
| 3 | AUC | "AUC" | `roc_auc_score` on the **binary** point-adjusted predictions (`calc_point2point`), not on the scores | Not an AUC of the detector |
| 4 | Threshold | POT coefficient 1e-4; low quantile 0.07 SMAP, 0.01 MSL, 0.001 others | SPOT q = 1e-5 with hand-set (level, multiplier) pairs per dataset **and per model**; e.g. SMD: TranAD (0.99995, 1.06), baselines (0.99995, 1.04) (`src/constants.py:5-16`) | Thresholds tuned by hand, differently for TranAD and its baselines |
| 5 | Validation | 80/20 split with early stopping | 5 fixed epochs, no validation (`main.py:310`) | Mismatch |
| 6 | Learning rate | 0.01 | Per dataset: SMD 1e-4, MSL 2e-3 (`src/constants.py`) | Mismatch |
| 7 | Normalisation | Training min and max (Eq. 1) | Training only for SMAP/MSL. Train + test for MSDS; the whole series for UCR; NAB trains on its test series (`preprocess.py`) | Test leakage on three datasets |
| 8 | Baselines | "Hyperparameters as in their papers" | The repo's own re-implementations; its README says to use the originals | TranAD's table does not compare against the original baselines |
| 9 | Diagnosis | HitRate@P%, NDCG@P% on SMD and MSDS | Needs per-dimension labels; SMD has them (`interpretation_label`); MSL/SMAP labels mark every dimension | Diagnosis is meaningful on SMD and MSDS only |
| 10 | Seeds | Averages only for the 20%-data runs | No seed set anywhere | Single unseeded runs |

Paper numbers, Table 2 (TranAD row):
- SMD: P 0.9262, R 0.9974, AUC 0.9974, F1 0.9605.
- MSL: P 0.9038, R 0.9999, AUC 0.9916, F1 0.9494.
- GDN as re-implemented in TranAD's table: SMD F1 0.8342, MSL F1 0.9591.

Table 4 (TranAD, SMD): H@100% 0.4981, N@100% 0.4941. These are the last extracted rows; verify on the PDF.

**What this means for us.** Neither baseline's published number is comparable to anything we run. In Stage 3, every method (ours included) uses one protocol:
- thresholds from validation only;
- no point-adjust;
- normalisation from training data only;
- seeds fixed;
- GDN from its original repository.

### Stage 2 registration (2026-12-08, before the run)

- **Where.** GitHub Actions CPU, workflow `.github/workflows/stage2.yml`. Harnesses: `caf/external_eval/stage2_gdn.py` and `stage2_tranad.py`. No third-party file is edited, and seeds are fixed.
- **TranAD.**
  - Runs on SMD machine-1-1 and MSL C-1, using the repo's own preprocessing and training.
  - Tolerance: the as-is F1 (POT + point-adjust) within ±0.05 of the paper's (SMD 0.9605, MSL 0.9494) counts as reproduced. Otherwise it is "not reproduced", reported and not fixed.
  - Diagnosis on SMD: H@100% within ±0.05 of 0.4981.
  - Caveat: the code runs one SMD machine and the paper reports four, so a match on machine-1-1 alone is only partial.
- **GDN.**
  - Runs on the MSL demo. No paper value exists for it, so "pass" means it runs end to end.
  - Scored three ways:
    - (a) the repo default: threshold searched on test labels, test-statistics normalisation;
    - (b) the paper's rule: maximum validation score as threshold;
    - (c) held-out: validation statistics for both normalisation and threshold.
- **Predictions.**
  - TranAD's F1 without point-adjust is at least 0.2 below its as-is F1, on both datasets.
  - GDN: (a) ≥ (b) and (a) ≥ (c).

### Stage K status: done 2026-12-15. **Kill criterion triggered: the claim "a learned density ratio beats regression" does not survive**

**Run card.**
- Command: `.venv\Scripts\python -I caf\exp\kill_test.py {tep,pamap2,summary}`; figure `caf\exp\kill_figure.py`; checker `caf\checks\verify_kill.py` (0 BAD).
- Seeds 0, 1, 2. RTX 4060, up to 4 processes in parallel. TEP about 100 s per seed; PAMAP2 about 2 to 2.5 min per fit (72 fits).
- Registration and code: commit `c382d54`, made before any full run. Outputs: `caf/results/kill/{summary.txt, summary.json, curves.csv, frontier.png}`, plus per-fit `.npz` files.

**Results.** ID is the mean over the nine matched budgets (1× to 100× the nominal bound). Also shown: plain detection, and false blame at the fixed nominal h = log 1000 in unseen and seen regimes.

| Method | PAMAP2 ID | PAMAP2 DET | PAMAP2 FB at log 1000 (unseen / seen, per IMU-h) | TEP ID | TEP DET | TEP FB at log 1000 (unseen / seen, per group-h) |
|---|---|---|---|---|---|---|
| Critic (all partners) | 0.213 | 0.371 | 189.1 / 97.8 | 0.163 | 0.336 | 0.468 / 0.023 |
| Critic (pairwise min) | **0.249** | 0.332 | 72.2 / 36.3 | 0.189 | 0.259 | **0.055** / 0.000 |
| Regression, homoscedastic | 0.140 | 0.215 | 120.8 / 71.3 | 0.188 | 0.395 | 0.904 / 0.033 |
| Regression, heteroscedastic | 0.191 | 0.261 | 143.3 / 74.4 | **0.192** | 0.397 | 0.890 / 0.032 |
| Recon-FD | 0.207 | 0.353 | 145.0 / 61.0 | 0.167 | 0.395 | 1.165 / 0.022 |
| PCA reconstruction | 0.155 | 0.281 | 189.6 / 59.4 | 0.143 | 0.390 | 1.278 / 0.019 |
| GOS-ARX | — | — | — | 0.146 | 0.398 | 1.382 / 0.017 |

The nominal bounds are 2.81 events per IMU-hour (PAMAP2) and 0.005 per group-hour (TEP).

**Verdicts.**

| Criterion | Result | Verdict |
|---|---|---|
| K-1 (PAMAP2) | Critic − heteroscedastic regression +0.021; exact sign-flip p = 0.152 (8 subjects) | **Not met** |
| K-2 (TEP) | −0.029; p = 0.9994 (250 runs) | **Not met** (the regression is better) |
| Decision rule | Neither rejects | **Does not survive → evaluation-paper framing (U.6 item 8)** |
| K-3 (mechanism) | FB unseen/seen at the 10× budget: critic 1.83, homoscedastic 1.73, heteroscedastic 2.02 | **Not met** (the homoscedastic regression is below the critic) |
| K-4 (copula/marginal) | PAMAP2, critic vs heteroscedastic: mimic 0.423 vs 0.315 and rotation 0.226 vs 0.215 (critic higher); gain 0.093 vs 0.201 and drift 0.207 vs 0.280 (regression higher). TEP: bias 0.251 vs 0.332, drift 0.143 vs 0.155 (regression higher) | **Met** on all six |
| K-5 | TEP: critic 0.163 ≥ PCA 0.143 | Met |
| K-6 (report only) | Pairwise min beats all partners: PAMAP2 0.249 vs 0.213, TEP 0.189 vs 0.163 | — |

**What it means.**
1. **The learned-ratio-beats-regression claim is dead as registered.** On TEP the variance-aware regression isolates slightly better. On PAMAP2 the critic is ahead by only 0.02, and the test cannot tell that apart from noise.
2. **Nobody stays silent on unseen change.** At the nominal threshold, false blame in held-out activities is 25–67× the bound for every method on PAMAP2. It is 11–280× on TEP when models are trained on fault-free runs only (the critic: 94×). X8-5's 0.0001 depended on the critic having seen the process faults, plus Mondrian calibration, tempering and the HMM. FB is also high in *seen* activities of a new person (13–35× on PAMAP2), so the person shift adds to the regime shift.
3. **What held is the structural prediction.** K-4 is met on all six family comparisons. Dependence tests (critic) see mimic, rotation and stuck faults; they are the only family with stuck ≥ 0.38, against 0.08–0.12 for the regressions. Residual/marginal tests see gain, drift, bias and noise. This is the copula/marginal proposition (U.6 item 4b) confirmed on two fields: the two classes need different tests.
4. **Not registered as primary, so reported as exploratory:** the pairwise-min critic (ERASE's isolation form) is the best method on PAMAP2 (0.249) and ties the regressions on TEP (0.189 vs 0.192). It also has by far the lowest TEP false blame at the nominal h (0.055).

**Errors and issues.**

| # | Issue | Fix / status |
|---|---|---|
| 1 | The 2-epoch smoke showed that a single budget could not be matched (evidence piles up in unseen regimes) | Amended before any full run: nine budgets, h grid to 2000 (recorded above) |
| 2 | The workers stopped on 2026-12-08 at 05:42 (the machine slept) with 44 of 72 fits saved | Resumed 2026-12-15 (per-fit files, deterministic); keep-awake requested |
| 3 | K-3's prediction rested on a mechanism (regressions blow up more in unseen regimes) that the data do not show | Reported as not met; no re-run |
| 4 | Plain conformal (no Mondrian) and no tempering for every method; X8 used both | Deliberate, for a controlled comparison. The absolute false-blame levels are therefore not comparable to X8 |

**Improve.** These follow from the evidence. None is run before the re-analysis.
- Make the paper about the structure: which fault classes each test family can see (K-4), the ladder, and the codeword limit, with the pairwise-min dependence test plus a marginal test as the composite method.
- A recording-level threshold (U.6 item 5) is now required: no method reaches the nominal bound in unseen regimes.

### Stage 2 status: done 2026-12-08 (runs 47948202531 and 47948987992, GitHub Actions CPU)

| Repo, data | As run (their protocol) | Paper | Same scores, honest protocol | Verdict |
|---|---|---|---|---|
| TranAD, MSL C-1 | P 0.9038, R 1.000, AUC 0.9916, **F1 0.9495** | P 0.9038, R 0.9999, AUC 0.9916, F1 0.9494 | **No point-adjust: F1 0.057** (P 0.23, R 0.03) | Reproduced exactly: the paper's MSL row is one channel, C-1 |
| TranAD, SMD machine-1-1 | F1 0.950 (P 0.907, R 0.997); H@100% 0.440, N@100% 0.469 | F1 0.9605; H@100% 0.4981 | **No point-adjust: F1 0.288** | F1 reproduced (−0.011). Diagnosis not reproduced (−0.058, outside ±0.05) |
| GDN, MSL demo (78.3% of test points anomalous) | (a) best-on-test threshold: F1 0.884, AUC 0.621 | — | (b) paper's validation rule: F1 0.208; (c) validation statistics only: **F1 0.885, AUC 0.912** | Runs end to end. Flagging every point gives F1 0.878 |

**Predictions.**
- TranAD loses ≥ 0.2 F1 without point-adjust: **met** (−0.66 on SMD, −0.89 on MSL).
- GDN: (a) ≥ (b) is met; (a) ≥ (c) is **not met** (0.884 vs 0.885, a tie). On this demo, normalising with the test set's own statistics *hurts* ranking (AUC 0.62 vs 0.91), because 78% of the test points are anomalies.

**What it means.**
1. TranAD's headline F1 (≈ 0.95) is almost entirely point-adjust. On the same scores and threshold, plain F1 is 0.06–0.29.
2. GDN's demo F1 is indistinguishable from flagging everything.
3. Neither number is a usable reference, which confirms the Stage 1 conclusion: in Stage 3 every method runs under one honest protocol. GDN's real benchmark (SWaT/WADI, paper F1 0.81 and 0.57) waits for iTrust access.

**Errors.** The first GDN job failed on a dependency missing from torch-geometric 1.5.0 (`googledrivedownloader`), and `tee` hid the failure. Fixed by installing the dependency and adding `set -o pipefail`; no GDN code was changed.

**Stop here (per Pushkar, 2026-12-08): joint re-analysis before Stage 3.**

### Exploratory TEP comparison, 2026-12-15

Pushkar requested evaluating other papers and using measured gaps to build a method. This separate pilot preserves the Stage K verdict and leaves the full Stage 3 comparison open. See the [run card and analysis](caf/results/transfer/REPORT.md), [fixed design](caf/exp/transfer_protocol.md) and [second-block results](caf/results/transfer/check/summary.csv).

* Independent implementations of selected mechanisms from GDN, TranAD, PCA reconstruction and Gaussian sensor estimation. The published implementations were not executed locally. Development and second block each contain 210 simulations and 420 injected episodes. Neural methods average three seeds.
* Second-block isolation averaged over nine matched budgets was 16.17% for self-only forecasting, 13.82% for learned graph forecasting and 14.38% / 14.60% for the two reconstruction passes. The prototype combined level and two-sided movement scores and subtracted the median of the other groups' peaks. It achieved 33.81% vs 25.34% without subtraction.
* **Low-false-alarm objective failed.** The clean-selected threshold gave 0.171875 false alarms per group-hour against a 0.005 target. At the strictest matched budget, 5 of the 6 correct first alarms out of 420 also earned credit on the unmodified paired run. This is group-level isolation with end-of-window timestamps. The Stage K numbers use a different protocol.
* First scoring attempt preceded completion of seed 2. The final score tables include every planned fit. All 11 transfer and Stage K tests passed. Next isolate the contribution of peer subtraction on each individual score and test localized process changes with paired controls. No new superiority or novelty claim.

### Direction A checks (definitions fixed 2026-12-19 before any output; exploratory, on already-used development data)

**Why.** Pushkar asked for a method paper. Direction A tests a *local* change (one sensor leaves its peers) against a *shared* one (the sensors move together). Three cheap checks come before any method design. Code: `caf/exp/local_shared.py`.

**Correction.** Stage K saved only alarm counts, not per-window scores, so checks 2 and 3 need a refit: Stage K's own code, seed 0 on PAMAP2 (24 fits) and seeds 0-2 on TEP. Each refit is compared with the saved Stage K counts.

- **Check 1: how many sensors does a real change move?** A sensor moved if its before/after distance exceeds the 95% quantile of the same distance when nothing changed. PAMAP2: activity changes (the 8 windows after each change are skipped). TEP: 20 process faults x 10 runs, 2 h / 8 h / to the end. CinC: true vs false alarms, ECG / ABP / PLETH. Direction A needs most real changes to move at least 2 sensors.
- **Check 2: peer-relative scores.** Each score minus the median of the other sensors' scores at the same time, against the same score without it: critic, heteroscedastic regression, marginal (level and two-sided motion, the TEP pilot's recipe).
- **Check 3: combination.** Mean of the two e-values: pairwise-min critic + peer-relative marginal, against each part alone and the heteroscedastic regression.
- **Reading.** Stage K's matched-budget ID. New: the same episodes scored on the unmodified stream ("null" credit), and net ID = ID - null. Cluster bootstrap over 8 subjects (PAMAP2) or simulation index (TEP). No claim is tested here.

#### Direction A checks: status, done 2026-12-19 (exploratory)

**Run card.** `.venv\Scripts\python -I caf\exp\local_shared.py {dump-tep, dump-pamap, check1, score, summary}`; checker `caf\checks\verify_local_shared.py`; results `caf/results/local_shared/`. Definitions committed first (`4668279`).

**Check 1. How many sensors does a real change move?**

| Domain | Changes | None detected | One sensor | Two or more | Two or more, of the detected |
|---|---|---|---|---|---|
| PAMAP2 (3 IMUs) | 97 activity changes | 21% | 25% | 55% | 69% |
| TEP (6 groups), first 2 h | 200 fault runs | 18% | 28% | 55% | 67% |
| TEP, first 8 h | 200 | 10% | 19% | 72% | 80% |
| TEP, to the end | 200 | 10% | 12% | 79% | 87% |
| CinC, true alarms | 294 | 79% | 20% | 1% | 6% |

- Most detected PAMAP2 and TEP changes are shared, but about a third start local. PAMAP2's one-sensor changes repeat by type: standing to ironing and walking to Nordic walking (hand), ironing to vacuuming (chest), descending stairs to walking or ascending (ankle).
- CinC is inconclusive. The detector misses 79% of true alarms, and true and false alarms look alike (20% vs 22% one-sensor). Its beat-count features over 12 s are too weak. Not tuned afterwards.

**Checks 2 and 3.** ID = Stage K's matched-budget isolation. Null = the same credit on the unmodified stream. Net = ID - null. FB = false blame in unseen regimes at h = log 1000, as a multiple of the bound.

| Score | PAMAP2 ID | null | net | FB | TEP ID | null | net | FB |
|---|---|---|---|---|---|---|---|---|
| Critic | 0.222 | 0.088 | 0.134 | 68x | 0.162 | 0.050 | 0.112 | 94x |
| Critic, peer-relative | 0.363 | 0.146 | **0.217** | 19x | 0.226 | 0.080 | 0.147 | 43x |
| Critic, pairwise min | 0.260 | 0.078 | 0.182 | 26x | 0.189 | 0.059 | 0.129 | 11x |
| Heteroscedastic regression | 0.198 | 0.120 | 0.078 | 51x | 0.191 | 0.046 | 0.145 | 178x |
| Regression, peer-relative | 0.243 | 0.165 | 0.078 | 37x | 0.233 | 0.061 | 0.172 | 97x |
| Marginal | 0.184 | 0.094 | 0.090 | 46x | 0.248 | 0.036 | 0.212 | 166x |
| Marginal, peer-relative | 0.258 | 0.147 | 0.111 | 36x | 0.322 | 0.055 | **0.268** | 88x |
| Pairwise min + marginal peer | 0.298 | 0.118 | 0.179 | 39x | 0.320 | 0.054 | 0.266 | 78x |
| Critic peer + marginal peer (post hoc) | 0.344 | 0.150 | 0.194 | 35x | 0.310 | 0.057 | 0.253 | 92x |

- **Check 2: supported, with a limit.** The peer contrast raises ID for all three scores on both datasets. Net ID: critic +0.083 [+0.068, +0.104] on PAMAP2 and +0.034 [+0.026, +0.045] on TEP; marginal +0.021 and +0.056; regression 0.000 on PAMAP2 and +0.027 on TEP. False blame falls 1.3-3.6x but stays 19-97x the bound.
- **Check 3: not supported as stated.** The planned combination never beats its better part: PAMAP2 net -0.003 vs pairwise min, TEP -0.001 vs marginal peer. What it buys is robustness: the best single score differs by domain (critic on PAMAP2, marginal on TEP), and the combination is near the top in both and beats the regression in both (net +0.102 and +0.121).
- **Still blind:** gain (net <= 0.12), saturation and spikes (about 0) on PAMAP2.

**Errors.**

| # | Issue | Status |
|---|---|---|
| 1 | Claude said checks 2 and 3 could use saved scores; Stage K kept only alarm counts | Refitted |
| 2 | **Stage K's ID has no placebo control.** Unmodified PAMAP2 streams earn 40% of the critic's credit and 61% of the regression's | Stage K's verdict stands as registered. Every later stage reports net ID |
| 3 | The first paired table weighted TEP's simulation indices equally; 40 of 50 hold only fault-free runs | Found because it disagreed with the pooled gap; now episode-weighted, and the checker tests the identity |
| 4 | The checker's 95% refit-agreement limit fails on PAMAP2 (s108_C 90.1%, median 98.3%); GPU non-determinism | Left as a failure. Mean ID per method differs from Stage K seed 0 by at most 0.0003 |
| 5 | Claude said the TEP pilot's second block was never opened | Wrong: commit `730a139` opened and reported it. Process-fault test runs 21-50 remain unused; fault-free runs 1-50 are used |

**Improve.** Peer contrast is worth keeping but is not a solution. The open problem is now narrower: *local* real changes, and calibration across people (FB is also 11-32x in seen activities).

#### Papers: Drive folder and missing prior work (2026-12-19)

**Drive folder:** 49 PDFs, numbered 01-58 with gaps (31, 33, 34, 36-39, 50, 57 absent). **Not there:** Dunia & Qin 1998, Kullaa 2011, GDN, TranAD and everything below.

| Paper (venue and DOI checked) | Why it matters for direction A | Read? |
|---|---|---|
| Lau & Tay 2019, IEEE TSP, 10.1109/tsp.2019.2939080 | **Closest theory.** Detect a critical change while ignoring a nuisance change; GLR CuSum. One stream; no sensor isolation | Through the test statistic (§III); proofs not read |
| Chen, Zuo, Veeravalli & Towsley 2024, Asilomar, 10.1109/ieeeconf60004.2024.10942912 | "Confusing change": S-CuSum and J-CuSum. One stream; all three distributions known | Abstract, model, main theorems |
| Krishnamachari & Iyengar 2004, IEEE Trans. Computers, 10.1109/tc.2004.1261832 | Event vs sensor fault in sensor networks; neighbour vote on binary readings | Model, main theorem, limits |
| Rognvaldsson et al. 2017, Data Min. Knowl. Discov., 10.1007/s10618-017-0538-6 | Vehicle fleet self-monitoring; precedent for peer comparison (confirmed) | Method and main results |
| Weston et al. 2008, ADAC, 10.1007/s11634-008-0021-8 | Peer group analysis for fraud; precedent for peer-relative scores (confirmed) | Abstract only |
| Xie & Siegmund 2013, Ann. Statist., 10.1214/13-aos1094 | Change affecting an unknown subset of sensors; streams independent | Abstract and model |
| Dayanik, Goulding & Poor 2008, Math. Oper. Res., 10.1287/moor.1070.0307 | Joint detection and identification of a change; i.i.d., finite known alternatives | Abstract and introduction |
| Tartakovsky 2021, IEEE TIT, 10.1109/tit.2021.3064344 | Joint detection and identification, general models; independent streams | Abstract, introduction, model |
| Kullaa 2013, MSSP, 10.1016/j.ymssp.2013.05.007 | Detection, identification and quantification of sensor faults; Gaussian, linear | Abstract only (paywalled) |
| Ni et al. 2009, ACM TOSN, 10.1145/1525856.1525863 | Sensor fault taxonomy | Title only (download failed) |

**Novelty risk.** Neither "compare with peers" nor "ignore a nuisance change" is new alone. The candidate gap is their combination: learned scores, unknown distributions, several sensors, isolation of the faulty one, and a stated limit when a real change is local. This must be confirmed by reading the title-only papers. **Updated the same day after reading: see the next section. The idea as stated is taken.**

#### Closest papers read: is direction A new? (2026-12-19)

**Verdict. No, not as stated.** "One sensor moves = sensor fault, several move = the world changed" is published, including with learned predictors, a nested test and a guarantee. What is still open, in the papers read, is the hard part: real, never-seen changes; real changes that hit one sensor; and false-blame control when they happen.

**The papers that matter most.**

| Paper | What it already does | What it does not do | Read |
|---|---|---|---|
| **LaRosa et al. 2022**, IEEE SPL, 10.1109/lsp.2022.3193903 | **Direction A, nearly word for word.** Exactly one sensor deviates = data anomaly; two or more = process anomaly. CNN predictors on sensor groups, nested test, reliability theorem | Needs predictors that stay accurate and one clean group in every process change. Tested on one simulator with 10 anomalies; no false-alarm rate | Full |
| **Suhr, Kaltenpoth & Vreeken**, NeurIPS 2026, arXiv 2601.23026 | Separates measurement errors from mechanism changes; identifiability theorem; shows the two cannot be told apart at sink nodes | Needs a causal graph; i.i.d. tabular samples; no streams | Main text |
| **Kulinski, Bagchi & Inouye**, NeurIPS 2020, arXiv 2107.06929 | Names the shifted sensors with learned conditional tests | With the real time order kept, the time-aware versions localize at no more than 11.1% precision and 3.8% recall on all three datasets. The authors leave natural vs adversarial shift open | Main text |
| **Wang, Lu & Wang 2026**, Sensors, 10.3390/s26154986 | Normal / sensor-local / process on UCI HAR wearables, from cross-channel residuals | Trained on injected fault labels; process faults are injected shocks. False-alarm rate on UCI HAR: **0.77** | Method, results, limits |
| **Kullaa 2011**, MSSP, 10.1016/j.ymssp.2011.05.017 | Sensor fault vs structural damage vs environment: faults are local, damage is global; likelihood-ratio test; remove the suspect sensor and re-test the rest | Gaussian, linear. Says itself that a novel environment raises false alarms and is hard to tell from damage | Full (PDF from Pushkar) |
| **Dunia & Qin 1998**, Control Eng. Practice, 10.1016/s0967-0661(98)00027-6 | Process and sensor faults as directions in one PCA model; conditions for when two faults cannot be told apart | Linear, near steady state; needs the direction of each process fault; the boiler case study tests sensor faults only | Full (PDF from Pushkar) |
| Qin & Guiver 2003, patent US 6,594,620 | If all structured residuals are affected, it is likely a process change, not a sensor fault | Linear model | The section on process changes |
| Krishnamachari & Iyengar 2004 | Faults are uncorrelated across sensors, events are correlated | Binary readings, fixed threshold; errors concentrate at the event boundary | Model, main theorem, limits |
| Rognvaldsson et al. 2017; Weston et al. 2008 | Compare each unit with its peers, which removes shared seasonal change | One unit against a fleet (19 buses); the authors say their p-values do not hold as false-alarm guarantees | See above |
| Lau & Tay 2019; Chen et al. 2024 | Ignore a nuisance change with a guarantee | One stream; known distributions (Lau & Tay also treat a parametrized post-change family) | See above |
| Sun, Blum & Venkitasubramaniam 2025, arXiv 2502.12086 | Local "measurement" vs spreading "cyber" anomalies, Neural ODE | Retrains on the anomalous data; simulated systems | Definitions and method overview |
| Jensen et al. 2026, arXiv 2609.16314 (preprint) | Cross-modal reconstruction that stays robust in unseen operating conditions | Detects faults; no sensor-vs-world decision found in the text | Introduction, partial method |

Also relevant: DataFix (Barrabes et al., NeurIPS 2023, arXiv 2312.04546) localizes shifted features with discriminators, so **a learned critic for localization is not new either** (tabular, not online). Salem et al. 2013 (10.1109/icc.2013.6655254) separates sensor fault from patient anomaly with regression, the ICU version of our question (abstract only).

**What we can no longer claim.** The one-vs-many rule; learned cross-sensor residuals for it; peer subtraction; ignoring a nuisance change; "some cases cannot be told apart" as a general statement.

**What looks open (in the papers read; not a proof that nobody did it).**
1. **Real changes never seen in training.** LaRosa's theorem assumes the predictors stay accurate. Kulinski fails on real time order. Wang injects the process class. Nobody read here reports false blame on real, unseen changes.
2. **Real changes that hit one sensor.** LaRosa's definition rules them out. In check 1 they are 31% of detected PAMAP2 changes (24 of 77).
3. **Online false-blame control** with unknown distributions, dependent sensors and new people.

**Our own data against LaRosa's condition.** Of 77 detected PAMAP2 changes, 24 (31%) move one sensor, which their rule would call a sensor fault; 30 (39%) move all three, which leaves no clean group; only 23 (30%) fit. Caveat: check 1 measures movement before vs after, not deviation from a predictor, so this is an indication, not a test of their method.

**What it means for the method.** The contribution cannot be the local-vs-shared rule. It has to be what happens where that rule breaks: a decision with three outcomes (blame, do not blame, cannot tell) that holds its false-blame rate on real unseen changes.

**Proposed next (needs Pushkar's go).**
1. Add LaRosa's rule, Kulinski's score test and Kullaa's remove-and-retest as baselines. They are closer to us than GDN and TranAD.
2. One deciding check before any design: can any second cue (persistence, return to normal, known-transition pattern, level and motion limits) separate the one-sensor and two-sensor real changes from injected one-sensor faults on the blamed sensor? If yes, that cue is the method's core. If no, the honest core is the "cannot tell" outcome and its measured cost.

**Errors.**

| # | Issue | Status |
|---|---|---|
| 1 | The prior-work list missed LaRosa 2022, Kulinski 2020, Suhr 2026 and Wang 2026 | Added. The plan had no search on "sensor vs process anomaly", the field's own name for the problem |
| 2 | U.4 says separating faults from real change exists "only as linear, single-modality, residual-based methods" | Wrong: LaRosa uses CNN predictors |

**Base papers read in full (2026-12-19, PDFs from Pushkar).**
- **Kullaa 2011 names our gap as unsolved.** The method assumes the training data cover the environmental conditions. Trained on only the first ten measurements, the healthy bridge raised false alarms (his Fig. 14). His suggested fix is to measure the environment. That is open point 1 above, in the closest classical paper.
- **His remove-and-retest step is a baseline we lack:** drop the suspect sensor; if the alarm stays, it was the world. It was shown on 47 simulated and 15 real sensors and needs more sensors than active modes, so three IMUs may be too few.
- **Dunia & Qin 1998 already prove the "cannot tell" limit** for linear models: two faults are not separable when their residual directions are collinear. So that limit is not ours to claim (Suhr et al. is the causal version).
- **With three sensors the limit is worse than we said.** In their Example 5, a process fault that shifts sensors 2 and 3 looks identical to a fault in sensor 1. Reproduced with our own PCA code: both give scores (6, 1.5, 1.5). So a two-sensor real change can also get the healthy third sensor blamed. 23 of our 77 detected PAMAP2 changes move exactly two of three sensors. They are at risk only if the two move coherently; not tested.
- **Consequence for the deciding check:** no cue built only from agreement between sensors can settle these cases when the redundancy is this low. The second cue must come from elsewhere (time pattern, known transitions, level and motion limits, or more sensors). Include the two-sensor changes as well as the one-sensor ones.
- **Our PCA baseline matches their equations.** `fit_pca`/`pca_stats` equals their SPE reduction (Eq. 25) to 1e-15 and reproduces Example 1. **One difference:** they choose the number of components by the smallest unreconstructed variance; we keep 90% of variance. Use their rule in the next run; Stage K's PCA row may be understated.

**Not read.** Kullaa 2013 (paywalled), Ni 2009, Salem 2013 (full text). PDFs of the rest are in `papers/directionA/` (gitignored).

#### Deciding check: can a second cue tell a real local change from a sensor fault? (definitions fixed 2026-12-19 before any output; exploratory, on already-used development data)

**Question.** When a real change moves only one sensor, the count rule (LaRosa, Kullaa, direction A) blames that sensor. Can evidence from inside that sensor, not from agreement between sensors, separate this from a fault on the same sensor? Code: `caf/exp/second_cue.py`.

**Cues left out, with the reason.**
- *Persistence and return to normal:* our injector chooses when a fault ends, so these would separate the groups by construction.
- *Abrupt start:* injected faults start at one sample, activities have unlabelled gaps. Same problem.
- *Known transition:* all PAMAP2 subjects follow the same activity order, so it would only test memory of the protocol.

**Set A (primary): one-sensor changes.**
- *Real:* check 1's changes A to B that move exactly one sensor m (PAMAP2 24; TEP 55 process-fault runs at the 2 h horizon). Same thresholds as check 1.
- *Faults, matched:* same subject, same sensor, injected while A continues. Pre-block = windows -40 to -25 of the bout, post-block = its last 16 windows, fault from window -24 to the end of the bout. 7 families (Stage K's), 10 draws each, in physical units. TEP: same group, on fault-free test runs 1-50, from onset to the end, 4 families, 10 draws.
- *Kept only if confusable:* exactly one sensor moved, and it is m. The kept share per family is reported.

**Cues, all computed on the blamed sensor's post-block only.** Each is scaled by clean data of the other subjects so that 1 = the 99% point of clean blocks.
- **C0, size (control):** how far the sensor moved. If this alone separates, the injected faults are simply bigger.
- **C1, known pattern:** mean distance to the 5 nearest clean blocks of the same sensor from other subjects (level and motion of each signal).
- **C2, self-consistency:** PAMAP2: five physical checks inside one IMU (gravity magnitude; gyro vs turning of gravity; noise floor; clipping; spikes), largest one. TEP: largest of noise loss, noise gain, and one gauge leaving the rest of its own group.
- **C3:** the larger of C1 and C2.
- Two versions: **unseen** (activity B removed from the clean library; TEP: that process-fault type removed) is the one that counts. **Seen** keeps it.

**Measure.** Win rate = probability that the fault scores higher than its matched real change (0.5 = no information), averaged over draws, cases, then families. Bootstrap over subjects (PAMAP2) or process-fault types (TEP). Three cues are tested, so intervals are 98.3%.
**Placebo.** The same win rate for the *unfaulted* continuation of A against the real change. Far below 0.5 means the cue fires on the real change itself.

**Reading (per domain, unseen version).**
- **Works:** mean win rate at least 0.80, lower limit above 0.70, at least 5 of 7 families (TEP 3 of 4) at 0.70 or more, and better than C0 (lower limit of the difference above 0).
- **Partly:** not "works", but lower limit above 0.50 and at least 2 families at 0.80 or more. The cue is then usable for those families, with "cannot tell" for the rest.
- **No:** otherwise. The core is then the "cannot tell" outcome.
- Also reported: at score > 1, the share of real changes blamed and of faults caught.

**Set B (descriptive, no verdict): two-sensor changes.** Real: PAMAP2's 23 changes that move exactly two sensors; the odd one out is the third. Faults: injected on each sensor at the 30 changes that move all three, kept if the faulty sensor is the only one that did not move. Reported: how often the peer contrast of movement picks the odd one out in the real changes, how many faults can look like this at all, and the pooled win rate if at least 10 are kept.

**Expected before running.** C2 should catch gain, stuck, saturation and spikes, be weak on drift, and be blind to mimic and rotation (a rotated IMU obeys the same physics). C1 should fire on unseen activities.

#### Deciding check: status, done 2026-12-19 (exploratory)

**Run card.** `.venv\Scripts\python -I caf\exp\second_cue.py {run, summary}`, about 80 s on CPU. Checker `caf\checks\verify_second_cue.py`: 0 BAD, 36 rows rebuilt from the raw recordings to 1e-15. Tests `caf/tests/test_second_cue.py`. Results `caf/results/second_cue/`. Definitions committed first (`7a27f0a`).

**Verdict. PAMAP2: partly. TEP: no.** On wearables, checks inside one IMU recover most of what the count rule gets wrong, for faults that break its physics. On TEP no cue works.

**Win rate, unseen version** (fault scores above its matched real change; 0.5 = no information; 98.3% intervals).

| Cue | PAMAP2 | vs C0 | Verdict | TEP | Verdict |
|---|---|---|---|---|---|
| C0 size (control) | 0.711 [0.561, 0.835] | | partly | 0.445 [0.197, 0.787] | no |
| C1 known pattern | 0.594 [0.521, 0.672] | -0.116 | partly | 0.572 [0.396, 0.823] | no |
| **C2 self-consistency** | **0.812 [0.731, 0.874]** | +0.102 [-0.014, +0.212] | **partly** | 0.558 [0.345, 0.801] | no |
| C3 larger of both | 0.789 [0.701, 0.874] | +0.078 | partly | 0.548 [0.332, 0.807] | no |

- C2 meets every "works" condition on PAMAP2 except one: its gain over plain size is not established (the interval touches 0).
- With the new activity in the clean library, C2 reaches 0.846 and "works" (real changes blamed 8%). The seen version does not count for the claim.

**C2 on PAMAP2, at score > 1.** The count rule blames all 24 one-sensor changes by construction. C2 blames 5 (21%); clean continuations 1 of 23 (4%).

| Fault | stuck | gain | saturation | spikes | drift | mimic | rotation |
|---|---|---|---|---|---|---|---|
| Confusable faults caught | 100% | 100% | 100% | 95% | 84% | **7%** | **7%** |
| Win rate | 1.00 | 0.92 | 1.00 | 0.89 | 0.91 | 0.53 | 0.45 |

- **Remaining false blame has a cause:** 4 of the 5 are Nordic walking on the hand (probably pole strikes, read as spikes); the fifth is rope jumping (gyro check, 1.17).
- **Mimic and rotation are the "cannot tell" cases,** as expected: both obey the physics of a healthy IMU.
- **C1 (known pattern) fails for the reason we care about:** it fires on new activities. This is the same weakness as the regression and Kullaa's method.

**TEP.** Real one-group changes are mostly reactor faults (4, 11, 14, 17) that leave the normal range further than the injected faults, so C2 blames 87% of them. The TEP version has no physics in it, only statistics inside a group. Some of the 55 cases are probably not real movement: single runs of faults 3, 9 and 15, which are known to be nearly undetectable.

**Set B (PAMAP2's 23 two-sensor changes).** The peer contrast of movement picks the healthy odd one out in 14 of 23 (61%), so the Dunia & Qin risk is real on our data. C2 on that sensor blames 2 of 23 (9%). Of 6,300 injected faults, 598 can look like this (mimic 289, saturation 221, gain 76, rotation 11, spikes 1); pooled win rate of C2 0.71.

**Limits.**
- Only 24 real changes from 7 people, in 10 kinds of transition.
- Injected stuck and saturation repeat exact sample values, which makes the clipping check easy. Real faults may not.
- The size control is itself informative (0.71): part of any separation is that injected faults are larger.
- Scores use a 16-window block (about 22 s), not an online alarm.

**Errors.**

| # | Issue | Status |
|---|---|---|
| 1 | "From onset to the end" would have stretched TEP drift ramps over 40 h | Clarified before the run: Stage K's 4-12 h ramps, which cover the 2 h horizon |
| 2 | Claude expected C2 to be weak on drift | Wrong: 84% caught, through the gravity check |
| 3 | One of 24 cases has no matched fault (bout shorter than 40 windows) | Kept in the real-change counts, not in the win rates |
| 4 | An edit script emptied this plan file before writing | Restored from the last commit; nothing lost |

**What it means for the method.** Two kinds of evidence, with different blind spots:
1. agreement between sensors finds that something is off and where;
2. self-consistency inside the suspect sensor decides blame or no blame;
3. when the suspect obeys its own physics, the answer is "cannot tell", not "fault".

This is a wearables result. It supports wearables as the primary domain; TEP would need real process equations.

**Next (needs Pushkar's go).**
1. Novelty check on self-consistency: IMU self-calibration from gravity is an established topic, so the claim can only be the combination and its false-blame behaviour. Not searched yet.
2. Then design the method and test it on fresh data. PAMAP2 cannot confirm it: it has now been used to choose the cue.

### Method v4: two-level sensor blame (approved direction 2026-12-19; supersedes §5 and Stage 3 onward of U.7/U.8)

**Question.** When one body-worn sensor stops agreeing with the others, is the sensor broken, or did the person do something new? All experiments are redone for this question. Old results stay in this file as history and are not headline numbers.

**Idea in one line.** A new movement can break agreement *between* sensors, but it cannot break the physics *inside* a healthy sensor. So: agreement finds the suspect, physics decides blame, and if the physics is intact the answer is "cannot tell".

#### V4.1 Novelty check (2026-12-19)

No paper found that does this combination. That is a search result, not a proof. Closest work, to cite and compare:

| Paper | What it has | What it lacks |
|---|---|---|
| Wang, Lu & Wang 2026 (Sensors 26(15):4986; read up to the discussion) | Sensor-local vs process fault from cross-channel residuals plus channel cues, on UCI HAR | Trained on fault labels; all faults injected; no physics; no unseen-activity test; no "cannot tell" seen in the text read |
| Sagha et al. 2011, 2013 | Detects bad body-worn sensors by classifier disagreement | Disagreement only, so a real local change is blamed |
| LaRosa 2022, Kullaa 2011 | Count rule: one sensor moves = fault | Wrong on all 24 real one-sensor changes of PAMAP2 (by construction of that set) |
| Suhr et al. 2026, Dunia & Qin 1998 | When sensor and process faults cannot be told apart | No within-sensor evidence for IMUs |
| Jensen et al. 2026 (arXiv 2609.16314; partly read) | Cross-modal reconstruction under unseen loads | Machine fault vs normal, not sensor vs world |
| Redundant-IMU fault detection (drones) | Voting between IMUs on one rigid body | Body-worn IMUs sit on different segments, so voting does not apply |

Not read: Wang 2017 (10.1155/2017/2587948, multi-attribute event detection; the site refused access).

#### V4.2 The method

Input: M body-worn IMUs, each with accelerometer a (m/s^2) and gyroscope w (rad/s). No fault examples and no activity labels are used for training.

**Level W, inside one sensor.** Over the last 7.68 s, integrate the gyro to rotate every accelerometer sample into one fixed frame, then average with a Hann window over two 5.12 s segments, giving vectors u1 and u2.
- **W1 size:** | ||(u1+u2)/2|| - g |. **W2 direction:** ||u1 - u2||.
- Hardware checks: **W3** exact repeats of a whole triad, **W4** samples stuck at a flat ceiling or floor, **W5** one-sample jumps that come straight back.
- Each check is scaled on clean data of other people (1 = 99% point); the score is the largest one.

**Level B, between sensors.** The learned critic's disagreement score of sensor m, relative to the other sensors (Stage K's `critic_peer`). It says where something is off.

**Evidence over time.** Both scores become conformal log e-values and run through one CUSUM per sensor.

**Verdict.** *Sensor fault (m)* when the physics evidence is enough. *Cannot tell (m)* when only agreement is broken. Otherwise no alarm.

#### V4.3 Theory (three statements, proofs to be written in full)

1. **World-free bound.** A healthy IMU measures a = R^T(dv/dt + g), w = angular rate of R. For any motion whose velocity stays within V of some constant, and a Hann taper h of length T: | ||u|| - g | <= V * integral|h'| + e = 4V/T + e, where e collects gyro drift and sensor bias. Proof: integrate by parts; h is 0 at both ends. The bound does not depend on the activity.
2. **Impossibility.** If a fault maps every healthy motion to another possible healthy motion (a slipped or rotated mount, a replay, a clock lag), any test whose false blame is at most alpha for every motion has power at most alpha against it. So "cannot tell" is the only honest output there.
3. **Between-sensor evidence alone cannot control false blame** over all world changes (restates Suhr et al. and Dunia & Qin for our setting; cited, not claimed as new).

#### V4.4 Real-unit fault injector (replaces Stage K's normalised faults)

Faults are applied to the raw signal in physical units, as hardware would cause them (`caf/data/hwfaults.py`).
- **Break the sensor's physics:** acc gain (0.7-0.9 or 1.1-1.3), gyro gain (0.5-0.8 or 1.25-2), acc drift (to 1-4 m/s^2), gyro drift (to 0.05-0.5 rad/s), wrong range (acc clipped at 2 g, gyro at 125 or 250 deg/s), bit flips (0.2-2% of samples, one of the top three data bits), freeze, sample-and-hold (0.1-0.5 s), one axis sign-flipped, acc-gyro desync (0.1-0.5 s), noise (acc 1-4 m/s^2, gyro 0.1-0.4 rad/s).
- **Obey the physics ("cannot tell" expected):** mount slip (30-120 deg over 0.5-1.5 s, with the matching gyro signal), replay of own data from at least 60 s away, lag of the whole IMU (0.5-2 s).
- **In between:** freeze with realistic noise.
- An episode counts only if it changes the signal: RMS change of at least 0.5 m/s^2 or 0.1 rad/s. Harmless ones are counted and left out.

#### V4.5 Design check on PAMAP2 (definitions fixed before the run; development data, exploratory)

Code `caf/exp/design_check.py`. 8 people x 3 held-out activity groups (Stage K's folds), seed 0, 10 fault schedules per person. Level W is calibrated on the other 7 people's seen activities; level B on Stage K's validation person.

- **Q1, is the physics score activity-free?** Share of clean steps above the calibrated 99% point, in activities left out of calibration. **Yes** if the pooled share is at most 2% and no activity exceeds 5%. Same number for the between-sensor score, for comparison.
- **Q2, which decision rule?** (a) W alone; (b) gate: B alarms and the median W score since the CUSUM's start exceeds 1; (c) both paths: a or b. Measure: net isolation on the physics-breaking families, averaged over the nine matched false-blame budgets. **The simplest rule (W alone) wins unless another is better by at least 0.02 with a subject-level 95% interval above 0.** If W alone wins, level B serves only the "cannot tell" output.
- **Q3, is a learned W needed?** Only if at least two physics-breaking families stay below 0.30 net isolation at the 10x budget. Then a learned acc-gyro critic is built and tested in a new registered step.
- Also reported: false blame at the nominal threshold (seen, unseen), the 24 real one-sensor changes, the share of physics-obeying faults flagged on the right sensor, and how often "cannot tell" fires on clean data.

#### V4.6 How all experiments are redone

| # | Experiment | Data | What it shows |
|---|---|---|---|
| E0 | Design check (above) | PAMAP2 | Fixes the method; not evidence |
| E1 | Invariance: false-blame rate per activity, seen and unseen | REALDISP | Statement 1 on new people, sensors and 33 exercises |
| E2 | Main table: blame the right sensor at matched false blame | REALDISP, ideal placement | The method against all baselines |
| E3 | Real one-sensor changes (arm-only, leg-only, trunk-only exercises) | REALDISP | Real world changes, nothing injected |
| E4 | Real misplacement (self-placed and displaced sensors) | REALDISP | Statement 2 on real data: "cannot tell", not "fault" |
| E5 | Fewer sensors: 9, 5, 3, 2, 1 | REALDISP | Which level still works with few sensors |
| E6 | Ablations: each check, taper, window length, rule (a/b/c) | PAMAP2 and REALDISP | Every part earns its place |
| E7 | Use: activity recognition with the blamed sensor dropped | REALDISP | Blame is useful; the original goal |
| E8 | Second data set, if time allows | OPPORTUNITY | Daily life, 4 people |

- **Baselines:** count rule (LaRosa), Kullaa remove-and-retest, PCA with Dunia & Qin's choice of components, same-encoder regression, Kulinski's score test, Sagha-style classifier disagreement, Stage K critic, the old `physics` checks, and a supervised classifier trained on injected faults (Wang 2026 style, tested on fault families it never saw).
- **Rules:** code, thresholds and go/no-go committed before REALDISP is opened; split by person; 3 seeds; matched false blame plus one deployable threshold chosen without test data; net isolation (minus credit on the unfaulted stream); intervals over people; Holm within each family of tests; first-round results only in the headline.
- **Go/no-go on REALDISP:** false blame in unseen activities at least 3x lower than `critic_peer` at the nominal threshold, and net isolation above the count rule and the regression with 95% intervals over people excluding 0. Otherwise no IJCAI-27 submission with this claim.

---

### VOUCH failure study: TEP and ICU (definitions fixed 2026-12-19 before any output; exploratory, on already-used development data)

**Why.** Quick tests gave VOUCH (blame a sensor only through relations that hold across worlds) good numbers on wearables and weak ones on TEP and ICU. Pushkar asked for a proper study first: what works, what fails, why, and a fix for each failure. The plan is rewritten only after this. Method v4 above is on hold.

**The shared rule (both fields).** q = all relation errors, each divided by its scale s_j. s_j = the 95% quantile over training worlds of that world's largest error, each world scored by a fit that never saw it; a relation the world can break gets a large s_j and loses its say. S_m = the error patterns sensor m alone can cause. e_m = distance from q to S_m = what stays unexplained if only m is broken.
- Vouch score: B = (second smallest of {e_m for all m, and ||q|| for "nothing broken"}) / (1 + smallest e_m). Large only if one sensor explains the errors and nothing else does.
- Blame the sensor with the smallest e_m when B > c.
- Promise: c is set so that a run from a world never seen has a false blame with probability at most alpha (two-layer conformal quantile: each training world has weight 1/(K+1), shared equally by its runs; the missing 1/(K+1) counts as infinite). This is known maths, cited, not claimed. Needs alpha >= 1/(K+1).

**TEP.** Data: training split only (runs 1-40 fit and certificate, runs 41-50 test). Process-fault test runs 21-50 stay closed. Worlds = normal + 16 process faults; the other 4 are held out (5 folds, every fault held out once). Hourly windows after the fault starts. Relations: each sensor from at most 4 others (valves that copy a sensor excluded), chosen on the training worlds.

| Step | What changes |
|---|---|
| T0 | Last analysis: level relations; limit on *any* broken relation; world = all its runs; blame if one sensor brings every error under the limit |
| T1 | T0 with the limit on the vouch score, world = all its runs |
| T2 | T1 with the per-run promise (two-layer quantile) |
| T3 | T2 + spread relations (log SD inside the hour) |
| T4 | T3 + waiting: B must hold for the same sensor for W hours; W in {2, 4} |
| T-usual | The best step, but with relations learned on normal data only (all other sensors as partners) |

- Sensor faults (added to the recorded signals, one sensor at a time, all 41 sensors): bias 3, 6, 10 SD; drift to 6 SD over 8 h; stuck; added noise 3 SD. Start at hour 4, 8 or 12 after the process fault (by run), both in normal runs and in the 4 unseen process faults.
- Right = the first blame within 8 h of the start names the broken sensor. Net right = right minus the same credit on the untouched run. Wrong = the first blame names another sensor.
- False blame = share of untouched runs of unseen process faults with any blame, averaged over the 20 faults.
- Autopsy: per process fault, how many relations break over time, who gets blamed, and whether one sensor really explains it.

**ICU (CinC 2015).** World = a patient record with a true alarm (the heart really changed). 5 folds over records; half of the training true alarms set s_j, the other half set c. Decision on the last 16 s.
- Timing relations, one per direction: share of beats in channel a with no partner in channel b at this patient's own delay (median from 30-200 s) +/- 0.12 s. ECG-ECG, pulse needs a heartbeat, heartbeat needs a pulse, and the two pulses. A pair is used only if it agreed in the patient's own calm stretch (at most 20% unmatched).
- Inside-sensor relations, against the patient's own calm stretch: amplitude, share of power above 40 Hz (ECG) or 8 Hz (pulse), baseline power below 0.5 Hz, share of flat samples, share of samples at the window's extremes.
- S_m = all relations that involve channel m.

| Step | Relations |
|---|---|
| I0 | Same heart rate (last analysis) |
| I1 | Beat timing, both directions counted alike (one scale per pair) |
| I2 | Beat timing, each direction with its own scale (one-way rule) |
| I3 | I2 + inside-sensor |
| I4 | Inside-sensor only |

- Sensor faults on one channel for the last 24 s: real ECG noise (electrode motion, muscle, wander at 0 dB; ECG only), lead-off, stuck, clipping, spikes, replay of the patient's own past, swap with another patient. Added at a true alarm and, separately, in a calm stretch of the same record (200-224 s).
- Right, net right, wrong and false blame as above. False blame is measured on untouched true alarms of held-out records. The share blamed on real false alarms is reported as a sign of use, not as accuracy: CinC does not say which sensor was bad.

**Bar.** In TEP or ICU, net right >= 30% averaged over all fault families at a promise <= 0.11, with measured false blame within the promise. Missing it means the method needs rethinking before the plan is rewritten. Steps are compared on development data, so any winner must be confirmed on fresh data.
**Expected by me.** T1 and T2 recover most of the lost power on TEP; T3 adds stuck and noise; T4 lowers false blame but not at strict promises. I2 beats I1 only a little; I3 carries most of the ICU gain; replay and swap stay weak.

**TEP amendment A (2026-12-19, after the first full TEP run, before the rerun; post hoc, so T5 and T6 are ideas to confirm, not results).**
- First run as registered: kept in `caf/results/study/tep/as_registered/`. At promise 0.111 the best step reached net right 0.066 (T4 W=4); T1 and T2 recovered almost nothing (0.021, 0.022 vs T0 0.014). My expectation was wrong.
- **Bug in the data, found while asking what sets the limit.** In fault 6 (50 of 50 runs, after about 6 h), fault 18 (42 of 50), and one run each of 12 and 13 the plant trips (reactor pressure reaches 3000 kPa), the simulator stops and the file repeats the last values. All continuous sensors are then exactly flat. Fix: hours from the trip on are dropped everywhere; a sensor-fault episode is kept only if the plant runs for at least 4 h after its start.
- **What sets the limit:** faults 6 (A feed lost, flow meter xmeas_1), 17 (reactor cooling water, xmeas_21) and 18 (separator cooling water, xmeas_22). In each, the outside world really changed and one sensor alone saw it.
- **T5 = T4 + noise floor (inside the sensor, one-way).** A live sensor cannot become quieter than its own noise; the world can add movement but not remove noise. Error = how far the log SD of sample-to-sample steps falls below the sensor's normal level (a rise counts as zero). Scored as its own channel; a sensor's score is the larger of the two.
- **T6 = T5 + boundary rule.** Sensors on streams that come in from outside the plant (feeds xmeas_1-4, steam xmeas_19, cooling water xmeas_21-22) have no other sensor that sees their cause. They may still explain errors (so the answer becomes "cannot tell"), but relations with other sensors may not blame them. Their own noise floor still can. The list follows from the flow sheet, but I wrote it after seeing which faults cause trouble.
- Waiting W = 2 and 4 h for both. Drop-one tests from T6 W=2: no spread, no noise floor, no waiting, whole-world promise. T-usual is rerun with T6's rules.

**Amendment B (2026-12-19, after the first full ICU run and the TEP rerun, before this step; post hoc).**
- ICU as registered: I3 reaches the bar (net right 0.356 at promise 0.10, false blame 0.099). The one-way rule adds nothing (I2 0.291 vs I1 0.292): my proposed ICU fix failed.
- Mixing timing and inside-sensor relations in one score costs timing its power (replay 0.48 in I2, 0.04 in I3), because the inside errors have a much longer tail and set the limit.
- **One recipe for both fields.** Relations between sensors and relations inside a sensor are two channels, each with its own vouch score. Each channel is divided by g = the 95% quantile over training worlds of its own peak score (the same rule that sets s_j), and a sensor's score is the larger of the two. One limit c as before.
- ICU step **I5** = this recipe on I3's relations. TEP step **T7** = this recipe in T6 W=2. No further steps will be added to this study.
- Expected: I5 beats I3 at 0.10 by keeping both strengths; T7 about equals T6.

#### VOUCH failure study: status, done 2026-12-19 (exploratory; development data)

> **In plain words.** The bar is met in both fields, but by steps I designed after seeing where the first ones failed, so this is a lead and not a result. At a promise of about 10% false blame, the shared recipe names the broken sensor 33% of the time on the plant (last analysis: 1%) and 39% on ICU alarms, and keeps its promise in both. Both kinds of relation are needed: inside one sensor and between sensors. Small biases, slow drifts and added noise are still mostly missed.

**Run card.** `.venv\Scripts\python -I caf\exp\study_tep.py` (44 s, 5 processes); `study_icu.py extract` (about 8 min, 10 processes), then `score`. Core `caf/vouch.py`; tests `test_vouch.py`, `test_study_tep.py`, `test_study_icu.py` (15); checker `caf\checks\verify_study.py` (8 checks pass, decisions redone by explicit least squares). Results `caf/results/study/`. Definitions `9e501e4`, amendment A `0c5a218`, amendment B `069c5a9`, each committed before its run.

**TEP, promise 0.111** (19 unseen process faults with episodes, 20 for false blame; 95% intervals over faults).

| Step | What | False blame, unseen plant fault | Net right | Wrong sensor | bias 3 / 6 / 10 SD | drift | stuck | noise |
|---|---|---|---|---|---|---|---|---|
| T0 | Last analysis | 0.000 [0.00, 0.00] | **0.008** [0.00, 0.01] | 0.000 | 0.00 / 0.00 / 0.04 | 0.00 | 0.00 | 0.00 |
| T2 | Limit on the vouch score, per-run promise | 0.040 [0.00, 0.12] | **0.023** [0.01, 0.03] | 0.013 | 0.00 / 0.03 / 0.09 | 0.01 | 0.00 | 0.00 |
| T4 W=2 | + spread relations, 2 h wait | 0.050 [0.00, 0.15] | **0.061** [0.04, 0.08] | 0.009 | 0.00 / 0.08 / 0.18 | 0.03 | 0.07 | 0.00 |
| T5 W=2 | + noise floor (post hoc) | 0.050 [0.00, 0.15] | **0.122** [0.09, 0.16] | 0.009 | 0.00 / 0.08 / 0.18 | 0.03 | 0.43 | 0.00 |
| T6 W=2 | + boundary rule (post hoc) | 0.085 [0.00, 0.22] | **0.368** [0.32, 0.41] | 0.039 | 0.15 / 0.33 / 0.50 | 0.21 | 0.95 | 0.08 |
| T7 | Shared recipe (post hoc) | 0.085 [0.00, 0.20] | **0.327** [0.29, 0.36] | 0.004 | 0.09 / 0.26 / 0.41 | 0.17 | 1.00 | 0.04 |
| usual T6 | T6 rules, relations from normal data only | 0.060 [0.00, 0.17] | **0.228** [0.21, 0.24] | 0.055 | 0.07 / 0.10 / 0.18 | 0.09 | 0.89 | 0.04 |

**ICU, promise 0.10** (294 true alarms as worlds, 456 false alarms; 95% intervals over records).

| Step | What | False blame, true alarm | Blamed, real false alarm | Net right, at alarm | Net right, calm | Wrong | stuck / lead-off / clipping | replay / swap | real ECG noise (3 kinds) |
|---|---|---|---|---|---|---|---|---|---|
| I0 | Same heart rate | 0.096 [0.07, 0.13] | 0.12 | **0.194** [0.17, 0.21] | 0.205 | 0.055 | 0.61 / 0.61 / 0.18 | 0.01 / 0.22 | 0.02 / 0.03 / -0.00 |
| I1 | Beat timing, both ways alike | 0.090 [0.06, 0.12] | 0.17 | **0.292** [0.27, 0.33] | 0.307 | 0.042 | 0.53 / 0.53 / 0.19 | 0.47 / 0.50 | 0.02 / 0.04 / 0.00 |
| I2 | Beat timing, one-way | 0.102 [0.07, 0.14] | 0.17 | **0.291** [0.27, 0.33] | 0.312 | 0.044 | 0.51 / 0.51 / 0.20 | 0.48 / 0.50 | 0.03 / 0.04 / 0.00 |
| I3 | I2 + inside-sensor, one score | 0.099 [0.07, 0.13] | 0.15 | **0.356** [0.33, 0.38] | 0.443 | 0.039 | 0.95 / 0.51 / 0.88 | 0.04 / 0.19 | 0.07 / 0.19 / 0.08 |
| I4 | Inside-sensor only | 0.098 [0.07, 0.13] | 0.14 | **0.336** [0.31, 0.35] | 0.413 | 0.045 | 0.95 / 0.47 / 0.88 | -0.02 / 0.12 | 0.07 / 0.19 / 0.09 |
| I5 | Shared recipe (post hoc) | 0.099 [0.07, 0.13] | 0.17 | **0.387** [0.36, 0.41] | 0.447 | 0.038 | 0.95 / 0.52 / 0.82 | 0.39 / 0.45 | 0.01 / 0.06 / 0.01 |

**What works, what fails, why, and the fix.**

| Field | Finding | Why | Fix and result |
|---|---|---|---|
| TEP | Nothing was detected at strict promises | 3 of 20 process faults (6, 17, 18) really change one sensor only: lost feed, cooling water. The limit must sit above them | Boundary rule: +0.246 [+0.200, +0.288] net right |
| TEP | Dead hours in the files | The plant trips and the file repeats the last value | Dropped; see errors |
| TEP | Stuck sensors were missed | Hourly averages hide them | Noise floor: +0.065 [+0.052, +0.082] overall |
| TEP | Waiting 2 h | Plant faults spread, sensor faults do not | Small gain: +0.032 [+0.014, +0.051] |
| TEP | Spread relations | They catch added noise but take power from bias and drift | **Did not help** at 0.111: -0.023 [-0.041, -0.007]. They help only at promises of 0.3 |
| TEP | Relations learned across worlds | They hold in faults never seen | +0.141 [+0.098, +0.183] over relations from normal data |
| ICU | One-way rule (a pulse needs a heartbeat) | In real heart events a pulse loses its heartbeat almost as often as the reverse (PLETH scales 0.72 and 0.86), so no direction is safe | **No gain:** -0.001 [-0.005, +0.003] |
| ICU | Inside-sensor checks | Stuck, clipped and lost leads are visible in the sensor itself | +0.161 [+0.139, +0.184] over heart rate alone |
| ICU | One score for everything kills timing | Long tail of the inside errors sets the limit | Two channels: +0.032 [+0.016, +0.049] |

**What this means for the method.**
1. **Both kinds of relation are needed, and which one carries the load depends on the field.** Wearables: inside the sensor (46% vs 6% between sensors, earlier analysis). ICU: about equal (inside only 0.34, timing only 0.29, both 0.39). TEP: mostly between sensors (T6 without the noise floor still reaches 0.30 of 0.37). Inside checks catch stuck, flat and clipped signals; relations between sensors catch larger biases, replay and swap.
2. **More worlds alone will not fix TEP.** I claimed that before. If 15% of worlds contain a real change that only one sensor sees, a promise below 15% forces the limit above those changes, however many worlds there are. What helps is knowing which sensors sit on the boundary.
3. **One recipe works in both fields** (T7, I5). On TEP it costs -0.041 [-0.058, -0.025] against T6.

**Not good enough yet.**
- [FLAG] **Post hoc.** T5-T7 and I5 were designed on the same faults and records they are scored on. They need fresh data: multi-mode TEP, and an ICU set we have not used.
- [FLAG] **Stuck sensors flatter the average.** Without them net right is 0.19 (T7), 0.25 (T6), 0.32 (I5), 0.28 (I3).
- [FLAG] **Real ICU artefacts.** On real false alarms I5 blames a channel 17% of the time, against 10% on true alarms. The gap is small, so success on added faults does not yet show up on real ones (not every false alarm is a sensor problem, and CinC does not say which are).
- [FLAG] **The ICU promise holds on average, not for every alarm type.** I5 falsely blames a channel in 25% of true asystoles (n = 22) and 38% of ventricular flutter/fibrillation (n = 6). Those are the most dangerous alarms.
- Real ECG noise is almost never named. The heartbeats survive it, so timing sees nothing.
- TEP false-blame intervals are wide (20 faults). The remaining false blame is fault 19 (xmeas_5) and 20 (xmeas_7).
- TEP sensor faults are added to recorded signals; in a real plant the controller would react to the broken sensor.

**Errors.**

| # | Error | Found by | Status |
|---|---|---|---|
| 1 | TEP files keep repeating the last value after a plant trip: fault 6 in all runs, fault 18 in 42 of 50 training and 49 of 50 test runs, fault 12 in 1 and 17, fault 13 in 1 and 2 | Asking which fault sets the limit | Fixed here. **Earlier TEP results used those hours** (X8, X12, Stage K, the TEP pilot, Direction A): 8% of test hours after a fault, 85% for fault 6. Not recomputed; they are replaced by the new experiments |
| 2 | *(mine)* Expected T1 and T2 to recover TEP's power | First full run | Wrong: 0.022 |
| 3 | *(mine)* Proposed the one-way rule as the ICU fix | I2 vs I1 | Wrong: no gain |
| 4 | *(mine)* Said more worlds would fix TEP | Autopsy | Wrong, see point 2 above |
| 5 | *(mine)* Expected T7 to equal T6 | T7 run | Slightly worse |
| 6 | A donor record for the swap fault had an empty channel | Extraction crashed | Fixed: 12 candidates, first with 95% real samples |

**Verdict against the bar (net right >= 0.30 at promise <= 0.111, false blame within the promise):** met by T6, T7, I3 and I5. I3 was registered before any ICU output; the others are post hoc.

**Improve.** ICU limit per alarm type (the monitor knows the type); a boundary rule written down per field before looking at data; real noise faults; the shared recipe on PAMAP2.
**Next.** Pushkar decides: rewrite the plan around VOUCH with these findings, then confirm the frozen recipe on fresh data (multi-mode TEP, DSADS, an unused ICU set).

## 0. Summary

### 0.1 The idea in plain words

> Many systems watch the world through several sensors at once: a wrist sensor and a chest sensor, an ECG and a blood-pressure line, dozens of gauges in a chemical plant. Sometimes the readings suddenly change, and there are two very different reasons why:
>
> - **The world really changed.** The person started running, the heart really stopped, the plant really failed.
> - **A sensor broke.** An electrode came loose, a value froze, or a wire picked up noise.
>
> Mistaking a broken sensor for a real change causes false alarms. Mistaking a real change for a broken sensor misses emergencies.
>
> Our method tells the two apart by asking one question over and over: **does each sensor still agree with the others?** When the world changes, all healthy sensors change *together*, so they keep agreeing. When one sensor breaks, it stops agreeing with the rest. We learn this agreement check from normal data only, so we never need examples of every possible fault.
>
> The mathematics then tells us:
> - how many sensors we need: two to notice a problem, three to know which sensor is broken;
> - how fast we can notice it;
> - which faults no method can ever notice: when every sensor is wrong in the same way.

### 0.2 The thesis, technically

A multimodal stream is a **code**. The latent state is the message, and the M channels × T time steps are redundant symbols. A faulty channel is an *error*; a fault whose location is known is an *erasure*. Two mechanisms turn errors into erasures:
1. **exogenous quality evidence**, such as clipping, flatline and dropout checks;
2. **the code's own syndrome**: a leave-one-channel-out consistency check, learned by a cross-modal contrastive critic from clean data. For smoothly moving physical signals (heartbeat timing, step cadence) it is computed exactly by a Kalman filter.

The syndrome is blind to world changes by construction, and it sees every fault except a *codeword error*, i.e. a fault that is consistent across all channels.

### 0.3 Contributions

- **C1, the syndrome ladder (T3).** Detecting needs M ≥ 2 channels, isolating needs M ≥ 3, correcting needs 2e + s < M, and codeword errors are undetectable by any method. The speed of each rung is set by an information quantity of clean data (Lautum information).
- **C2, the critic is the parity check (P5).** The best possible contrastive critic *is* the syndrome. This links self-supervised multimodal learning, control-theory fault isolation (parity space; banks of Kalman filters), and coding theory. Corollary: a check on the physical common cause beats a check on the task label.
- **C3, ERASE v3.** A label-free, fault-type-agnostic decoder that outputs:
  - a state belief;
  - per-channel fault attribution;
  - a four-way decision: EMIT, DEFER-SENSOR(m), DEFER-INCONSISTENT or DEFER-AMBIGUOUS.

  It has two guarantees: false sensor alarms are rare at any stopping time, and the error rate among emitted answers is controlled.
- **C4, the limits.** The single-channel Le Cam wall (T2) and the codeword-error wall (T3b) are the same impossibility, in time and in space.
- **C5, evidence from four fields.** Wearables, critical care, chemical process control, sleep medicine. The headline dataset is real and expert-labelled: false ICU alarms, PhysioNet/CinC 2015.

### 0.4 Status (2026-11-29; updated 2026-12-08; **§U supersedes the framing below**)

| Item | State |
|---|---|
| T1, T2, P6–P8 | proved; short proofs to write up in W1 |
| T3 (a)–(c); T3 (d) for i.i.d. states; P5 | proved in sketch (§6.3); checked numerically (§6.4) |
| Kalman syndrome (E2b) | checked numerically (Part C3): exact and faster than the static version when signals are smooth |
| T3 (d) for Markov states | confirmed numerically in X1 in its slope form (delay = h/L + C); proof to write (§6.3) |
| T4 | open (§6.3 gives the route) |
| X0 (setup), X1 (theory checks + figures) | **done**; see their status blocks in §10 |
| X2 (full method on simulated streams + pipeline test) | **done and independently rechecked**; 9 design errors + 10 review findings fixed; method revised (§5.2) |
| X3 (PAMAP2 main table) | **done, main gate G2 failed** (no gain over the fair flags-only baseline on corrupted-changing); learned-syndrome validity fails (criterion 1); small real gain on corrupted-stable |
| X4 (unseen faults, PAMAP2 half) | **done, label-free claim not met** (−4.0 AUROC vs supervised); wins on alignment-breaking families, loses on amplitude-only ones. **CinC half (2026-12-07): condition 3 met as registered** (set B +11.7 [+11.0, +12.3]), but the margin is lead-off, where the supervised model inverts (0.14 vs 0.77); without lead-off it is a tie, and both are near chance on NSTDB noise. Same pattern as PAMAP2: detectability tracks broken cross-channel agreement |
| X5 (ladder, PAMAP2 half) | **done, ladder holds** on real IMUs (M = 1 blind, M = 2 detects at chance isolation, M = 3 isolates 0.83, abstains at 2e + s = M) |
| Main empirical claim | now rests on CinC (X6); conditions 2 and 3 of §4.3 are open, and condition 3 failed on PAMAP2 |
| X12a (revised) + X3-R1, X4-R1 | **done 2026-12-06.** Per-person validity restored in 7 of 8 by nested-LOSO scaling; detection drops 0.41 → 0.16. X3 corrupted-stable gain survives (+2.0, CI excludes 0); G2 still failed. Endogenous checks narrow the X4 set-B gap from −4.0 to −1.7 but dilute the critic; not adopted. Subject 108 is a whole-person mismatch (all pairs disagree) |
| ERASE v3.1 | **adopted 2026-12-06** by the registered rule (explaining away in pairwise evidence). Single-fault gains; regression when two sensors fail at once (beyond the correction radius) |
| X7 (PAMAP2 + CinC halves) | **done.** Physical > task on every measure, about 2× on PAMAP2 (predicted ≥ 3×) and 4–6× on CinC pulse mimics. The Kalman check fails on wrist cadence (83× its bound) but is valid on beat timing |
| X6 (CinC) | **done (v1); main claim not supported.** TNR 0.513 at TPR 0.949 (score 63.3), indistinguishable from flags-only fused heads (+0.37 [−1.86, +2.63]); the same decision on 731 of 750 records. The ladder direction holds (C5), the size does not (C4) |
| X8 (TEP) | **done 2026-12-07.** Valid at full strength (c* = 1 for all detectors). Process-fault vs sensor-fault confound solved: false gauge blame during process faults 0.0001 per group-hour (critic) vs 0.44–0.53 (PCA). Critic nearly blind to single transmitters (detect 0.07; isolates 0.97 of its alarms); the z syndrome ties the strongest PCA on correct isolations per episode (0.355 vs 0.360). Ladder holds for M ≥ 3; M = 2 above chance (0.69) via single-channel atypicality |
| X9 (Sleep-EDF) | **done 2026-12-07.** T3b on real signals with a paired control: exact codeword AUROC 0.500 vs the same content in one channel 0.938. T3c on mimics: M = 2 0.486, M = 3 0.855. Natural movement is a codeword (0.373); content-blind quality sees it only at 0.769 (movement looks like Wake, A2). Staging under one bad electrode +0.133 over HMM fused. Missed narrowly: X9-2 (0.782 vs 0.80), X9-6 (+0.011, CI touches 0). Critic c* = 1 in all folds |
| X10 (delay law) | **done 2026-12-07; registered criteria not met.** Slope × L̂ in band on PAMAP2 (1.05) and TEP (1.00), out on Sleep-EDF (1.43) and CinC (−0.30); Spearman 0.61. Post hoc: per-episode (Jensen) check 0.81–0.91 on all three critic datasets; CinC's timing syndrome gets ~0 evidence from a lag mimic (periodic signal). By the plan's rule the figure is dropped as registered (novelty 6.5) unless re-registered. **X10-R1 (re-registered at the user's request): met.** Per-episode prediction from validation data, obs ÷ pred 0.98 (PAMAP2), 1.02 (Sleep-EDF), 1.14 (CinC, cross-record mimic); TEP undefined as registered (validation runs too short; 0.87 post hoc); Spearman 0.80. A second round, labelled as such |
| X11 (ablations) | **done 2026-12-07.** Earn their place: critic over z (−0.035), per-sensor contamination over the fused gate (−0.079, P6), exogenous flags on stuck/saturation (−0.025). Do not: the syndrome over flags-only on corrupted-changing accuracy (−0.001), explain-away and CUSUM on accuracy, the time decoder (a trade-off), the critic over pairwise Recon-FD (+0.002); CinC flags (−0.93 score, n.s.) |
| X12 (guarantees) | **done 2026-12-07; P9 holds only under exchangeability.** Clean alarms within 2 × bound on TEP (0.0×) and Sleep-EDF (0.7×), not on PAMAP2 for any syndrome (critic 2.6×, z 11.6×, Kalman 83.5×). Mondrian calibration cuts alarms 10× under real TEP process faults. LTT holds on window splits (0 / 0 / 15 of 200) and fails on subject splits (84 / 28 / 84, extended grid). Decoder beliefs saturate (10–18% of "≥ 0.99" answers wrong on PAMAP2 and TEP). **X12-R1 (unit-level LTT):** TEP 0 of 200 violations at coverage 0.40 (was 28 at 0.59); PAMAP2 and Sleep-EDF abstain always: a person-level guarantee needs ≥ 22 calibration units |
| X13 (sensitivity) | **done 2026-12-07; X13-1 not met (S7 only).** Temperature, Δ, critic width and 10% label noise move accuracy ≤ 2.1 points (refit floor 1.3). Window 5.12 s: +5.2 after changes with matched cells, detection 0.39 → 0.22. [FLAG] A 50-ms inter-IMU lag doubles clean alarms on typical subjects; ≥ 100 ms cuts isolation 0.71 → 0.53 (100 ms) → 0.44 (200 ms). The e^-h bound holds at h ≤ log 100, fails from log 1000. **X13-R1 (per-sensor shift augmentation): all three met.** Clean alarms +26% at 200 ms (was 5.6×), isolation at 200 ms 0.68 (was 0.44), accuracy unchanged; costs at 0 ms: isolation 0.75 → 0.69, subject 102 9 → 35 events |
| X14 (PPG-DaLiA, stretch) | **done 2026-12-07; X14-1 and X14-2 not met.** E6 + quality 17.62 bpm vs WoLF 14.95 (onsets +2.90 [−1.46, +7.40]): E6's Gaussian-vs-uniform gate shuts beyond ~12 bpm and loses lock at exercise onsets. Quality-only ties WoLF (15.15). A2 violated (AUROC 0.869). **X14-R1: all three met.** A t₄ clean law fixes the gate: onsets −3.19 bpm [−6.84, −0.45] vs WoLF (carried by subjects 5 and 11); motion-dependent Q was switched off by training. Post hoc: the gain needs the quality prior (flat prior ≈ WoLF). Second round on the same 15 subjects |
| Next | **Stages 0, K, 1, 2 done (2026-12-15).** Stage K's kill criterion triggered (the learned ratio does not beat a same-encoder regression; nobody stays silent in unseen regimes); K-4 (copula/marginal) met on all six comparisons. Stage 2: TranAD's F1 is point-adjust (0.95 → 0.06–0.29). **2026-12-19:** direction A checked and the closest papers read: the local-vs-shared rule is already published (LaRosa et al. 2022). Open: real unseen changes, one-sensor real changes, false-blame control. **Deciding check done:** self-consistency inside the IMU separates real one-sensor changes from most faults on PAMAP2 ("partly"), not from mimic or rotation; nothing works on TEP. **Waiting for Pushkar's go on the novelty check and method design** |
| Run cards | Every X1–X5 status block now has the exact command, runtime, seed, an errors-and-bugs table (fixed or open) and an "Improve" note |
| Deadline | **not officially announced** (§13) |

**Scorecard** (details in §15): novelty 2 (v1) → 5 (v2) → **7 (v3 design)** → **7.5 at submission, conditional** on three results (§4.3).

---

## 1. Key terms

> **In plain words.** If a word in this file is unfamiliar, it is here. The middle column is the everyday meaning; the right column is the precise one.

### 1.1 Coding and redundancy

| Term | In plain words | Technical meaning |
|---|---|---|
| Channel | One sensor stream, e.g. the wrist IMU | Observation source m with window x_t^m |
| Latent state z_t | What is really happening, which we cannot see directly: activity, heart rhythm, plant fault, sleep stage | Hidden discrete variable, Markov in time |
| Physical latent u_t | A physical quantity all sensors feel but which is not the answer we want: heartbeat timing, step rhythm | Shared nuisance latent; continuous, smooth in time |
| Redundancy | Having more than one way to know the same thing | Hardware (several sensors), analytical (physics links them), temporal (the state persists) |
| Error | A wrong reading, and we don't know which sensor gave it | Corrupted symbol at an unknown location |
| Erasure | A reading we know is bad, so we ignore it | Corrupted symbol at a known location |
| Repetition code | Saying the same thing several times, so one mistake can be outvoted | n copies; corrects e errors and s erasures iff 2e + s < n |
| Syndrome | A check of whether a sensor agrees with the others that does not need the true answer | Coding: H·y, which depends on the error only. Here: σ_t^m, an agreement score (high = agrees); alarms add up −σ |
| Codeword error | Every sensor wrong in the same way, so they still agree with each other | An error that maps one valid codeword to another; invisible to any syndrome |
| Parity relation / residual | An equation that holds whenever sensors are healthy, whatever the state | State-decoupled residual (Chow & Willsky 1984) |
| Detect / isolate / correct | Notice something is wrong / say which sensor / still give the right answer | The three rungs of the ladder: M ≥ 2 / M ≥ 3 / 2e + s < M |
| Duplex / triplex (TMR) | Two sensors can show a disagreement; three can outvote the broken one | Classical hardware redundancy (triple modular redundancy) |
| Common-mode fault | One cause breaks several sensors at once (body movement on all head electrodes) | Violates A3; a codeword or near-codeword error |

### 1.2 Information and statistics

| Term | In plain words | Technical meaning |
|---|---|---|
| Likelihood ratio | How much more likely the data are under one explanation than another | p₁(x)/p₀(x) |
| KL divergence | How different two distributions are, measured as evidence per observation | KL(P‖Q) = E_P[log P/Q] |
| TV distance | The best possible edge for telling two distributions apart from one look | sup_A \|P(A) − Q(A)\| |
| Mutual information (MI) | How much one sensor tells you about the others | I(X;Y) = KL(P_XY ‖ P_X ⊗ P_Y) |
| PMI | The same idea for one specific pair of readings | log p(x,y) / (p(x)p(y)) |
| Lautum information | Evidence per step that a sensor has stopped sharing information with the others, i.e. it now shows a plausible but unrelated signal | L(X;Y) = KL(P_X ⊗ P_Y ‖ P_XY) (Palomar & Verdú 2008) |
| Le Cam two-point bound | If two situations produce almost the same data, no method can tell them apart | P₀(error) + P₁(error) ≥ 1 − TV(P₀, P₁) |
| Chernoff–Stein lemma | The best possible speed of telling two distributions apart grows with their KL | Error exponent = KL |
| Huber contamination | Assume a reading follows the model with probability 1 − π and is arbitrary with probability π | (1−π)f + πg |
| Exchangeability | The order of the data points does not matter statistically | Joint law invariant to permutations |

### 1.3 Sequential testing

| Term | In plain words | Technical meaning |
|---|---|---|
| Null hypothesis H0 | The "nothing is wrong" assumption we test against | Here: channel m is clean |
| e-value | A betting score against H0: if H0 is true, it does not grow on average | E ≥ 0 with E_{H0}[E] ≤ 1 |
| Test martingale / e-process | Keep betting step by step; under H0 the money does not grow on average, so a big win is real evidence | Product of conditional e-values; Ville: P(sup ≥ 1/α) ≤ α |
| CUSUM | A running suspicion score that rises with evidence and never goes below zero | W_t = max(0, W_{t−1} + log e_t); alarm at W ≥ h |
| Shiryaev–Roberts (SR) | A cousin of CUSUM that adds up evidence from all possible start times | R_t = (R_{t−1} + 1)·e_t |
| Threshold h | How sure we must be before raising an alarm | ARL ≥ e^h |
| ARL | Average time between false alarms when everything is fine | Average run length under H0 |
| Detection delay | How long after a fault starts we notice it | τ − t_fault |
| Anytime-valid | The guarantee holds whenever you look, not only at a planned time | Uniform over stopping times |
| Conformal p-value | How unusual a new score is compared with scores from clean data kept aside | Rank-based p-value; valid under exchangeability |
| Mondrian conformal | Do that comparison separately per group (here: per decoded state) | Group-conditional calibration |

### 1.4 Filters and state-space models

| Term | In plain words | Technical meaning |
|---|---|---|
| Bayes filter | Predict the next state, then correct with the new reading | p(z_t \| o_{1:t}) by predict–update |
| HMM | The state is a category that usually stays the same and sometimes switches | Discrete Markov chain + emissions; forward algorithm |
| HSMM | An HMM that also models how long each state lasts | Explicit duration distributions |
| Kalman filter | The same predict-and-correct idea for a smoothly moving *number* with Gaussian noise; tracks a best guess and its uncertainty | Exact Bayes filter for linear-Gaussian state-space models |
| Innovation | The surprise: reading minus prediction | ν_t = y_t − ŷ_{t\|t−1}, variance S_t |
| Leave-one-channel-out predictive | Predict one sensor from the other sensors and the past | p(o_t^m \| o_t^{−m}, F_{t−1}) |
| Bank of observers (DOS / GOS) | Run several filters, each blind to one sensor, to see who is lying | Classical FDI isolation (dedicated / generalized observer schemes) |
| IMM / SLDS | Several Kalman filters for different modes, mixed by how likely each mode is | Interacting multiple model; switching linear dynamical system |
| KalmanNet | A Kalman filter whose gain is computed by a small neural network | Learned gain inside an interpretable filter |
| Robust Kalman (WoLF) | A Kalman filter that trusts surprising readings less | Weighted-likelihood update with bounded influence |
| Scaled likelihood | Converts a classifier's output into something a filter can use | p(k\|x)/p(k) ∝ p(x\|k) (hybrid HMM/ANN) |

### 1.5 Machine learning

| Term | In plain words | Technical meaning |
|---|---|---|
| Head | A small classifier that looks at one sensor only | Per-channel network producing p̃^m(k) |
| Calibration | When the model says 80%, it is right 80% of the time | Reliability; fixed by temperature scaling |
| Temperature scaling | One number that softens or sharpens a model's confidence | softmax(logit / T) |
| Contrastive critic | A network trained to answer "do these two signal pieces come from the same moment?" | Classifier between joint samples and product-of-marginals samples |
| Positive / negative pair | A matched pair (same moment) / a mismatched pair (different moments) | Samples from P_joint / from P_m ⊗ P_{−m} |
| Density-ratio trick | A classifier that separates two sets learns how much more likely each example is under one set | logit* = log p₁/p₀ + log(π₁/π₀) |
| InfoNCE | A popular contrastive loss; good for representations, but its score carries an unknown offset | Identifies PMI only up to an additive f(x^{−m}) |
| LOSO | Train on everyone except one person, test on that person, repeat for each person | Leave-one-subject-out cross-validation |
| Leakage | Test information sneaking into training, e.g. the same person in both | Invalidates results |
| Augmentation | Small harmless changes to training data so the model does not over-react | Jitter, gain, noise |
| Ablation | Remove one part and see what breaks | Component analysis |

### 1.6 Sensors and signals

| Term | In plain words | Technical meaning |
|---|---|---|
| IMU | A motion sensor: accelerometer (acceleration including gravity), gyroscope (rotation speed), magnetometer (heading) | 3 axes each; PAMAP2 samples at 100 Hz |
| Cadence | Steps per second while walking or running | Dominant frequency of acceleration magnitude, about 1.5–3 Hz |
| ECG / lead | The heart's electrical activity, measured between electrodes | Each lead is a voltage difference; the R-peak marks a beat |
| ABP | Arterial blood pressure from a catheter in an artery | Pulsatile waveform, one pulse per heartbeat |
| PPG | An optical pulse from a finger or wrist sensor | Blood-volume pulse |
| PTT | The delay between the heart's electrical beat (ECG) and the pulse arriving (ABP/PPG) | Slowly varying; a physical link between channels |
| EEG / EOG / EMG | Electrical activity of the brain / eye movements / muscles | The channels used for sleep scoring |
| Artifact | Part of the signal not caused by what we want to measure | Motion, electrode pop, sweat, mains hum |
| Lead-off / electrode pop | An electrode loses skin contact | Flat or step-like signal, or large noise |
| Baseline wander | A slow drift of the signal level (breathing, sweat) | Components below about 1 Hz |
| Line noise | 50/60 Hz hum from mains power | Narrow-band interference |
| Clipping / saturation | The signal hits the sensor's maximum | Flat tops at full scale |
| Stuck-at / flatline | The sensor keeps repeating one value | Zero variance |
| Drift | A slow false trend | Additive ramp |
| Dropout | Missing samples, e.g. lost wireless packets | NaNs; an availability fault (a natural erasure) |
| Jitter / desynchronisation | Sensors' clocks disagree slightly | Time offset between channels |
| Sample-and-hold | A slow analyser repeats its last value until the next measurement (TEP) | Zero-order hold; looks stuck by design |

### 1.7 Evaluation

| Term | In plain words | Technical meaning |
|---|---|---|
| 2×2 cells | Four situations: clean or corrupted, stable or changing | The protocol; corrupted-changing is the hard cell |
| False-freeze | The method refuses to follow a real change | Missed change during a fault |
| Coverage / selective risk | How often we answer / how often we are wrong when we do answer | Risk–coverage curve, AURC |
| Matched coverage | Compare methods when they answer equally often | Fair abstention comparison |
| Macro-F1 | Average F1 score over classes, so rare classes count as much as common ones | Unweighted mean of per-class F1 |
| AUROC | How well a score ranks faulty cases above clean ones: 1 is perfect, 0.5 is random | Area under the ROC curve |
| Cohen's κ | Agreement beyond chance; standard in sleep scoring | (p_o − p_e)/(1 − p_e) |
| Subject-level paired bootstrap | Resample *people*, not windows, to get honest error bars | Bootstrap over subjects |
| Holm correction | Adjusts significance when many comparisons are made | Step-down family-wise error control |
| LTT (Learn-then-Test) | Pick thresholds so the error rate stays below a target, with stated confidence | Risk control by multiple testing |
| CinC challenge score | Accuracy on ICU alarms where missing a true alarm costs 5× | (TP+TN) / (TP+TN+FP+5·FN) |

---

## 2. Problem statement

> **In plain words.** We watch a hidden state (what is really happening) through several sensors over time, and any sensor can be healthy or faulty at any moment. At every moment we want three things:
> 1. our best guess of the state;
> 2. which sensors are faulty;
> 3. a decision: give the answer, or hold it back and say why.

**Model.**
- **Latent state:** z_t ∈ [K], Markov with transition matrix A.
- **Channels:** m = 1..M. Each gives a raw window x_t^m, and a frozen head turns it into a calibrated soft symbol s_t^m(k).
- **Physical latent:** u_t, shared across channels and not part of the task (heartbeat timing, gait cadence, plant load).
- **Faults:** c_t^m ∈ {0,1}. A clean channel emits from f_m(· | z_t, u_t); a faulty one from an arbitrary, possibly mimicking law g.
- **Quality:** q_t^m is computed from the raw input only.

**The four cells.** Clean / corrupted × stable / changing. Every single-stream method fails in the corrupted-changing cell.

**The coding dictionary.**

| Multimodal stream | Coding theory | Control / FDI |
|---|---|---|
| state z_t | message | system state |
| channels × time | repetition code over space × time | hardware × temporal redundancy |
| silent fault | error | undetected sensor fault |
| flagged fault (quality index, syndrome alarm) | erasure | isolated fault |
| agreement score σ_t^m | syndrome | parity residual / innovation |
| fault consistent across all channels | codeword error (undetectable) | common-cause fault |
| abstention | bounded-distance decoder failure | fault accommodation by shutdown |

**Assumptions, and where they fail.**
- **A1:** clean channels are conditionally independent given (z, u). Only the *model-based* syndrome needs A1; the learned critic estimates the true joint law (P5-ii). Pooling relaxes A1 through the exponents ω.
- **A2:** quality ⟂ (z, o) | c, i.e. fidelity is independent of content.
  - Fails on PPG-DaLiA: wrist acceleration is caused by the same exercise that raises heart rate.
  - Fails partly on Sleep-EDF: movement clusters in Wake and around arousals.
  - So T2 is stated on the joint law (§6.2).
- **A3:** faults are independent across channels. Fails for common-mode artifacts, which are exactly the codeword errors of T3b; only exogenous quality can see them.

---

## 3. Literature: best part and gap of each line of work

> **In plain words.** Many papers solve one piece of this problem:
> - **Robust filters** handle bad readings in one stream, but cannot tell a long fault from a real change.
> - **Fusion methods** weigh sensors, but have no memory.
> - **Control-engineering fault detectors** check consistency, but need hand-made physics models.
> - **Coding theory** gives exact rules, but assumes the worst case.
> - **Abstention methods** decide when to stay silent, but not why.
>
> We take the strongest part of each. Verify every citation before it goes into the .bib.

### 3.1 Temporal robustness on one stream (time only)

| Paper | Best part (take) | Gap |
|---|---|---|
| **WoLF**, Duran-Martin et al., [ICML 2024](https://proceedings.mlr.press/v235/duran-martin24a.html) | Generalized-Bayes weighted-likelihood Kalman update: closed form, provably bounded influence | Weight is endogenous and acts on one stream; a persistent, self-consistent corruption is eventually accepted |
| **BONE**, [TMLR 2025](https://arxiv.org/abs/2411.10153) | Unified recipe for non-stationary online learning | Its auxiliary variable models change in the *world*, not the *sensor* |
| **Robust BOCPD**, Altamirano et al., [ICML 2023](https://arxiv.org/pdf/2302.04759) | Conjugate, outlier-robust changepoint detection | Persistence is the only discriminator |
| Outlier vs drift, [arXiv 2512.12289](https://arxiv.org/abs/2512.12289v1) | Joint outlier / drift taxonomy | Persistence only |
| **KalmanNet** (TSP 2022), **Adaptive KalmanNet** (ICASSP 2024), **Gated KalmaNet** (2025/26); PDFs in `papers/` | Keep the Kalman structure and learn the gain; a hypernetwork adapts without retraining; DeltaNet-family layers read as Kalman approximations | Black-box gain, no attribution; gating not grounded in input reliability |
| **BeliefPPG**, [UAI 2023](https://proceedings.mlr.press/v216/bieri23a.html) | Discretised-target belief propagation for heart rate | One channel; motion artifacts coincide with real HR rises |

### 3.2 Static reliability-aware fusion (space, no time)

| Paper | Best part | Gap |
|---|---|---|
| **QMF**, [ICML 2023](https://proceedings.mlr.press/v202/zhang23ar.html) | Dynamic fusion beats static when weights are negatively correlated with unimodal error | Per-sample; endogenous confidence is confidently wrong for stuck sensors |
| **PDF**, [ICML 2024](https://proceedings.mlr.press/v235/cao24c.html) | Predictable Co-Belief, tighter generalization bound | Static, endogenous |
| **TMC**; **AEMRL**, [IJCAI 2026](https://www.ijcai.org/proceedings/2026/128) | Dirichlet evidence + Dempster–Shafer | Static; DS misbehaves under conflict |
| **PML (vMF)**, [IJCAI 2025](https://www.ijcai.org/proceedings/2025/600) | Distributional embeddings, conflict-aware fusion | Static |
| **gPoE** ([arXiv 2211.03587](https://arxiv.org/pdf/2211.03587.pdf)), **MMVAE** ([arXiv 1911.03393](https://arxiv.org/pdf/1911.03393)) | PoE is dominated by an overconfident expert; MoE is under-confident | Fixed weights, no attribution |

### 3.3 Missing or faulty sensors (mostly known erasures)

| Paper | Best part | Gap |
|---|---|---|
| **Centaur**, [IEEE Sensors 2024](https://arxiv.org/abs/2303.04636) | Separates cleaning from recognition; +11–17% under missing data on PAMAP2/Opportunity/HHAR | Silent, plausible-but-wrong data is not flagged |
| **AnySleep**, [arXiv 2512.14461](https://arxiv.org/html/2512.14461) | Any EEG/EOG channel configuration | The mask must be known |
| **MCCF**, [arXiv 2608.07183](https://arxiv.org/pdf/2608.07183) | Mondrian conformal coverage per modality mask | The mask must be known |
| **SensorFault-Bench**, [NeurIPS 2026](https://arxiv.org/html/2605.10822) | Value / timing / availability fault taxonomy | Forecasting only; methods tuned to known faults |
| **MSC-Bench**, [arXiv 2501.01037](https://arxiv.org/pdf/2501.01037) | 16 corruption types for driving perception | Benchmark, no remedy |

### 3.4 Coding theory and secure estimation (worst-case errors)

| Paper | Best part | Gap |
|---|---|---|
| **DCFECC**, Wang, Han, Varshney, Chen, IEEE JSAC 2005 ([PDF](https://ir.lib.nycu.edu.tw/bitstream/11536/13868/1/000228098300005.pdf)); soft decision, [TWC 2006](https://unpaywall.org/10.1109%2FTWC.2006.1673081); TIT 2007 | **Prior art:** error-correcting codes for fusing faulty sensors' decisions | *Designs* the code; no time dimension, no learned parity; side information unclear from the abstracts (read the full papers) |
| **Mishra et al.** ([arXiv 1504.05566](https://www.arxiv.org/pdf/1504.05566)); **Diggavi & Tabuada 2020** ([record](https://bibbase.org/network/publication/diggavi-tabuada-acodingtheoreticviewofsecurestatereconstruction-2020)) | **Prior art:** coding reading of 2s-sparse observability | Worst case, linear, no learned encoders |
| **Fawzi, Tabuada, Diggavi**, TAC 2014 ([arXiv 1205.5073](https://pdf.arxiv.org/pdf/1205.5073)) | s attacked sensors need 2s+1 redundancy | Noiseless, worst case |
| **Fellouris, Bayraktar, Lai**, [TIT 2018](https://arxiv.org/pdf/1609.02661) | Byzantine-robust sequential change detection | Worst case; one-shot change |
| [arXiv 1903.05698](https://arxiv.org/pdf/1903.05698); [arXiv 1503.05829](https://arxiv.org/pdf/1503.05829) | Probabilistic attack and corrupted-report models | No learned critics, no abstention |

### 3.5 Fault detection and isolation (parity space, observer banks)

| Paper | Best part | Gap |
|---|---|---|
| **Chow & Willsky**, TAC 1984; Gertler 1998 | State-decoupled parity residuals: **the control-theory syndrome** | Linear, hand-derived relations |
| **Kalman innovation tests**: χ² test (Mehra & Peschon 1971); GLR (Willsky & Jones 1976) | A correct Kalman model has white innovations, so a fault shows as surprise | One filter over all sensors flags *any* surprise, including real changes |
| **Observer banks**: DOS (Clark 1978), one filter per sensor; GOS (Frank 1990), one filter per "all sensors but one"; GOS with particle filters ([IFAC 2005](https://skoge.folk.ntnu.no/prost/proceedings/ifac2005/Fullpapers/01438.pdf)); with unknown-input observers ([aircraft, 2008](https://emerald.com/insight/content/doi/10.1108/00022660810899919/full/html)) | **Prior art for leave-one-sensor-out isolation** | Linear or hand-modelled; no task latent, no learned parity, no rates |
| Triplex / TMR hardware redundancy (avionics) | Two sensors detect, three outvote | Hardware voting, no statistics |
| **Dunia, Qin, Edgar, McAvoy**, AIChE J. 1996 (PCA sensor validity index) | Reconstruction-based faulty-sensor identification; the TEP standard | Linear PCA; process and sensor faults smear in contribution plots |
| Deep Koopman parity ([IET CTA 2023](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/cth2.12366); [CEP 2023](https://www.sciencedirect.com/science/article/abs/pii/S0967066123003131)) | Learned lifting + parity space from normal data | One plant, no task latent, no rates |
| **Cross-modal reconstruction FD**, [arXiv 2609.16314](https://arxiv.org/abs/2609.16314) | Reconstruct each modality from the others; adaptive thresholds | Regime shifts break the learned relations (false alarms, as the authors note); no isolation guarantee |

### 3.6 Self-supervised multimodal learning (the critic's toolbox)

| Paper | Best part | Gap |
|---|---|---|
| **COCOA**, [arXiv 2208.00467](https://arxiv.org/pdf/2208.00467); **FOCAL**, [arXiv 2310.20071](https://arxiv.org/abs/2310.20071) | Cross-modal contrastive objectives for sensor time series; shared vs private latent spaces | The critic is thrown away after pre-training |
| SyncNet (Chung & Zisserman 2016); audio-visual synchronisation (Owens & Efros 2018) | A critic trained on aligned vs shifted pairs detects desynchronisation | Not used for fault isolation |
| NCE (Gutmann & Hyvärinen 2010) | A logistic critic between joint and product samples estimates PMI | Not connected to FDI |

### 3.7 Sequential, anytime-valid testing

| Paper | Best part | Gap |
|---|---|---|
| **E-detectors** ([arXiv 2203.03532](https://arxiv.org/abs/2203.03532)); universality ([arXiv 2608.12660](https://arxiv.org/pdf/2608.12660)); SAVI survey ([arXiv 2210.01948](https://arxiv.org/pdf/2210.01948)) | Nonparametric change detection with ARL control at threshold log(1/α) | Detect *any* change, so they cannot separate sensor from world |
| Lorden 1971; Pollak 1987; Lai 1998; Vovk (conformal test martingales) | CUSUM/SR optimality, delay ≈ h/KL, distribution-free martingales | Single stream |

### 3.8 Selective prediction and deferral

| Paper | Best part | Gap |
|---|---|---|
| **Learn-then-Test**, [AoAS 2025](https://arxiv.org/abs/2110.01052) | Multi-risk, finite-sample control | Needs exchangeability; silent on cause |
| Online selective conformal ([arXiv 2508.10336](https://arxiv.org/abs/2508.10336v2)) | Online coverage / FCR | Not cause-aware |
| **aSAGA**, [J. Sleep Res. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12069739/) | Human-in-the-loop flagging of ambiguous epochs | Cannot say "electrode off" vs "real transition" |
| Noisy TTA: SoTTA, [AdaND](https://arxiv.org/html/2502.14604v2), [MoTTA](https://ojs.aaai.org/index.php/AAAI/article/view/33179/35334) | Filter noisy samples before adapting | Per-sample, no channels |

### 3.9 A cross-field instance: satellite land-cover monitoring

**CCDC** (Zhu & Woodcock 2014, [abstract](https://modis.gsfc.nasa.gov/sci_team/pubs/abstract.php?id=10221)) already fits the dictionary:
- cloud masks are erasures;
- a change is confirmed only after three consecutive exceedances (configurable), which is time-only decoding and therefore under T2's wall;
- fusing cloud-immune SAR (Sentinel-1) with optical (Sentinel-2) would add space diversity.

This is discussion and future work only.

### 3.10 Who fixes whose gap

| Gap | From | Fixed by | How |
|---|---|---|---|
| Persistence is the only way to separate fault from change | 3.1, CCDC | Syndrome (T3a) | Agreement given the state is unaffected by world changes |
| Regime shifts trigger false fault alarms | 3.5 (cross-modal reconstruction) | Latent-state predictive (P5) | Consistency is judged *given the state* |
| Fault models must be known or labelled | 3.3 | Contrastive critic on clean data | Misaligned windows are free mimic faults |
| Linear, hand-modelled parity and observer banks | 3.5 | Learned critic (P5) + Kalman syndrome where a model exists (E2b) | Nonlinear parity with a proven meaning; exact Kalman parity for smooth physics |
| One innovation test flags every surprise | 3.5 (χ² / GLR) | Leave-one-channel-out innovations | The null is "channel m agrees with the others", not "nothing changed" |
| Worst-case 2s+1 redundancy | 3.4 | Quality flags + syndrome alarms → erasures | A flagged fault costs one channel, not two (T1) |
| No temporal memory | 3.2 | HMM / Kalman decoders (E6) | Time diversity for the state |
| The critic is discarded after pre-training | 3.6 | ERASE v3 | The critic becomes the test statistic |
| Change detectors cannot tell sensor from world | 3.7 | Leave-one-channel-out e-processes | Per-channel nulls |
| Deferral without a cause | 3.8 | Four-way decision (E7) | The ladder rungs give the deferral categories |

---

## 4. Novelty: what others did first, and what is ours

> **In plain words.** We say openly what others did first: the coding view (2005), consistency checks in control engineering (1970s–1990s), and contrastive learning (2016 onward). What is ours:
> - the proof that a contrastive critic *is* the consistency check;
> - the exact ladder with speeds;
> - doing it without fault labels;
> - showing one law of detection speed across four fields.

### 4.1 Prior art vs our delta

| Claim | Closest prior art | Already known | Our delta |
|---|---|---|---|
| Coding view of faulty-sensor fusion | DCFECC; Mishra et al.; Diggavi & Tabuada | ECC fusion of decisions; coding reading of sparse observability | Probabilistic, learned channels, space × time; quality *and* syndromes as erasure sources; abstaining decoder |
| Leave-one-sensor-out isolation | DOS/GOS observer banks; triplex voting | Linear observer banks; hardware voting | Nonlinear learned parity with a proven optimal form (P5); exact rates (T3d); task-latent decoding with abstention |
| State-decoupled residuals | Chow & Willsky; Dunia & Qin; deep Koopman parity | Linear / lifted-linear parity | Learned critic = PMI; no fault labels |
| Cross-modal consistency | arXiv 2609.16314 | Reconstruction residuals | Change-blind by construction (T3a); isolation thresholds (T3c); rates (T3d) |
| Contrastive critics | COCOA, FOCAL, SyncNet, NCE | Critic ≈ PMI; representation learning | The critic *is* the syndrome; its Lautum rate predicts delay before any fault is seen |
| Sequential detection | Lorden; Pollak; Lai; e-detectors | Delay ≈ h/KL; anytime-valid ARL | Per-channel nulls separate sensor from world; KL specialises to Lautum information |
| Selective prediction | LTT, conformal, aSAGA | Whether to abstain | *Why*: a four-way decision with two guarantees |

### 4.2 What we will not claim

- "First coding view of sensor fusion": DCFECC was first.
- "First leave-one-out sensor isolation": observer banks were first.
- "M ≥ 3 isolates is new": triplex redundancy already knows it. Our contribution is the statistical form with rates.
- "T1 is deep": it is elementary repetition-code decoding.
- Any real-data superiority before the gates in §13 pass.

### 4.3 The conditions for novelty 7.5

The design supports **7/10** today. It reaches **7.5** only if all three of these land; each is tested by a named experiment:
1. **T3 holds for Markov (persistent) states**, not only i.i.d. states: proof plus experiment X1.
2. **The delay law holds on real data in its slope form:** detection delay grows with the alarm threshold h at rate 1 / L̂, with fitted slope × L̂ in [0.8, 1.2], on at least three of the four datasets (X10). The level h / L̂ alone is not the test: X1 showed that persistent states add a constant offset (Lai's h/L + O(1)). This criterion was revised after X1 and before any real-data run.
3. **Label-free beats the closest learned competitor on fault types never seen in training**, i.e. cross-modal reconstruction FD, on CinC and PAMAP2 (X4).

**Falls back to 6.5 if:** (2) fails.

---

## 5. Method: ERASE v3

> **In plain words.**
> - **E1:** each sensor makes its own guess.
> - **E2:** a small neural network scores whether each sensor agrees with the others. **E2b:** for smooth physical signals such as heartbeat timing, a Kalman filter does the same job exactly.
> - **E3:** a running suspicion score turns disagreement into alarms, with a guaranteed low false-alarm rate.
> - **E4–E5:** suspicious sensors get less say.
> - **E6:** a filter over time tracks the state.
> - **E7:** we answer, or say "sensor m is broken", "the sensors disagree but we cannot tell which one", or "the state itself is unclear".

### 5.1 Pipeline

```
x_t^1..x_t^M ──► per-channel heads ──► soft symbols s_t^m(k)                                      [E1]
     │                                        │
     ├──► contrastive critic T_φ(x^m, x^-m) ──┴──► agreement scores σ_t^m (learned + model-based)  [E2]
     ├──► Kalman filter on physical latent u_t ──► leave-one-channel-out innovations σ_t^{m,K}     [E2b]
     │                                                   ▼
     │                         per-channel e-processes, CUSUM Γ_t^m  (false-alarm time ≥ e^h)      [E3]
     │                                                   ▼
     └──► exogenous quality φ_exo (optional) ──►  erasure prior π_t^m = g(Γ_t^m, φ_exo, φ_endo)    [E4]
                                                         ▼
                 contaminated pooling   e_t(k) = Π_m [(1−π_t^m) s_t^m(k) + π_t^m]^{ω_m}             [E5]
                                                         ▼
          time decoder: HMM/HSMM for categories; robust Kalman for continuous targets               [E6]
                                                         ▼
     EMIT ẑ_t | DEFER-SENSOR(m*) | DEFER-INCONSISTENT | DEFER-AMBIGUOUS   (LTT + ARL guarantees)   [E7]
```

### 5.2 Blocks

| Block | Rule | Source | Purpose |
|---|---|---|---|
| **E1** Soft symbols | p̃ = softmax(β_m · logit); s_t^m(k) = p̃(k)/ν_k, normalised so Σ_k ν_k s = 1 (ν = class prior) | hybrid HMM/ANN (Bourlard & Morgan 1994); temperature scaling (Guo et al. 2017) | Any backbone plugs into an exact filter; corrects class imbalance |
| **E2** Learned syndrome | Binary logistic critic T_φ(x^m, x^j). Positives are time-aligned windows; negatives take channel m from the same subject ≥ Δ away. Encoder per modality: 1D-CNN, 4 conv blocks (kernel 7; 32-64-64-128 channels; stride 2; GroupNorm; GELU), then **flatten + linear to 128-d (keeps timing; revised in X2, see below)**. Bilinear head. Trained with random partner dropout, then scored **pairwise** (m against each partner j alone); per channel the **minimum over partners** is used (revised in X2). With k negatives per positive, PMI = logit + log k | NCE; SyncNet-style misalignment | The parity check, learned from clean data only. **Not InfoNCE**: its additive offset f(x^{−m}) breaks e-value normalisation |
| **E2** Model-based syndrome | σ_t^{m,z} = log Σ_k b̃_t^{−m}(k) s_t^m(k), with b̃^{−m} the filter's predictive without channel m at t | ERASE v2 attribution term | Free; exact under A1 |
| **E2b** Kalman syndrome | A Kalman filter tracks a smooth physical latent u_t (RR interval and pulse transit time on CinC; step cadence on PAMAP2; a linear plant model on TEP). σ_t^{m,K} = log N(y_t^m; ŷ_{t\|−m}, S_{t\|−m}) − log N(y_t^m; ŷ_{t\|own}, S_{t\|own}), comparing the prediction from all past data plus the other channels now with channel m's own-past prediction | Kalman 1960; innovation tests; GOS observer bank | **Exact e-values under temporal dependence** (T3a needs the exact predictive given the past; Part C3) |
| **E3** Sequential test | **Model-based:** e_t^m = exp(−σ_t^m), exact under the model; σ uses the **own-past alternative** (plan T3; change-blind). **Learned:** conformal p-value against the clean validation subject, Mondrian by the state the other sensors indicate, ties randomised, calibrator κ p^{κ−1} (κ = 0.5), then **tempered by the effective-sample-size factor (1−ρ)/(1+ρ)** of the clean validation stream (revised in X2). CUSUM Γ_t^m = max(0, Γ_{t−1}^m + log e_t^m), **restarted after each alarm** | Lorden; Pollak; e-detectors; Vovk | Anytime-valid sensor alarms that ignore world changes |
| **E4** Erasure prior | **Shiryaev posterior of a two-state burst chain** per channel (α = P(clean→faulty), β = P(faulty→clean) per step), whose emission likelihood ratio is the syndrome e-value times the quality ratio; the other channels are discounted by everything observed about them at t. Exogenous flags (NaN, flatline, clipping) by noisy-OR. Label-free: α, β fixed a priori (α = 0.01, β = 0.05 on real data). *(The earlier label-free rule sigmoid(Γ − h) was wrong; X2.)* | SensorFault-Bench, QMF, TMC | Exogenous checks cover codeword errors, M = 1, and isolation at M = 2 |
| **E5** Pooling | e_t(k) = Π_m [(1−π)s + π]^{ω_m}, ω_m ∈ (0,1]; optional common-mode term | Huber; WoLF; covariance intersection | Corrects short faults per step (T1, T4); no double counting (P8) |
| **E6** Time decoder | **Categories:** b_t ∝ e_t ⊙ Aᵀb_{t−1}; HSMM for sleep; change posterior. **Continuous targets** (HR, process variables): Kalman update with measurement variance R_m / w_t^m, where w_t^m = 1 − P(c_t^m = 1 \| ·) | BONE, BeliefPPG; WoLF; *the old BRD idea (quality-scaled R), now with a principled weight* | Time diversity for the state |
| **E7** Decision | EMIT if max b_t ≥ τ₁. Otherwise: DEFER-SENSOR(m*) if exactly one channel has π^m ≥ 0.5 (and M ≥ 3); DEFER-INCONSISTENT if a suspicion cannot be isolated (M = 2, or two or more channels); else DEFER-AMBIGUOUS. τ₁ from LTT; alarms (Γ ≥ h) carry the ARL target | LTT; e-detectors; aSAGA | The deferral categories are the ladder's rungs |

### 5.3 Where the Kalman filter lives (and why it came back)

> **In plain words.** An HMM and a Kalman filter are the same idea, predict then correct, for two kinds of hidden quantity:
> - an HMM tracks a **category** (walking or sitting);
> - a Kalman filter tracks a **smoothly moving number** (the delay between heartbeat and pulse).
>
> v3 needs both. The categories are what we report; the smooth numbers are what the sensors share physically. A sensor that stops sharing them is broken.

The Kalman filter was dropped from the main method in the first v3 draft, and that was a mistake. It has four roles:
1. **E2b, the exact physical parity check.** T3a's guarantee requires the exact prediction of channel m given the whole past. When the shared physical latent is smooth, that prediction is a Kalman filter.
   - Part C3: at smoothness φ = 0.99 the Kalman syndrome has about twice the false-alarm safety margin (ARL 1865 vs 862) and is about 19% faster (delay 13.0 vs 16.1) than a test that ignores the past. An independent random stream (`--c3`) gives the same picture: 1864 vs 937, and 12.7 vs 15.5.
   - At φ = 0 the two are identical, as theory predicts.
2. **E6, the decoder for continuous targets.** Heart rate (PPG-DaLiA stretch) and TEP process variables. The update down-weights a channel by its posterior fault probability. This is where your original BRD idea (quality-scaled measurement noise) survives, with a weight that now has a meaning.
3. **Learned gain (optional).** KalmanNet / Adaptive KalmanNet (PDFs in `papers/`) learn the gain when the noise statistics of u_t drift. They appear as one ablation row, not as a core component.
4. **Baselines.** χ² innovation test on the fused stream; a GOS bank of leave-one-out Kalman filters (classical isolation); WoLF robust Kalman (continuous targets).

If the physical latent's dynamics depend on the task state (cadence differs between walking and running), the exact model is a switching linear dynamical system, and IMM (Blom & Bar-Shalom 1988) is the standard approximation. The default keeps u ⟂ z, with IMM as an extension.

### 5.4 Space and time divide the work

- **Short faults** (shorter than about h / L_m steps) are corrected per step by pooling when M ≥ 3 (T1, T4).
- **Long faults** are detected and isolated by the CUSUM, then erased (T3).
- **Codeword errors** fall to exogenous quality and the time prior (T2, T3b).

### 5.5 Cost

- **Model-based path:** filter + model-based and Kalman syndromes: O(K² + MK + M·d_u³) per step, microseconds on CPU.
- **Critic:** M forward passes of about a 150k-parameter CNN per window, milliseconds on CPU.
- **Learned parameters:** β_m, ω_m, A, the critic φ, the Kalman noise variances (fitted on clean training data), and in supervised mode the logistic π-model.

---

## 6. Theory

> **In plain words.** The theory answers four questions exactly:
> - **How many sensors do you need?** Two to notice a problem, three to name the broken one.
> - **How fast can you notice?** It depends on how much the sensors share, and we can measure that from clean data.
> - **What can never be noticed?** All sensors wrong in the same way.
> - **When is one sensor hopeless?** When its fault looks exactly like a real change.

### 6.1 Results

| ID | Statement (short) | Status | Checked by |
|---|---|---|---|
| **T1** | Errors and erasures: correctable iff 2e + s < M | proved (elementary) | Part A, 34/34 cells |
| **T2** | Single-channel wall: advantage ≤ TV of the joint law of (quality, observations) | proved | Part B |
| **T3** | Syndrome ladder: (a) change-blind validity, under any dependence, if the predictive is exact; (b) codeword errors undetectable; (c) M = 2 cannot isolate (only the onset break gives weak evidence), M ≥ 3 can; (d) delay = h / L + C, slope 1/L, tight | (a)–(c) and (d)-i.i.d. sketched; (d)-Markov confirmed numerically (slope form), proof to write | Parts C, C2, C3, C4; X1 |
| **T4** | Soft errors and erasures: concentration iff Σ_clean KL_m > Σ_E Λ(π_m) | route only | — |
| **P5** | The Bayes-optimal aligned-vs-misaligned critic equals the syndrome (PMI); corollaries (i)–(iv) | proved | Part C2 |
| **P6** | Fuse-then-filter is insufficient unless π ≡ 0; gating a fused stream turns one flag into M erasures | proved | Part A |
| **P7** | Bounded influence: \|Δ log-odds\| ≤ ω_m Λ(π_m), Λ(π) = log(1 + (1−π)/(π ν_min)) | proved | — |
| **P8** | No double counting when Σω = 1 | proved | — |
| **P9** | LTT selective risk ≤ ε with probability ≥ 1−δ; sensor alarms with ARL ≥ e^h | proved / conditional | X12 |

### 6.2 Statements

**T1.** Take one step with M channels: s flagged, and e silent errors among the n = M − s unflagged. The plurality-with-margin decoder is correct if e ≤ t, abstains if t < e < n − t, and can miscorrect beyond that, with 2t < n. The correctable region is 2e + s < M. The s = 0 case is the 2s+1 rule of secure estimation.

**T2 (A2-robust form).** Let M = 1, with H_chg a real a → b change and H_cor a mimic burst of length L. For any causal decoder and any lag j < L:
P_cor(say b) + P_chg(miss b) ≥ 1 − TV(𝓛_chg(q, o)_{s:s+j}, 𝓛_cor(q, o)_{s:s+j}).
Under A2 this reduces to the TV of the quality laws, and with uninformative quality, E[delay] ≥ (1−ε)L.

**T3 (syndrome ladder).** The syndrome of channel m is

σ_t^m = log p(o_t^m | o_t^{−m}, F_{t−1}) − log p(o_t^m | F_{t−1}^m),

i.e. the clean predictive given the other channels, against an independent-mimic alternative that knows only channel m's own past.
- **(a)** Under H0^m, e_t = exp(−σ_t^m) has conditional mean 1 *for any law of the state path*, because the path is integrated out of the predictive. Hence CUSUM has ARL ≥ e^h (proof in §6.3, no independence needed). Persistence is never needed to tell a fault from a change.
- **(b)** A persistent fault with joint law Q_E is detectable at a positive rate iff D_E = inf_{P clean} KL(Q_E ‖ P) > 0. A consistent all-channel mimic has D_E = 0, so it is undetectable by any statistic of the data.
- **(c)** With M = 2 and independent-mimic faults, the two single-fault laws *after onset* coincide, so no test isolates from the faulty stream itself. With i.i.d. states, σ¹ ≡ σ² (PMI is symmetric) and every alarm is a tie. *Refinement (X1):* with persistent states and a clean shared history before the fault, the clean channel continues that history while the faulty one breaks from it at onset. This gives weak isolating evidence (up to 0.68 in X1), never reliable isolation. With M ≥ 3 and informative channels, single faults are isolable (0.94–1.00 in X1).
- **(d)** For i.i.d. states, delay = (h / L_m)(1 + o(1)), with L_m = KL(P^m ⊗ P^{−m} ‖ P^{m,−m}) (Lautum). By Lai (1998), no detector with ARL ≥ e^h is faster to first order. *For persistent (Markov) states:* delay = h / L_cond + C + o(1), with L_cond the conditional Lautum rate.
  - The offset C does not depend on h. It grows with state persistence (X1: about 17, 5, 2 and 0 steps at ρ = 0.01, 0.05, 0.2 and i.i.d.), because a mimic often shows the true state and gives no task-level evidence until the two disagree.
  - **The testable law is therefore the slope:** d(delay)/dh = 1 / L_cond. X1 gives slope × L_cond = 0.85–1.16 over 24 settings.

**P5.** Train a balanced binary classifier on aligned tuples (o^m, o^{−m}) vs tuples with o^m drawn from an independent time. Its Bayes-optimal logit is σ^m; under A1 it equals log Σ_k P(z=k | o^{−m}) s^m(k). Corollaries:
- (i) clean data suffice;
- (ii) the raw critic does not need A1;
- (iii) physical redundancy dominates task redundancy (data processing), so L^raw ≥ L^z;
- (iv) L_m = E_neg[−T*] and I = E_pos[T*] can be estimated from clean data, so the delay h / L̂_m is **predicted before any fault is seen**.

**T4.** Each corrupted channel's per-step influence is capped at ω_m Λ(π_m) (P7). The posterior concentrates iff Σ_clean KL_m(a‖b) > Σ_E Λ(π_m), with delay ≈ log(1/ε) / (Σ_clean KL − Σ_E Λ).

### 6.3 Proof sketches and open routes

- **T3a.** Under H0^m, E[e_t | F_{t−1}, o_t^{−m}] = ∫ p(o | F_{t−1}^m) do = 1.
  1. Define the Shiryaev–Roberts statistic R_t = (R_{t−1} + 1)e_t. Then E[R_t | F_{t−1}] = R_{t−1} + 1, so R_t − t is a martingale.
  2. Optional stopping at τ = inf{R_t ≥ e^h} gives E[τ] = E[R_τ] ≥ e^h (Pollak's argument).
  3. CUSUM's statistic is the log of a max over start times, which is at most the log of the SR sum. So CUSUM alarms no earlier than SR, and its ARL ≥ e^h.

  **This needs only an exact predictive, not independence.** That is why E2b uses a Kalman filter when u_t is smooth: a test that ignores the past (the "static" syndrome) does not have conditional mean 1, and Part C3 shows it losing half its safety margin.

  *Caveat:* validity is with respect to the model's law of the state path, and on real data the model is misspecified. X12 measures the real false-alarm rate.
- **T3b.** Chernoff–Stein against a composite null. A consistent mimic driven by a path with the clean dynamics lies inside the null set.
- **T3c.** For M = 2, Q_1 = Q_2 = P¹ ⊗ P², so Le Cam gives isolation error ≥ ½. For M ≥ 3, Q_m ≠ Q_{m'}.
- **T3d.** i.i.d. increments with mean L_m: achievability from Lorden, converse from Lai. **Markov states, still to write:** the Lai (1998) r-quick conditions on the normalised log-likelihood ratio give delay = h / L_cond + O(1). The proof should also bound the O(1) term by the expected time until the mimic first disagrees with the true state. X1 already confirms the slope form numerically; the written proof must match it.
- **P5.** Balanced logistic loss gives logit = log density ratio; then apply A1 and Bayes' rule.
- **T4.** Log-likelihood-ratio sum, capped by P7, plus Azuma–Hoeffding on the clean part.

### 6.4 Numerical checks (`python caf/phase.py`, about 110 s, numpy only; saved output in `caf/results/phase_output.txt`)

**Part A (T1).** All 34 (M, e, s) cells with M ∈ {2, 3, 5} match.

| M | e | s | prediction | ERASE acc | abstain | wrong-emit | PoE acc | gated-fused acc |
|---|---|---|---|---|---|---|---|---|
| 3 | 1 | 0 | correctable | .996 | .018 | .001 | .949 | .949 |
| 3 | 0 | 2 | correctable | .993 | .026 | .001 | .054 | .250 (abstains 100%) |
| 3 | 1 | 1 | boundary | .151 | **.986** | .007 | .050 | .250 |
| 5 | 1 | 2 | correctable | .995 | .016 | .001 | .104 | .250 |
| 5 | 2 | 1 | boundary | .261 | **.969** | .016 | .101 | .250 |
| 5 | 3 | 0 | beyond | .008 | .024 | .974 | .102 | .102 |

**Part B (T2).** Best advantage is 1 − miss − false-accept over each filter family's settings.

| M | κ (quality informativeness) | lag | TV bound | best ERASE | best EMA |
|---|---|---|---|---|---|
| 1 | 0 | 0 / 2 / 5 | 0 / 0 / 0 | .002 / .000 / .001 | .001 / .001 / .001 |
| 1 | 2 | 0 / 2 / 5 | .683 / .917 / .986 | .668 / .870 / .951 | ≈ 0 |
| 3 | 0 | 0 / 2 / 5 | 0 / 0 / 0 | **1.000** | .954 / 1 / 1 |

**Part C (T3), no quality signal.**
- **Setup:** the state is redrawn **every step**, so the world changes about 75% of the time. h = log 100, so ARL must be ≥ 100.
- **Columns:** "ARL" is the time to the first false alarm on clean data, capped at 3000 steps, so it is a lower bound. "isolate" is the fraction of runs where the faulty channel alarms first, with no tie.

| M | signal a | MI | Lautum L | ARL ch0 / any | delay | h / L | isolate | tie | codeword alarm rate (vs H0) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.0 | .080 | .084 | 1595 / 1595 | 49.7 | 54.7 | **.000** | **1.000** | .774 (.767) |
| 3 | 1.0 | .139 | .155 | 1212 / 484 | 27.6 | 29.7 | .878 | .031 | .998 (.999) |
| 5 | 1.0 | .221 | .259 | 957 / 212 | 17.5 | 17.8 | .933 | .005 | 1.000 (1.000) |
| 2 | 2.0 | .610 | 1.012 | 679 / 679 | 5.4 | 4.6 | **.000** | **1.000** | .989 (.991) |
| 3 | 2.0 | .813 | 1.623 | 662 / 237 | 3.7 | 2.8 | .844 | .119 | 1.000 (1.000) |
| 5 | 2.0 | .904 | 2.009 | 675 / 143 | 3.1 | 2.3 | .968 | .018 | 1.000 (1.000) |

Reading the table:
- **(a)** ARL ≥ 100 everywhere, although the world changes 75% of the time.
- **(b)** The consistent fault is "detected" exactly as often as false alarms on clean data, i.e. it is undetectable.
- **(c)** With M = 2 the tie rate is exactly 1.000; M ≥ 3 isolates at .84–.97.
- **(d)** Delay is within 0.9–1.3× of h / L.

**Part C2 (P5-iii).** M = 3, a = 1. The channels also share a physical latent u_t, which the class posteriors cannot see.

| Syndrome | Lautum L | delay | h / L | isolate | ARL ch0 |
|---|---|---|---|---|---|
| task latent only (z) | 0.156 | 27.6 | 29.6 | .872 | 1191 |
| task + physical latent (z, u) | **1.980** | **4.1** | 2.3 | .799 | 1014 |

Checking agreement on the physical common cause raises the rate **12.7×** and cuts the delay **6.7×**.

**Part C3 (why the Kalman filter is needed).** M = 3. The shared physical latent is AR(1) with smoothness φ. "Static" compares channels at the same time only; "Kalman" is the leave-one-channel-out Kalman syndrome (E2b).

| φ (smoothness) | static ARL | static delay | Kalman ARL | Kalman delay |
|---|---|---|---|---|
| 0.00 | 1175 | 4.5 | 1175 | 4.5 |
| 0.90 | 968 | 7.4 | 1275 | 6.9 |
| 0.99 | 862 | 16.1 | **1865** | **13.0** |

These numbers come from the full run. `python caf/phase.py --c3` uses an independent random stream and gives 1145 / 4.5, 962 / 7.5 vs 1291 / 6.9, and 937 / 15.5 vs 1864 / 12.7: the same pattern.

Reading the table:
- At φ = 0 the two are identical, because the Kalman predictive reduces to the static one.
- As signals get smoother, the static test loses safety margin (it is no longer an exact e-process) and speed. The Kalman test stays exact and is 7–19% faster.
- Both slow down with smoothness. A smooth mimic path stays close to the true path for long stretches, so consecutive looks carry less new evidence. **Consequence for X10:** the real-data delay law must use the *conditional* (temporal) Lautum rate, not the i.i.d. one.

**Part C4 (T3 with persistent states; full sweep in X1).**
- **Setup:** states switch with probability ρ per step; the exact predictive comes from forward filters; CUSUM is reset at fault onset (worst-case delay).
- **Settings:** M ∈ {2, 3, 5} × a ∈ {1, 2} × ρ ∈ {0.01, 0.05, 0.2, 0.75} × h ∈ {log 20, log 100, log 1000}.
- **Results:**
  - false-alarm time ≥ e^h in all 72 settings;
  - codeword faults invisible (mean alarm difference +0.001);
  - isolation 0.94–1.00 at M ≥ 3;
  - delay = h / L_cond + C with slope × L_cond = 0.85–1.16; C ≈ 17 / 5 / 2 / 0 steps for ρ = 0.01 / 0.05 / 0.2 / i.i.d.
- **Details:** the X1 status block in §10 and `caf/results/x01/summary.txt`.
- **Figures:** `caf/results/x01/fig_phase`, `fig_wall`, `fig_ladder`, `fig_delay_law` (PNG + PDF).

**System level (`python caf/synth.py`, about 13 s, v2 pipeline).**
- **S1, corrupted-changing:** ERASE v2 .831; old BRD .507; gated fused HMM .318; HMM on fused .693; oracle .905.
- **S3 (M = 1):** every method, including the oracle, scores .08–.12. This is T2 observed.
- **S4 (common-mode):** ERASE drops to .599 on corrupted-stable. This is T3b observed.

**Caveat.** Every synthetic generator satisfies the model it tests. These runs check the mathematics, not real-world gains.

---

## 7. Datasets from four fields

> **In plain words.** Four real datasets from four fields, each chosen to test a specific claim:
> - **PAMAP2 (wearables):** three motion sensors on the body that lose packets naturally.
> - **CinC 2015 (hospital ICU):** alarms that experts labelled real or false. This is the core question with real answers.
> - **Tennessee Eastman (chemical plant):** real plant faults versus broken gauges.
> - **Sleep-EDF (sleep lab):** where body movement breaks all channels at once, the case our theory says cannot be detected.

### 7.1 Sensor primer (what each dataset measures)

- **PAMAP2.**
  - Three IMUs (wrist, chest, ankle) at 100 Hz, each with a 3-axis accelerometer, gyroscope and magnetometer, plus a heart-rate monitor at about 9 Hz.
  - Wireless links drop packets, which shows up as missing values: natural erasures.
  - While walking, all three IMUs feel the same step rhythm (cadence): a physical common cause.
- **CinC 2015.**
  - ICU monitor waveforms at 250 Hz: two ECG leads plus arterial blood pressure (ABP) and/or a finger pulse (PPG). Check availability per record.
  - Each heartbeat produces an ECG R-peak followed, about 0.1–0.4 s later, by a pulse in ABP/PPG. That delay is the pulse transit time (PTT, from memory; verify the range).
  - A loose ECG electrode looks like "no heartbeat", but the pulse continues. A real cardiac arrest stops both.
  - The two ECG leads share electrodes, so they are *not* independent witnesses. The pulse channels are.
- **Tennessee Eastman.**
  - A simulated chemical plant with 52 variables sampled every 3 minutes: flows, temperatures, pressures, levels, valve positions, and composition analysers that update every 6–15 minutes (sample-and-hold). Confirm against the dataset description.
  - Physics (mass and energy balances) links the units: a real process fault propagates consistently, a gauge fault does not.
- **Sleep-EDF.**
  - Two EEG channels (Fpz-Cz, Pz-Oz) and one EOG channel at 100 Hz, scored in 30-s epochs into five stages.
  - Eye movements appear in both the EOG and the frontal EEG (a physical link).
  - Body movement corrupts all head channels at once (common-mode).

### 7.2 Datasets

| # | Field | Dataset | Channels (M) | Latent state | Real change | Corruption | Tests | Priority |
|---|---|---|---|---|---|---|---|---|
| D0 | — | Synthetic (`caf/`) | 1–5 | K-class, i.i.d. or Markov | every switch | mimic, codeword, bursts, common-mode | T1–T4, P5 exactly | must |
| D1 | Wearables | **PAMAP2** (UCI; Reiss & Stricker 2012) | 3 IMUs (+HR) | 12 protocol activities | activity transitions | **natural dropouts** + injected silent faults | main dataset; T3 at M = 3; cadence (physical) parity | **must (main)** |
| D2 | Critical care | **PhysioNet/CinC 2015** ([data](https://physionet.org/content/challenge-2015/); [overview](https://pmc.ncbi.nlm.nih.gov/articles/PMC4910643)) | 2 ECG + ABP and/or PPG | rhythm; alarm true/false | **true** asystole, extreme brady/tachycardia, VT, VF | **natural artifacts / lead-off**, expert labels | **headline**; beat-level parity; ladder on real clinical data | **must (headline)** |
| D3 | Process control | **Tennessee Eastman**, Rieth et al. 2017 (Harvard Dataverse, DOI 10.7910/DVN/6C3JR1) | 52 variables in M = 5–6 unit groups | normal + 20 process faults | **process fault onset** | **injected sensor faults** (A2 holds by construction) | T3 at M = 5–6; process vs sensor fault | should |
| D4 | Sleep medicine | **Sleep-EDF-20** (PhysioNet; Kemp et al. 2000) | Fpz-Cz, Pz-Oz, EOG | 5 stages | stage transitions | channel-local artifacts + **natural common-mode movement** ("Movement time" epochs) | T3b limit; DEFER-SENSOR case study | should |
| — | ECG noise source | **MIT-BIH Noise Stress Test DB** ([PhysioNet](https://physionet.org/content/nstdb/), ODC-By) | — | — | — | real electrode-motion (`em`), muscle (`ma`) and baseline-wander (`bw`) recordings to inject into CinC | realistic unseen faults (X4) | must (with D2) |
| S1 | Wearable PPG | PPG-DaLiA | wrist PPG + accelerometer | HR (continuous) | exercise onset | motion artifacts | A2-violated T2; robust Kalman decoder (X14) | stretch |
| S2 | Remote sensing | Sentinel-1 + Sentinel-2 | 2 | land cover | land change | clouds, haze | discussion (§3.9) | future |

**Dataset notes and flags.**
- **CinC 2015:**
  - 1,250 alarms in total, of which 750 are public with labels.
  - The challenge score weights a suppressed true alarm 5×.
  - [FLAG] Patient grouping is unconfirmed. If several alarms come from one patient, random CV leaks; check in X0.
- **TEP:** use 50 runs per fault for training and 50 for test. The fault onset sample is fixed per split; confirm it in the file description.
- **Sleep-EDF:** check how many "Movement time" epochs exist before relying on them (X0).
- **Cut:** OPPORTUNITY, WESAD, E-DAIC, MELD, S&P 500 (except an intro teaser).

### 7.3 Which dataset tests which claim

| Claim | D0 | D1 PAMAP2 | D2 CinC | D3 TEP | D4 Sleep |
|---|---|---|---|---|---|
| T1: 2e + s < M | ✓ | ✓ (M = 3) | — | ✓ (M = 5–6) | ✓ (M = 3) |
| T2: single-channel wall | ✓ | single-IMU ablation | single-lead ablation | — | single-channel ablation |
| T3a: change-blind ARL | ✓ | ✓ | ✓ | ✓ | ✓ |
| T3b: codeword limit | ✓ | — | — | — | ✓ (movement) |
| T3c: isolation M = 2 vs ≥ 3 | ✓ | ✓ (subsets) | ✓ (one vs two pulse channels) | ✓ | ✓ |
| T3d: delay ≈ h / L̂ | ✓ | ✓ | ✓ | ✓ | ✓ |
| P5-iii: physical > task parity | ✓ (C2) | ✓ (cadence) | ✓ (beats, PTT) | ✓ (mass balance) | ✓ (eye movements) |
| Kalman syndrome exact under dependence | ✓ (C3) | ✓ (cadence) | ✓ (RR/PTT) | ✓ (GOS) | — |
| Label-free on unseen faults | — | ✓ | ✓ (NSTDB + natural) | ✓ | ✓ |

---

## 8. Baselines

> **In plain words.** We compare against the strongest existing method of every type: fusion, filtering, voting, classical fault detection (including Kalman-filter banks), modern learned fault detection, and robust training. If we only beat weak methods, the result means nothing.

All methods share the same frozen per-channel heads where they apply.

| Group | Methods | Priority |
|---|---|---|
| Static fusion | PoE; QMF (or PDF) | must |
| | TMC; gPoE; MoE average | nice |
| Temporal | HMM on fused; quality-gated fused HMM (WoLF-style = old BRD) | must |
| Kalman / FDI classics | χ² innovation test on the fused stream; **GOS bank of leave-one-out Kalman filters**; robust Kalman (WoLF) for continuous targets | must (GOS on D2 and D3) |
| Byzantine / vote | L-of-M voting over per-channel HMMs; median | must |
| Learned FDI | Cross-modal reconstruction residual with adaptive threshold (2609.16314-style): **the closest learned competitor** | must |
| | PCA T² / SPE + Dunia–Qin sensor validity index | must on D3 |
| | Deep Koopman parity | nice |
| Change detection | E-detector on the fused stream (detects change, cannot attribute) | must |
| Robust training | Causal GRU/TCN with corruption augmentation + modality dropout | must |
| Domain rules | CinC: beat cross-validation between ECG and pulsatile channels with signal-quality indices, as in the challenge entries | must on D2 |
| Abstention scores (same LTT) | max softmax probability, energy, ensemble entropy, quality-only, PDF Co-Belief | must |

---

## 9. Evaluation protocol

> **In plain words.** We score every method in the same four situations: clean or corrupted, stable or changing. We count how often it is right, how fast it notices faults, how often it raises false alarms, and how well it names the broken sensor. Splits are always by person, so no one appears in both training and testing.

**9.1 Metrics.**
- **Per cell:** accuracy, macro-F1, Cohen's κ (sleep).
- **Changes:** false-freeze rate; change delay.
- **Sensor alarms:** attribution AUROC; isolation accuracy; ARL on clean held-out subjects; detection delay vs h / L̂.
- **Selective prediction:** risk–coverage; selective risk at 90/80/70% matched coverage.
- **Domain-specific:** CinC TPR, TNR and challenge score; TEP detection rate, false-alarm rate and delay.

**9.2 Splits.**
- Subject-wise always: LOSO on PAMAP2, subject folds on Sleep-EDF; CinC per §7.
- The critic and the calibration sets see **clean data only**.
- Injected fault families used at test are never used in training (X4).
- Normalisation statistics come from training subjects only.

**9.3 Statistics.** Subject-level paired bootstrap with 10k resamples; 5 seeds for final numbers (3 during development); Holm correction across datasets for the main comparisons.

**9.4 Falsification criteria (registered before the runs).**
1. **Validity.** If the learned critic's ARL on clean held-out subjects is below e^h / 2 on any dataset, the anytime-valid claim for learned syndromes is withdrawn. The model-based and Kalman versions stay.
2. **Symmetry.** If syndrome-only isolation at M = 2 exceeds chance by more than 0.05, there is a bug: T3c is exact.
3. **Delay law (slope form, revised after X1, before any real data).** If the fitted slope of delay against h, multiplied by L̂_cond, falls outside [0.8, 1.2] on two or more datasets, the unifying figure is dropped and novelty falls to 6.5.
4. **Physical redundancy.** If neither the raw critic nor the Kalman syndrome beats the z-syndrome on CinC, P5-iii has no practical value.
5. **Main gate.** If ERASE v3 does not beat both the gated fused HMM and cross-modal reconstruction FD on corrupted-changing at matched coverage on PAMAP2 and CinC, the empirical claim fails.

---

## 10. Experiments

> **In plain words.** Fifteen experiments (X0–X14), from cheap checks to the main results:
> - **X0–X2** make sure the code and the mathematics are right before touching real data.
> - **X3–X9** test the claims on four real datasets.
> - **X10–X13** turn the results into one law, check every guarantee, and stress-test the method.
> - **X14** is optional.
>
> Each experiment says what we do, why, where the files live, how we do it, what we expect and why, what the result means for the paper, and how long it takes on your computer (one RTX 4060).
>
> **The bottleneck is your time (about 28 working days), not the GPU (about 28 GPU-hours in total).**

### 10.0 Overview

| ID | Experiment | Claim tested | Data | Week | Priority | Days | GPU-h | CPU-h |
|---|---|---|---|---|---|---|---|---|
| X0 | Setup: environment, data, splits, fault injectors, tests | — | all | W1 | must | 2 | 0 | 3 |
| X1 | Theory checks + Markov-state check + theory figures | T1–T3, P5 | D0 | W1 | must | 1.5 | 0 | 0.5 |
| X2 | ERASE v3 on synthetic streams + pipeline test with known answers | system | D0 | W1–W2 | must | 1.5 | 0.5 | 1 |
| X3 | Main 2×2 table on wearables | main gate | D1 | W2 | must | 5 | 6 | 2 |
| X4 | Fault types never seen in training (label-free) | §4.3-3 | D1, D2 | W3 | must | 1 | 0.5 | 1 |
| X5 | The redundancy ladder on real sensors | T1, T3c | D1, D3 | W3, W4 | must | 1 | 0 | 1 |
| X6 | ICU alarms: sensor or world? | headline | D2 | W3 | must | 4 | 5 | 2 |
| X7 | Physical vs task parity; Kalman syndrome | P5-iii, E2b | D2, D1 | W3–W4 | must | 1.5 | 2 | 1 |
| X8 | Process fault vs sensor fault | T3 at M = 5–6 | D3 | W4 | should | 3 | 2 | 3 |
| X9 | The codeword limit + a sleep case study | T3b, E7 | D4 | W5 | should | 3 | 5 | 1 |
| X10 | One delay law across four fields | T3d, §4.3-2 | D1–D4 | W4–W5 | must | 0.5 | 0 | 0.5 |
| X11 | Ablations | each block | D1, D2 | W5 | must | 2 | 2 | 3 |
| X12 | Guarantee checks (ARL, LTT) | P9 | D1–D4 | W4 | must | 1 | 0 | 2 |
| X13 | Sensitivity and robustness | stability | D1 | W5 | should | 1.5 | 4 | 1 |
| X14 | Continuous heart rate with a robust Kalman decoder | T2 (A2 violated) | S1 | W6 | stretch | 3 | 2 | 1 |
| | **Total (X0–X13)** | | | | | **≈ 28.5** | **≈ 27** | **≈ 22** |

Compute estimates assume one RTX 4060 (8 GB), about 8 CPU cores, models of about 0.1–0.2M parameters, and 3 development seeds (5 final). Treat them as accurate to ±2×.

---

### X0. Setup: environment, data, splits, fault injectors, tests

- **What (plain).** Build a working Python setup, download the data, cut it into windows, decide which people go into training and testing, and write the code that injects sensor faults. Then test the code on cases where we know the right answer.
- **Why.** Every later number depends on this. Data leakage and buggy fault injection are the two easiest ways to get a fake result.
- **Where.**
  - Environment: `D:\ijcai\.venv`.
  - Raw data, read-only: `D:\ijcai\data\raw\{pamap2, cinc2015, tep_rieth, sleepedf, nstdb}`.
  - Processed data: `D:\ijcai\data\proc\`.
  - Code: `caf/data/*.py`, `caf/data/inject.py`, `caf/tests/` (all to create).
- **How.**
  1. Create the venv (§14), install CUDA torch, and check that the GPU is visible.
  2. Download PAMAP2 (UCI), CinC 2015 training set (PhysioNet), NSTDB (PhysioNet), TEP (Harvard Dataverse) and Sleep-EDF-20 (via MNE).
  3. Write one loader per dataset with a fixed output: windows `(n, channels, samples)`, labels, subject IDs, timestamps, saved as `.npz`.
  4. Splits. PAMAP2: LOSO over subjects 101–108; check whether 109 has enough protocol data. Sleep-EDF: 5 subject folds. CinC: 5 folds stratified by alarm type, grouped by patient if identifiers exist. TEP: separate simulation runs. Save the splits to `.json`.
  5. Fault injector library (`inject.py`). Every family has a parameter range and a log of exactly what was injected where:
     - *Value faults:* bias, gain, drift, spikes, saturation, noise burst.
     - *Timing faults:* stuck-at, delay, hold.
     - *Availability faults:* dropout, flatline.
     - *Semantic fault:* mimic, i.e. a segment of the same sensor from another time.
     - *Placement faults (IMU):* rotation, axis swap.
     - *ECG faults:* NSTDB `em`/`ma`/`bw` at SNR 0–12 dB, lead-off.
  6. Unit tests:
     - ERASE with π ≡ 0 equals PoE + HMM;
     - the Kalman filter matches the closed-form posterior;
     - CUSUM on simulated clean data has ARL ≥ e^h;
     - no subject appears in two splits;
     - normalisation statistics come from training data only.
- **Expected.** All loaders run; all tests pass. Also produce a data report: number of windows per class and subject, the dropout rate per PAMAP2 IMU, the CinC channel mix, and the number of Sleep-EDF "Movement time" epochs.
- **What it means for us.** Gate for all real-data work. The data report also settles two open flags: CinC patient grouping, and whether Sleep-EDF has enough movement epochs.
- **Time / compute.** 2 days. About 3 CPU-hours, mostly downloads and the TEP conversion. Disk: 6–10 GB. Peak RAM 8–10 GB while converting the largest TEP `.RData` file; convert once to per-fault `.npz`, after which it stays under 2 GB.

#### X0 status: done (2026-11-29)

> **In plain words.** The computer is set up, all five datasets are downloaded and checked, the code that injects sensor faults works, and 41 automatic tests pass. Two findings change later experiments:
> - real sensor dropouts and real body-movement artifacts are much rarer than we assumed;
> - the ICU data have no patient IDs, so we cannot rule out the same patient appearing in both training and testing.

**What exists now.**
- **Environment:** `.venv`, Python 3.10, torch 2.14.1+cu130 (CUDA works on the RTX 4060), numpy 2.2.6, scikit-learn 1.7.2, MNE 1.12.1, wfdb 4.3.1, pyreadr + polars.
- **Code:**
  - `caf/data/{inject, splits, pamap2, cinc2015, nstdb, sleepedf, tep}.py`;
  - `caf/decode/{hmm, erase, kalman, cusum}.py`;
  - `caf/exp/x00_setup.py`;
  - 41 tests in `caf/tests/`, all passing (`.venv\Scripts\python -m pytest`).
- **Outputs:** processed data and `splits.json` per dataset in `data/proc/` (1.1 GB); raw data in `data/raw/` (6.6 GB); facts in `caf/results/x00/*.json` and `data_report.txt`.
- **Re-run:** `.venv\Scripts\python -I caf\exp\x00_setup.py pamap2 cinc sleepedf tep report`. Use `-I` because the downloads are untrusted input.

**Facts that check the loaders against published numbers.**
- Sleep-EDF-20 stage counts (W 8,284 / N1 2,804 / N2 17,799 / N3 5,703 / REM 7,717) match the standard counts reported for DeepSleepNet to within one wake epoch.
- On TEP, fault onset estimated from the data alone agrees with the documented onset: fault 6 at exactly sample 20 / 160, fault 1 at +1 / +3 samples, fault 2 at +8 / +10 (slower faults show up later, as expected).
- All 78 Sleep-EDF files match MNE's SHA1 checksums.

**Findings that change later experiments.**

| Finding | Number | Consequence |
|---|---|---|
| [FLAG] PAMAP2 natural dropouts are rare | 0.06–0.67% of samples per IMU | They test only the erasure path. Injected faults carry X3 |
| [FLAG] PAMAP2 has few real activity changes | 11–14 segments per subject, about 100 transitions in total (8 subjects; subject 109 excluded, it has 1 activity) | X3 runs **10 random fault schedules per subject** to populate the corrupted-changing cell; CIs still come from the subject bootstrap |
| [FLAG] CinC 2015 headers have no patient identifiers | 0 of 750 | Splits are by record, stratified by alarm type × truth (5 folds). Same-patient leakage cannot be ruled out: state it as a limitation |
| CinC pulse channels | 220 records with ABP **and** PPG; 530 with one pulse channel | A ready-made T3c test: isolation should be possible only in the 220 (X6) |
| CinC labels | 39% true alarms; false alarms dominated by VT (252) and asystole (100) | Report per alarm type; VT is the hard case |
| [FLAG] Sleep-EDF has few real movement epochs | 61 in total (0.15%), mostly subjects 9 and 15–17 | X9 transplants these 61 real movement epochs into all channels at once, as labelled common-mode faults, and still reports the 61 natural ones |
| TEP licence | public-domain dedication | No restriction on processed copies (e.g. a private Kaggle dataset) |
| Download speed | physionet.org about 0.2 MB/s; the AWS mirror (`physionet-open`) 4.5 MB/s, but CinC 2015 is not mirrored | Use the mirror where it exists |

### X1. Theory checks, the Markov-state check, and the theory figures

- **What (plain).** Re-run the mathematical checks on simulated data, add the realistic case where the state stays the same for a while (as activities and sleep stages do), and draw the three theory figures for the paper.
- **Why.** T3d for Markov states is condition 1 for novelty 7.5 (§4.3), and the paper needs Fig. 2 (the ladder) and the synthetic half of Fig. 3 (the delay law).
- **Where.** `caf/phase.py` (Parts A–C3 exist; add Part C4); `caf/figures.py` (to create); outputs to `caf/results/x01/`.
- **How.**
  1. Part C4: Markov states with switch probability ρ ∈ {0.01, 0.05, 0.2}; persistent mimic faults; the exact predictive from the forward filter.
  2. Estimate the conditional Lautum rate L_cond by Monte Carlo of the per-step increments under the fault.
  3. Compare the observed delay with h / L_cond for h ∈ {log 20, log 100, log 1000}.
  4. Figures:
     - (a) phase diagram: the empirical correct / abstain / miscorrect regions against the line 2e + s = M;
     - (b) the Le Cam wall;
     - (c) the ladder: detect / isolate / correct vs M.
- **Expected.** ARL ≥ e^h in every setting, since validity is exact. Delay within [0.8, 1.3]× h / L_cond. The ratio departs from 1 only when h / L is a few steps, because of overshoot, as in Part C.
- **What it means for us.**
  - *Pass:* write the Markov proof via Lai's conditions with confidence.
  - *Fail* (delay far from h / L_cond): state T3d for i.i.d. or mixing states only, and novelty stays at 7.
- **Time / compute.** 1.5 days; under 1 CPU-hour.

#### X1 status: done (2026-11-29)

> **In plain words.** Every prediction of the theory held on simulated data, with one important correction.
> - When the true state stays the same for a long time (like an activity or a sleep stage), a fault that replays an old stretch of the same sensor often shows the *right* state by chance. During those stretches no agreement check can see it.
> - So the time to notice a fault is not "threshold ÷ rate" but "threshold ÷ rate + a fixed waiting time". The waiting time grows the longer states last.
> - The part that grows with the threshold still follows the theory exactly, and that is the version we now test on real data.

**Where.** `caf/exp/x01_theory.py` (about 4 min, seed 2027). Part C4 is in `caf/phase.py` (`--c4` runs a short version); figures come from `caf/figures.py`. Outputs are in `caf/results/x01/`: `summary.txt`, `x01_results.json`, and four figures (PNG + PDF): `fig_phase`, `fig_wall`, `fig_ladder`, `fig_delay_law`. Re-plotting needs no re-run: `x01_theory.py --summary-only`. After the refactor, the default `phase.py` output for Parts A–C3 is byte-identical to before.

**Results.**

| Claim | Result | Verdict |
|---|---|---|
| T1: errors and erasures | observed class = predicted class in **110 / 110** cells, M = 2…7 | holds |
| T2: Le Cam wall | informative quality: 0.028–0.048 *below* the bound at every lag. Without quality the bound is 0, and the best advantage of up to +0.026 is noise plus best-of-10 selection: a 7× larger recheck gives +0.006. Three channels reach advantage 1.000 | holds |
| T3a: no false alarms from world changes | false-alarm time ≥ e^h in **72 / 72** settings (min ratio 1.26), states persisting or not | holds; the proof needs no independence (§6.3) |
| T3b: codeword faults are invisible | alarm rate codeword − clean: mean +0.001, SD 0.021 over 72 settings | holds |
| T3c: M = 2 cannot isolate, M ≥ 3 can | M ≥ 3: 0.94–1.00. M = 2: **exact ties (0.00) when states are redrawn every step**; 0.35–0.50 at ρ = 0.05–0.2; up to **0.68** when states persist (ρ = 0.01) | holds, with a refinement (below) |
| T3d: delay law | **slope form holds:** fitted slope × L_cond = 0.85–1.16 (median 0.98) over 24 settings. **Level form fails when states persist:** delay ÷ (h/L) up to 16× | refined (below) |
| Ladder | 1 channel detects nothing. 2 detect (1.00) but cannot correct. 3 correct one silent error (0.98) but abstain on one silent + one flagged (0.01, since 2e + s = M). 4 correct both (0.98) | holds exactly |

**Two refinements to the theory, both now in §6.2.**
1. **T3d, delay = h / L_cond + C.**
   - The constant C does not depend on h. It is about 17 steps at ρ = 0.01, 5 at ρ = 0.05, 2 at ρ = 0.2 and 0 when states are redrawn every step: Lai's h/L + O(1).
   - *Cause:* a mimic replays the same sensor from another time. When states persist, the replay often shows the true state, and that stretch carries no task-level evidence. Detection waits for the two to disagree.
   - *Consequence:* the real-data test (X10) uses the **slope** of delay against h, not the level.
2. **T3c at M = 2.**
   - The two single-fault laws coincide *after* onset, so no test isolates from the faulty stream itself.
   - With persistent states, though, the clean channel *continues* the shared pre-fault history while the faulty one *breaks* from it at onset. That continuity is weak isolating evidence (at most 0.68 here), never the reliable isolation of M ≥ 3.

**Consequences for later experiments.**
- **X10:** test the slope law using the X13 threshold sweep, and report C separately.
- **X7, a new prediction:** activities and sleep stages persist for minutes, so *task-level* syndromes will show large offsets C. *Physical* latents (heartbeat timing, gait phase) decorrelate within seconds, so a replayed segment almost never matches the current beat or step. Physical syndromes should therefore show small C. This sharpens P5-iii: the physical latent is not only stronger evidence but **shorter memory**.
- **E7 and X12:** per-channel thresholds control each channel's false-alarm time, but the *any-channel* false-alarm rate grows with M (0.04 at M = 2 to 0.22 at M = 6 in a 100-step window). For family-wise control use h + log M (Bonferroni) and report both.
- **Palette check:** the figures use the dataviz reference palette unchanged; its slots 1–3 are documented as passing all pairs. Node is not installed here, so the validator script itself was not re-run.

**Run card.** `.venv\Scripts\python caf\exp\x01_theory.py`: CPU only, about 4 min, seed 2027, simulated data only. `--summary-only` rebuilds `summary.txt` and the four figures from `x01_results.json` without re-running.

**Errors and bugs in X1** (all mine; all fixed).

| # | Error | How it was found | Fix |
|---|---|---|---|
| 1 | My two-phase delay prediction was 1.5× too low in every setting | compared with the observed delays | discarded; replaced by the slope law, delay = h/L + C |
| 2 | The T3b row used a single-proportion standard error for a codeword − clean *difference* | self-check of the summary | SE of a difference, and the mean difference reported |
| 3 | T2 showed +0.026 above the bound at one lag | self-check: at that lag both hypotheses give identical data, so the true advantage is 0 | recheck with 7× more samples (n = 40,000): +0.006, i.e. noise plus best-of-10 selection |
| 4 | Figure collisions: the phase-diagram label sat on cells; the wall legend covered the orange line | looking at the PNGs | label moved into the legend; legend moved |
| — | Not run: the palette validator (Node is not installed) | — | open; low risk, since the palette is used unchanged |

**Improve.** Nothing blocks the paper. One thing I want before submission: derive the offset C from the state dwell time (measured at about 17, 5 and 2 steps for ρ = 0.01, 0.05, 0.2). It is measured, not yet predicted, so it is a refinement and not a proposition.

### X2. ERASE v3 on synthetic streams, and a pipeline test with known answers

- **What (plain).** Run the complete new method on simulated sensor streams where we know the truth, first at the level of probabilities and then on simulated raw signals passed through the exact real-data code.
- **Why.** To catch bugs in the real pipeline on data where the right answer is known, before real data hides them.
- **Where.** `caf/synth.py` (add v3: E2 model-based syndrome, E3 CUSUM, label-free E4, four-way E7); `caf/exp/x02_pipeline.py` (to create).
- **How.**
  1. Run scenarios S1–S4, plus a new S5 with no quality signal at all (label-free).
  2. Pipeline test: generate raw multichannel signals with a shared cadence (a sinusoid with a random-walk frequency) and class-dependent waveform shapes. Train heads and the critic on them, inject the same fault families as on real data, and decode.
- **Expected.**
  - v3 within ±2 points of v2 on S1 (quality is informative there, so the syndrome adds little).
  - v3 beats v2 by 5–15 points on the corrupted cells of S2 (uninformative quality, so the syndrome replaces it).
  - S4 unchanged (codeword errors).
  - Label-free S5 within 5 points of v2-with-quality.
  - Pipeline test: critic AUROC ≥ 0.95 for aligned vs misaligned windows, and delays ≈ h / L̂.
- **What it means for us.**
  - *If v3 < v2 anywhere except S4:* the E4 mapping is too aggressive or there is a bug. Fix it before real data.
  - *If the pipeline test fails:* the real-data code is wrong, not the idea.
- **Time / compute.** 1.5 days; 0.5 GPU-hours; 1 CPU-hour.

#### X2 status: done (2026-11-29)

> **In plain words.** The full method now runs end to end. The test on simulated sensor signals with known answers worked as designed: it caught **nine design errors before any real data**. An independent review then found ten more problems, including one data leak that would have affected X3.
>
> After all fixes, the method is best on the hardest cell (a sensor fails while the activity changes) on both data seeds, but by a modest margin: **+1.1 to +1.6 points over the strongest fair baseline**, and +3 to +6 over the standard filter. It raised almost no false alarms on clean data: 0 and 5, against a bound of about 8.
>
> One component failed for good. The cheap check that compares a sensor's class guess with the others' guesses does not transfer from the calibration person to new people when the per-sensor classifiers are learned. It is reported as a negative result. The learned physical check (the critic) is the one that works.

**Where.** `caf/decode/erase.py` (`erase_v3`, `decide`), `caf/models/{nets,train}.py`, `caf/pipe.py`, `caf/exp/runner.py`, `caf/exp/x02_pipeline.py` (`synth`, about 5 min; `pipeline`, about 2 min on the GPU), `caf/exp/x02_raw.py`. Outputs are in `caf/results/x02/`: `synth_v3.txt/.json`, `pipeline.txt/.json`, `pipeline_log.txt`. Tests: `caf/tests/test_erase_v3.py` (6 identities, including reduction to v2 at M = 1).

**Part 1: probability-level scenarios** (3 seeds × 3,000 streams; v2 = the earlier per-channel method).

| Scenario | Registered expectation | Result | Verdict |
|---|---|---|---|
| S1 informative quality | v3 within ±2 of v2 | +0.3 to +1.1 in every cell | met |
| S2 no quality | v3 +5–15 on corrupted cells | corrupted-stable +1.2, corrupted-changing −2.1 | **not met** |
| S3 one sensor | no syndrome is possible | the burst prior alone gives +6.9 on corrupted-stable | as theory |
| S4 common-mode faults | unchanged | corrupted-stable −7.1 | **not met** (limitation) |
| S5 label-free vs v2 with quality | within 5 | −3.3 stable, **−11.7** changing | **not met** |
| S6 long bursts, no quality *(added post hoc, see below)* | §5.4: the syndrome pays for long faults | corrupted-changing +6.5, clean-changing +3.3, corrupted-stable −1.6 | supports §5.4 |

- Validity holds: on fully clean streams, 0.0002 alarm events per channel-step against the bound of about 0.01 at h = log 100. Isolation at M = 3 is 0.87–0.89.
- *Why S2 and S5 miss:* `synth.py` bursts last 2–6 steps. §5.4 already says that faults shorter than about h/L steps are handled by pooling, which v2 does too, and that the syndrome pays only for longer faults. S6 tests exactly that. It was added *after* S2's null result and is labelled post hoc here.
- *Why S4 misses:* when all channels show the same wrong state, the model honestly reads it as a world change (log-LR around −5). Only a hard exogenous flag overrides that. On real data, flatline and NaN checks are such flags.

**Part 2: raw-signal pipeline test** (8 synthetic subjects × 30 min, 3 sensors × 6 signals, shared cadence, 4 classes; test subjects 6–7 × 3 fault schedules with 7 families). Final numbers after the review fixes, for two independent data and model seeds (`pipeline.txt`, `pipeline_recheck_seed1_data2028.txt`):

| Method | corrupted-changing (seed 0 / seed 1) | corrupted-stable | clean-changing | isolation | clean-stream alarms |
|---|---|---|---|---|---|
| HMM fused | 0.934 / 0.849 | 0.961 / 0.911 | 0.986 / 0.985 | — | — |
| Gated HMM fused (drops the step if any flag) | 0.843 / 0.697 | 0.922 / 0.813 | 0.986 / 0.985 | — | — |
| **Flags-only HMM, per sensor** (fair: same flags as ERASE, no syndrome) | 0.939 / 0.895 | 0.961 / 0.933 | 0.986 / 0.985 | — | — |
| 2-of-3 vote (per-sensor HMMs) | 0.949 / 0.859 | 0.996 / 0.941 | 0.933 / 0.949 | — | — |
| Recon-FD (same decoder) | 0.474 / 0.325 | 0.903 / 0.834 | 0.979 / 0.962 | 0.73 / 0.66 | 1 / 1 |
| ERASE v3 (z only) | 0.824 / 0.615 | 0.986 / 0.943 | 0.943 / 0.792 | 0.67 / 0.63 | **85 / 230** |
| ERASE v3 (z + critic) | 0.919 / 0.780 | 0.993 / 0.972 | 0.975 / 0.941 | 0.91 / 0.79 | 0 / 19 |
| **ERASE v3 (critic)** | **0.965 / 0.906** | 0.990 / 0.958 | 0.986 / 0.987 | **1.00 / 0.78** | **0 / 5** |

- **Registered checks.**
  - Critic AUROC, aligned vs ≥ 30 s misaligned: 0.96–0.985 (registered ≥ 0.95), **pass**.
  - Delay law on mimic faults: slope × L̂ = 0.84 / 0.87 (critic) and 1.03 / 1.12 (z + critic), **pass** (band [0.8, 1.2]). The delays are only 2.5–8 steps, so the slope sits near integer-step resolution. One pre-review run gave 1.21.
- **Margin.**
  - Over the strongest fair baseline (vote on seed 0, flags-only on seed 1): **+1.6 and +1.1 points**.
  - Over HMM fused: +3.1 and +5.7.
  - Before the review I reported +9.5. That figure was against weaker baselines and with a risk metric that favoured ERASE. **Expect modest gains on X3.**
- **Clean false alarms.** The bound is about 8 events per 8,400 clean channel-steps at h = log 1000. The critic raised 0 and 5. The z-only variant raised 85 and 230, which is invalid.
- **Recon-FD** has the best raw attribution AUROC (0.885 / 0.866) but collapses on corrupted-changing. It reconstructs each sensor from *all* the others, so one faulty sensor makes every sensor look faulty: the same failure our critic had before fix 9. The fair ablation, pairwise reconstruction with the minimum over partners, goes to X11.
- **Detection rate.** Only 0.34 / 0.51 of fault episodes raise an alarm at h = log 1000, because gain, drift and spikes barely break alignment. Decoding still gains because the burst posterior acts on weaker evidence than an alarm needs. X4 tests the per-family ordering.

**Recheck (independent).** Three parts:
1. **Regression.** Part 1 re-run after the decoder changes: byte-identical.
2. **Second seed.** New data seed and model seed (table above).
3. **Fresh-context code review.** It reported 10 findings, all checked against the code and fixed:
   - **Data leak, X3:** the X3 normaliser was fitted on train + val + **test** subjects. Fixed before any X3 run.
   - **Metric bias:** risk@80% kept every window tied at the quantile. Saturated PoE/HMM beliefs were scored at about 99% coverage while ERASE was scored at 80%. Now exact 80% with random tie-breaking.
   - The validation subject did three jobs: early stopping, temperature and calibration. Now the first half tunes the heads and the second half calibrates. The z false alarms did **not** go away (85 / 230), so subject shift remains the explanation.
   - The gated baseline was a straw man. The fair per-sensor flags-only HMM was added.
   - Isolation now counts over episodes with *any* alarm, and wrong-channel alarms are reported.
   - Erased channels now get exactly zero calibrated z evidence.
   - Clip flags are no longer raised on zero-filled NaN windows.
   - Two different "delay" definitions are now labelled in the code.
   - Macro-F1 is documented as over the classes present in the test subject.
   - A wrong label in the synth summary was fixed.

   Tests: 55 pass, including new tests for Mondrian calibration under a group shift, ties, tempering, pairwise-minimum isolation, flagged and all-NaN partners, exact-coverage risk, and zero z evidence on erased channels.

**Self-check: errors found and fixed in X2** (all mine unless marked as the plan's).

| # | Error | Symptom | Fix |
|---|---|---|---|
| 1 | *(plan)* label-free E4 rule π = sigmoid(Γ − h) | v3 worse than v2 everywhere; prior e^−h ≈ 0.001 means no robustness until an alarm | Shiryaev burst posterior (E4 above) |
| 2 | used the marginal alternative in the syndrome | −6 to −11 points on changing cells: early adopters of a real change get flagged | own-past alternative, which is the plan's T3 definition |
| 3 | CUSUM never restarted | Γ about 9 at burst onset from earlier bursts; isolation at chance (0.33) | restart after each alarm (renewal) |
| 4 | quality and syndrome combined with stale contamination | S4 −15 points: a common-mode fault vetoes the quality evidence | discount the others by everything observed at t (S4 now −7) |
| 5 | fix attempt: two posteriors OR'ed | prior counted twice; S1 corrupted-changing −11 | reverted |
| 6 | critic encoder used global average pooling | same-class aligned vs misaligned AUROC 0.44–0.56: the critic ignored the physical latent | flatten + linear (AUROC → 0.96–0.985) |
| 7 | conformal e-values treated as independent | 102–1,943 false alarms on clean streams (lag-1 autocorrelation up to 0.82) | effective-sample-size tempering |
| 8 | *(plan, then skipped by me)* no Mondrian calibration | class-dependent score level gives evidence with no fault (π 0.2–0.6 in stable periods) | Mondrian by the others' state |
| 9 | partners mean-pooled, then e-values averaged | π ≈ 0.95 on all three sensors during a one-sensor mimic; corrupted-changing 0.79 | pairwise scores, minimum over partners (0.978) |
| — | test design: the first synthetic task was too easy | heads at 1.000, PoE unbeatable | lower class separability (heads 0.85–0.93) |
| — | process | a stdin-blocking command, non-idempotent patch scripts, and a wrong caption bound | now checked before running |
| R1–R10 | found by the independent recheck (above) | X3 normaliser leak; risk@80% tie bias; val subject's triple use; straw-man gated baseline; loose isolation denominator; z evidence on erased channels; NaN clip flags; delay labels; macro-F1 doc; synth label | all fixed; X2 re-run |

**Open, and what it means.**
- **The z-syndrome on learned heads is invalid: 85 and 230 clean alarms, 10–29× the bound,** even after the validation subject was split. Its level depends on how accurate the heads are on *this* subject, so one calibration subject does not transfer.
  - *Consequence:* the real-data main variant is **ERASE v3 (critic)**. z + critic is reported as an ablation.
  - P5's claim that the z-syndrome is free and exact stays true only for exact likelihoods (D0).
  - This sharpens P5-iii: physical parity is not only stronger, it is **subject-invariant**.
- **S5 (label-free vs informative quality) fails on very short faults.** State it plainly: label-free cannot match a per-step quality signal on faults lasting a few steps.
- **Real-data hyperparameters were fixed before X3:** α = 0.01, β = 0.05, κ = 0.5, h = log 1000, Mondrian groups = the others' argmax.

**Run card.**
- Part 1: `.venv\Scripts\python caf\exp\x02_pipeline.py synth`: CPU, about 5 min, 3 seeds × 3,000 streams.
- Part 2: `... x02_pipeline.py pipeline`: RTX 4060, about 2 min, model seed 0 and data seed 2027.
- Recheck: `... x02_pipeline.py pipeline --recheck`: model seed 1, data seed 2028.
- Tests: `.venv\Scripts\python -m pytest caf\tests` (55 pass).

**Improve.** Nothing more on X2 itself. It is a pipeline-validity check, not a headline result. **Rule:** whenever the decoder changes again, re-run part 1 (it must be byte-identical unless the change is intended) and part 2 on both seeds before any real-data run.

**v3.1 validation (2026-12-06; the rule above applied).**
- **Part 1** (`x02_pipeline.py synth`) re-run after the decoder change: `synth_v3.txt` and `.json` are **byte-identical**.
- **Part 2:** `x02_pipeline.py pipeline --v31` and `pipeline --recheck --v31` write new files (`pipeline_v31.txt`, `pipeline_recheck_seed1_data2028_v31.txt`); the originals are kept. No `-I` here: it drops `caf/exp` from the import path, and X2 uses no downloaded data.

| Seed | v3 critic → v3.1 critic, corrupted-changing | isolation | clean alarms | mean delay (steps) |
|---|---|---|---|---|
| 0 | 0.965 → **0.968** | 1.000 → 1.000 | 0 → 0 | 18.9 → 20.3 |
| 1 | 0.906 → **0.916** | 0.750 → **0.878** | 4 → 2 | 9.0 → 12.4 |

- **V1 met** on both seeds. The cost is slower detection, from the per-step evidence cap log(1/p), as derived.
- **Reproducibility caveat (new).** Re-running v3 in part 2 does not reproduce the original files bit for bit: seed-1 isolation 0.778 vs 0.750, alarms 5 vs 4, attribution AUROC ±0.003. Training is nondeterministic on the GPU (cuDNN). The accuracy cells match exactly. *Consequence:* v3 vs v3.1 is always compared within one run. For the paper run, set `torch.use_deterministic_algorithms(True)` and report it.

### X3. Main 2×2 table on wearables (PAMAP2)

- **What (plain).** Recognise 12 activities from three body-worn motion sensors while sensors fail, both naturally (lost packets) and through injected silent faults (frozen, drifting, rotated, or showing another moment's data). Then check whether we still follow real activity changes.
- **Why.** The main dataset:
  - three IMUs on separate wireless links at different body sites, the closest real case to A3;
  - natural dropouts are real erasures;
  - the shared step rhythm is a physical common cause for P5-iii.
- **Where.** `data/proc/pamap2/`; `caf/models/heads.py`, `caf/models/critic.py`, `caf/decode/{hmm,kalman,cusum,erase}.py`, `caf/exp/x03_pamap2.py` (to create); outputs to `caf/results/x03/`.
- **How.**
  1. **Channels.** Per IMU: 3-axis accelerometer (±16 g) + 3-axis gyroscope = 6 signals at 100 Hz. Heart rate is an optional 4th channel (ablation).
  2. **Windows.** 2.56 s (256 samples, at least two gait cycles) with a 1.28-s stride, so the stream step is 1.28 s. Transient segments (label 0) stay in the stream as unlabelled steps, so real transitions keep their natural timing.
  3. **Normalisation.** Per-signal z-score from training subjects. NaNs become a mask channel plus zero-fill, and raise the availability flag (an erasure).
  4. **Heads.** Per-IMU 1D-CNN (E2 encoder + linear softmax): cross-entropy, label smoothing 0.05, AdamW 1e-3, batch 256, ≤ 30 epochs, early stopping on a validation subject, then temperature scaling on a dev subject.
  5. **Critic (E2).** Clean training subjects only. Negatives: the same IMU from the same subject at least 30 s away, 1:1 with positives. Augmentation: ±2-sample jitter and ±10% gain, so benign variation is not flagged. 20 epochs.
  6. **Kalman syndrome (E2b).** Cadence per IMU = dominant frequency of |acc| in 0.5–3.5 Hz, from a 2.56-s spectrum. Random-walk Kalman filter; leave-one-IMU-out innovations. During static postures the cadence measurement gets a large variance, so the check correctly becomes uninformative.
  7. **Faults at test.**
     - One IMU at a time; bursts of 10–120 s covering about 20% of the time.
     - Half the bursts start within ±10 s of a true activity transition, to fill the corrupted-changing cell.
     - Families: mimic, stuck, drift, gain, rotation, saturation, spikes.
     - Natural NaN dropouts are left as they are.
     - **10 random fault schedules per test subject** (X0 found only about 100 real transitions in total), logged for replay.
  8. **Decoding.** v3 and all must-baselines; h = log 1000 (at most about one false sensor alarm per 21 minutes per channel).
  9. **Metrics and statistics** as in §9, with LOSO over 8 subjects.
- **Expected (with reasons).**
  - **Clean cells:** v3 within 1 point macro-F1 of the HMM-fused baseline. With no alarms, π ≈ 0 and v3 reduces to PoE + HMM. Published LOSO results on PAMAP2 vary widely across protocols, and deep models are known to pick up subject-specific features, so we claim *relative* gains only.
  - **Corrupted-stable:** v3 at least 15 points above HMM-fused and 5 above L-of-M voting. One silent faulty IMU out of three is isolable (T3c).
  - **Corrupted-changing:** v3 at least 10 points above the gated fused HMM and 5 above cross-modal reconstruction FD, at matched coverage. The synthetic gap was 51 points; real heads are weaker and channels correlated, so expect a smaller gap.
  - **Attribution AUROC:** ≥ 0.85 for faults during locomotion (walking, running, cycling, stairs, rope jumping, Nordic walking). Only 0.6–0.75 during static postures (lying, sitting, standing, ironing), because there is no shared step rhythm, L̂ is small, and detection is slow, exactly as T3d predicts.
  - **Natural dropouts:** attribution ≈ 1.0 through the availability check. This is trivial: it tests the erasure path, not the syndrome.
- **What it means for us.**
  - *Pass:* the paper has its main table.
  - *Pass on locomotion only:* expected. Report per-activity L̂ against delay; this becomes evidence for X10.
  - *Fail overall:* check head calibration (reliability diagrams), L̂ for each IMU pair, and leakage. If L̂ ≈ 0 for every pair, the IMUs are too weakly coupled for the critic, and CinC becomes the main dataset.
- **Time / compute.** 5 days (3 building, 2 running). Heads: 8 folds × 3 IMUs × 5 seeds ≈ 3 GPU-hours. Critic: 8 folds × 5 seeds ≈ 3 GPU-hours. Decoding and bootstrap: 2 CPU-hours. RAM ≤ 8 GB; disk about 2 GB.

#### X3 status: done, main gate failed (2026-11-29; development run, 1 seed)

> **In plain words.**
> - **What works on real data.** The method recognises activities as well as the standard filter on clean data. When one of three body sensors goes bad, it loses almost nothing: 0.6 points, against 3.8 for the standard filter. Its alarms usually name the right sensor (86%), and it catches replayed-signal faults almost perfectly (AUROC 0.96).
> - **What fails.** The hardest cell, a sensor fails while the activity changes, shows **no gain** over a simple per-sensor version that uses the same hard checks (flatline, clipping, missing data). That cell turns out to be dominated by something else: for the first ~5 seconds of every new activity, *no* method can recognise it, not even one that looks at a single window.
> - The guaranteed false-alarm rate does not hold on real people: 18 false alarms per sensor-hour against a promised 2.8.

**Where.** `caf/exp/x03_pamap2.py` (8 LOSO folds × 10 fault schedules, about 11 min on the RTX 4060). Outputs are in `caf/results/x03/`: `summary.txt`, `folds/fold*_seed0.json`, `x03_log.txt`. The pre-fix smoke run is kept as `summary_smoke_oldcode.txt`; it is not used.

**Results** (8 subjects; mean over subjects; each subject is the mean over 10 schedules; h = log 1000; α, β, κ fixed before the run).

| Method | clean-stable | corrupted-stable | clean-changing | corrupted-changing | macro-F1 | isolation | attr. AUROC |
|---|---|---|---|---|---|---|---|
| HMM fused | 0.867 | 0.829 | 0.375 | 0.414 | 0.831 | — | — |
| Gated HMM fused | 0.867 | 0.756 | 0.375 | 0.348 | 0.810 | — | — |
| Flags-only HMM (per sensor) | 0.867 | 0.843 | 0.375 | 0.425 | 0.834 | — | — |
| 2-of-3 vote | 0.886 | 0.846 | 0.308 | 0.346 | 0.846 | — | — |
| Recon-FD (same decoder) | 0.873 | 0.860 | 0.373 | 0.411 | 0.846 | 0.45 | 0.750 |
| ERASE v3 (z + critic) | 0.869 | 0.858 | 0.371 | 0.413 | 0.840 | 0.71 | 0.729 |
| **ERASE v3 (critic)** | 0.865 | 0.859 | 0.371 | 0.425 | 0.838 | **0.86** | 0.736 |

Subject-bootstrap differences for ERASE v3 (critic) minus each baseline, with 95% CIs (n = 8):

| Baseline | corrupted-changing | corrupted-stable |
|---|---|---|
| Gated HMM | **+7.6 [+3.6, +10.7]** | **+10.3 [+8.1, +12.6]** |
| Recon-FD | +1.4 [−3.8, +6.0] | −0.1 [−4.4, +2.9] |
| Flags-only HMM | −0.1 [−2.6, +1.4] | **+1.7 [+0.3, +3.0]** |
| HMM fused | +1.0 [−1.6, +2.9] | **+3.0 [+1.0, +5.5]** |
| 2-of-3 vote | **+7.9 [+5.1, +10.8]** | +1.3 [−3.8, +5.0] |

Clean macro-F1 is within 1 point of HMM fused (0.838 vs 0.831).

**Registered checks.**

| Check | Result | Verdict |
|---|---|---|
| G2: beats gated HMM *and* Recon-FD on corrupted-changing, CI excludes 0 | gated: yes; Recon-FD: CI [−3.8, +6.0] | **fail** |
| G2: clean macro-F1 within 1 point | 0.838 vs 0.831 | pass |
| G2 / criterion 1: learned-critic false alarms ≤ 2 × bound on clean held-out subjects | **18.4 per IMU-hour** vs bound 2.81, so 6.5× | **fail: the anytime-valid claim for learned syndromes is withdrawn on PAMAP2**, as registered (z: 41.9; Recon-FD: 20.9) |
| Expected: corrupted-stable ≥ +15 over HMM fused, ≥ +5 over vote | +3.0 and +1.3 | **fail** |
| Expected: corrupted-changing ≥ +10 over gated, ≥ +5 over Recon-FD | +7.6 and +1.4 | **fail** |
| Expected: attribution AUROC ≥ 0.85 in locomotion, 0.6–0.75 static | 0.73 locomotion, 0.76 static (no ordering) | **fail** |

**Self-check: the changing cells are dominated by onset ambiguity, not by faults.**
- Accuracy against labelled steps since an activity change, on clean streams, folds 101–103:
  - static PoE: 0.11, 0.08, 0.19, 0.39, 0.58, 0.69, 0.72, 0.89 for steps 0–7, then 0.94 at step 8;
  - HMM fused: the same shape.
- PoE has no memory, so this is not decoder lag. Window labels are ≥ 0.86 pure, and windows and labels share the same start index, so it is not a label-alignment bug.
- *Reading:* PAMAP2's annotated activity onset leads the observable behaviour by about 5 s, after a median transient of about 75 s. Inside the registered 8-step "changing" window every method sits near the floor, which makes the cell almost blind to fault handling.
- *Post hoc, secondary (labelled as such):* the fault-induced loss within the stable cell (clean-stable minus corrupted-stable) is **0.6 points for ERASE v3 (critic)**, against 3.8 (HMM fused), 2.45 (flags-only), 4.0 (vote), 1.3 (Recon-FD) and 11.1 (gated). ERASE removes about 85% of the fault damage that the standard filter suffers.

**Why the gains are small (diagnosis, not excuse).**
1. **Most fault families are nearly invisible to every syndrome.** Per-family attribution AUROC (critic): gain 0.52, spikes 0.55, drift 0.67, rotation 0.69, saturation 0.78, mimic **0.96**, stuck 1.00 (flatline flag). Only mimic and stuck are strongly detectable, and stuck is caught by the hard flag that the flags-only baseline also has.
2. **The heads are weak** (validation accuracy 0.62–0.75 per IMU). Their own errors dominate the error budget, so removing a faulty IMU recovers little.
3. **Validity.** The learned critic is calibrated on one half-subject. Subject shift breaks the conformal premise, as it broke the z-syndrome in X2.

**What it means for us.**
- **The main empirical claim (criterion 5) now depends on CinC (X6).** PAMAP2 supports a narrower claim: syndrome-based isolation (0.86) and near-perfect attribution of semantic (mimic) faults, with small accuracy gains on corrupted-stable (+1.7 over the fair baseline, CI excludes 0).
- **The anytime-valid claim is restricted to exact model-based e-values (D0), as criterion 1 prescribed.** For learned syndromes we report empirical false-alarm rates, and **X12 must re-calibrate h on held-out clean subjects**: an honest empirical threshold, not a guarantee.
- **Scoring the changing cells.** For X6 and the paper, either define the cell from the *observable* onset, or report the fault-induced loss. That decision is recorded before X6.
- **Seeds.** One development seed only. More seeds tighten the CIs but cannot turn −0.1 into a +5 gain.

**Run card.** `.venv\Scripts\python -I caf\exp\x03_pamap2.py`: 8 LOSO folds × 10 fault schedules, seed 0, about 11 min on the RTX 4060. `--folds 101` runs one fold; `--summary` rebuilds `summary.txt` from `folds/`. The log is `x03_log.txt`.

**Errors and bugs in X3.**

| # | Error | How it was found | Fixed? |
|---|---|---|---|
| 1 | The normaliser was fitted on train + val + **test** subjects (a leak) | the X2 independent recheck (R1) | **yes, before the full run**: fitted on training subjects only |
| 2 | The one-fold smoke run used pre-review code (the leak, tie-biased risk@80%, z + critic as the main variant) | — | its numbers were discarded; kept only as `summary_smoke_oldcode.txt` |
| 3 | *(plan, mine)* The "changing" cell = the first 8 labelled steps after an *annotated* change. The annotated onset leads the observable behaviour by about 5 s, so every method sits near the floor | onset check: static PoE 0.08–0.19 at steps 0–2 | not changed post hoc for X3. X6 must score from the observable onset, or report the fault-induced loss (registered) |
| 4 | X3 did not cache its fold models, so X4 had to retrain them (statistically equivalent, not bit-identical) | when starting X4 | yes: cache in `data/proc/models/`, shared by X4 and X5 |
| 5 | I quoted the flags-only fault-induced loss as 2.4, then as 2.5 | recomputed from `folds/`: 0.8672 − 0.8427 = 2.45, an exact rounding tie | yes: written as 2.45 |

**X3-R1 (2026-12-06, after X12a; the original verdicts above stand).** This is the same table with every learned detector at its nested-LOSO scale c* (cached models, the same 10 schedules). Details are in the X12a status block.
- Critic at c*: corrupted-stable **+2.0 [+0.9, +3.3]** over flags-only, so the small real gain survives calibration. Corrupted-changing −1.5 [−3.7, −0.0]: **G2 stays failed**.
- Fault-induced loss: 2.0 (critic, c*) vs 2.6 (flags-only) vs 4.5 (HMM fused).
- Validity: held-out clean false alarms ≤ 2 × bound in 7 of 8 people (was failing in pooled form). Subject 108 alone is at 80.6 per IMU-hour, 29× the bound.
- Price: detection falls 0.414 → 0.164; isolation rises 0.846 → 0.885.
- Critic + endo is **worse**: −1.0 on corrupted-stable and −1.8 on clean-stable vs the critic. Not adopted.

**Improve.** Only one change that can alter a verdict: **re-calibrate h on held-out clean data (X12a, below).** *(Superseded 2026-12-06: re-setting h cannot change accuracy. The revised X12a above scales the e-values instead.)* Criterion 1 failed because h = log 1000 was taken from theory, while the learned critic's evidence is not a true e-value on a new subject. I do not want more seeds or stronger heads now. Neither can turn −0.1 into +5, and the heads (validation accuracy 0.62–0.75) cap every method equally.

### X4. Fault types never seen in training (the label-free claim)

- **What (plain).** Test faults that no part of the system has ever seen. Compare a version trained on example faults with our version, which never sees any fault.
- **Why.** This is the generalisation claim and condition 3 for novelty 7.5. SensorFault-Bench found that robustness methods tuned to known faults do not transfer.
- **Where.** Reuses the models from X3 and X6; `caf/exp/x04_unseen.py`.
- **How.**
  1. Split fault families into set A = {mimic, stuck, spikes} and set B = {drift, gain, rotation, saturation, axis swap, noise burst; on CinC also NSTDB `em`/`ma`/`bw` and lead-off}.
  2. The supervised π-model trains on A and is tested on B. The cross-modal reconstruction FD baseline is trained on clean data. Our critic trains on misaligned clean pairs only.
  3. Score attribution AUROC and isolation per family.
- **Expected.**
  - Supervised ≥ label-free on A (by 0–5 AUROC points).
  - Label-free beats supervised on B by at least 5 points, and beats cross-modal reconstruction by at least 5 points.
  - Within B, families that break cross-channel agreement strongly (rotation, stuck, electrode motion) should score ≥ 0.85. Families that barely change the joint law (a 10% gain change) should score ≤ 0.7. T3b/T3d predict this ordering from D_E.
- **What it means for us.**
  - *Pass:* "fault-type-agnostic" is supported.
  - *Label-free loses on B:* the critic has memorised misalignment patterns. Add augmentation and harder negatives (small shifts, cross-subject), and retry once.
- **Time / compute.** 1 day; 0.5 GPU-hours (reconstruction baseline); 1 CPU-hour.

#### X4 status: PAMAP2 half done, label-free claim not supported as registered (2026-11-29; 1 seed)

> **In plain words.** Our detector was never shown a fault. It does recognise new kinds of faults *if they break the agreement between sensors*, such as a sensor turned or its axes swapped. It does not see faults that only change one sensor's loudness or add noise, because the sensors still agree on the rhythm. A detector trained on example faults catches those, because "more jitter" looks the same whatever its cause. Overall, on the unseen fault types, the trained detector wins by 4 points.

**Where.** `caf/exp/x04_unseen.py`. Outputs are in `caf/results/x04/`: `summary.txt`, `fold*.json`, `x04_log.txt`. The fold models are cached in `data/proc/models/pamap2_seed0_fold*.pt` and reused by X5; they were retrained with the same seeds, so they are statistically equivalent to X3's models, not bit-identical. The supervised model is a logistic regression on [Γ, critic minimum, reconstruction, z, exogenous flag, log SD, log mean |diff|], trained on set-A faults injected into the validation subject.

**Results** (attribution AUROC at the window-sensor level, 8 subjects).

| Set | Supervised (trained on A) | Label-free ERASE (critic) | Recon-FD | Label-free − supervised | Label-free − Recon-FD |
|---|---|---|---|---|---|
| A = mimic, stuck, spikes | 0.860 | 0.828 | 0.812 | −0.032 [−0.046, −0.016] | +0.016 [−0.012, +0.042] |
| B = never seen | 0.728 | 0.689 | 0.718 | **−0.040 [−0.069, −0.012]** | −0.029 [−0.063, +0.010] |

Per family (supervised / label-free / Recon-FD; label-free isolation among alarmed episodes):

| Family | Set | Supervised | Label-free | Recon-FD | Isolation |
|---|---|---|---|---|---|
| mimic | A | 0.900 | **0.950** | 0.801 | 0.92 |
| stuck | A | 0.999 | 1.000 | 1.000 | 0.82 |
| spikes | A | 0.710 | 0.577 | 0.677 | 0.46 |
| rotation | B | 0.610 | **0.735** | 0.597 | 0.64 |
| axis swap | B | 0.819 | **0.848** | 0.724 | 0.82 |
| saturation | B | 0.736 | **0.785** | 0.730 | 0.39 |
| drift | B | 0.710 | 0.673 | 0.718 | 0.68 |
| gain | B | 0.617 | 0.512 | 0.673 | 0.31 |
| noise burst | B | **0.898** | 0.572 | 0.884 | 0.43 |

**Registered checks.**
- Supervised ≥ label-free on A by 0–5 points: −3.2, **met**.
- Label-free beats supervised on B by at least 5: −4.0, **not met**.
- Label-free beats Recon-FD on B by at least 5: −2.9, **not met**.
- Within B, alignment-breaking families ≥ 0.85 and a gain change ≤ 0.7: axis swap 0.848, rotation 0.735, gain 0.512. **Ordering right, levels below 0.85.**

**Self-check: the registered fallback is not applied, because its premise is contradicted.**
- The plan said: if label-free loses on B, the critic has memorised misalignment patterns, so retry once with harder negatives.
- The data say otherwise. The critic beats the supervised model on every *new* alignment-breaking family (rotation +12.5, saturation +4.9, axis swap +2.9). It loses only on families that leave cross-sensor alignment intact (noise burst −32.6, gain −10.5, drift −3.7).
- The supervised model's gain on B comes from the endogenous single-sensor feature log mean |diff| (standardised coefficient 1.29). Spikes in set A and noise bursts in set B both raise it. So "unseen" was not unseen in that feature space.
- Harder misalignment negatives cannot fix a blind spot that has nothing to do with misalignment, so the retry was not run.

**What it means for us.**
- **§4.3 condition 3 (the label-free claim) is not met on PAMAP2.** The CinC half (NSTDB `em`/`ma`/`bw`, lead-off) is still open after X6.
- The defensible claim is narrower and theory-shaped: *a learned parity check generalises to unseen faults in proportion to how much they break cross-channel agreement* (T3b/T3d: detectability scales with D_E). Single-channel amplitude faults are a different, complementary detection problem.
- **Follow-up registered for X11 (decided now, before running it):** label-free *endogenous* checks, i.e. conformal e-values of per-sensor statistics (log SD, log mean |diff|) against the clean validation subject (Mondrian), averaged with the critic. They use no fault labels. Prediction: they close most of the noise-burst and gain gap without hurting the alignment-breaking families.

**Run card.** `.venv\Scripts\python -I caf\exp\x04_unseen.py`: 8 folds × (5 set-A + 5 set-B schedules), seed 0, about 10 min on the RTX 4060. Most of that time retrains and caches the fold models (`data/proc/models/pamap2_seed0_fold*.pt`). Once they are cached, a re-run takes minutes.

**Errors and bugs in X4.**

| # | Error | How it was found | Fixed? |
|---|---|---|---|
| 1 | `predict_proba` was called on a 3-D feature array | crash at the first fold, after training | yes: `((F − mu) / sd).reshape(−1, 7)` |
| 2 | I launched the full run without a one-fold smoke test, so the crash cost a full re-launch | the crash above | yes, as a process rule: smoke-test one fold first (applied in X5) |
| 3 | *(plan)* The registered fallback, harder misalignment negatives, assumed the critic had memorised patterns | the per-family table: it wins on every new alignment-breaking family | the fallback was not run; X11 endogenous checks were registered instead |
| — | *(plan)* "Unseen" set B is not unseen in feature space: log mean \|diff\| rises for set-A spikes and set-B noise bursts | supervised coefficient 1.29 on that feature | kept as registered; stated in the paper as a caveat on the supervised baseline's advantage |

**X4-R1 (2026-12-06, run in X12a; same models and the same 10 schedules; the original verdicts above stand).** The label-free endogenous checks (two-sided Mondrian conformal e-values of log SD and log mean |diff|, averaged with the critic):
- **Set B gap narrowed from −4.0 to −1.7 [−3.7, +0.8]** vs supervised. The CI now includes 0. Endogenous effect on B: +2.3 [−0.1, +4.9].
- **They win where the critic was blind.** Gain 0.512 → **0.654** (supervised 0.617). Noise burst 0.572 → 0.773 (supervised 0.898). Saturation 0.785 → 0.798.
- **They cost where the critic was strong** (mean-merge dilution). Rotation 0.735 → 0.635, axis swap 0.848 → 0.786, mimic 0.950 → 0.921, set A −1.6.
- Registered predictions: 1 of 4 met (gain). **Condition 3 is still not met**, as predicted.
- **Reading.** The two checks are complementary detectors. Merging them with an equal-weight mean trades one family for another. X11 tests fixed 0.8 / 0.2 weights.

**Improve.** Yes, one thing: the X11 label-free endogenous checks registered above. They are the only change that targets the actual gap: noise burst 0.572 vs 0.898, and gain 0.512 vs 0.617. The CinC half of X4 runs after X6, on the same protocol.

#### X4 CinC half: lean design, registered 2026-12-07 before any run

> **In plain words.** The same test as the PAMAP2 half, on ICU signals. A detector trained on three example fault types (replayed signal, frozen signal, spikes) competes with our check, which never sees a fault and only asks whether each heartbeat reaches the pulse sensors on time. Both are then scored on six fault types neither has seen: three kinds of real ECG noise from the MIT-BIH noise database, a loose lead, clipping and a gain change.

**Fixed from X6-v1** (nothing refit beyond X6's own fold procedure):
- 750 records, X6's 5 record-level folds.
- Per fold: X6's heads, temperatures, PTT variances, conformal tables and c* for ERASE v3.1 (PTT), the X6 main variant, rebuilt by X6's own code with the same seeds.
- Injection as in X6's isolation test: on a test record's 30–90 s segment, one role is faulted for 70–90 s, and the whole record is re-processed (filters, beat detection, windows, PTT).

**Families.** Each record gets one stream per family. The faulted role is ECG for the NSTDB families and a random available role otherwise (seed 4400 + fold).
- **Set A** (the supervised model trains on these):
  - *mimic*: the role's own 0–20 s replayed;
  - *stuck*: held at its value at 70 s;
  - *spikes*: one impulse per second at a random position, 3 × the role's amplitude reference.
- **Set B** (never seen by any model):
  - NSTDB *em*, *ma*, *bw*, added to both ECG leads at 0 dB, as in X6;
  - *lead-off*: the role replaced by Gaussian noise at 5% of its amplitude reference (above the flatline flag's 2% threshold);
  - *saturation*: clipped at ±0.3 × the reference around the median;
  - *gain*: × 3.

**Scores per window-role** (4-s windows, 1-s stride, 30–90 s).
- **Positive:** the faulted role's windows ending at ≥ 72 s (≥ 50% faulted).
- **Negative:** every other non-erased window-role of the same stream. Windows ending in (70, 72) are excluded.
- **Methods:**
  - *Label-free:* ERASE v3.1 (PTT) posterior π per role at the fold's c*. It never sees a fault.
  - *Supervised:* logistic regression (balanced classes) on [Γ of v3.1, minimum PTT pair log e, z log e, hard flag, log amplitude ratio, log SD, log mean |diff|]. It is trained on set-A streams injected into the fold's *validation* records, 3 per record.
  - *Flags only:* the hard flag (erased or flat), for reference.
- *Dropped (stated):* Recon-FD. No cross-modal reconstruction model exists for CinC, and building one is out of scope.

**Metrics.**
- Attribution AUROC per set, pooled over the test records of all folds, with a record-bootstrap CI (1,000 resamples).
- AUROC per family.
- Label-free isolation per family: at the last step, exactly the faulted role has π ≥ 0.5.

**Registered criteria and predictions.**

| # | Claim | Pass if / prediction |
|---|---|---|
| X4C-1 | Supervised ≥ label-free on set A | Difference in [0, 5] AUROC points (as on PAMAP2) |
| X4C-2 | §4.3 condition 3 on CinC | Label-free − supervised on set B ≥ +5 points. *Prediction:* **not met.** The PTT check sees only beat timing; X6 showed XQRS keeps finding beats under 0 dB `em`, and lead-off, gain and clipping leave the timing of the remaining beats intact or remove beats (no evidence) |
| X4C-3 | Ordering (T3b/T3d) | Reported: label-free AUROC per family. *Prediction:* mimic and spikes (timing-breaking) above every set-B family |

**Run.** `.venv\Scripts\python -I caf\exp\x04_cinc.py [--folds 0] [--summary]`, CPU, local. A one-fold smoke run comes first (X4 error 2). Results go to `caf/results/x04/cinc/`.

#### X4 CinC half status: done (2026-12-07; 750 records, 5 folds, 9 injected streams per record; 1 seed)

> **In plain words.** As registered, our check wins on ICU fault types it never saw, by 12 points. But the win has one main source. When a lead comes loose or a signal is clipped, the detector trained on example faults gets it backwards: it learned that "fault = more variance", so a signal going quiet looks extra healthy to it. Our check still sees that the heartbeats no longer line up. On real ECG noise (electrode motion, muscle, wander), both are close to guessing, and on a pure gain change the trained detector wins. It is the same pattern as on wearables: our check sees faults that break agreement between sensors, not faults that only change one sensor's loudness.

**Run card.**
- `.venv\Scripts\python -I caf\exp\x04_cinc.py --folds k` for k = 0–4 as five parallel CPU processes, about 27 min each (1,573–1,652 s), then `--summary`.
- A 5-record smoke run of fold 0 went to the scratchpad first; it is not used.
- Outputs:
  - `caf/results/x04/cinc/` (`fold*.json` with per-stream rows, `summary.txt`, logs);
  - per-window scores in `data/proc/x04_cinc/fold*.npz` (864,299 window-roles, 127,094 faulty; gitignored).
- Checks: `caf/tests/test_x04_cinc.py` (3: faults only at 70–90 s, family shapes, lead-off above the flatline flag); `caf/checks/verify_x04_cinc.py`.
- c* per fold: 0.35 / 0.18 / 0.25 / 0.50 / 0.35, inside X6's range (0.18–0.50), so the rebuilt models match X6.

**Results** (window-role attribution AUROC, pooled over records; supervised / label-free / flags only; label-free isolation at the last step).

| Set | Supervised (trained on A) | Label-free ERASE v3.1 (PTT) | Flags only | Label-free − supervised |
|---|---|---|---|---|
| A = mimic, stuck, spikes | 0.796 | 0.802 | 0.629 | +0.5 [+0.1, +0.9] |
| B = never seen | 0.475 | 0.592 | 0.492 | **+11.7 [+11.0, +12.3]** |

| Family | Set | Supervised | Label-free | Flags | Isolation (M = 3 / M = 2) |
|---|---|---|---|---|---|
| mimic | A | 0.732 | **0.778** | 0.497 | 0.22 / 0.02 |
| stuck | A | 0.873 | **0.933** | 0.893 | 0.23 / 0.26 |
| spikes | A | **0.775** | 0.689 | 0.497 | 0.08 / 0.02 |
| em (NSTDB) | B | 0.552 | 0.543 | 0.485 | 0.03 / 0.01 |
| ma (NSTDB) | B | 0.495 | 0.554 | 0.485 | 0.03 / 0.01 |
| bw (NSTDB) | B | 0.481 | 0.515 | 0.485 | 0.00 / 0.01 |
| lead-off | B | 0.138 | **0.769** | 0.492 | 0.05 / 0.00 |
| saturation | B | 0.411 | **0.642** | 0.498 | 0.06 / 0.02 |
| gain | B | **0.784** | 0.530 | 0.503 | 0.06 / 0.02 |

**Verdicts.**

| # | Result | Verdict |
|---|---|---|
| X4C-1 | Supervised − label-free on A: −0.5 (label-free slightly ahead) | **Not met** as registered, in the direction favouring label-free |
| X4C-2 | Label-free − supervised on B: **+11.7 [+11.0, +12.3]** | **Met** (§4.3 condition 3 on CinC). *My prediction (not met) was wrong.* But see the post-hoc breakdown: the margin is one family |
| X4C-3 | Label-free: mimic 0.778, spikes 0.689; best set-B family lead-off 0.769 | **Does not hold** (lead-off beats spikes) |

**Post-hoc breakdown (not registered; point estimates).**
- **Lead-off drives the margin.** The supervised model scores 0.13–0.15 on every role: a quiet, flat-ish signal moves its features (log SD, amplitude) the opposite way from every set-A fault. The label-free check scores 0.75–0.81 on every role, because a lost signal no longer keeps time with its partners.
- **Set B without lead-off:** supervised 0.545, label-free 0.557, a tie. **Without lead-off and saturation:** 0.579 vs 0.535, so supervised wins.
- **Real ECG noise (NSTDB em/ma/bw):** 0.509 vs 0.537, both near chance. XQRS still finds the QRS complexes, so timing survives (as X6 found).
- **Gain:** supervised wins on every role (0.776–0.795 vs 0.474–0.565), just as on PAMAP2.
- **Isolation is poor throughout** (≤ 0.26). At c* ≤ 0.5 the evidence rarely singles out one role, X6's validity-versus-power problem again.

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | For records whose ECG lead is all-NaN over 30–70 s, the NSTDB scaling is NaN, so that lead becomes NaN (erased) during the fault. This affects 8 of 750 records (13 leads); X6's isolation test behaves the same | `nanvar` warnings in the logs; counted afterwards | Left as is (about 1% of records; the lead is erased anyway) |
| 2 | [FLAG] The registered set-B pooled AUROC lets one family whose sign flips for the supervised model dominate the comparison. A per-family or two-sided-feature comparison would have been fairer. My design choice | Results | Registered verdict stands; per-family table and post-hoc pooled numbers reported |

**What it means for us.**
1. **§4.3 condition 3 is met on CinC as registered, but the honest reading is the same as PAMAP2's.**
   - A label-free parity check generalises to faults that break cross-channel agreement: lead-off, clipping, mimics.
   - A supervised detector generalises to faults that look like its training faults in feature space, and can *invert* on faults that move features the other way (lead-off 0.14).
   - Neither sees additive ECG noise that leaves beat timing intact.
2. **For the paper:** this is a good illustration of *why* label-free matters, since a supervised model trained on "noisy" faults confidently calls a dead lead healthy. It is not evidence that the label-free check is a strong detector overall (set B 0.59, isolation ≤ 0.26).
3. Combined with X4 (PAMAP2), the defensible claim is the one stated there: *detectability tracks how much a fault breaks cross-channel agreement* (T3b/T3d). Lead-off and rotation are high; gain and additive noise are low. Both halves agree.

### X5. The redundancy ladder on real sensors

- **What (plain).** Use 1, 2 or 3 sensors (up to 6 sensor groups on the chemical plant) and check the predictions on real data: one sensor cannot tell a fault from a change, two can notice but not name the broken sensor, three can name it.
- **Why.** This is the paper's most exact real-data prediction (T1, T3c), and it gives the real-data half of Fig. 2.
- **Where.** `caf/exp/x05_ladder.py`, reusing X3 models (and X8 for TEP).
- **How.**
  1. Run v3 on every channel subset.
  2. Inject e silent and s flagged (NaN) faults with 2e + s on both sides of M.
  3. Record accuracy per cell, detection rate, isolation accuracy using the syndrome only, and the abstention rate at the boundary.
- **Expected.**
  - M = 1: corrupted-changing accuracy close to the time-only filters (the wall).
  - M = 2: DEFER-INCONSISTENT fires, but syndrome-only isolation ≈ 0.5 ± 0.05.
  - M = 3: isolation ≥ 0.8; at e = 1, s = 1 (2e + s = M) v3 abstains, as T1 predicts.
  - TEP: isolation improves steadily from M = 3 to 6.
- **What it means for us.**
  - *Pass:* a theorem visibly predicting real sensor behaviour, the kind of figure reviewers remember.
  - *M = 2 isolation well above chance:* the two learned syndromes are not symmetric; find out why (exogenous leakage, implementation).
- **Time / compute.** 1 day (0.5 on PAMAP2, 0.5 on TEP); 1 CPU-hour.

#### X5 status: PAMAP2 half done, the ladder holds (2026-11-29; 1 seed)

> **In plain words.** The theorem's sensor-count predictions came true on real body sensors:
> - with one sensor, a silent fault is invisible;
> - with two, the method notices that *something* is wrong but cannot say which sensor (a coin flip), so it says "the sensors disagree";
> - with three, it names the right sensor 83% of the time and is more accurate than the standard filter;
> - when one of three is silently wrong *and* another is missing, which is exactly the theorem's limit, it mostly declines to answer.
>
> The one cost: with one sensor missing, the two left can only check each other. The detector's false alarms on real people then make it distrust both, which costs 5.6 points.

**Where.** `caf/exp/x05_ladder.py` (cached X4 fold models; `--smoke` runs one fold). Outputs are in `caf/results/x05/`: `summary.txt`, `fold*.json`. Episodes last 60 s (about 47 steps), with 8 per stream. Silent faults are mimics; flagged faults are NaN dropouts. Every IMU subset is used.

**Results** (8 subjects; accuracy on labelled episode steps; detection and isolation of the silent IMU by the critic's alarms; E7 shares at τ = 0.9).

| M | e | s | 2e+s vs M | HMM fused | Flags-only | Vote | ERASE v3 | Detect | Isolate (ties fail / split) | DEFER-INCONSISTENT |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | > | 0.071 | 0.071 | — | 0.073 | **0.00** | — | 0.00 |
| 1 | 0 | 1 | = | 0.344 | 0.344 | — | 0.352 | — | — | 0.92 |
| 2 | 0 | 1 | < | 0.736 | 0.736 | — | 0.740 | — | — | 0.13 |
| 2 | 1 | 0 | = | 0.503 | 0.503 | — | 0.477 | **0.97** | **0.45 / 0.55** | **0.55** |
| 2 | 1 | 1 | > | 0.091 | 0.091 | — | 0.095 | 0.00 | — | 0.18 |
| 3 | 0 | 1 | < | 0.848 | 0.848 | 0.805 | **0.792** | — | — | 0.03 |
| 3 | 0 | 2 | < | 0.715 | 0.715 | 0.564 | 0.713 | — | — | 0.10 |
| 3 | 1 | 0 | < | 0.756 | 0.756 | 0.725 | **0.805** | 0.91 | **0.83 / 0.84** | 0.05 |
| 3 | 1 | 1 | = | 0.531 | 0.531 | 0.609 | 0.487 | 0.95 | 0.38 / 0.50 | **0.55** |
| 3 | 2 | 0 | > | 0.369 | 0.369 | 0.338 | 0.435 | 0.95 | 0.23 / 0.29 | 0.46 |

**Registered checks.**

| Expectation | Result | Verdict |
|---|---|---|
| M = 1 cannot detect a silent fault; all methods equal (the wall) | detection 0.00; 0.071–0.073 | **holds** |
| M = 2: DEFER-INCONSISTENT fires; isolation 0.5 ± 0.05 | DEFER-INCONSISTENT 0.55; isolation 0.45 (ties as failure) / 0.55 (ties split) | **holds** |
| Criterion 2: M = 2 isolation more than 0.05 above chance means a bug | 0.55 at most | not triggered |
| M = 3: isolation ≥ 0.8 | 0.83 | **holds** |
| M = 3 at e = 1, s = 1 (2e + s = M): v3 abstains | DEFER-INCONSISTENT 0.55; isolation 0.38 | **holds** |

**Self-check.**
- **Smoke vs full run.** The one-fold smoke test showed M = 2 isolation 0.62, which would have triggered criterion 2. Over all 8 folds it is 0.45 / 0.55: small-sample noise.
- **Position bias.** The first-alarm table shows a mild bias toward the ankle IMU: ankle alarms first in 15 of 36 chest-faulty episodes and 11 of 23 hand-faulty ones. There is no consistent "faulty first" signal, which is what the T3c symmetry predicts.
- **The (3, 0, 1) cost is real: −5.6 vs HMM fused.**
  - With one IMU erased, the minimum over partners reduces to the single remaining pair, whose evidence is symmetric.
  - The critic's real-data false alarms (X3: 18.4 per IMU-hour against a bound of 2.81) then raise π on both remaining IMUs.
  - Remedy, registered for X12: re-calibrate h and the burst prior on held-out clean subjects, so the false-alarm rate is honest. *Prediction:* the cost shrinks to within 1–2 points, while (3, 1, 0) keeps a gain.
- **One seed.** The ladder pattern has large margins, e.g. detection 0.00 vs 0.97, so it does not depend on the seed. The accuracy differences of a few points do.

**What it means for us.**
- Fig. 2 (the ladder) has its real-data half for PAMAP2, and it matches the synthetic half from X1 rung for rung. This is currently the paper's strongest real-data result.
- The TEP half (M = 3 to 6) waits for X8.

**Run card.** `.venv\Scripts\python -I caf\exp\x05_ladder.py`: 8 folds, every IMU subset, 8 episodes of 60 s per stream, seed 0, about 6 min. It reuses the cached X4 fold models, so no training. `--smoke` runs fold 101 only and writes to `x05/smoke/` (kept; it is not used in any number).

**Errors and bugs in X5.**

| # | Error | How it was found | Fixed? |
|---|---|---|---|
| 1 | I quoted the position-bias count for hand-faulty episodes as 16 of 40 | number check against `summary.txt` | yes: 11 of 23 |
| — | Not a bug: the smoke run's M = 2 isolation of 0.62 would have triggered criterion 2 | full 8-fold run: 0.45 / 0.55 | the smoke result was not used |
| — | Method weakness, not a bug: (3, 0, 1) costs −5.6 vs HMM fused | the table | open; assigned to X12a |
| 2 | *(found 2026-12-06)* At M = 2 the critic's Mondrian group, "the others' state", is computed from all three IMUs, including the one outside the pair. A small leak of a sensor the subset does not have | code read while writing X12a | kept in X12a so X5 reproduces exactly; isolation at M = 2 stayed at chance, so it did not manufacture isolation. The new endogenous checks group within the subset only. Fix in the paper run |
| 3 | *(found 2026-12-06)* The X12a remedy registered on 2026-11-29 (re-set h) cannot change accuracy: π never sees h | code read before running | design replaced before any run (see "X12a revised") |

**X5 at the calibrated scale (2026-12-06, X12a; the original X5 table stands).**
- The (3, 0, 1) cost improved from −5.6 to **−4.0**, missing the registered −2.0. It is concentrated in subjects 104 (−22.7) and 108 (−16.5).
- (3, 1, 0) gain is **+3.8**, and M = 3 isolation rises to 0.98.
- But detection at (3, 1, 0) falls 0.91 → 0.31, and abstention at (3, 1, 1) falls 0.55 → 0.15.
- M = 2 isolation is 0.53 pooled (chance), or 0.46 with the group leak removed.
- **The ladder figure keeps the c = 1 numbers, with the calibrated row reported beside them.**

**Improve.** Yes, two steps in order:
1. **X12a re-calibration** *(done 2026-12-06, see above)*. Registered prediction: the (3, 0, 1) cost shrinks to within 1–2 points, and (3, 1, 0) keeps its gain.
2. **Only if X12a does not close the cost:** replace the independent per-sensor π with a posterior over fault *patterns* (at most e faulty sensors). With one pair left and symmetric evidence, the state belief then becomes the mixture of the two single-sensor beliefs, instead of discounting both sensors. This is the decoder the coding view (T1) actually implies.

#### Next: X12a, threshold re-calibration on held-out clean data, before X6 (decided 2026-11-29; **superseded 2026-12-06, see the revised X12a below; kept for the record**)

- **Why first.**
  - It is the one open defect shared by X3 (criterion 1: 18.4 false alarms per IMU-hour vs 2.81) and X5 (the −5.6 cost).
  - X6 uses the same kind of learned critic. Without a fixed calibration protocol, X6 would inherit the same violation and have to be re-run.
  - It is cheap: cached models, CPU only, about 1 hour including code.
- **How.**
  - Per fold, choose h per IMU from the clean held-out validation subject, so its alarm rate meets the target of 2.81 per IMU-hour. The validation subject is the only subject that fold's models never trained on.
  - Freeze that h, then measure the test subject's clean alarm rate and the X3 and X5 cells.
  - Report the ratio (test rate ÷ target) per fold.
- **Registered expectations.**
  - Test clean alarm rate ≤ 2 × target in at least 6 of 8 folds.
  - (3, 0, 1) cost within 1–2 points.
  - X3 corrupted-stable gain over flags-only stays positive.
- **If the rate is still above 2 × target:** one subject cannot capture the subject shift. The claim becomes "empirical threshold, rate reported". X6 then calibrates on 2 held-out records per fold.
- **Then X6,** with three lessons pre-registered:
  1. smoke-test one fold first;
  2. cache the fold models;
  3. use the X12a calibration protocol.

#### X12a revised, plus revisions X3-R1 and X4-R1: registered 2026-12-06, before any run

> **In plain words.** My first X12a design could not have worked, for two reasons:
> - The alarm threshold h does not touch the decoder's beliefs. It only decides when an alarm is logged. So changing h could not fix the 5.6-point X5 cost.
> - The person I planned to calibrate on is the same person whose data the detector is already calibrated against. They cannot show how much a *new* person differs.
>
> The revised design turns down the detectors' evidence by one factor c. Each person's c is chosen only from how many false alarms the *other seven* people raised.

**[FLAG] Why the 2026-11-29 design is wrong** (found while reading the code, before running):
1. In `erase_v3` the posterior is π = sigmoid(lo_now + le). The CUSUM Γ only marks alarm events (Γ ≥ h). The unit test "h does not change beliefs" already proves it. So re-calibrating h changes false alarms, detection and isolation, but **never accuracy**, and the registered (3, 0, 1) prediction was mechanically impossible.
2. The second half of the validation subject *is* the conformal calibration set. Tuning h on it is in-sample and would return h ≈ log 1000. It cannot see the between-subject shift that broke criterion 1.

**Design (one knob, chosen for validity only, never by accuracy).**
- **The knob.** Multiply every learned detector's tempered per-step log e-values by one scalar c ∈ {1, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05}.
  - For c ≤ 1, Jensen gives E[e^{cL}] ≤ (E[e^L])^c ≤ 1. So under the calibration distribution the result is still an e-value. c only removes evidence that the shift between people inflates.
  - h = log 1000, α = 0.01, β = 0.05 stay fixed.
- **Nested LOSO selection.** For test subject k, c*₍₋ₖ₎ is the largest c whose clean alarm rate, pooled over the *other seven* folds' clean test streams, is at most the bound of 2.81 per IMU-hour. Subject k's own data never choose its c.
- **Variants, each with its own c*:**
  - ERASE v3 (critic);
  - **ERASE v3 (critic + endo)**, the X11 label-free endogenous checks registered in X4;
  - Recon-FD, calibrated the same way so the baseline gets the same help.
- **Endogenous checks.**
  - Per window and IMU: log SD and log mean |diff|.
  - Each is scored by Mondrian conformal p-values against the clean calibration half of the validation subject, grouped by the others' state.
  - Each is two-sided, since gain faults go both ways (×0.5–0.8 or ×1.25–2.0).
  - The four e-values are averaged (valid without independence), tempered by their own lag-1 factor, zeroed on erased windows, then averaged with the critic's pairwise minimum inside `erase_v3`.
  - No fault labels are used.
- **Same models and same fault schedules.**
  - Cached fold models (X4/X5); the X3, X4 and X5 random generators are replayed in the same order.
  - Reproduction checks at c = 1: X4 critic AUROC and X5 ERASE accuracies must match their result files. X3 can only match approximately, because X3 trained its own models.
  - Smoke test on fold 101 first.

**Registered expectations.**

| # | Claim | Expectation |
|---|---|---|
| 1 | X12a validity (criterion 1, empirical) | c*₍₋ₖ₎ < 1 in every fold. Held-out clean alarm rate ≤ 2 × bound (5.6 per IMU-hour) in at least 6 of 8 folds, for the critic |
| 2 | X5 (3, 0, 1) cost | shrinks from −5.6 to no worse than −2.0 vs HMM fused |
| 3 | X5 (3, 1, 0) gain | stays above +2.0 over HMM fused (was +4.9). The ladder (M = 1 blind, M = 2 chance isolation, M = 3 isolation ≥ 0.8) still holds, with detection possibly lower |
| 4 | X3-R1, critic at c* | corrupted-stable gain over flags-only stays > 0 (was +1.7). Corrupted-changing stays within ±2 of flags-only, so **G2 stays failed**. The original X3 verdicts are not rewritten |
| 5 | X3-R1, critic + endo vs critic | corrupted-stable +1 point or more. Clean-stable no worse than −0.5 |
| 6 | X4-R1, endogenous effect at c = 1 (isolates the endogenous checks) | noise burst ≥ 0.80 (was 0.572; supervised 0.898); gain ≥ 0.60 (was 0.512); rotation, axis swap and saturation each within −0.02 of before; set-B label-free − supervised ≥ −1.0 point |
| 7 | X4-R1, §4.3 condition 3 (label-free beats supervised on B by ≥ 5) | **still not met.** I do not expect +5 |

**Outputs:** `caf/exp/x12a_calib.py` → `caf/results/x12a/` (`summary.txt`, `fold*.json`, log).

#### X12a status: done (2026-12-06; 8 folds, 1 seed, cached models)

> **In plain words.**
> - **False alarms.** X3's false-alarm failure came almost entirely from **one person**. Subject 108 raised 114 false alarms per sensor-hour; the other seven *together* raised 3.0, against a limit of 2.8. Turning the detector down until held-out people pass fixed 7 of 8 people. But because that one person was in every pool, the detector was turned down for everyone. It now catches 16% of fault episodes instead of 41%. Accuracy barely moved: +2.0 points over the fair baseline when one sensor is silently broken.
> - **Per-sensor checks.** Adding simple checks of each sensor's own noise and jitter helped on fault types the detector could not see (gain, noise bursts). It blurred the ones it saw well (rotation, axis swap, mimic). Net: better on unseen faults, worse on the main table. Not adopted as the main method.

**Run card.**
- Main run: `.venv\Scripts\python -I caf\exp\x12a_calib.py`. 8 folds, about 22 min on the RTX 4060. `--folds 101` is the smoke test (166 s); `--summary` rebuilds the summary.
- Self-checks: `x12a_subject108.py`, `x12a_m2check.py`, and `x12a_tradeoff.py` (post hoc, descriptive).
- Outputs in `caf/results/x12a/`: `summary.txt`, `fold*.json`, `subject108_check.txt`, `m2_group_check.txt`, `tradeoff_posthoc.txt`, `x12a_log.txt`.
- Tests: `caf/tests/test_x12a.py` (4 new); the suite has 59 passing.
- Number checks (plan vs result files): `caf\checks\verify_plan_numbers.py` (X2–X5, 49 checks) and `caf\checks\verify_x12a.py` (34 checks). All pass.

**Registered expectations vs results** (critic unless stated; c* = the nested choice).

| # | Expectation | Result | Verdict |
|---|---|---|---|
| 1 | c* < 1 in every fold; held-out clean rate ≤ 2 × bound in ≥ 6 of 8 folds | c* = 0.12 in 7 folds, 0.70 in fold 108. 7 of 8 folds at 0.0–0.6 per IMU-hour; fold 108 at 80.6 | **met**; the pooled rate stays 11.6 because of 108 |
| 2 | X5 (3, 0, 1) cost no worse than −2.0 | −4.0 (0.808 vs 0.848) | **not met** (was −5.6) |
| 3 | X5 (3, 1, 0) gain > +2.0; the ladder holds | gain +3.8. M = 1 detection 0.00. M = 2 isolation 0.53 pooled. M = 3 isolation 0.98. **But** (3, 1, 0) detection fell 0.91 → 0.31 and (3, 1, 1) DEFER-INCONSISTENT fell 0.55 → 0.15 | gain met; the ladder keeps its direction, the abstention rung weakened |
| 4 | X3-R1: corrupted-stable vs flags-only > 0; corrupted-changing within ±2 | +2.0 [+0.9, +3.3]; −1.5 [−3.7, −0.0] | **met**; G2 stays failed |
| 5 | critic + endo vs critic: corrupted-stable ≥ +1; clean-stable ≥ −0.5 | −1.0 [−2.2, −0.2]; −1.8 [−4.7, +0.2] | **not met** |
| 6 | X4-R1 at c = 1: noise burst ≥ 0.80; gain ≥ 0.60; rotation, axis swap, saturation within −0.02; set B − supervised ≥ −1.0 | 0.773; **0.654**; rotation −0.100, axis swap −0.062, saturation +0.013; −1.7 [−3.7, +0.8] | 1 of 4 met (gain) |
| 7 | §4.3 condition 3 still not met | set B −1.7 | as predicted |

**Self-checks.**
- **Reproduction at c = 1.** X4: 16 of 16 (fold, set) AUROCs exact. X5: 320 of 320 accuracies exact. X3: approximate by design, mean +0.2 points and max 2.4, because X3 trained its own models. So the replayed schedules and the batched decoder are correct.
- **Subject 108.** My hypothesis that one IMU was misplaced is **rejected**.
  - The alarms are spread over all three IMUs: 140, 124 and 124.
  - Every pair disagrees, including chest–ankle: mean pair log e +0.49 to +0.57, against −0.26 to +0.06 for the other people.
  - This is a whole-person mismatch. In coding terms, all-pairs disagreement is the syndrome of no single-sensor fault: a *detected, uncorrectable* pattern. The honest output is a stream-level DEFER-AMBIGUOUS, not blame on three sensors.
- **Operating curve** (post hoc, descriptive only; `tradeoff_posthoc.txt`).
  - Without 108 the critic is at **3.03 per IMU-hour at c = 1** and 2.10 at c = 0.7: almost calibrated as it was.
  - The pooled rule let one person set c for everyone. At c = 0.12, detection drops from 0.41 to 0.11 in X3 and from 0.91 to 0.27 in X5 (3, 1, 0), while the X3 accuracy gain only moves from +2.1 to +1.5.
- **(3, 0, 1) per subject at c = 1:** 104 −22.7, 108 −16.5, the other six 0.0 to −3.8. The "symmetric last pair" mechanism is real but person-specific: it bites where that pair is badly calibrated for that person.
- **Criterion 2.** M = 2 isolation shows 0.57 as a mean of per-cell ratios. Pooled over the 135 alarmed episodes it is 0.53 (SE 0.04), so criterion 2 is **not triggered**. With Mondrian groups taken inside the pair (the leak found while writing X12a), it is 0.46. The leak was worth about +0.07 isolation.
- **Why critic + endo dilutes.** The arithmetic mean is the admissible way to merge e-values under arbitrary dependence (Vovk & Wang 2021, *Ann. Statist.*). But when one detector has evidence and the other has none, the mean halves it: −log 2 per step. That is the measured loss on rotation (−0.10), axis swap (−0.06) and mimic (−0.03).

**Errors and bugs in X12a.**

| # | Error | How it was found | Fixed? |
|---|---|---|---|
| 1 | *(mine)* The registered X12a, re-setting h, could not change accuracy, and it calibrated on the calibration subject | code read before running | yes: replaced before any run |
| 2 | *(mine)* My unit test's tolerance was too tight for heavy-tailed e-values: one calibration draw gave a mean of 1.10 | the test failed | yes: validity is now tested over 20 calibration draws, and Jensen exactly on the sample. No seed-hunting |
| 3 | *(mine)* The summary shows M = 2 isolation as a mean of per-cell ratios (0.57); the pooled value is 0.53 | `x12a_m2check.py` | both reported; criterion 2 is judged on the pooled value |
| 4 | *(X5 code)* The M = 2 Mondrian group uses the third IMU | `m2_group_check.txt`: +0.07 isolation | open; fix in the paper run (X5 numbers then move slightly) |
| 5 | *(plan, mine)* The pooled selection rule is hostage to one outlier person | operating curve | X6 registers a robust rule plus a stream-level mismatch check (below) |

**Decisions (2026-12-06).**
- **Main variant stays ERASE v3 (critic).** Critic + endo is not adopted; it is reported as X4-R1, with mixed results.
- **Learned syndromes: no anytime-valid claim.** Nested-LOSO calibration restores per-person validity in 7 of 8 people, at a large cost in detection power. The paper reports both numbers.
- **Registered for X6 now, before any CinC run.**
  1. *Robust selection.* c* = the largest c for which the **median** held-out group's clean alarm rate is ≤ bound. Report the share of groups above 2 × bound.
  2. *Stream-level mismatch check.* If every available sensor is suspect (π ≥ 0.5) on ≥ 50% of the steps in the last 60 s, the stream gets DEFER-AMBIGUOUS. Per-sensor blame is suspended; the HMM keeps running. W = 60 s and q = 0.5 are fixed now. The motivation is post hoc (PAMAP2 subject 108); CinC is the test.
- **X11 (registered):** merge critic and endogenous e-values with fixed weights 0.8 / 0.2 as well as 0.5 / 0.5. Any fixed weights give a valid e-value, and 0.8 / 0.2 costs only log 1.25 when the critic carries the evidence.

#### ERASE v3.1: fixes from X12a's findings and bugs (registered 2026-12-06, before any run)

> **In plain words.** When two sensors disagree, it means "one of these two is broken". The decoder was counting that as evidence against *both*. When only two sensors are left, or when every pair disagrees, it blamed everyone and threw away good information. v3.1 asks first whether the partner is already suspected; if so, the partner explains the disagreement.

**[FLAG] The flaw: shared pairwise evidence is double-counted.**
- The pairwise e-value e_mj tests "m or j is faulty". ERASE feeds it into m's burst chain and, independently, into j's chain, through each one's minimum over partners.
- With clean partners elsewhere this is harmless: the minimum picks the agreeing partner.
- It fails in three cases, which are the measured losses:
  - only one partner is left: X5 (3, 0, 1) −5.6 and (2, 1, 0) −2.6;
  - every pair disagrees: subject 108, 114 alarms per IMU-hour;
  - two sensors are faulty: at (3, 2, 0) the clean sensor disagrees with both and gets blamed.

**Changes (v3.1).**
1. **Explaining away** (method fix, parameter-free).
   - The pairwise term becomes e′_mj = e_mj / ((1 − p_j) + p_j e_mj), with p_j the partner's *predicted* fault probability π_pred, which is known from the past.
   - f(e) = e / (1 − p + p e) is increasing and concave with f(1) = 1. So E[f(e)] ≤ f(E[e]) ≤ 1 and e′ is still an e-value.
   - With clean partners (p ≈ α) it is unchanged, except for a per-step cap of log(1/p) (4.6 nats at α = 0.01).
   - *Known limit, derived before running:* with persistent symmetric evidence at M_avail = 2, both π settle at 1/(1 + √β) ≈ 0.82, not 0.5. So this is a partial fix. The exact fix, a joint posterior over fault patterns, is deferred until it is needed.
2. **Bug fix:** Mondrian groups are computed inside the sensor subset (X5 M = 2 rows).
3. **X11 slice:** critic + endo merged with fixed weights 0.8 / 0.2.
4. **Metric fix:** isolation is pooled over alarmed episodes (total correct ÷ total alarmed), not a mean of per-cell ratios.

**Validation order:** unit tests → X2 part 2 (synthetic, known answers, both seeds) → PAMAP2 X3/X4/X5 through the X12a machinery (same models, same schedules, nested c*). All critic variants in this run, v3 included, use the subset-group fix, so v3.1 − v3 isolates the explaining-away effect.

**Registered expectations.**

| # | Expectation |
|---|---|
| V1 | X2 synthetic, both seeds: v3.1 critic corrupted-changing ≥ v3 critic − 1.0 point; isolation ≥ v3 − 0.05; clean-stream alarms ≤ v3's |
| V2 | PAMAP2 subject 108: clean critic alarm rate at c = 1 falls by ≥ 30% |
| V3 | nested c* > 0.12 in ≥ 6 of 8 folds; X3 detection at c* ≥ 0.25 (v3: 0.164) |
| V4 | X3 at c*: corrupted-stable vs flags-only ≥ +1.5 with CI excluding 0. G2 stays failed |
| V5 | X5 at c = 1, v3.1 − HMM fused: (2, 1, 0) ≥ −1.3 (v3 −2.6); (3, 0, 1) ≥ −4.0 (v3 −5.6); (3, 1, 0) ≥ +3.0 (v3 +4.9); (3, 2, 0) ≥ v3's value |
| V6 | M = 2 isolation (pooled, subset groups) within 0.50 ± 0.05. Explaining away is symmetric, so it cannot create isolation |
| V7 | critic + endo (0.8 / 0.2) at c = 1, X4: rotation and axis swap within −0.03 of critic alone; gain ≥ 0.60; set B vs supervised ≥ −2.0 |

**Decision rules (fixed now).**
- v3.1 replaces v3 as the main variant only if V1 and V4 hold *and* X5 (3, 1, 0) stays ≥ +3.0. Otherwise v3 stays and v3.1 is an ablation.
- critic + endo (0.8 / 0.2) is adopted only if V7 holds *and* its X3 corrupted-stable at c* is no worse than the critic's −0.3.

#### ERASE v3.1 status: done (2026-12-06; X2 two seeds + PAMAP2 8 folds, 1 seed). **Adopted as the main variant by the registered rule**

> **In plain words.** The fix stopped the decoder from counting the same disagreement against two sensors. It cut the false alarms of the problem person (subject 108) by two thirds and kept every gain on the main table. But it has a new blind spot: when **two** sensors are broken at once, each one's suspicion excuses the other, so both escape. That case is beyond what three sensors can fix in theory anyway, but it is a real, measured cost.

**Run card.**
- Unit tests: `caf/tests/test_v31.py` (5 new); the suite has 64 passing.
- X2: `x02_pipeline.py pipeline --v31` and `pipeline --recheck --v31`; part 1 is byte-identical.
- PAMAP2: `.venv\Scripts\python -I caf\exp\x12a_calib.py --v31`. 8 folds, about 20 min. Smoke test `--v31 --folds 101`, 121 s. Output: `caf/results/x12b/` (`summary.txt`, `fold*.json`).
- Reproduction: the v3 critic reproduces X12a exactly on X3, X4 and X5 (M = 1, 3 rows). Only the M = 2 rows move, from the subset-group fix.

**Registered expectations vs results.**

| # | Result | Verdict |
|---|---|---|
| V1 | X2 corrupted-changing 0.965 → 0.968 and 0.906 → 0.916; isolation 1.000 → 1.000 and 0.750 → 0.878; clean alarms 0 → 0 and 4 → 2 | **met** |
| V2 | Subject 108's clean alarm rate at c = 1: 114.2 → 40.3 per IMU-hour (−65%). Pooled over all 8 people: 18.87 → 7.25 | **met** |
| V3 | c* > 0.12 in 8 of 8 folds (0.18 in 7, 1.00 in fold 108). X3 detection at c* 0.158 (needed ≥ 0.25) | **half met** |
| V4 | X3 at c*: corrupted-stable vs flags-only **+1.8 [+0.9, +2.8]**; corrupted-changing −0.8 [−2.1, +0.3] (G2 stays failed) | **met** |
| V5 | v3.1 − HMM at c = 1: (2, 1, 0) −2.4; (3, 0, 1) −5.1; (3, 1, 0) **+5.2**; (3, 2, 0) −1.4 (v3: +6.6) | **1 of 4** |
| V6 | M = 2 isolation, pooled, subset groups: 0.49 at c = 1, 0.50 at c* | **met** |
| V7 | critic + endo (0.8 / 0.2) at c = 1: rotation 0.693 vs 0.734 (−0.041); axis swap −0.008; gain 0.601; set B vs supervised −0.9 [−3.6, +2.1] | **3 of 4** (rotation misses by 0.011) |

**Decisions, by the registered rules.**
- **v3.1 replaces v3** (V1 met; V4 met; (3, 1, 0) +5.2 ≥ +3.0). From here on, X6 onwards use v3.1.
- **critic + endo is not adopted** (V7 missed). It is reported as an ablation. The 0.8 / 0.2 weighting more than halved the unseen-fault gap left by the equal mean: set B −0.9 vs −1.7 (critic alone −4.0). Rotation's cost fell from −0.10 to −0.04.

**Self-check: the new failure, diagnosed.**
- At (3, 2, 0), two mimicking sensors disagree with each other and with the clean one. Under explaining away, each one's pair term with the *other faulty sensor* is explained away by that sensor's suspicion: f(e) → 1, log → 0. The **minimum** over partners then picks that neutral value. Both faulty sensors are cleared and the clean one is not favoured.
- Accuracy at c = 1 falls from 0.435 (v3) to 0.355 (v3.1); HMM fused is 0.369. At c* the cost is −1.2 (0.400 → 0.388). At (3, 1, 1) the cost is −3.1 at c = 1 (0.487 → 0.456) and −0.9 at c*.
- Both cells are at or beyond the correction radius (2e + s ≥ M), where T1 promises nothing. v3's gain there came from double-counting that discounted every sensor, an accidental fallback to the temporal prior. Reported as a limitation, not argued away.
- *Registered for later, not run now* (this would be a third round of development on the same data): trust-weighted partners. Replace the minimum by a mean weighted by (1 − p_j), which stays valid because the weights are known in advance. Prediction: it repairs (3, 2, 0) without losing single-fault isolation. Test it on CinC or TEP first, not PAMAP2.
- **Post hoc sensitivity** (descriptive; the robust rule registered for X6, applied to PAMAP2): the median-over-people rule picks **c = 1.0 in every fold** for both critic variants. That gives 6 of 8 people within 2 × bound, X3 detection 0.41 (v3) and 0.37 (v3.1) instead of 0.16, and corrupted-stable +2.1 / +1.9. So the pooled rule's loss of power was caused by one person. For learned syndromes, the paper should report the median rule plus a per-person alarm-rate table.

### X6. ICU alarms: sensor or world? (PhysioNet/CinC 2015)

- **What (plain).** Each record ends with an ICU monitor alarm, such as "heart stopped" or "dangerously fast rhythm", and experts say whether it was real. We decide whether the alarm is real (the patient changed) or false (a sensor problem) and, if false, which sensor caused it.
- **Why.** The only dataset where the core question has real expert answers. It also has a clear clinical motivation: false alarms cause alarm fatigue.
- **Where.** `data/raw/cinc2015/`, `data/raw/nstdb/`; `caf/data/cinc2015.py`, `caf/exp/x06_cinc.py`; outputs to `caf/results/x06/`.
- **How.**
  1. **Load** with `wfdb`. Per record: 2 ECG leads + ABP and/or PPG at 250 Hz. Use data only up to the alarm (the real-time setting; check the alarm position per record).
  2. **Filter.** ECG band-pass 0.5–40 Hz; ABP/PPG 0.5–8 Hz; 50/60 Hz notch.
  3. **Beat detection per channel.** ECG with `wfdb`'s XQRS; ABP/PPG with slope-sum pulse-onset detection.
  4. **Heads** on 4-s windows with a 1-s stride:
     - Inputs: rate, beat count, RR variability, signal-quality indices, plus a small CNN on the raw window.
     - Latent z ∈ {normal, no pulse/asystole, extreme bradycardia, extreme tachycardia, ventricular tachyarrhythmia}.
     - Labels come from the alarm truth on the last 16 s; earlier windows are unlabelled.
     - Temperature-calibrated.
  5. **Syndromes.**
     - (a) z-syndrome.
     - (b) Raw critic on ECG ↔ pulse pairs (8-s windows). Negatives come from the same record at least 20 s away, *avoiding shifts within ±50 ms of a multiple of the median RR*, because periodic signals make shifted negatives look aligned. Add 20% cross-record negatives.
     - (c) Kalman syndrome (E2b) on RR interval and PTT: does each pulse arrive where the ECG beat predicts?
  6. **Decision at alarm time.** DEFER-SENSOR(m) means "suppress, with a named cause". DEFER-AMBIGUOUS always **keeps** the alarm (safety; this mirrors the 5× penalty on missing a true alarm).
  7. **Metrics.**
     - TPR, TNR, challenge score, per alarm type.
     - Isolation: no channel-level ground truth exists. Use (i) injected NSTDB artifacts on true-alarm and normal segments, where the faulty channel is known; and (ii) the proxy "a false alarm is attributed to an ECG lead". Arrhythmia alarms are ECG-triggered, so a false one should usually be an ECG problem.
- **Expected.**
  - TPR ≥ 0.95, by design.
  - TNR roughly 0.4–0.7 overall:
    - highest for asystole and bradycardia (a flat ECG while pulses continue is a clean inconsistency);
    - lowest for ventricular tachycardia (artifacts mimic it, and a true VT can still produce pulses). VT was reported as the hardest category; verify in the challenge overview.
  - Challenge score within ±5 points of our signal-quality-rule baseline, and below the best challenge entries, which used alarm-specific engineering. Report their published numbers for context.
  - Records with **two** pulse channels should produce more DEFER-SENSOR (isolable); records with **one** pulse channel more DEFER-INCONSISTENT (detectable, not isolable). That is T3c on real clinical data.
- **What it means for us.**
  - *Pass* (TNR ≥ 0.5 at TPR ≥ 0.95, with the predicted isolation pattern): the headline figure and the clinical story.
  - *Low TNR but the correct ladder pattern:* still a strong qualitative result, because the theory predicts the behaviour.
  - *Nothing works:* fall back to the Kalman RR/PTT syndrome and report the learned critic as a negative result.
- **Time / compute.** 4 days. Beat detection ≈ 1 CPU-hour; heads ≈ 1.5 GPU-hours; critic 5 folds × 5 seeds ≈ 3 GPU-hours. RAM 4 GB; disk about 1 GB.

#### X6-v0: lean design, registered 2026-12-06 before any CinC run

> **In plain words.** First version of the ICU test, built to answer the paper's questions without the full four-day build. Each channel (ECG, arterial pressure, finger pulse) guesses whether the alarm is real. A simple physical check asks: does every heartbeat on the ECG produce a pulse a moment later? Our decoder then decides whether to keep the alarm, and which sensor to blame.

**Deviations from the X6 spec above, and why.**
1. **Witnesses.** The two ECG leads share electrodes (X0), so they form **one** witness: per window, the more regular lead's beats are used, and the ECG head sees both leads. Roles are ECG, ABP and PLETH, with a missing channel treated as erased. This makes 2-pulse records (220) M = 3 and 1-pulse records (530) M = 2, which is the T3c test.
2. **Heads.** One gradient-boosted classifier per role on beat and rhythm features (beat count, heart rate, RR CV, max RR gap, amplitude) plus the alarm type. No CNN and no signal-quality features, so the heads do not learn artifacts as features.
   - Labels: windows ending in the last 16 s before the alarm take the alarm's truth; windows from 30–90 s are labelled "condition absent".
   - Temperature is fitted on the validation fold.
3. **Physical syndrome (replaces the learned critic and the Kalman RR/PTT filter in v0).** Pairwise beat-timing agreement per 4-s window:
   - ECG→pulse beats count as matched within [+0.05, +0.6] s; ABP↔PLETH within ±0.3 s.
   - Suspicion = 1 − the symmetric matched fraction. Two silent channels agree (true asystole).
   - Scores are turned into conformal e-values against the 30–90 s segments of the *training* records, per pair type, and tempered by their lag-1 factor.
   - The learned critic is deferred to X6b, and only if v0 is weak.
4. **Calibration of c.** CinC has no patient IDs, so the registered median-over-people rule cannot be applied. c* is chosen on the **validation fold's** 30–90 s segments, pooled, with rate ≤ bound. These segments were used neither to build the conformal tables nor to choose τ.

**Fixed a priori.**
- Windows of 4 s with a 1-s stride; the decision segment is the last 60 s.
- Two-state HMM {condition absent, present} with stay probability 0.97; prior = the alarm type's training base rate.
- α = 0.01, β = 0.05, h = log 1000.
- Keep the alarm iff P(present) ≥ τ, with τ the largest value giving TPR ≥ 0.95 on the validation fold.
- The stream-level mismatch check from X12a: if all available roles have π ≥ 0.5 on ≥ 50% of the last 60 s, return DEFER-AMBIGUOUS and **keep** the alarm.
- Decoders: ERASE v3 and v3.1. The main variant follows the X12b decision rule.

**Baselines.**
- Monitor: keep every alarm.
- Flags-only fused heads: the same heads and flags, no syndrome.
- SQI rule (a priori): suppress iff some pulse channel in the last 16 s has ≥ 4 beats with RR CV < 0.2 and a heart rate outside the alarm's range. That is HR ≥ 45 for asystole and bradycardia, and HR ≤ 130 for tachycardia, VT and VF.

**Isolation test (known faulty channel).** On test records, take the 30–90 s segment and inject a fault into one role for the last 20 s:
- ECG: NSTDB `em` added to both leads at 0 dB;
- pulse: flatline plus small noise (lead-off).

Score whether the faulty role alone ends with π ≥ 0.5 (isolated) or the decoder gives DEFER-INCONSISTENT, split by M.

**Registered expectations (adding to the X6 spec above).**

| # | Expectation |
|---|---|
| C1 | ERASE at TPR ≥ 0.95: TNR 0.4–0.7 overall; highest for asystole and bradycardia, lowest for VT |
| C2 | ERASE TNR > flags-only fused heads at matched TPR (the syndrome adds value) |
| C3 | Challenge score within ±5 of the SQI rule |
| C4 | Injected faults: M = 3 isolation ≥ 0.7; M = 2 isolation ≤ 0.6 with DEFER-INCONSISTENT ≥ 0.5 (T3c on clinical data) |
| C5 | Real false alarms suppressed with a named cause: the share of DEFER-SENSOR is higher in 2-pulse than in 1-pulse records |
| C6 | Of the named causes for false arrhythmia alarms, ≥ 60% name the ECG (the alarms are ECG-triggered) |

**Amendments, 2026-12-06, before any CinC data was processed** (both are flaws in my own registration):
1. **The stream-level mismatch rule applies only when M_avail ≥ 3.** At M = 2, "both suspect" is the normal signature of a *single* fault (T3c), not an uncorrectable pattern. Applied there, it would keep every 1-pulse false alarm. This also corrects the rule as written in the X12a decisions.
2. **C5 is measured as the share of suppressed false alarms with *exactly one* role suspect (π ≥ 0.5)**, not by the DEFER-SENSOR label. `decide` never emits DEFER-SENSOR at M = 2, so the original C5 was true by definition.
3. **The pulse fault in the isolation test is a *mimic*:** the role's own signal from 0–20 s, replayed at 70–90 s. A flatline would trip the hard flatline flag and test only the erasure path.

**X6-v0 smoke test (fold 0, 153 test records): failed. Not run further.**
- With a known injected fault, the syndrome flagged no sensor in **92–94%** of cases (M = 3 isolation 0.03). v3 and v3.1 give identical numbers.
- ERASE (beat): TPR 0.867, TNR 0.548, score 55.7. Flags-only fused: TPR 0.950, TNR 0.538, score 64.8. The a-priori SQI rule: TPR 0.483, TNR 0.753, score 35.7, a badly tuned rule kept as registered.
- [FLAG] **Root cause (my design error).** The ECG→pulse matching window (0.80 s for PLETH, 0.55 s for ABP) is as wide as a heartbeat (about 0.75 s). Any pulse matches *some* ECG beat, so agreement measures **rate, not timing**, and a replayed pulse at the same rate looks perfect.
- **Second cause.** 4-s windows at a 1-s stride overlap by 3 s, giving ρ = 0.83 and a tempering factor of 0.092. Each window's evidence is divided by about 11.
- The heads and decision layer work (TNR 0.54 at TPR 0.95 is in the registered C1 band). Only the syndrome is broken.

#### X6-v1: the plan's own E2b pulse-transit-time syndrome (registered 2026-12-06, after the v0 smoke and before any v1 run)

Fold 0's test records informed this redesign. It is disclosed, and the result is reported with and without fold 0.

**Syndrome** (replaces v0's beat agreement; everything else is unchanged).
- For each pair (ECG→ABP, ECG→PLETH, ABP→PLETH), every source beat t_i is paired with the first unused partner beat in [t_i + lo, t_i + hi]. The delay d_i is the transit time.
- A Kalman random walk tracks the delay: q = (5 ms)² per beat, fixed a priori. v comes from the IQR of successive delay differences on *training* records' 30–90 s segments. Delays here are continuous at 4-ms resolution, unlike the binned cadence of X7.
- Per beat: e_i = U(d_i) / ((1 − ε) N(d_i; prediction, P + v) + ε U(d_i)), with ε = 0.05 and U uniform on [lo, hi].
  - Under the contaminated-Gaussian null, E[e_i] = ∫ U = 1, so e_i is an e-value. It is capped at 1/ε = 20.
  - It is computed from the past, so the product over beats is a test martingale under the model.
- The filter updates only on inliers (|d − m| < 4 sd). A beat with no partner gives no evidence (a lost pulse is the flatline flag's job).
- Log e is summed per 1-s step, over beats in (t − 1, t]. Each beat counts once: **no window overlap, no tempering, no conformal step.**
- The filter warms up from 0 s (calibration segment) and 180 s (decision segment); warm-up steps are not scored.
- The pair value is symmetric, pair_loge[m, j] = pair_loge[j, m]. ERASE takes the minimum over partners, so at M = 3 the faulty role is the one that breaks both of its pairs.
- c* on the validation fold, as before. Expectations C1–C6 are unchanged.
- **Amendment (2026-12-06, from a synthetic unit test, before any v1 run on CinC).**
  - The uniform alternative has no power against a slowly drifting phase. The Gaussian null (prediction sd ≈ 12 ms) has a higher density than U = 1/0.55 s up to |z| ≈ 2.5, so a replayed pulse drifting 20–30 ms per beat gives *negative* evidence.
  - The alternative becomes T3's **own-past alternative**: the partner beat time is predicted from the partner's *own* previous beat plus its own RR estimate. That is an EWMA with weight 0.3, updated only for RR within [0.6, 1.6] × the estimate, with sd 50 ms and the same ε-uniform mixture.
  - e = g / f₀ with g known from the past, so E_{f₀}[e] = ∫ g ≤ 1. The truncation to the matching window makes this approximate, by the factor 1 / P_{f₀}(window) ≈ 1.
  - *Known blind spot:* a **constant** phase shift becomes a new stable transit time, which the re-lock rule absorbs after 5 beats.

#### X6 status: X6-v1 done; main claim not supported on CinC (2026-12-06; 750 records, 5 folds, 1 seed)

> **In plain words.**
> - **What works.** The system keeps 95% of real ICU alarms and silences about half the false ones (TNR 0.51). That is in the range we predicted.
> - **What doesn't.** Almost all of that comes from each channel's own heart-rate reading. The part that is ours (checking that every heartbeat on the ECG produces a pulse at the right moment) changes the keep-or-silence decision on only 19 of 750 alarms, with no measurable gain.
> - **Why.** On real patients the timing check raises too many false alarms of its own: missed beats, irregular rhythms. Turning it down enough to be safe also makes it nearly blind.
> - The theory's pattern is still visible, only weak: with a second pulse sensor, the system names a single culprit five times more often.

**Run card.**
- `.venv\Scripts\python -I caf\exp\x06_cinc.py`: 5 folds, about 3 min per fold on CPU, after a one-time extraction (windows about 5 min, beats about 5 min, cached in `data/proc/cinc2015/x06_{windows,beats}.pkl`). `--folds 0` is the smoke test; `--summary` rebuilds the summary.
- Output: `caf/results/x06/` (`summary.txt`, `fold*.json`, `x06_log.txt`). The v0 smoke result is kept in `caf/results/x06/v0_smoke/`.
- Tests: `caf/tests/test_x06_ptt.py` (2).

**Results on real alarms** (keep the alarm iff P(present) ≥ τ, with τ chosen for TPR ≥ 0.95 on the validation fold).

| Method | TPR | TNR | Score | TNR by type (Asys / Brady / Tachy / VT / VF) |
|---|---|---|---|---|
| Monitor (keep all) | 1.000 | 0.000 | 39.2 | 0 everywhere |
| SQI rule (a priori) | 0.483 | 0.739 | 35.3 | 0.75 / 0.86 / 0.56 / 0.73 / 0.67 |
| Flags-only fused heads | 0.949 | 0.507 | 63.0 | 0.76 / 0.74 / 0.89 / 0.35 / 0.50 |
| ERASE v3 (PTT) | 0.949 | 0.509 | 63.1 | 0.72 / 0.77 / 0.89 / 0.37 / 0.50 |
| **ERASE v3.1 (PTT)** | 0.949 | **0.513** | **63.3** | 0.73 / 0.79 / 0.89 / 0.37 / 0.52 |
| ERASE v3 (z) | 0.942 | 0.491 | 61.2 | 0.72 / 0.77 / 0.67 / 0.35 / 0.48 |

- v3.1 − flags-only, bootstrap over records: score **+0.37 [−1.86, +2.63]**, TNR +0.007 [−0.009, +0.022]. The decision is the same on **731 of 750 records**.
- c* per fold: v3 (PTT) 0.05–0.18; v3.1 (PTT) 0.18–0.50; z 0.7–1.0.

**Injected faults** (known faulty role; outcome at the last step; v3.1).

| | isolated | wrong | both / multiple | missed |
|---|---|---|---|---|
| M = 3, all faults (n = 603) | 0.16 | 0.08 | 0.04 | 0.72 |
| M = 3, PLETH mimic | 0.25 | 0.07 | 0.03 | 0.65 |
| M = 2, all faults (n = 1,111) | 0.02 | 0.03 | 0.28 | 0.68 |
| M = 2, PLETH mimic | 0.04 | 0.01 | **0.47** | 0.49 |
| M = 2, ECG em noise | 0.01 | 0.04 | 0.10 | 0.85 |

**Registered expectations.**

| # | Result | Verdict |
|---|---|---|
| C1 | TNR 0.513 at TPR 0.949. Lowest for VT (0.37); highest for tachycardia (0.89, only 9 false alarms), then bradycardia (0.79) and asystole (0.73) | **met** (band and lowest type); ordering mostly right |
| C2 | v3.1 − flags-only TNR +0.007 [−0.009, +0.022] | **not met**: no measurable syndrome effect |
| C3 | 63.3 vs the SQI rule's 35.3 | outside ±5, but my a-priori SQI rule is a bad baseline (TPR 0.48); not informative |
| C4 | M = 3 isolation 0.16 (needed ≥ 0.7); at M = 2, isolation 0.02 ✓ but "both suspect" 0.28 (needed ≥ 0.5) | **not met**; the direction (M = 3 isolates, M = 2 shows both suspect) holds |
| C5 | exactly one role suspect among suppressed false alarms: 2-pulse **0.24** vs 1-pulse **0.04** | **met** |
| C6 | ECG share of named causes 0.43 (n = 23) | **not met** |

**Self-checks.**
- **Validity holds.** Mean log e per step on clean validation segments is negative for every pair in every fold (−0.30 to −2.09). But the alarm *rate* still needed c* ≤ 0.5: detection errors and arrhythmic stretches make the transit-time errors burst together, which breaks the model's independence. The X12a/X7 lesson repeats: on real data, **validity costs most of the power**.
- **v3.1 > v3 on single faults again:** M = 3 isolation 0.16 vs 0.10; c* 0.18–0.50 vs 0.05–0.18.
- **ECG `em` noise at 0 dB is mostly missed** (0.80–0.86). XQRS still finds the QRS complexes, so the beat times, and so the alarm decision, barely change. That is arguably the right outcome, but it means this injection does not test ECG isolation.
- **Fold 0 informed the v1 redesign**, so the cleaner number is folds 1–4. That split was not computed separately; flagged as open.

**Errors and bugs in X6.**

| # | Error | How it was found | Fixed? |
|---|---|---|---|
| 1 | *(mine)* The mismatch rule applied at M = 2 | design review before any data | yes: amendment 1 |
| 2 | *(mine)* C5 was true by definition | design review before any data | yes: amendment 2 |
| 3 | *(mine)* The SQI baseline read only the last 4 s | code review before the smoke test | yes |
| 4 | *(mine)* Many-to-one beat matching (chance matches at high heart rate) | sanity check on 5 records | yes: one-to-one |
| 5 | *(mine)* ABP→PLETH lag window centred on 0; the true median is +0.38 s | measured on fold-0 training records | yes |
| 6 | *(mine)* **v0's matching window was as wide as a heartbeat, so the check saw rate, not timing** | v0 smoke test (92–94% missed) | yes: v1 (PTT Kalman) |
| 7 | *(mine)* The uniform alternative had no power against a drifting phase | synthetic unit test | yes: own-past alternative |
| 8 | *(mine)* The summary header still said "X6-v0" | final read | yes |
| — | Known blind spot: a constant phase shift is absorbed by the re-lock rule | unit-test design | open, documented |

**What it means for us** (decision for the user; see the closing note).
- **§4.3 condition 2 (the main empirical claim on CinC) is not supported.** On both real datasets, every gain comes from the heads plus hard flags. The learned or physical syndrome either adds a small amount (PAMAP2 corrupted-stable +1.8) or nothing measurable (CinC).
- What survives on real data:
  - the ladder pattern (X5);
  - physical > task checks (X7: about 2×; CinC pulse mimics are detected 4–6× more often by PTT than by z);
  - validity: the e-values have a negative drift on clean data.
- The consistent failure mode, seen in X3, X12a, X7 and X6, is **calibration across people and records**: honest validity forces c ≪ 1, which removes the power.
- The highest-value next step is therefore test-time self-calibration: each stream's e-values calibrated against *its own* recent clean past (a conformal test martingale). It targets exactly that failure. To be registered before any run.

### X7. Physical vs task parity, and the Kalman syndrome

- **What (plain).** Compare three ways of checking agreement:
  - by the answer itself (the task label);
  - by a learned network on the raw signals;
  - by a Kalman filter on a physical quantity (heartbeat-to-pulse delay, step rhythm).
- **Why.** Tests P5-iii (checking the physical common cause is faster) and E2b (the Kalman check is exact and competitive). Synthetic C2 gave 12.7× more evidence per step; C3 showed the Kalman version is exact under smooth dynamics.
- **Where.** `caf/exp/x07_parity.py`, reusing X3 and X6 models.
- **How.** For each syndrome type, on clean and fault-injected data:
  1. Estimate L̂ (mean of −σ on misaligned clean pairs, and the conditional version on consecutive windows).
  2. Measure delay, isolation and ARL.
  3. Repeat on PAMAP2 (cadence).
- **Expected.**
  - Physical checks (learned or Kalman) have L̂ at least 3× the task check, and 2–5× shorter delays. The synthetic 12.7× is an upper bound, since there the model was exact.
  - On CinC, Kalman ≈ learned, because beat timing is well modelled. On PAMAP2, learned > Kalman, because cadence is a crude feature and the critic sees more.
  - The Kalman ARL is closest to its target, since it is exact up to misspecification.
- **What it means for us.**
  - *Pass:* both the critic and the Kalman filter earn their place.
  - *Physical ≈ task:* the physical coupling is weaker than expected; simplify the method to the z-syndrome and say so.
- **Time / compute.** 1.5 days; 2 GPU-hours; 1 CPU-hour.

#### X7 (PAMAP2 half): registered 2026-12-06, before running

**Design.**
- Same cached fold models. Per subject: the clean test stream plus 3 schedules of 8 mimic episodes of 60 s (one silent IMU at a time, M = 3). Three syndromes are scored on identical windows.
  - **Task:** the z-syndrome on the heads' scaled likelihoods. Mondrian conformal against the validation half, tempered.
  - **Learned physical:** the critic, minimum over partners. Tempered conformal.
  - **Kalman physical:** leave-one-IMU-out Kalman syndrome on step cadence.
    - Cadence is the dominant 0.5–3.5 Hz frequency of the three accelerometer axes, zero-padded FFT of the 2.56-s window.
    - There is no cadence, and so no evidence, when that band holds < 50% of the 0.2–20 Hz power (static postures).
    - The latent is a random walk. v and q are set by robust moments (MAD) on the training subjects' clean windows.
    - It is exact under its own model, so it is **not** conformalised or tempered.
- **Metrics:**
  - L̂ = mean per-step log e on the faulty IMU's mimic windows; also the clean mean log e;
  - delay with the CUSUM restarted at onset, for h ∈ {log 20, log 100, log 1000}, giving slope × L̂ and the offset C;
  - first-alarm isolation;
  - clean-stream alarm rate per IMU-hour vs the bound at each h.
- Decoder-free (syndrome level), at c = 1.

**Registered expectations.**

| # | Expectation |
|---|---|
| X7-1 | L̂ of the critic ≥ 3 × L̂ of the z-syndrome |
| X7-2 | Critic delay 2–5× shorter than z at h = log 1000 |
| X7-3 | Critic > Kalman in L̂ and detection. Cadence carries no phase, and a mimic of the same activity keeps the cadence (X1) |
| X7-4 | The Kalman clean alarm rate is closest to its bound (an exact model), i.e. the smallest ratio to the bound of the three. *Risk, stated now:* harmonic jumps in the cadence are heavy-tailed, which may break the Gaussian model |
| X7-5 | (X1) The offset C is larger for z (task memory) than for the critic (physical) |

#### X7 status: PAMAP2 half done (2026-12-06; 8 folds, 192 mimic episodes, 23.9 clean IMU-hours; 1 seed)

> **In plain words.**
> - The physical check (the critic, which looks at how the raw signals line up in time) beats the check based on the class guesses on every measure. It collects twice the evidence per step, catches faults sooner, names the right sensor 96% of the time against 75%, and raises fewer false alarms.
> - But the advantage is about 2×, not the 3× or more we predicted from simulation (12.7×).
> - The hand-built physical check (a Kalman filter on step rhythm) fails on wearables. Step rhythm measured from short windows is too jumpy for its Gaussian model, so it raises false alarms everywhere.

**Run card.**
- `.venv\Scripts\python -I caf\exp\x07_parity.py`: 8 folds, about 2 min, cached models. `--folds 101` is the smoke test.
- Output: `caf/results/x07/` (`summary.txt`, `fold*.json`, `x07_log.txt`).

**Results** (syndrome level, c = 1; delays with the CUSUM restarted at onset; L̂ = mean log e per step on the faulty IMU's mimic windows).

| Syndrome | L̂ (loco / static) | Clean mean log e | Detection at log 1000 | Median delay | Isolation | False alarms ÷ bound at log 20 / 100 / 1000 |
|---|---|---|---|---|---|---|
| Task (z) | 0.423 (0.520 / 0.328) | 0.001 | 0.85 | 11.0 | 0.75 | 0.6 / 1.8 / 11.6 |
| **Learned physical (critic)** | **0.855** (0.992 / 0.720) | −0.161 | **0.96** | **7.0** | **0.96** | 0.3 / 1.0 / 6.7 |
| Kalman, cadence (as registered) | 4.202 (meaningless: see clean) | **+2.339** | 0.89 | 5.0 | 0.18 | 2.2 / 9.5 / **83.5** |
| Kalman, plain moments *(post hoc)* | 0.079 | 0.016 | 0.30 | 23.0 | 0.55 | 0.3 / 0.8 / 5.0 |

| # | Expectation | Result | Verdict |
|---|---|---|---|
| X7-1 | L̂ critic ≥ 3 × z | 2.02× | **not met** |
| X7-2 | Critic delay 2–5× shorter | 11.0 vs 7.0 steps: 1.57× | **not met** |
| X7-3 | Critic > Kalman in L̂ and detection | detection 0.96 vs 0.89, isolation 0.96 vs 0.18. The Kalman L̂ is inflated by misspecification (clean +2.34) | **met on detection and isolation**; L̂ not comparable |
| X7-4 | Kalman closest to its bound | 83.5× as registered (the worst); 5.0× post hoc (the best, but nearly blind) | **not met**; the stated risk occurred |
| X7-5 | Offset C: z > critic | 0.5 vs −0.1 steps | direction holds; size negligible |

**Self-checks.**
- **Why the registered Kalman fails** (found in the smoke run, kept as registered).
  - Most IMU pairs land on the same FFT peak bin, so the MAD of their cadence differences is near 0: v = 0.0105–0.0419.
  - The real error is heavy-tailed: harmonic jumps (picking 2× the cadence) and the 0.1-Hz bin grid. Under a light-tailed Gaussian each jump becomes a huge log e.
  - Plain moments (v = 0.22–0.28) restore rough calibration (5.0×) but drown the signal. The Kalman syndrome is exact only if its model is; **a 2.56-s cadence estimate is not a Gaussian measurement**.
  - Fix for CinC: beat timing is millisecond-precise, which is the setting where E2b was meant to work (the X7 spec says "On CinC, Kalman ≈ learned").
- **Why 2×, not 12.7×.**
  - The synthetic 12.7× assumed exact models.
  - Here the critic's own validity cost (6.7× bound at c = 1, the same subject-shift problem as X3) and weaker static-posture evidence (0.72 vs 0.99) both narrow the gap.
  - The z-syndrome's clean mean is ≈ 0, not negative: it is badly calibrated on new people (X2), which inflates its L̂ too. So 2.0× is, if anything, an *underestimate* of the clean separation: L̂ − clean mean gives 1.02 vs 0.42 = 2.4×.
- **X1's offset C did not appear.** The z offset is 0.5 steps, not the ~17 predicted for persistent states. One reading: PAMAP2 mimics replay a segment ≥ 60 s away, usually from a *different* activity, so the replay rarely shows the true state. That is unlike X1's persistent-state replays. Not tested further.

**What it means for us.**
- P5-iii holds in direction on real wearables (physical > task on all five measures), at about 2×, not the order of magnitude. The paper states 2× with this table.
- "Kalman ≈ learned" is **not** supported on PAMAP2; the Kalman check is unusable here. Its test moves to CinC (beat timing, X6/X7 CinC half).

**X7 CinC half** (from the X6-v1 run; physical = PTT Kalman, task = z-syndrome on the heads; same records and injections).

| | Physical (PTT, v3) | Task (z) |
|---|---|---|
| Injected PLETH mimic, M = 2: detected (1 − missed) | **0.49** | 0.08 |
| Injected ABP mimic, M = 2: detected | **0.39** | 0.10 |
| Injected faults, M = 3: isolated | 0.10 (v3.1: 0.16) | 0.07 |
| Real alarms: TNR at TPR ≈ 0.95 | 0.509 | 0.491 |
| Clean validation mean log e | −0.30 to −2.09 (all negative) | (conformal) |

- On beat timing the Kalman check **is** valid (negative drift on clean data): ms-precise beats fit its model, wrist cadence did not. That is the X7 spec's prediction, "Kalman on CinC".
- It detects replayed pulses **4–6× more often** than the task check at M = 2. The planned learned ECG↔pulse critic (X6b) was not built, so "Kalman ≈ learned" on CinC is untested.
- **Errors in X7:** (1) the registered MAD moment estimate (a design error, kept and reported); (2) dead code `if True else None` and an empty-slice warning in `kalman_params`, fixed before the full run.

### X8. Process fault vs sensor fault (Tennessee Eastman)

- **What (plain).** In a simulated chemical plant, tell a real plant fault (a stuck valve, a feed change) from a broken gauge, using 5–6 groups of gauges that physics links together.
- **Why.** A second field, M-scaling up to 6, and the field's classic confound: in contribution plots, process faults and sensor faults look alike. It also has a strong classical baseline, the GOS Kalman bank.
- **Where.** `data/raw/tep_rieth/` → `data/proc/tep/`; `caf/data/tep.py`, `caf/exp/x08_tep.py`.
- **How.**
  1. Channels = variable groups by unit: feed, reactor, separator, stripper, compressor, analysers. Standardise on fault-free training runs.
  2. Heads: small TCN per group over 20-sample (1-hour) windows, classifying normal + 20 faults. HMM with sticky transitions, since faults persist.
  3. Critic per group vs the rest.
  4. Baselines: PCA T²/SPE + Dunia–Qin index; GOS bank of leave-one-group-out Kalman filters on a linear model identified from normal data (ARX or subspace identification); cross-modal reconstruction FD.
  5. Inject sensor faults on one group: bias 2–4σ, drift, stuck, precision loss. Half of them overlap process-fault onsets.
  6. Leave-3-process-faults-out test: does the critic raise false sensor alarms on process faults it never saw?
- **Expected.**
  - **Process-fault detection:** comparable to the PCA baselines. Faults 3, 9 and 15 are nearly undetectable for every method; they are widely reported as hard in the TEP literature (verify). This illustrates D ≈ 0 (T3b).
  - **Sensor-fault isolation:** ≥ 0.9 for bias/stuck ≥ 2σ at M = 6, and at least 10 points better than the Dunia–Qin index when a process fault happens at the same time.
  - **GOS-Kalman:** strong on bias faults near the operating point; weaker when a process fault moves the plant away from the linear model. That is where the learned critic should win.
  - **Unseen process faults:** more false sensor alarms (an honest limitation; the critic's notion of "clean" must cover the states it will meet).
- **What it means for us.**
  - *Pass:* a second field and the M = 6 ladder.
  - *The unseen-fault result* sets the limitations paragraph: how much state coverage the critic needs.
- **Time / compute.** 3 days. 2 GPU-hours; 3 CPU-hours (conversion, PCA, GOS). Peak RAM 8–10 GB during conversion; disk 3–5 GB. **First cut if behind schedule.**

#### X8 lean design: registered 2026-12-07, before any X8 run

> **In plain words.** One plant, six groups of gauges, 21 plant states (normal + 20 process faults). We break one gauge at a time and ask two questions: does the method blame the right group, and does it stay quiet when the *plant* changes but every gauge is honest? Everything about the method is fixed in advance from X3–X7; nothing is tuned on test runs.

**Data and splits (all from X0).** Rieth et al. TEP, 3-min samples. Training runs 1–40 of every fault train the models; runs 41–45 (val A) give early stopping, temperature, conformal tables and tempering; runs 46–50 (val B) choose c (the X12a validity rule). Test: all 50 fault-free testing runs and testing runs 1–10 of each fault 1–20 (250 runs, 48 h each, process fault from 8 h). Standardised with fault-free training statistics.

**Model (ERASE v3.1, as adopted).**
- Channels: the six unit groups of `caf/data/tep.py` (9/5/7/7/5/19 variables, zero-padded to 19). Windows of 20 samples (1 h), hop 4 (12 min, 5 steps per hour). Window label = the run's fault if the window starts at or after onset, normal if it ends before, else unlabelled.
- Heads: the X3 CNN per group, 21 classes. HMM with transitions and prior from training labels.
- Critic: the X3 critic (flat pooling; the encoder projection now uses the true conv output length, identical for L = 256). Trained on clean windows of every known process fault; negatives from the same run ≥ 2 h away.
- **No exogenous checks.** TEP has no missing data, and the X3 clip rule misfires on 20-sample windows and on sample-and-hold analysers. Every alarm must come from a syndrome.
- Burst prior α = 0.01, β = 0.05 per step; h = log 1000. Bound: e^−h per group-step = 0.005 alarm events per group-hour.

**Baselines (each with its own c* by the same rule, where it has a log e-value).**
- *HMM fused* (no syndrome; equals flags-only here, since there are no flags).
- *ERASE v3 (z)*, *ERASE v3 (critic)*, *Recon-FD* (X3 MLP, same decoder).
- *GOS-ARX* (same decoder): one leave-one-group-out ridge predictor per group, of its window means from the other groups' window means now and one step back, identified on **fault-free** training runs (the classical observer bank in innovations form; not a full subspace Kalman). Score = Mahalanobis residual, then Mondrian conformal like the others.
- *PCA SPE + RBC* (its own rule): PCA on fault-free training window means (90% variance). Sensor alarm when SPE exceeds its 99.9% fault-free val A quantile; blamed group = arg max of reconstruction-based contribution (Alcala & Qin 2009) over group directions, each normalised by its own 99.9% fault-free quantile. For state detection: T² or SPE above their 99% limits.

**Sensor faults.** One transmitter at a time: a random **xmeas** variable of a random group (manipulated variables are commands, not gauges). Families: bias 2–4σ (random sign); drift ramping to 2–4σ; stuck at the last clean value; precision loss (added noise of 1–2σ). Duration 4–12 h. Half start within ±1 h of the process-fault onset, half at random. Two faulted copies of every test run, plus its clean copy. Injection is offline (open loop): the plant's controllers never see the fault. That is a stated simplification.

**Extra tests.**
- *Ladder (X5's TEP half):* ERASE v3.1 (critic) on every subset of M = 2…6 groups that contains the faulty group. Mondrian groups and calibration groups are recomputed within the subset (the X5 leak fix). c* is the one chosen at M = 6.
- *Unseen process faults:* the whole model (heads, critic, Recon-FD) is retrained and recalibrated without faults {1, 12, 14} (a step, a random variation, a sticking valve; fixed now). We compare false sensor alarms on their clean test runs against the main model.

**Registered criteria.**

| # | Criterion | Pass if |
|---|---|---|
| X8-1 | Process-fault detection | ERASE v3.1 and HMM fused mean FDR over the 17 detectable faults ≥ PCA (T² ∨ SPE) − 0.10; faults 3, 9, 15 FDR ≤ FAR + 0.10 for every method (D ≈ 0, T3b) |
| X8-2 | Sensor-fault isolation (M = 6) | ERASE v3.1 (critic) isolation ≥ 0.9 on bias and stuck episodes |
| X8-3 | The classic confound | On episodes in process-fault runs, ERASE v3.1 isolation ≥ PCA-RBC + 0.10 (run bootstrap CI reported) |
| X8-4 | GOS near the operating point | GOS isolation on bias: normal runs > process-fault runs |
| X8-5 | Validity | Clean copies, false sensor alarms ≤ 2 × bound: (a) fault-free runs, every syndrome method; (b) known-process-fault runs, ERASE v3.1. PCA-RBC expected far above (the confound) |
| X8-6 | Unseen process faults | Leave-3-out false sensor alarm rate on faults {1, 12, 14} > the main model's (direction only; the size sets the limitation) |
| X8-7 | Ladder (T3c) | Isolation at M = 2 ≤ 0.6; at M = 3 ≥ M = 2 + 0.2; non-decreasing within ±0.05 from 3 to 6 |
| X8-G | State under sensor faults | ERASE v3.1 − HMM fused accuracy on corrupted windows, run bootstrap CI (reported, the X3 G2 analogue) |

**Run.** `.venv\Scripts\python -I caf\exp\x08_tep.py` (1 seed; `--smoke` = 2 test runs per fault, 4 head epochs, 2 critic epochs). Results in `caf/results/x08/`.

**Amendment (2026-12-07, after the smoke test, before any full-run evaluation).** X8-1's detection rule is now *FDR at matched FAR*. Each method's threshold on its score is the 99% quantile over the fault-free validation runs 41–50: 1 − P(normal) for the decoders, and for PCA the maximum of T² and SPE, each over its 99% limit. The smoke showed that "most likely state ≠ normal" fires on 70% of fault-free steps: faults 3, 9 and 15 are indistinguishable from normal and share its belief. Compared that way, FDR would be meaningless.

#### X8 status: done (2026-12-07; 250 test runs, 500 broken-gauge episodes, 1 seed)

> **In plain words.** On the chemical plant, the method finally keeps its promise **at full strength**: validation and test runs come from the same simulator, so no turning down was needed (c* = 1 for every detector, against 0.12–0.5 on people and ICU records). It also fixes the field's classic confusion. During real plant faults with honest gauges, classical PCA blames a gauge about 0.5 times per group-hour, while ERASE's critic blames one almost never (0.0001). The weakness is power. The learned critic notices only 7% of single broken gauges, though it names the right group 36 times out of 37 when it does. The heads-based check (z) notices 40%, and ties the strongest PCA on correct isolations per episode with 77× fewer false blames during process faults. The ladder holds from M = 3 up. At M = 2 isolation is above chance, because a broken gauge often looks wrong *on its own*, which is information T3c does not cover.

**Run card.**
- Command: `.venv\Scripts\python -I caf\exp\x08_tep.py` on the RTX 4060. Fit: main model 571 s, leave-3-out model 431 s, 16.8 min wall in all (cached in `data/proc/models/x08_{main,l3o}.pt`). Evaluation: 92 s from the cached models. Post-hoc M = 2 check: `caf\exp\x08_m2check.py`, about 90 s.
- Outputs in `caf/results/x08/`: `summary.txt`, `results.json` (every episode and fault), `m2_check.txt`, logs. `summary_run1.txt` / `results_run1.json` are the first evaluation, before the post-hoc PCA was added. All non-PCA lines are byte-identical between the two (reproducible from the cache).
- Models: heads val acc 0.40–0.66 (21 classes, one group each); critic val AUROC 0.989–0.998; c* = 1.0 for all five detectors; tempering critic 0.35, recon 0.24, GOS 0.13, z 0.33 (80%-overlapping windows); PCA k = 20 (means) and 50 (means + SDs).
- Checks: `caf/tests/test_x08.py` (4 tests); `caf/checks/verify_x08.py` recomputes the headline numbers from `results.json` and checks the quotes below.

**Verdicts.**

| # | Result | Verdict |
|---|---|---|
| X8-1 | FDR over the 17 detectable faults at matched FAR (1.3–1.9% on test): HMM fused **0.886**, ERASE v3.1 **0.863**, z 0.849; registered PCA 0.796. Faults 3/9/15: 0.020–0.032 for every method | **Met**. [FLAG] Against the post-hoc stronger PCA (means + SDs, **0.953**), ERASE v3.1 clears the −0.10 margin by only 0.010 |
| X8-2 | ERASE v3.1 isolation on bias + stuck **1.000** (n = 228), but detection **0.105** | Met as registered; hollow (see below) |
| X8-3 | Process-fault runs, isolation of alarmed episodes: ERASE v3.1 − PCA-RBC **+0.625 [+0.531, +0.698]**; vs PCA (means + SDs) +0.598 [+0.510, +0.673] | Met as registered. [FLAG] Per *episode* (post hoc) it reverses: −0.225 [−0.278, −0.172] |
| X8-4 | GOS-ARX on bias: detect/isolate 0.571 / 0.550 in fault-free runs (n = 28) vs 0.423 / 0.464 in process runs (n = 97) | Met (direction; small n) |
| X8-5 | False sensor alarms per group-hour (bound 0.005): fault-free runs, all syndrome methods ≤ 0.0044; known process faults, ERASE v3.1 **0.0001**, while PCA-RBC **0.4426** (89×) and PCA (means + SDs) 0.5348 (107×) | **Met**. z, Recon-FD and GOS sit at 0.0054–0.0072 on process runs (1.1–1.4×), up to 0.065 on single faults (f7 for z, f6 for Recon-FD/GOS) |
| X8-6 | Faults {1, 12, 14} unseen in training: ERASE v3.1 0.0001 → **0.0016** (14×, still 0.3× the bound); Recon-FD 0.0052 → **0.1251** (25× the bound) | Met (direction). GOS fell (0.0058 → 0.0005), a recalibration artefact (its leave-3-out tempering is 0.026), so it is not read |
| X8-7 | Isolation by M: **0.691** / 0.987 / 0.988 / 0.982 / 0.973 (M = 2…6); zero clean alarms at every M | **Partly met**: M = 2 ≤ 0.6 fails; the M = 3 step (+0.296) and the 3–6 plateau hold |
| X8-G | Corrupted-window state accuracy: ERASE v3.1 0.671 vs HMM fused 0.672, −0.000 [−0.005, +0.005] | No gain. One broken transmitter out of 52 barely moves the plant-state estimate |

**Broken gauges, all 500 episodes** (detect / isolate of alarmed / median delay):

| Method | Fault-free runs (n = 100) | Process runs (n = 400) | Correct isolations per episode, process runs (post hoc) |
|---|---|---|---|
| ERASE v3.1 (critic) | 0.080 / 1.000 / 6.6 h | 0.070 / 0.966 / 4.4 h | 0.070 |
| ERASE v3 (z) | 0.490 / 0.828 / 3.2 h | 0.380 / 0.830 / 2.9 h | **0.355** |
| Recon-FD | 0.180 / 0.394 / 2.3 h | 0.203 / 0.543 / 3.0 h | 0.175 |
| GOS-ARX | 0.350 / 0.667 / 4.4 h | 0.295 / 0.530 / 3.9 h | 0.200 |
| PCA SPE + RBC (registered) | 0.550 / 0.881 / 1.0 h | 0.490 / 0.340 / 1.0 h | 0.295 |
| PCA SPE + RBC, means + SDs (post hoc) | 0.870 / 0.837 / 0.6 h | 0.625 / 0.367 / 0.6 h | **0.360** |

Post-hoc run-bootstrap differences in correct isolations per episode (process runs): z − PCA (means + SDs) **−0.005 [−0.072, +0.068]**; critic − PCA (means + SDs) −0.290 [−0.345, −0.233]. By family, the critic detects bias 0.13, stuck 0.08, precision 0.05, drift 0.04. It never detects an analyser fault: one transmitter of 19 is invisible to a group-level critic.

**Why M = 2 isolates above chance (post-hoc check, `m2_check.txt`).** The critic is not a symmetric agreement test. T(x^m, x^j) uses target m's own bilinear form and its own conformal table. With the broken group as the *target*, the evidence is larger in 61.6% of the 2,500 pair-episodes (mean +0.107 vs +0.084 log e per step). M = 2 isolation is highest for bias (0.773, 163/211), a value outside the gauge's normal range, and near chance for drift (0.573) and stuck (0.576). T3c rules out isolation from *agreement* alone. A fault with a single-channel signature carries extra information, as in X6's exogenous checks. The totals reconcile with the main run (469 alarmed, 324 isolated).

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | The critic's flat projection assumed a window length divisible by 16 (20 fails) | Writing X8 | Fixed generally (true conv output length); identical for L = 256, tested |
| 2 | X3's clip rule flags every 20-sample window, and sample-and-hold analysers look "clipped" | Design | No exogenous checks in TEP (registered) |
| 3 | [FLAG] Detection as "argmax ≠ normal" fires on 70% of fault-free steps (faults 3/9/15 look normal) | Smoke | Amended to FDR at matched FAR before any full evaluation; the first process was stopped after fitting (fit unaffected) |
| 4 | Running the smoke and the full fit at once ran the 24-GB machine out of memory (smoke crashed) | Smoke | My scheduling error; the evaluation code was tested separately on the cached smoke model; results unaffected |
| 5 | [FLAG] "Isolation of alarmed episodes" rewards a method that rarely alarms | Reading the results | Post-hoc per-episode rate added and labelled; it reverses X8-3 for the critic |
| 6 | [FLAG] The registered PCA (window means) averages away oscillating faults: FDR 0.06 on f14, 0.14 on f19 vs about 1.0 in the literature | Reading the results | Post-hoc PCA on means + SDs added (f14, f19 → 1.00); it only weakens our claims, and both are reported |
| 7 | Leave-3-out GOS tempering 0.026 (lag-1 ρ near the 0.95 cap) | Fit log | GOS left out of X8-6 |
| 8 | GPU nondeterminism, 1 seed | Known | Caveat; the two evaluation passes from the cached models agree exactly |

**What it means for us.**
1. **The cross-record calibration failure is about data shift, not the method.** Where calibration and test data are exchangeable, every detector is valid at c = 1. This is the cleanest evidence so far for the paper's diagnosis of X3, X6 and X12a.
2. **Process fault vs sensor fault works as the theory says.** A world change moves every group together, so the syndrome stays quiet (0.0001 false blames per group-hour). A single classical contribution plot blames gauges throughout every process fault (0.44–0.53). That is the field's confound, measured.
3. **The learned critic has the wrong granularity for single gauges.** Its negatives replace a whole group's window with one from ≥ 2 h earlier, a far larger change than one bad transmitter. So it is precise but nearly blind (7%). The z syndrome, built from the heads, is the useful ERASE detector here.
4. **The ladder from M = 3 up is a clean T3c result on a second field.** The M = 2 surprise is explained, and it refines what T3c should say: agreement alone cannot isolate, while single-channel atypicality can.

**Improve (one change worth registering, not run).** A *partial-negative* critic: negatives that replace one random transmitter of the group, not the whole window. That targets the fault granularity that matters in plants. It is a training-time change only, cheap on the cached data, and judged by X8-2/X8-3 per episode against PCA (means + SDs). Separately, non-overlapping windows (hop 20) would lift the tempering factors from 0.13–0.35 toward 1, which is more evidence per hour at the cost of 5× coarser alarms. I recommend registering both together as **X8-R1** only if you want TEP in the main paper; otherwise X8 stands as the second-field validity and confound result.

**Next.** X9 (Sleep-EDF) **waits for your go**, as asked.

### X9. The codeword limit, and a sleep case study (Sleep-EDF)

- **What (plain).** Show the case our theory says cannot be detected by agreement: body movement corrupting all head channels together. Also show one night where an electrode fails and the method says "re-seat electrode Fpz-Cz" while the sleep stages continue from the other channels.
- **Why.** A paper that predicts *where it must fail*, and then shows it, is more credible. The case study is the deferral demonstration.
- **Where.** `caf/data/sleepedf.py`, `caf/exp/x09_sleep.py`.
- **How.**
  1. Subjects 0–19 of the sleep-cassette set (about 39 nights); Fpz-Cz, Pz-Oz and EOG at 100 Hz; 30-s epochs.
  2. Map R&K stages to 5 classes (merge S3 and S4; drop unknown); keep 30 minutes of wake around sleep.
  3. Heads: small CNN per channel. Decoder: HSMM. Critic on raw epoch pairs (negatives at least 10 epochs apart).
  4. Exogenous quality: EMG power, power above 30 Hz, amplitude.
  5. Common-mode artifacts:
     - the 61 natural "Movement time" epochs (X0 count);
     - the same 61 epochs **transplanted into all channels at once** at random clean times, which gives a labelled, realistic common-mode fault set large enough to test T3b.

     Channel-local faults are injected: electrode pop, flatline, 50 Hz, EMG burst.
- **Expected.**
  - Injected channel-local faults are isolated (AUROC ≥ 0.8).
  - On movement epochs the syndrome alarm rate stays close to the clean rate (undetectable, as T3b predicts), while exogenous quality flags them (AUROC ≥ 0.85).
  - Clean staging accuracy of the fused HMM ≈ 0.78–0.84 (published single-channel Fpz-Cz CNNs report about 0.82–0.85; verify).
- **What it means for us.**
  - *Pass:* the negative prediction holds on real data.
  - *The syndrome fires on movement:* movement is not perfectly common-mode (it hits channels differently), so it is partially detectable. Report it as "near-codeword", with the measured D_E. That is a nuance, not a failure.
- **Time / compute.** 3 days. Heads 5 folds × 3 channels × 3 seeds ≈ 3 GPU-hours; critic ≈ 2 GPU-hours; 1 CPU-hour; disk about 2 GB. **Second cut if behind schedule.**

#### X9 lean design: registered 2026-12-07, before any X9 run

> **In plain words.** Three head channels, five sleep stages, 39 nights. We corrupt the channels in three ways and ask whether the method can tell. (1) One electrode goes bad: it should notice and name the electrode. (2) All channels are replaced *together* by a clean epoch from another time: the theory says no agreement check can notice this, because the channels still agree. (3) Real body-movement epochs are pasted into all channels, or into only one: is real movement a perfect "agreeing" fault or not? Everything is fixed before the run, as in X8.

**Two fixes to the X9 text above, made before any run.**
- [FLAG] **No 50 Hz family.** The recordings are sampled at 100 Hz, so 50 Hz sits exactly at the Nyquist frequency. A 50 Hz sine sampled there is a ±A alternating sequence, which no real amplifier with an anti-alias filter produces. It is replaced by *sweat / baseline wander* (0.1–0.5 Hz), a common channel-local EEG artifact.
- [FLAG] **One movement epoch cannot raise a CUSUM alarm.** The 61 natural movement epochs form 57 runs: 53 single 30-s epochs and 4 pairs. One conformal log e-value is at most about log 0.5 + 0.5 log(n_cal) ≈ 3.8, below h = log 1000 = 6.9, and tempering lowers it further. So "the alarm rate stays at the clean rate" would hold *by construction* and test nothing. The codeword tests therefore use the **per-step syndrome evidence** (the decoder's log e-value per channel and step, before the CUSUM), compared by AUROC against clean steps. Alarm rates are reported as a secondary measure only.

**Data and splits (X0).** Sleep-EDF-20, 39 nights from 20 subjects, already trimmed to 30 min of wake around sleep. Channels Fpz-Cz, Pz-Oz and horizontal EOG at 100 Hz; one decoder step per 30-s epoch (120 steps per hour). The 5 subject folds come from `splits.json`. In each fold, 12 subjects train; validation subjects 1–2 are **val A** (early stopping, temperature, conformal tables, tempering, exogenous reference); validation subjects 3–4 are **val B** (c*); 4 subjects test. Every test night is used once across the 5 folds. Standardised per channel with training statistics. Movement epochs (label −2) are never used for training or calibration.

**Model (ERASE v3.1, as adopted).**
- Heads: the X3 CNN per channel on the raw 3,000-sample epoch, 5 classes. HMM with transitions and prior from the training labels.
- Critic: the X3 flat critic on raw epoch triples. Trained on labelled epochs only; negatives come from the same night, at least 10 epochs (5 min) away.
- Recon-FD: the X3 MLP on window features.
- Burst prior α = 0.01, β = 0.05 per step; h = log 1000. Bound: e^−h per channel-step = **0.12 alarm events per channel-hour**.
- The decoder gets **no exogenous input**: the syndrome is the object of study. Exogenous quality is scored separately.
- **Exogenous quality q** (label-free, from raw input). Per channel and epoch it is the most extreme of three ranks against clean val-A epochs: two-sided rank of log SD (amplitude), upper rank of log power above 30 Hz, and upper rank of log chin-EMG relative to the night's median.
- Detectors compared: ERASE v3.1 (critic), ERASE v3 (z), Recon-FD (each with its own c* by the X12a rule on val B), and HMM fused for staging.

**Corruptions on each test night (offline).** Each corruption is applied to its own copy of the night, besides the clean copy.
- *Channel-local injected faults* (3 copies). Each copy has 3 episodes, one per channel in random order, one in each third of the night. Family drawn at random. Duration 20–120 epochs (10–60 min). Units are each channel's clean training SD σ:
  - **pop**: steps of 5–10σ decaying with τ 0.3–1 s, one every 5–15 s;
  - **flatline**: N(0, 0.02σ);
  - **sweat**: a 0.1–0.5 Hz sine of 2–4σ;
  - **EMG**: Gaussian noise high-passed above 20 Hz, RMS 1–2σ.
- *Transplants* (4 paired copies). 20 events per night at labelled epochs at least 10 epochs apart. The positions and sources are the same across the 4 copies:
  - **codeword-common**: all three channels **and** the EMG replaced by the same night's epoch from ≥ 10 epochs away, with a *different* stage. This is an exact codeword error on real signals.
  - **codeword-local**: only one random channel replaced by that source. This is a pure mimic.
  - **movement-common**: all three channels and the EMG replaced by a random natural movement epoch (pool of 61).
  - **movement-local**: only one channel replaced (EMG unchanged).
- *Case study* (1 copy). Fpz-Cz fails with the pop family from the middle of the night to the end. The timeline of the first test night of fold 0 is saved for the figure.

**Registered criteria.**

| # | Criterion | Pass if |
|---|---|---|
| X9-1 | Clean staging (sanity) | HMM fused accuracy on clean test copies ≥ 0.78 (pooled over the 5 folds) |
| X9-2 | Channel-local faults | ERASE v3.1 per-step AUROC (faulty channel-steps vs clean channel-steps) ≥ 0.80, pooled over the 4 families. Episodes: detect / isolate / per-episode correct isolation reported by family |
| X9-3 | Codeword limit (T3b), exact codeword | ERASE v3.1 AUROC: codeword-common ≤ 0.60 **and** codeword-local ≥ 0.80 (subject-bootstrap CIs reported; z reported too) |
| X9-4 | Natural movement | ERASE v3.1 AUROC on movement-common ≤ 0.65 (T3b: close to clean). Otherwise movement is reported as "near-codeword", with the movement-local AUROC alongside. Exogenous q AUROC ≥ 0.85 on movement epochs (transplanted and natural) |
| X9-5 | Validity | False alarms on clean test copies ≤ 2 × bound (0.24 per channel-hour) for every syndrome detector at its c* |
| X9-6 | DEFER-SENSOR case | Fpz-Cz pop for the second half of the night: ERASE v3.1 − HMM fused staging accuracy on the failure half, lower subject-bootstrap CI > 0; ERASE v3.1 within 0.05 of its own clean-copy accuracy on the same epochs |
| X9-7 | Ladder on mimics (T3c) | Per-step isolation of the replaced channel on codeword-local events (its log e strictly the largest in the subset): M = 2 ≤ 0.60, and M = 3 ≥ M = 2 + 0.20 |

Also reported (no criterion):
- natural movement epochs in place (AUROC);
- exogenous q AUROC per family and on codewords (expected ≈ 0.5);
- **exogenous q AUROC for Wake vs sleep on clean epochs**: the A2 violation measured directly;
- single-channel staging accuracy;
- staging accuracy during the random local episodes;
- alarm rates at transplant events.

**Run.** `.venv\Scripts\python -I caf\exp\x09_sleep.py` (5 folds, 1 seed). `--smoke` runs fold 0 only, with 2 test nights, 2 head epochs, 1 critic epoch, 1 fault copy and 5 events. Results go to `caf/results/x09/`.

#### X9 status: done (2026-12-07; 39 test nights, 42,307 labelled epochs, 1 seed)

> **In plain words.** The two theory predictions hold on real brain signals, about as cleanly as they can.
> - **Agreeing faults are invisible.** We replaced all three channels together with a real epoch from another time. The method cannot tell (AUROC 0.500). The *same* replacement in one channel only is caught almost always (0.938).
> - **Two channels cannot name the culprit; three can** (0.486 vs 0.855).
> - Real body movement behaves like an agreeing fault, so the agreement check cannot see it. The plain quality check sees it only partly (0.77), because movement looks like being awake.
> - In practice, when one electrode goes bad, sleep staging stays 13 points more accurate than the standard fused model.
>
> Two registered bars are missed narrowly: channel-local detection (0.782 vs 0.80) and the long-failure accuracy gain (+0.011, CI touching 0).

**Run card.**
- Command: `.venv\Scripts\python -I caf\exp\x09_sleep.py` on the RTX 4060; 2,554 s for 5 folds (fit about 7 min and evaluation about 1.5 min per fold). Models are cached in `data/proc/models/x09_f{0..4}.pt`.
- Outputs in `caf/results/x09/`: `summary.txt`, `results.json`, logs; `x09_stdout_oom_run1.txt` is the crashed first attempt (error 4).
- Models: heads val acc 0.74–0.86 per channel; critic val AUROC 0.89–0.99 (aligned vs ≥ 5 min misaligned); c* = **1.0 for the critic in every fold**, z 0.12–0.7, Recon-FD 0.12–1.0; tempering critic 0.47–0.85.
- Checks: `caf/tests/test_x09.py` (5 tests); `caf/checks/verify_x09.py` recomputes the headline numbers from `results.json` and checks the quotes below.

**Verdicts.**

| # | Result | Verdict |
|---|---|---|
| X9-1 | Clean staging accuracy: HMM fused **0.836** (macro-F1 0.792), ERASE v3.1 0.842; single channel 0.781–0.805 | **Met** |
| X9-2 | ERASE v3.1 per-step AUROC **0.782 [0.763, 0.802]**: pop 0.796, flatline 0.866, sweat 0.683, EMG 0.788. Episodes: detect 0.613, isolate 0.947, median delay 7 min | **Not met** (by 0.018; the CI reaches 0.80). Recon-FD 0.860 is the better per-step scorer here |
| X9-3 | Exact codeword: codeword-common **0.500 [0.485, 0.516]**, codeword-local **0.938 [0.926, 0.950]** | **Met.** The same content, with only consistency changed |
| X9-4 | Movement-common **0.373 [0.332, 0.413]** (≤ 0.65); natural movement in place 0.356. Exogenous q on movement **0.769** (registered ≥ 0.85) | Syndrome half **met** (a codeword); exogenous half **not met**. A2 check: q separates clean Wake from sleep at 0.763, so movement looks like Wake |
| X9-5 | False alarms per channel-hour (bound 0.12, 2× = 0.24): ERASE v3.1 **0.079**, z 0.230, Recon-FD 0.266 | **Partly met**: the two ERASE detectors pass; Recon-FD fails. [FLAG] Per subject, ERASE v3.1 has median 0 but a maximum of 1.57 |
| X9-6 | Fpz-Cz pops for half the night: ERASE v3.1 − HMM fused **+0.011 [−0.001, +0.025]**; ERASE faulted − clean −0.018. Alarm on Fpz-Cz in 0.795 of nights (median 13.5 min); first alarm isolated **0.969**; DEFER-SENSOR(Fpz-Cz) on 0.503 of the failure steps | **Not met** (the CI touches 0); the within-0.05-of-clean part holds |
| X9-7 | Per-step isolation on mimics: M = 2 **0.486**, M = 3 **0.855**; movement-local 0.526 / 0.869 | **Met.** T3c exactly, with no single-channel atypicality |

Also measured:
- Staging accuracy on the epochs of the 351 random local episodes: ERASE v3.1 0.776 vs HMM fused 0.641, so **+0.133 [+0.109, +0.158]**. Both are 0.83 on the clean copy.
- The z syndrome gives AUROC **below 0.5** on common-mode corruptions (codeword 0.265, movement 0.288). An agreeing corruption looks *more* consistent to the heads than a typical clean epoch does.

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | The registered 50 Hz family sits exactly at Nyquist for 100 Hz data | Design | Replaced by sweat (0.1–0.5 Hz) before any run |
| 2 | A single-epoch event can never reach h = log 1000 (per-step log e ≤ 3.8) | Design | The codeword tests use per-step AUROC; alarm rates are secondary |
| 3 | Transplant sources could be read from an already corrupted copy | Writing the code | Sources come from the clean copy; tested |
| 4 | The first full run ran out of RAM in fold 0 (Recon-FD features needed about 1 GB at once with 6.4 GB free) | Full run | Features computed in chunks; rerun from scratch (nothing had been cached); results unaffected |
| 5 | The smoke summary crashed when a family had no episodes | Smoke | Fixed |
| 6 | [FLAG] Validity is uneven across subjects (one subject at 1.57 alarms per channel-hour for ERASE v3.1) | Results | Reported; the bound is a mean over subjects, not per subject |
| 7 | 1 seed; GPU nondeterminism | Known | Caveat |

**What it means for us.**
1. **T3b is now shown on real signals, with a paired control.** Identical content gives 0.500 when the channels still agree and 0.938 when they don't. That is the strongest codeword evidence in the programme and the clean figure for the paper's limits section.
2. **Real movement is a codeword, not a near-codeword.** Its evidence is even *below* clean (0.37). The plan's fallback ("near-codeword") is not needed.
3. **Content-blind quality cannot rescue common-mode faults on sleep data.** Movement resembles Wake (A2 check 0.763), so q reaches only 0.769. This is the honest limitation: in sleep, body movement is invisible to the syndrome by theory and to quality checks by A2.
4. **T3c on real data without the X8 caveat.** For pure mimics (no single-channel atypicality), M = 2 is at chance (0.486) and M = 3 isolates (0.855).
5. **Calibration across subjects held for the critic at full strength** (c* = 1 in all 5 folds), unlike PAMAP2 and CinC. EEG epochs are more exchangeable across people than IMU streams or ICU records.
6. **The practical gain is in staging under a bad electrode** (+13 points on random local faults). Under intermittent pops the fused HMM already loses only 2 points, so there is little to recover (X9-6).

**Improve (not run).** Pops are caught on only 42% of episodes, because the epochs between pops look clean. A per-epoch peak-amplitude feature in the quality index would catch them, but that is exogenous, not syndrome, work. Recommendation: no X9 re-run. X9 is the case-study dataset, and its two theory results are already clean.

### X10. One delay law across four fields

- **What (plain).** One figure. For every dataset, sensor and activity or state, plot how long it actually took to notice a fault against how long the theory predicted from clean data alone. If the points fall on the diagonal, one formula describes four very different fields.
- **Why.** T3d on real data; condition 2 for novelty 7.5; Fig. 3 of the paper.
- **Where.** `caf/exp/x10_law.py`, collecting from X3, X6, X8, X9.
- **How** (revised after X1: test the slope, not the level).
  1. Compute L̂_cond from clean data only: the mean of −σ on misaligned clean pairs, using consecutive windows so that temporal correlation is included.
  2. Observed delays come from injected mimic faults at several thresholds h (the X13 sweep: log 20, log 100, log 1000, log 10⁴).
  3. For each (dataset, channel, state group) fit delay = slope · h + C.
  4. Plot fitted slope × L̂_cond (theory = 1) with the [0.8, 1.2] band, as in `fig_delay_law` panel B. Report C separately: it measures how long faults stay consistent by chance.
- **Expected.**
  - Slope × L̂_cond inside [0.8, 1.2] for at least 3 datasets.
  - C large for task-level syndromes on persistent states (activities, sleep stages) and small for physical syndromes (beats, gait), as X1 predicts.
- **What it means for us.**
  - *Slope inside the band:* the paper has a law, not just a method.
  - *Ranking holds (Spearman ≥ 0.7) but the slope is off:* present it as "predicts which channels are slow"; novelty stays at about 7.
  - *Neither:* drop the figure; novelty 6.5.
- **Time / compute.** 0.5 days; under 1 CPU-hour.

#### X10 lean design: registered 2026-12-07, before any X10 run (run in parallel with X11, at the user's request)

> **In plain words.** For each of the four datasets, we predict from clean data alone how much evidence per step a "copycat" channel gives. Then we check whether the detection delay grows with the alarm threshold at exactly the rate that prediction implies.

**The fault (the same idea on every dataset).** A *lag mimic*. From the episode onset on, channel m shows its **own** signal from Δ steps later in the same recording. It is a clean, realistic signal of the right kind, only from the wrong time. Consecutive mimic steps are consecutive real windows, so the mimic's temporal correlation is real (X1: the law must use the conditional rate). Δ = 2× the critic's negative gap: PAMAP2 60 s, TEP 4 h, Sleep-EDF 20 epochs. On CinC the pulse beat train of the role is shifted by 3 s.

**Syndromes (decoder-free, as in X7).** Per-step tempered conformal log e at c = 1, per channel, minimum over partners:
- the learned critic on PAMAP2 (X3 cached folds), TEP (X8 main model) and Sleep-EDF (X9 cached folds);
- the PTT syndrome on CinC (X6 pipeline, refitted per fold, CPU).

**Prediction from clean data only.** L̂_cond(m) = mean per-step log e of channel m under the lag mimic, over the **validation / calibration** recordings. The test recordings never enter it.

**Observation.** Lag-mimic episodes on the test recordings: as many non-overlapping episodes as fit, at a random phase, up to 20 per channel per recording. *Amended before any run:* "3 per channel per recording" would give PAMAP2 only 72 episodes. The syndrome is per step (no decoder state), so all episodes of a channel are cut from one copy in which that channel is shifted throughout.
- Length: 120 steps (PAMAP2, TEP, Sleep-EDF), or the whole decision segment (CinC).
- A CUSUM restarted at onset runs on channel m's log e. Delay is measured at h ∈ {log 20, log 100, log 1000, log 10⁴}.
- Slope of mean delay against h (least squares) over the episodes detected at every h. The censored share is reported.

**Criteria** (§9.4, criterion 3).

| # | Criterion | Pass if |
|---|---|---|
| X10-1 | Delay law | Dataset-level slope × L̂_cond ∈ [0.8, 1.2] on ≥ 3 of 4 datasets. Dataset-level = median over channels of the per-channel slope × L̂_cond, over channels with ≥ 10 episodes detected at every h (fixed before any run) |
| X10-2 | Ranking | Otherwise: Spearman ≥ 0.7 between 1 / L̂_cond and the fitted slope over the (dataset, channel) points |

The offset C per dataset is reported. X1 predicts C large for task-level syndromes on persistent states and small for physical ones.

**Run.**
- `.venv\Scripts\python -I caf\exp\x10_law.py` (PAMAP2, TEP and Sleep-EDF, local, cached models).
- The CinC part runs on GitHub Actions CPU, with CinC downloaded from PhysioNet inside the runner; no data is committed.
- Results go to `caf/results/x10/`.

#### X10 status: done, registered criteria not met (2026-12-07; 4 datasets, 12 + 3 channels, 1 seed)

> **In plain words.** On the chemical plant and the wearables, one formula predicted from clean data how fast a copycat sensor is caught, to within 5%. On sleep, the pooled prediction was 43% off. Most of that is an averaging artefact: sleep stages give very different evidence per step. Checked episode by episode, all three of these datasets agree with the law to within about 20%, but that check was added afterwards. On ICU data the timing check gets essentially no evidence from a copycat pulse, because a heartbeat shifted in time still lines up with the rhythm. So the law cannot be tested there. As registered, X10 fails: 2 of 4 datasets, not 3.

**Run card.**
- Local half: `.venv\Scripts\python -I caf\exp\x10_law.py` on cached models (PAMAP2 X4 cache, X8 main model, X9 folds), about 5 min.
- CinC half: `caf/exp/x1011_cinc.py` on GitHub Actions ([run 47713621960](https://github.com/pushkar1887/ijcai_1/actions/runs/47713621960), commit `b3cc01b`; CinC downloaded from PhysioNet in the runner). The artifact is copied to `caf/results/x10/cinc/`, with `SOURCE.txt`.
- Outputs: `caf/results/x10/summary.txt`, `{pamap2,tep,sleep}.json`, `points_all.json`. The registered first run is `summary_run1.txt` / `*_run1.json`; the two reruns, which added the post-hoc diagnostics, reproduce its delays and L̂ exactly.
- Checks: `caf/tests/test_x10_x11.py` (5 tests); `caf/checks/verify_x10_x11.py`.

**Verdicts.**

| # | Result | Verdict |
|---|---|---|
| X10-1 | Median slope × L̂: PAMAP2 **1.05**, TEP **1.00** (in band); Sleep-EDF **1.43**, CinC **−0.30** (out) | **Not met** (2 of 4; registered ≥ 3 of 4) |
| X10-2 | Spearman(1 / L̂, slope) = **0.61** over 12 points | **Not met** (registered ≥ 0.7) |

Offsets C: PAMAP2 4.9, TEP 1.4, Sleep-EDF 4.3, CinC 6.4 steps. Detection at h = log 10⁴ is 0.92–0.99 on the three critic datasets, and 0.44–0.64 on CinC.

**Post-hoc diagnostics (not registered; they explain, they do not rescue).**
- *Validation-to-test transfer.* Using the test episodes' own mean log e in place of L̂ gives PAMAP2 1.13, TEP 0.96, Sleep-EDF 1.33. So Sleep-EDF's miss is not a transfer problem.
- *Jensen.* When episodes differ in evidence rate, the mean delay is h · mean(1/Lᵢ), which is at least h / mean(Lᵢ). Slope ÷ mean(1/Lᵢ) gives PAMAP2 **0.82**, TEP **0.81**, Sleep-EDF **0.91**. The law holds within about 20% episode by episode on all three critic datasets. Pooling across heterogeneous states (sleep stages) is what pushes the registered measure up.
- *CinC.* The test episodes' mean PTT log e is 0.155 / −0.322 / −0.073 (ECG / ABP / PLETH), with only 30–53% of episodes positive. A beat train shifted by 3 s still matches the rhythm, so for a timing syndrome the lag mimic is near a codeword (T3b). The detected episodes are the positive-evidence minority (mean 0.62–0.85), a selection effect. CinC cannot test the law with this syndrome.

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | `shift` used the wrong channel axis for TEP's (runs, steps, groups, …) layout | Sanity test before any run | Fixed; tested on both layouts |
| 2 | `.gitignore` pattern `data/` also hid `caf/data/`, so the first GitHub run failed on import | GitHub run 1 | Patterns anchored to the root; the loaders are now in the repo; rerun succeeded |
| 3 | The diagnostic list was not reset before TEP's first channel | Code review before the rerun | Fixed before the diagnostic rerun |
| 4 | [FLAG] The registered dataset-level measure (slope × mean L) is biased upward by between-episode heterogeneity (Jensen) | Results | The post-hoc per-episode check is reported and labelled; the registered verdict stands |
| 5 | [FLAG] The lag mimic is not a fair fault for a timing syndrome on periodic signals | Results (predicted beforehand in the session notes) | Reported; CinC needs a non-periodic mimic to test the law |

**What it means for us.**
1. **By the plan's own rule (§4.3 condition 2, §9.4 criterion 3), the unifying delay-law figure is dropped as registered, and novelty falls to 6.5.**
2. The honest, paper-usable statement is narrower and still strong: on the three learned-critic datasets the slope law holds per episode within about 20% (post hoc), and in the registered pooled form on two of them. That is a figure for an appendix or a discussion paragraph, labelled post hoc, not a headline.
3. The registered pooled measure was the wrong estimator for heterogeneous states. That lesson belongs in the method: predict with mean(1/L) over states, not 1/mean(L).
4. **Decision for you (not taken here):** keep the delay law as a post-hoc appendix result, or re-register it with the per-episode estimator and a non-periodic CinC mimic as a new pre-registered test (X10-R1). Per your instruction there is no reframe until all stages are done.

#### X10-R1: per-episode delay law and a cross-record CinC mimic; registered 2026-12-07 before any run (the X10 verdicts above stand; run at the user's request)

> **In plain words.** X10 averaged the evidence rate over very different episodes before inverting it, which overstates the delay (Jensen). The law says each episode's delay is about h divided by *that episode's* evidence rate. So we predict the slope as the average of 1 / (rate) over validation episodes, then check it on test episodes. On ICU data, the old copycat (the same pulse 3 s later) lined up with the heartbeat rhythm and gave no evidence. It is replaced by a copycat pulse from *another patient*, whose beats do not keep time with this patient's ECG.

**Unchanged from X10:** models, syndromes (critic minimum over partners at c = 1; exact PTT on CinC), lag mimic and Δ on PAMAP2 / TEP / Sleep-EDF, test episodes (same seeds, so identical to X10's; checked), h grid, CUSUM restarted at onset, the "detected at every h" selection and the ≥ 10-episode rule.

**Changes.**
1. **Prediction, per channel, from validation recordings only.**
   - Validation recordings are cut into episodes exactly like the test ones: 120 steps, random phase, up to 20 per recording, with their own seed (20000 + fold).
   - Lᵢ = the mean per-step log e of validation episode i.
   - **Predicted slope = mean(1 / Lᵢ)** over validation episodes with Lᵢ ≥ L_min = log 10⁴ / (episode length). This mirrors, on the prediction side, the test side's "detected at every h".
   - ≥ 10 such validation episodes are needed.
2. **CinC mimic.** The role's beat train is replaced by the same role's beats from a different record of the same split, at the same times (validation ↔ validation, test ↔ test; seed 30000 + fold). It is a real pulse from the wrong patient.
   - One episode per record: the 30–90 s segment for validation, the decision segment for test (57 steps, so L_min = log 10⁴ / 57).

**Registered criteria.**

| # | Claim | Pass if |
|---|---|---|
| X10R-1 | Per-episode delay law | Dataset-level observed slope ÷ predicted slope ∈ [0.8, 1.2] on ≥ 3 of 4 datasets (median over channels with ≥ 10 test and ≥ 10 validation episodes) |
| X10R-2 | Ranking | Spearman(predicted slope, observed slope) ≥ 0.7 over the (dataset, channel) points |

*Prediction:* PAMAP2, TEP and Sleep-EDF near the lower band edge (0.75–0.95). The reflected CUSUM and the "detected" selection both shorten delays below h / L. CinC is uncertain: the cross-record mimic should give positive evidence, but the PTT model's validity scaling is untested here.

**Run.** `.venv\Scripts\python -I caf\exp\x10_r1.py` (local: critic datasets on cached models; CinC on CPU) → `caf/results/x10/r1/`.

#### X10-R1 status: done, registered criteria met (2026-12-07; 4 datasets, 12 + 3 channels, 1 seed)

> **In plain words.** With the averaging done the right way (episode by episode), one formula predicts how fast a copycat sensor is caught on wearables, sleep and ICU data, using only validation data: observed ÷ predicted = 0.98, 1.02 and 1.14. On ICU data, a copycat pulse from another patient is caught well, where the time-shifted copycat was not. The chemical plant could not be scored as registered, because its validation runs are shorter than one test episode, my oversight. Scored afterwards with whole runs, it gives 0.87.

**Run card.**
- `.venv\Scripts\python -I caf\exp\x10_r1.py`, about 4 min (PAMAP2 44 s, TEP 63 s, Sleep-EDF 116 s, CinC 18 s), cached models; run alongside X13-R1 and the X4 CinC half.
- Outputs in `caf/results/x10/r1/`: `summary.txt` (registered part = `summary_run1.txt`), `{pamap2,tep,sleep,cinc}.json`, `tep_run1.json` (the registered TEP file), `points.json`, logs.
- Checks: `caf/checks/verify_x10_r1.py`.
- **X10's test episodes are reproduced exactly** on PAMAP2, TEP and Sleep-EDF (checked in the summary).

| Dataset | Channel | Validation episodes (used) | Predicted slope | Test episodes (all h) | Observed slope | Obs ÷ pred |
|---|---|---|---|---|---|---|
| PAMAP2 | IMU0 / IMU1 / IMU2 | 156 (133 / 133 / 128) | 2.61 / 1.73 / 2.10 | 156 (144 / 143 / 147) | 1.81 / 1.69 / 2.17 | 0.69 / 0.98 / 1.03 → **0.98** |
| Sleep-EDF | Fpz-Cz / Pz-Oz / EOG | 165 (160 / 157 / 157) | 2.28 / 2.16 / 2.51 | 327 (308 / 309 / 307) | 2.21 / 2.55 / 2.55 | 0.97 / 1.18 / 1.02 → **1.02** |
| CinC | ECG / ABP / PLETH | 738 / 309 / 621 (513 / 165 / 431) | 0.82 / 1.01 / 0.73 | 742 / 313 / 621 (560 / 197 / 469) | 0.87 / 1.14 / 0.90 | 1.06 / 1.14 / 1.23 → **1.14** |
| TEP | 6 groups | **0** (runs too short) | — | 250 each | 1.69–2.68 | not defined → OUT |

**Verdicts.**

| # | Result | Verdict |
|---|---|---|
| X10R-1 | Median obs ÷ pred: PAMAP2 **0.98**, Sleep-EDF **1.02**, CinC **1.14** (in band); TEP undefined (OUT) | **Met** (3 of 4) |
| X10R-2 | Spearman(predicted, observed slope) = **0.80** over 9 points | **Met** (registered ≥ 0.7) |

For comparison, X10 as registered gave 1.05 / 1.00 / 1.43 / −0.30 and Spearman 0.61.

**The CinC mimic now works.**
- The test episodes' mean PTT log e is ECG 1.372, ABP 0.741, PLETH 1.331, against the lag mimic's 0.155 / −0.322 / −0.073.
- Detection at h = log 10⁴ is 0.75 / 0.63 / 0.76.
- A pulse from another patient does not keep time with this patient's ECG; one from the same patient 3 s later does (X10's T3b codeword).

**Post hoc (not registered): TEP with whole validation runs.**
- Each 101-step validation run is used as one episode, with L_min = log 10⁴ / 120.
- Obs ÷ pred per group: 0.86 / 0.87 / 0.85 / 1.02 / 0.96 / 0.83, **median 0.87**, in band.
- With it, all four datasets agree with the per-episode law. It is not counted.

**My prediction** (0.75–0.95, near the lower edge) was right only for TEP (post hoc). PAMAP2 and Sleep-EDF sit at about 1, and CinC above 1.

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | [FLAG] TEP's validation runs (500 samples → 121 steps, 101 after the 20-step shift) are shorter than the registered 120-step episode, so the registered prediction is undefined for TEP. My oversight: run lengths were not checked at registration | Results (0 validation episodes) | Counted as OUT; post-hoc whole-run estimate reported (0.87) |
| 2 | A shell heredoc collapsed `\\n`, so the scripted edit adding the post-hoc section did not match | Assertion in the edit script | Edited by hand; no effect on any number |
| 3 | The post-hoc TEP rerun rewrote `r1/tep.json` | Planned | The registered file is kept as `tep_run1.json`; the rerun reproduces its episodes, L̂ and validation episodes exactly |

**What it means for us.**
1. **The delay law is back as a registered result, in its per-episode form:** slope = mean over episodes of 1 / Lᵢ, predicted from validation data. It holds within 0.98–1.14 (dataset medians) on three fields from three different syndromes (learned critic on IMU and EEG/EOG, exact PTT on ICU). TEP agrees post hoc. By the plan's rule (§4.3 condition 2) this restores the law figure.
2. **Honest framing:** X10-R1 was designed after X10's diagnosis, so it is a second round. Two things keep it from being fishing: the estimator change is what T3d says (the per-episode rate), and it was fixed before the run on test episodes identical to X10's. The paper should show both: X10's pooled estimator failing (Jensen) and the per-episode one holding.
3. Channel spread remains (PAMAP2 IMU0 0.69, CinC PLETH 1.23). The law is a dataset-level regularity with about ±30% per channel, not an exact per-channel identity.
4. On a timing syndrome, a same-patient time-shifted copy is a codeword, and another patient's pulse is not. Both outcomes are what T3b predicts.

### X11. Ablations

### X11. Ablations

- **What (plain).** Remove one part at a time and see what breaks, so that every part of the method has to earn its place.
- **Where.** `caf/exp/x11_ablate.py` on PAMAP2 and CinC.

**Rows and the expected effect of each:**

| Remove or replace | Expected effect |
|---|---|
| No syndrome (v2) | −10 to −20 points on corrupted cells with silent faults; no change on NaN dropouts |
| z-syndrome only / raw critic only / Kalman only | Physical versions faster (X7) |
| No exogenous quality (label-free) | Worse on flatline, NaN and common-mode; similar on mimic |
| No time decoder | Unstable on clean-changing; larger delays |
| One contamination on the fused stream (= gated HMM) | Worst on corrupted-changing (P6) |
| ω = 1 (no double-counting control) | Overconfident on correlated channels (sleep) |
| No common-mode term | Worse on movement epochs |
| Per-step test instead of CUSUM | More false alarms or slower detection at matched ARL |
| Supervised π vs label-free | Supervised wins on known faults, label-free on unseen (X4) |
| KalmanNet gain instead of a fixed-noise Kalman filter | Small gain at most; kept only if it helps |

- **What it means for us.** Any part that does not move a number gets cut from the paper.
- **Time / compute.** 2 days; 2 GPU-hours; 3 CPU-hours.

#### X11 lean design: registered 2026-12-07, before any X11 run (in parallel with X10)

> **In plain words.** Same data, same faults and same trained models as X3 and X6. We switch one part of the method off at a time and see which numbers move.

**PAMAP2 half** (X3 cached folds, the same 10 fault schedules per subject, and the same seeds; LOSO over 8 subjects).

| Row | What is removed or replaced | Primary metric |
|---|---|---|
| A0 | Nothing: ERASE v3.1 (critic), the reference | — |
| A1 | No syndrome: flags-only HMM per sensor | corrupted-changing accuracy |
| A2 | Learned critic → z syndrome only | corrupted-changing accuracy; clean false alarms |
| A3 | No explain-away (v3.1 → v3) | corrupted-changing accuracy |
| A4 | No exogenous quality: no flat/clip flags (NaN erasures kept) | corrupted accuracy on flatline/saturation episodes |
| A5 | No time decoder: memoryless transitions (A = uniform) | clean-changing and corrupted accuracy |
| A6 | One contamination on the fused stream (gated HMM) | corrupted-changing accuracy |
| A7 | Per-step test instead of CUSUM; threshold matched to the CUSUM's clean alarm rate on the validation subject | detection rate and median delay at matched false-alarm rate |
| A8 | Recon-FD → **pairwise** Recon-FD with the minimum over partners (the fair version X2 promised) | attribution AUROC; corrupted-changing accuracy |

**CinC half** (X6 pipeline, CPU, GitHub Actions). ERASE v3.1 (PTT) compared with no exogenous checks (π_exo = erasures only), each with its own c* and τ as in X6. The outcome is X6's score and TNR at TPR ≥ 0.95, with a record bootstrap. *Amended before any run:* the per-step-test row is dropped on CinC. X6's keep/silence decision uses beliefs and π only, never the CUSUM alarms, so that row cannot change the outcome there.

**Criterion X11-1.** A part *earns its place* if removing it worsens its primary metric with a 95% bootstrap CI that excludes 0: subject bootstrap on PAMAP2, record bootstrap on CinC. A part that does not earn its place is cut from the paper or reported as neutral.

**Dropped from the X11 text above, with reasons.**
- ω = 1: the v3 decoder has no pooling exponent.
- The common-mode term: tested directly in X9.
- Supervised π and KalmanNet: a new training pipeline each; stretch.

**Run.** `.venv\Scripts\python -I caf\exp\x11_ablate.py` (PAMAP2, local). The CinC half runs on GitHub Actions. Results go to `caf/results/x11/`.

#### X11 status: done (2026-12-07; PAMAP2 8 subjects × 10 schedules; CinC 750 records; 1 seed)

> **In plain words.** Three parts of the method clearly earn their place:
> - the learned critic beats the heads-based check;
> - per-sensor fault tracking beats one gate on the fused stream;
> - the simple flatline/clipping checks help on stuck sensors.
>
> The uncomfortable result: on PAMAP2, switching the whole agreement check off and keeping only the simple checks loses *nothing* on the accuracy that matters (−0.001). X3 already showed this. Several parts help in other ways (fewer false alarms) but not on their registered metric. On CinC the exogenous checks do not change the score.

**Run card.**
- PAMAP2: `.venv\Scripts\python -I caf\exp\x11_ablate.py` on the cached PAMAP2 folds (X4's retrain), X3's fault schedules (seed 0), c = 1, h = log 1000. About 25 min.
- CinC: `caf/exp/x1011_cinc.py` on GitHub Actions (same run as X10). The artifact is in `caf/results/x11/cinc/`.
- Outputs: `caf/results/x11/summary.txt`, `folds/fold*.json`, `cinc/summary.txt`.

**Verdicts (X11-1: a part earns its place if removing it hurts its primary metric, CI below 0).**

| Row | Change | Primary metric, row − A0 [95% CI] | Verdict |
|---|---|---|---|
| A1 | No syndrome (flags-only HMM) | corrupted-changing **−0.001 [−0.014, +0.015]** | **Does not earn** |
| A2 | Critic → z only | corrupted-changing **−0.035 [−0.057, −0.012]** | **Earns** (and z raises 924 clean alarms vs 173) |
| A3 | No explain-away (v3) | corrupted-changing −0.006 [−0.018, +0.001] | Does not earn on accuracy; v3 raises 450 clean alarms vs 173 |
| A4 | No exogenous flags | accuracy in stuck + saturation **−0.025 [−0.055, −0.004]**; mimic control +0.000 | **Earns** |
| A5 | No time decoder | clean-changing **+0.037 [+0.016, +0.060]**; corrupted-stable −0.046 [−0.056, −0.036] | Does not earn on its primary. The HMM trades transitions for stability |
| A6 | Gated HMM fused | corrupted-changing **−0.079 [−0.105, −0.047]** | **Earns** (P6) |
| A7 | Per-step test instead of CUSUM (matched on the validation subject) | detection −0.035 [−0.206, +0.084]; median delay 17.2 → 11.2 windows; clean alarms 173 → 121 | Does not earn |
| A8 | Critic → pairwise Recon-FD (min over partners) | corrupted-changing +0.002 [−0.017, +0.033]; attribution AUROC +0.026 [−0.003, +0.052] | Does not earn: the fair Recon-FD matches the critic |
| CinC | No exogenous flags | score **−0.93 [−3.07, +0.97]**; TNR +0.022 [+0.009, +0.038]; 17 of 750 decisions differ | Does not earn |

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | [FLAG] The registered "regression check" against X3's stored numbers cannot hold: X3 never cached its fit, and the cached models are X4's retrain (18:20 vs X3's JSONs at 18:09–18:12). Differences reach 0.179 | Summary self-check | Relabelled as information only. Every X11 comparison uses one model set, so the ablations are internally valid |
| 2 | The per-step-test row cannot apply on CinC (the decision never reads alarms) | Design | Dropped there before the run |
| 3 | 8 subjects make wide CIs (A7: ±0.15) | Known | Caveat |

**What it means for us.**
1. **The paper cannot claim that the syndrome improves corrupted-changing accuracy on PAMAP2** (A1). The method's measured value there is elsewhere: valid alarms, isolation, and beating the fused gate (A6).
2. **Learned critic over z** (A2) and **per-sensor contamination over one gate** (A6) are the two architectural claims with clean support. A6 is P6 on real data.
3. **The fair Recon-FD (pairwise, min over partners) is as good as the critic on PAMAP2** (A8). The critic's distinct value has to come from validity and the theory, not raw accuracy. Report pairwise Recon-FD as the strong baseline it is.
4. **The time decoder is a trade-off, not a free win** (A5): +4.6 points on stable cells, −3.7 on transitions.
5. Paper Table 2 should list A2, A4 and A6 as earned, and A1, A3, A5, A7 and A8 as neutral or trade-offs, honestly labelled.

### X12. Guarantee checks

- **What (plain).** Check that our promises hold on real data: false sensor alarms really are as rare as promised, and the error rate among answers really stays below its target.
- **Where.** `caf/eval/ltt.py`, `caf/exp/x12_guarantees.py`.
- **How.**
  1. **ARL.** Run v3 on clean held-out subjects with no injected faults and count sensor alarms per hour, against the target e^h. Do this for the model-based, Kalman and learned syndromes, and for the learned one with and without per-state calibration.
  2. **LTT.** 200 random subject splits; count how often selective risk exceeds ε (target: in at most δ = 10% of splits).
- **Expected.**
  - Model-based and Kalman syndromes ≥ e^h / 2. Real data are misspecified, so "exact" holds only approximately.
  - Learned syndrome with per-state conformal calibration ≥ e^h / 2; *without* stratification it may fail. Showing that failure justifies Mondrian calibration.
  - LTT violations ≤ δ.
- **What it means for us.**
  - *Pass:* P9 holds in practice.
  - *Learned ARL fails:* withdraw its anytime-valid claim (criterion 9.4-1) and keep the model-based and Kalman guarantees.
- **Time / compute.** 1 day; 2 CPU-hours.

#### X12 lean design: registered 2026-12-07, before any X12 run (X12 → X13 → X14 in sequence, at the user's request)

> **In plain words.** Most false-alarm counts already exist from X6–X9 and X12a; X12 gathers them into one table and adds the two checks never run. (1) Does grouping the calibration by "what the other sensors say the state is" (Mondrian) actually matter? We switch it off and count false alarms on clean data. (2) Does the answer-or-abstain threshold keep its promise ("at most 10% wrong among the answers") when it is set on some people and used on others?

**X12-1, consolidation (no new run).** One table of clean held-out alarm rates ÷ bound for every syndrome on every dataset, read from the result files:
- PAMAP2: X7 (z, critic, Kalman at c = 1) and X12a (critic at the nested c*);
- TEP: X8;
- Sleep-EDF: X9.

Verdict per the X12 text above: ≤ 2 × bound counts as "≥ e^h / 2". CinC has no clean records (every record holds an alarm), so it is not in this table.

**X12-2, Mondrian vs pooled calibration (new).**
- Detector: ERASE v3.1 (critic) at c = 1 on the clean held-out data of PAMAP2 (8 LOSO folds, cached X4 models), TEP (X8 main model, all 250 test runs) and Sleep-EDF (5 X9 folds).
- The only change: conformal log e-values ranked against the **whole** calibration table (`groups=None`) instead of the Mondrian group of the target's others-state. Tempering and everything else stay as fitted.
- Metric: alarm events per channel-hour ÷ bound. On TEP it is split into fault-free and process-fault runs, because a plant state change is where grouping should matter.
- **Pass (Mondrian justified)** if pooled > Mondrian on ≥ 2 of 3 datasets. Each case where pooled crosses 2 × bound while Mondrian stays below is reported.

**X12-3, LTT (new).**
- Decoder: ERASE v3.1 (critic) at each dataset's operating c (PAMAP2 c = 1 as in X3/X11; TEP and Sleep-EDF c* = 1). EMIT a window iff its max belief ≥ τ.
- Windows: clean copies plus faulted copies, with the stored seeds:
  - PAMAP2: X3's first 3 schedules per subject;
  - TEP: X8's 2 copies;
  - Sleep-EDF: X9's 3 local-fault copies.
- Labelled windows only.
- τ̂ by Learn-then-Test (Angelopoulos et al. 2021): τ grid 0.99 → 0.30 in steps of 0.01, tested in fixed sequence from high to low. Each test uses the Hoeffding–Bentkus p-value of H₀: selective risk > ε on the emitted calibration windows, rejected while p ≤ δ. τ̂ = the lowest τ rejected; if none is rejected, abstain.
- ε = 0.10, δ = 0.10.
- **200 random splits by unit** (subjects; TEP: runs) into halves, calibrate on one half and test on the other. Violation = test selective risk > ε.
- **Pass** if violations ≤ δ (≤ 20 of 200) per dataset. Coverage at τ̂ is reported.
- *Diagnostic (registered):* the same with **window-level** random splits, which ignore units. If units fail and windows pass, the cause is between-subject shift, not the LTT code.

**Run.** `.venv\Scripts\python -I caf\exp\x12_guarantees.py` (local, cached models); `caf/eval/ltt.py` is tested on i.i.d. data, where violations must be ≤ δ. Results go to `caf/results/x12/`.

#### X12 status: done (2026-12-07; PAMAP2 8 subjects, TEP 250 runs, Sleep-EDF 20 subjects; 1 seed)

> **In plain words.** Both promises hold when the data used to set them and the data they are used on are alike, and both break when they come from different people. False alarms stay within their limit on the chemical plant and on sleep, but not across PAMAP2 subjects. The "at most 10% wrong among answers" promise holds when windows are mixed at random (0 / 0 / 15 violations of 200, limit 20). It fails when people or runs are split (84 / 28 / 84). Grouping the calibration by plant state matters a lot in the plant: 10× fewer false alarms during real process faults. It matters little on people.

**Run card.**
- `.venv\Scripts\python -I caf\exp\x12_guarantees.py`, about 10 min (PAMAP2 4.5 min, TEP 46 s, Sleep-EDF about 4 min), cached models.
- Outputs in `caf/results/x12/`: `summary.txt`, `{pamap2,tep,sleep}.json` (per-window LTT rows and alarm counts), `ltt_diagnostic_posthoc.txt`, log.
- Checks: `caf/tests/test_ltt.py` (3, including LTT's guarantee on i.i.d. data); `caf/checks/verify_x12.py`.

**X12-1, consolidated clean held-out alarm rates (÷ bound; "≥ e^h / 2" means ≤ 2×).**

| Syndrome | PAMAP2 | TEP | Sleep-EDF |
|---|---|---|---|
| Model-based (z) | 11.6× (X7, c = 1) | ≤ 0.9× fault-free; 1.1–1.4× on process runs (X8) | 1.9× (X9) |
| Kalman (cadence) | 83.5× robust moments; 5.0× plain (X7) | — | — |
| Learned critic, ERASE v3.1, c = 1 | **2.6×** (X12-2; 7 of 8 subjects ≤ 0.8×, subject 108 at 14.3×) | **0.0×** (X12-2) | **0.7×** (X9) |

Verdict: **not met on PAMAP2 for any syndrome, including the "exact" ones; met on TEP and Sleep-EDF.**
- The model-based and Kalman syndromes are not more robust to real-data misspecification than the learned one. On PAMAP2 they are worse.
- The plan's fallback ("keep the model-based and Kalman guarantees") is therefore not available.

**Verdicts.**

| # | Result | Verdict |
|---|---|---|
| X12-2 | Pooled vs Mondrian alarms per channel-hour: PAMAP2 8.09 vs **7.25**; TEP 0.0008 vs **0.0000** (process runs 0.0010 vs 0.0001, 58 vs 3 events); Sleep-EDF 0.0652 vs 0.0794 | **Met** (pooled > Mondrian on 2 of 3). Large only where the state shifts the score (TEP process faults); +12% on PAMAP2; reversed on Sleep-EDF. Pooled never crosses 2 × bound where Mondrian is below |
| X12-3 | LTT violations of 200 unit splits (pass ≤ 20): PAMAP2 **84** (116 abstentions), TEP **0** (200 abstentions), Sleep-EDF **84** (coverage 0.817). Window splits: 0 / 0 / **15** | **Not met** on PAMAP2 and Sleep-EDF; TEP "met" only by abstaining every time. The registered diagnostic points at between-unit shift: window splits pass where unit splits fail |

**Post-hoc diagnostic (`ltt_diagnostic_posthoc.txt`, not registered).**
- The decoders' beliefs are **saturated**:
  - PAMAP2: 86.6% of windows at max belief ≥ 0.99, with **10.3%** of those wrong;
  - TEP: 71.2% at ≥ 0.99 with **18.4%** wrong (faults 3/9/15, confidently called normal);
  - Sleep-EDF: 70.8% at ≥ 0.99 with 6.1% wrong.
- The registered grid starts at τ = 0.99, which is already unsafe on PAMAP2 and TEP, so LTT stopped at once. That design flaw is mine.
- With the grid extended to 1 − 10⁻⁶, nothing abstains:
  - unit splits: PAMAP2 **84**, TEP **28**, Sleep-EDF **84** violations of 200 (coverage 0.83 / 0.59 / 0.82);
  - window splits: **0 / 0 / 15**.
- So the failure is the between-unit shift itself, not the abstentions.

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | [FLAG] The registered τ grid (0.99 → 0.30) cannot express thresholds for saturated HMM beliefs; LTT abstains | Results | Post-hoc extended grid reported; registered verdict unchanged |
| 2 | [FLAG] LTT's i.i.d. guarantee is invoked on windows, but splits are by unit: the effective sample size is the number of units (8, 250, 20), not windows | Results (the window-vs-unit contrast) | Reported. A unit-level (cluster) LTT is the fix; registered below as an option, not run |
| 3 | The Sleep-EDF Mondrian result is reversed (0.079 vs 0.065) | Results | Reported as is |

**What it means for us.**
1. **P9 holds only under exchangeability.** Both guarantees (ARL and LTT) are valid within a population sampled like the calibration data. Across people they fail on PAMAP2 and Sleep-EDF. This matches X3, X6, X8 and X12a: the method's guarantees are exchangeability guarantees, and person shift breaks them. The paper must state P9 that way.
2. **Mondrian calibration earns its place where it matters by design:** under a real state change (TEP process faults, 10×). On people its effect is small.
3. **The decoder is overconfident.** About 10–18% of its "≥ 0.99" answers are wrong on PAMAP2 and TEP. Any selective-prediction claim needs either belief calibration (temperature on the fused posterior) or a cluster-level LTT.
4. **Option X12-R1 (not run):** a unit-level LTT that treats each calibration subject's selective risk as one sample, plus temperature-scaling of the fused belief. This is cheap on the stored rows, but with 4–10 calibration units it will mostly abstain. It belongs in the limitations, not in a rescue.

#### X12-R1: unit-level LTT; registered 2026-12-07 before any run (the X12 verdicts above stand; run at the user's request)

> **In plain words.** X12's "at most 10% wrong" promise counted windows as independent, but windows from one person are not. This version counts *people* (or plant runs): each calibration person contributes one number, their own error rate among answered windows. The catch is that a promise built from a handful of people has to be very cautious.

**Method** (on X12's stored rows: unit, max belief, correct; no rerun of any model).
- Per unit u and threshold τ: r_u(τ) = error rate among u's windows with max belief ≥ τ (0 if none).
- H0(τ): mean over units of r_u(τ) > ε. Tested with the Hoeffding–Bentkus p-value on the calibration units' r_u (values in [0, 1], n = number of calibration units), in a fixed sequence over a descending grid. The grid is X12's post-hoc extended one: 1 − 10⁻⁶, 1 − 10⁻⁵, 1 − 10⁻⁴, 0.999, 0.995, then 0.99 … 0.30.
- ε = δ = 0.10; X12's 200 random unit splits into halves (same seed).
- **Violation:** the test units' mean r_u(τ̂) > ε. The window-pooled test risk (X12's measure) is reported beside it.
- *Dropped from the option as first written:* temperature-scaling the fused belief. It is a monotone map of the max belief, so it changes only the grid's spacing, not which windows can be selected. The extended grid already covers that.

**Registered criterion.**

| # | Claim | Pass if |
|---|---|---|
| X12R-1 | Unit-level selective risk is controlled | Violations ≤ 20 of 200 per dataset. A dataset that abstains in more than half of the splits is reported as "no usable guarantee", not as a pass |

*Prediction (arithmetic, before running):* HB cannot reject at ε = δ = 0.10 with fewer than 22 calibration units, even with zero observed risk (0.9²² ≈ 0.098). So **PAMAP2 (4 units) and Sleep-EDF (10) abstain in every split**. TEP (125 units) can give a threshold, and its violations should be ≤ 20.

**Run.** `.venv\Scripts\python -I caf\exp\x12_r1.py` → `caf/results/x12/r1/`.

#### X12-R1 status: done (2026-12-07; X12's stored rows; 200 unit splits)

> **In plain words.** Counting people instead of windows makes the "at most 10% wrong" promise honest. On the chemical plant, with 125 calibration runs, it now holds in all 200 splits (it failed in 28 before). The price is answering on 40% of windows instead of 59%. On wearables (4 calibration people) and sleep (10), no honest promise is possible: the test refuses to answer at all, exactly as the arithmetic predicted. A promise of this kind needs at least 22 calibration people.

**Run card.** `.venv\Scripts\python -I caf\exp\x12_r1.py`, 20 s, CPU, no model rerun. Outputs: `caf/results/x12/r1/results.json` (per split: τ̂, unit-mean risk, pooled risk, coverage), `summary.txt`. Check: `caf/checks/verify_x12_r1_x14_r1.py`.

| Dataset | Units (calibration) | Abstain | Violations: unit-mean risk > ε | Pooled-window risk > ε | When a τ is chosen | X12 unit splits, extended grid (window-level LTT) |
|---|---|---|---|---|---|---|
| PAMAP2 | 8 (4) | **200 / 200** | 0 | 0 | — | 84 violations, coverage 0.83 |
| TEP | 250 (125) | 3 / 200 | **0 / 200** | 0 / 200 | τ̂ = 1 − 10⁻⁶ in all 197; coverage median **0.397** (10–90%: 0.363–0.425); unit risk median 0.025, max 0.048 | 28 violations, coverage 0.59 |
| Sleep-EDF | 20 (10) | **200 / 200** | 0 | 0 | — | 84 violations, coverage 0.82 |

**Verdict.**

| # | Result | Verdict |
|---|---|---|
| X12R-1 | TEP 0 of 200 violations at coverage 0.40; PAMAP2 and Sleep-EDF abstain in every split | **Met on TEP. No usable guarantee on PAMAP2 and Sleep-EDF**, as predicted from the 22-unit minimum |

**Errors and bugs.** None found. Temperature scaling was dropped from the option at registration, with the reason given there.

**What it means for us.**
1. **The selective-risk promise is fixable, at the right level.** A unit-level LTT is the correct procedure under person shift, and on TEP it holds where the window-level one failed (0 vs 28 violations). It costs coverage (0.59 → 0.40).
2. **It sets a data requirement the paper must state:** at ε = δ = 0.10, at least 22 calibration units, before any errors are counted. PAMAP2 and Sleep-EDF are too small, so on people the paper can offer the guarantee only as a procedure, not as a demonstrated result.
3. On TEP the threshold always lands at the top of the grid: only fully saturated beliefs are certified. Better-calibrated beliefs would buy coverage (X12's point 3 still stands).

### X13. Sensitivity and robustness

- **What (plain).** Change the settings one at a time to show the results do not hinge on lucky choices, and test realistic sensor problems such as clocks drifting slightly out of sync.
- **Where.** `caf/exp/x13_sensitivity.py` on PAMAP2.
- **How.** Sweeps:
  - the threshold h ∈ {log 20, log 100, log 1000, log 10⁴};
  - window length (2.56 / 5.12 s);
  - negative offset Δ (10 / 30 / 120 s);
  - critic width (32 / 64 / 128);
  - ω on/off; temperature scaling on/off;
  - 10% label noise in the heads;
  - **inter-sensor timing jitter of ±50–200 ms.** Wireless IMUs and monitor channels can drift apart; a critic that flags benign jitter would raise false alarms on healthy sensors.
- **Expected.**
  - Delay grows linearly in h with slope ≈ 1 / L̂ (R² ≥ 0.9), a direct test of T3d.
  - Jitter within the augmentation range keeps ARL ≥ e^h / 2; beyond it false alarms rise, and we report the tolerance.
  - Other settings shift results by less than 3 points.
- **What it means for us.** Robust results go in the appendix. A fragile setting becomes a stated limitation, or gets fixed with augmentation.
- **Time / compute.** 1.5 days; 4 GPU-hours; 1 CPU-hour.

#### X13 lean design: registered 2026-12-07, before any X13 run

> **In plain words.** Turn one setting at a time on PAMAP2 and see whether the main numbers move by more than 3 points. Also nudge one wrist/chest/ankle sensor's clock by 50–200 ms and see whether the method starts blaming a healthy sensor.

**Common to every setting.**
- PAMAP2, 8 LOSO folds, ERASE v3.1 (critic) at c = 1, h = log 1000, α = 0.01, β = 0.05.
- Streams: the clean stream plus X3's first 3 fault schedules per subject (the same random generator, seed 0).
- Base (S0): the cached X4 fold models.
- A full fold fit takes about 45 s on the RTX 4060, so every retrain uses `runner.fit_fold` with only the swept argument changed. Calibration is always redone the fit_fold way.

| Setting | What changes | Retrain |
|---|---|---|
| S1 | h ∈ {log 20, log 100, log 10⁴} | none (decoder) |
| S2 | temperature scaling off (T = 1) | none |
| S3 | **inter-sensor timing offset**: one IMU (chosen at random per subject) lags the others by 50 / 100 / 200 ms, on clean and faulted streams | none |
| S4 | critic negative offset Δ = 10 s and 120 s (base 30 s) | critic + its calibration |
| S5 | critic width 32 and 64 (encoder widths × ¼ and × ½; base 128) | critic + its calibration |
| S6 | 10% of training labels flipped uniformly to another class | heads + all calibration |
| S7 | window 5.12 s, hop 2.56 s (base 2.56 / 1.28 s) | full fold |

*Dropped:* ω on/off, because the v3 decoder has no pooling exponent (as in X11).

*Noise floor (S0r):* the base arguments refit from scratch with the same seeds. GPU nondeterminism alone moves a refit, so S4–S7 are also shown against S0r. X13-1 is judged against S0 as registered, with S0r's own shift reported next to it.

**Metrics:** subject means of clean-stable, corrupted-stable and corrupted-changing accuracy; episode detection and isolation; clean alarm events per IMU-hour ÷ bound (the bound depends on h and on the step length).

**Registered criteria and predictions.**

| # | Claim | Pass if / prediction |
|---|---|---|
| X13-1 | Robust settings | For each of S2, S4–S7: each of the three accuracy cells moves < 3 points vs S0 (subject-mean difference) |
| X13-2 | Timing tolerance | Reported: the largest offset whose clean alarm rate is ≤ 2 × S0's. *Prediction:* < 50 ms. The critic's ±2-sample augmentation shifts all sensors together, so inter-sensor offset is never trained |
| X13-3 | h sweep | Accuracy identical across h (h only marks alarms); detection non-increasing in h; clean alarm rate ÷ bound reported at each h |

The delay-vs-h slope law was tested in X10 and is not repeated here.

**Run.** `.venv\Scripts\python -I caf\exp\x13_sensitivity.py` → `caf/results/x13/`.

#### X13 status: done (2026-12-07; PAMAP2, 8 LOSO folds, clean + 3 fault schedules per subject; 1 seed)

> **In plain words.** The method's settings mostly do not matter. Temperature, the critic's negative offset, its size and 10% wrong training labels each move accuracy by at most 2.1 points, about as much as simply retraining (1.3). Window length does matter: 5.12-s windows recover faster after an activity change but catch fewer faults. Sensor clocks matter most. If one IMU's clock lags by 100 ms or more, healthy sensors raise 3–6 times more false alarms, and the method's guess of *which* sensor is broken drops from 71% to 44%. A higher alarm threshold h barely reduces false alarms on new people, so the e^-h promise fails at the usual thresholds.

**Run card.**
- `.venv\Scripts\python -I caf\exp\x13_sensitivity.py`, about 2.1 h on the RTX 4060 (plus `--posthoc`, 2.5 min):
  - S0–S3 about 160 s each (cached X4 models);
  - each critic or head refit about 16 min (S0r, S4, S5, S6); S7 (full refit at 5.12 s) 9.4 min.
- Crashed once at the start of S4 (error 1); resumed from the saved settings.
- Outputs in `caf/results/x13/`: `summary.txt`, `settings/*.json` (15 settings, per subject and stream), `s7_matched_posthoc.txt`, `posthoc/`, logs (`x13_log.txt`, `x13_stdout_part1.txt`, `x13_stdout_part2.txt`).
- Checks: `caf/tests/test_x13.py` (3); `caf/checks/verify_x13.py` (recomputes every cell, alarm rate and quote from the JSONs).

**Main table** (subject means; max |d| = the largest of the three accuracy cells' differences, in points).

| Setting | Clean-stable | Corrupted-stable | Corrupted-changing | max \|d\| vs S0 | vs S0r | Detect | Isolate | Clean alarms / IMU-h (÷ bound) |
|---|---|---|---|---|---|---|---|---|
| S0 (cached) | 0.879 | 0.840 | 0.433 | 0.0 | 1.3 | 0.390 | 0.707 | 7.25 (2.6×) |
| S0r (refit) | 0.867 | 0.845 | 0.433 | 1.3 | 0.0 | 0.377 | 0.754 | 7.13 (2.5×) |
| S2 temperature off | 0.875 | 0.855 | 0.429 | 1.5 | 1.0 | 0.384 | 0.723 | 7.17 (2.5×) |
| S4 Δ = 10 s | 0.867 | 0.836 | 0.412 | 2.1 | 2.1 | 0.385 | 0.734 | 8.18 (2.9×) |
| S4 Δ = 120 s | 0.867 | 0.851 | 0.428 | 1.2 | 0.6 | 0.385 | 0.723 | 8.59 (3.1×) |
| S5 width 32 | 0.869 | 0.851 | 0.435 | 1.1 | 0.6 | 0.305 | 0.819 | 5.70 (2.0×) |
| S5 width 64 | 0.869 | 0.844 | 0.426 | 1.0 | 0.7 | 0.309 | 0.701 | 7.25 (2.6×) |
| S6 10% label noise | 0.861 | 0.826 | 0.424 | 1.8 | 1.9 | 0.387 | 0.729 | 7.63 (2.7×) |
| S7 window 5.12 s | 0.872 | 0.823 | 0.680 | **24.7** | 24.7 | 0.224 | 0.692 | 3.94 (2.8×) |
| S3 lag 50 ms | 0.870 | 0.842 | 0.431 | 0.9 | 0.4 | 0.410 | 0.712 | 9.60 (3.4×) |
| S3 lag 100 ms | 0.859 | 0.832 | 0.424 | 2.0 | 1.3 | 0.382 | **0.525** | 23.31 (8.3×) |
| S3 lag 200 ms | 0.861 | 0.827 | 0.408 | 2.5 | 2.5 | 0.392 | **0.438** | 40.50 (14.4×) |

**Verdicts.**

| # | Result | Verdict |
|---|---|---|
| X13-1 | S2, S4 (both), S5 (both), S6 move ≤ 2.1 points (refit noise floor 1.3); **S7 moves 24.7** (corrupted-changing 0.433 → 0.680) | **Not met** (6 of 7 settings robust; S7 is not). S7's move is mostly a cell-definition artefact (error 4; post hoc below), but it still fails when the cells are matched |
| X13-2 | Clean alarms vs S0 (7.25 per IMU-h): 50 ms 1.3×, 100 ms 3.2×, 200 ms 5.6×. Tolerance (≤ 2×) = **50 ms** | Reported: 50 ms. *Prediction (< 50 ms) not confirmed* on the registered aggregate. Post hoc, without subject 108, 50 ms is already 2.2× (below) |
| X13-3 | Accuracy identical across h; detection 0.474 / 0.432 / 0.390 / 0.333 (non-increasing); clean alarms ÷ bound **0.1 / 0.4 / 2.6 / 18.6** at log 20 / 100 / 1000 / 10⁴ | **Met**. The bound holds at h ≤ log 100 and fails from log 1000 up: clean alarms fall only 3.5× (18.19 → 5.24 per IMU-h) while the bound falls 500× |

**Post-hoc checks (not registered).**
- **S7 with matched cells** (`s7_matched_posthoc.txt`). "Changing" means the first 8 windows after a label change: 10.24 s at the base hop, 20.48 s at S7's. Rescored with 4 windows (10.24 s) from the same cached S7 models:
  - clean-stable 0.871 (−0.8 vs S0), corrupted-stable 0.827 (−1.3), corrupted-changing **0.485 (+5.2)**.
  - So longer windows really do help after a change (+5.2, still > 3), but they lose detection (0.390 → 0.224). That is a trade-off, not a free gain.
- **Clean alarms by subject.** Subject 108 gives 137 of S0's 173 clean alarm events, so the aggregate 2× rule mostly tracks one person. On the other 7 subjects:
  - S0 36 events; lag 50 ms 80 (**2.2×**); 100 ms 401 (11.1×); 200 ms 810 (22.5×). Hours are identical across S0 and S3, so counts compare directly.
  - At 100 ms, 6 of the 7 rise (subject 107 stays at 0); at 200 ms all 8 rise.
  - So on typical subjects the tolerance is below 50 ms, as predicted. The registered aggregate says 50 ms only because subject 108 dominates it.

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | `get_model` passed `min_gap_s` twice (`TypeError: dict() got multiple values for keyword argument 'min_gap_s'`) at the first setting that overrides the gap (S4) | Crash | Fixed (`kw = {"min_gap_s": 30.0, **refit}`); resumed; settings already done were unaffected |
| 2 | Summary: the tolerance loop assumed evenly spaced offsets; the clean-stable cell used the clean stream instead of X3's faulted-schedule convention | Code read before results | Fixed before any number was read |
| 3 | `np.float64(...)` in the detection list of `x13_stdout_part2.txt` | Output read | Cosmetic; `summary.txt` regenerated |
| 4 | [FLAG] S7 was registered without time-matched cells: `cell_masks` counts 8 *windows* after a change, and corruption is "≥ 50% of a window's samples", so both change with window length. My design error | Result check (0.680 looked impossible) | Registered verdict stands; matched-horizon rescore reported (+5.2) |
| 5 | [FLAG] The X13-2 rule uses an aggregate rate dominated by subject 108 (79% of S0's events) | Per-subject check | Reported post hoc (above) |
| 6 | Alarm events are not stored per channel, so whether the *lagged* IMU is the one blamed is not shown directly | Write-up | Isolation drop (0.707 → 0.438) is indirect evidence only; logged under Improve |

**What it means for us.**
1. **Hyperparameters are not the story.** Temperature, Δ, critic width and label noise sit within about the refit noise. This is a clean appendix table.
2. **Window length is a trade-off and must be stated:** +5.2 points after changes (matched cells) for −0.17 detection. Report 2.56 s as a choice, with S7 beside it.
3. **[FLAG] Inter-sensor timing is a real weakness.** On typical subjects a 50-ms lag doubles false alarms, and ≥ 100 ms hurts isolation badly (0.71 → 0.53 → 0.44). Bluetooth IMUs drift by tens of ms. A reviewer from wearables will ask. The cause is known: the critic's ±2-sample augmentation shifts all sensors together, so lag between sensors is never seen in training.
4. **The e^-h bound fails in the tail for the same reason as X12.** Clean alarms barely depend on h (3.5× drop over a 500× bound range). So clean alarms come from steady positive drift under person shift, not random excursions. Ville's bound assumes exchangeability, which X12 already showed fails across people. In the paper, h is a knob set by held-out clean rate, not by e^h.

**Improve (options, not run).**
- **X13-R1:** train the critic with *independent* per-IMU shifts (each IMU ±0–20 samples, i.e. up to ±200 ms), then rerun S3. That is 8 critic refits, about 2 h. It is the direct fix for item 3, and cheap.
- Store per-channel alarm counts, so a lag test can show which sensor is blamed.
- Define cells in seconds, not windows, before any further window-length comparison.

**Next.** X14 write-up (its run finished on GitHub Actions while X13 ran).

#### X13-R1: per-sensor shift augmentation; registered 2026-12-07 before any run (the X13 verdicts above stand)

> **In plain words.** Retrain the cross-sensor checker while showing it, during training, sensors whose clocks are up to 200 ms apart, each by its own amount. Then repeat the clock-lag test. If the fix works, a lagged clock stops raising false alarms, and the method still catches real faults.

**Change.** `train_critic(..., sensor_shift=20)`: on top of the shared ±2-sample roll, each sensor in each training window is shifted by its own integer in [−20, +20] samples (±200 ms at 100 Hz), with edge padding (no wrap-around). The default (0) leaves every earlier fit unchanged. Nothing else changes: same seeds and folds, `runner.fit_fold(..., critic_shift=20)`, calibration redone the fit_fold way.

**Runs** (PAMAP2, 8 LOSO folds, ERASE v3.1 critic, c = 1, h = log 1000, X3's seed-0 streams: clean + first 3 schedules; the same lagged IMU per subject as S3):
- one refit per fold, cached as `x13_R1_fold<test>.pt`;
- scored at lags 0 / 50 / 100 / 200 ms (R1_0ms … R1_200ms);
- compared with S0r (the same refit without the augmentation) and S3.
- New: clean alarm events are also stored per IMU, so whether the *lagged* IMU is blamed is shown directly.

**Registered criteria.**

| # | Claim | Pass if |
|---|---|---|
| X13R-1 | The fix removes the lag weakness | Clean alarms at 100 ms ≤ 2 × R1_0ms (all subjects), and at 50 ms ≤ 2 × R1_0ms on the 7 subjects other than 108 |
| X13R-2 | It costs little at 0 ms | Each of the three accuracy cells within 3 points of S0r, and detection ≥ S0r − 0.05 |
| X13R-3 | Isolation survives lag | Isolation at 200 ms ≥ 0.60 (S3: 0.438) |

*Prediction:* X13R-1 and X13R-3 met. X13R-2 is the risk: a critic taught to ignore 200-ms offsets may lose some timing-based detection (mimic).

**Run.** `.venv\Scripts\python -I caf\exp\x13_r1.py` → `caf/results/x13/r1/`.

#### X13-R1 status: done, all three registered criteria met (2026-12-07; PAMAP2, 8 LOSO folds, 1 seed)

> **In plain words.** The fix works. Trained with each sensor's clock jittered by up to 200 ms, the checker no longer panics when one IMU really lags. False alarms rise at most 26% at a 200-ms lag (before the fix: 5.6×), and it still names the right broken sensor 68% of the time (before: 44%). Accuracy is unchanged. Two small costs at zero lag: naming the right sensor drops from 75% to 69%, and one person (subject 102) gets more false alarms (9 → 35 events).

**Run card.**
- `.venv\Scripts\python -I caf\exp\x13_r1.py`, about 20 min on the RTX 4060: R1_0ms 830 s including the 8 refits; the other lags about 2 min each.
- Run alongside the X4 CinC half (CPU) and X10-R1.
- Outputs in `caf/results/x13/r1/`: `R1_{0,50,100,200}ms.json`, `summary.txt`, logs. Fold models cached as `data/proc/models/x13_R1_fold*.pt`.
- Checks: `caf/tests/test_x13_r1.py` (2: the gather is an edge-padded per-sensor delay; training runs with the shift); `caf/checks/verify_x13_r1.py`.

| Setting | Clean-stable | Corrupted-stable | Corrupted-changing | Detect | Isolate | Clean alarm events (without 108) | ÷ bound | Lagged IMU's share |
|---|---|---|---|---|---|---|---|---|
| S0r (no augmentation) | 0.867 | 0.845 | 0.433 | 0.377 | 0.754 | 170 (37) | 2.5 | — |
| S3 lag 50 / 100 / 200 ms | 0.870 / 0.859 / 0.861 | 0.842 / 0.832 / 0.827 | 0.431 / 0.424 / 0.408 | 0.410 / 0.382 / 0.392 | 0.712 / 0.525 / 0.438 | 229 / 556 / 966 (80 / 401 / 810) | 3.4 / 8.3 / 14.4 | not recorded |
| **R1, 0 ms** | 0.868 | 0.850 | 0.441 | 0.360 | 0.689 | 149 (57) | 2.2 | 0.38 |
| **R1, 50 ms** | 0.868 | 0.849 | 0.436 | 0.356 | 0.713 | 153 (58) | 2.3 | 0.38 |
| **R1, 100 ms** | 0.867 | 0.850 | 0.431 | 0.357 | 0.705 | 165 (67) | 2.5 | 0.38 |
| **R1, 200 ms** | 0.868 | 0.846 | 0.424 | 0.356 | 0.679 | 188 (85) | 2.8 | 0.37 |

**Verdicts.**

| # | Result | Verdict |
|---|---|---|
| X13R-1 | Clean alarm events: 100 ms 165 vs 0 ms 149 (1.1×); 50 ms without subject 108: 58 vs 57 (1.0×) | **Met** |
| X13R-2 | At 0 ms vs S0r: cells +0.1 / +0.5 / +0.8 points; detection −0.017 | **Met** |
| X13R-3 | Isolation at 200 ms 0.679 (S3: 0.438) | **Met** |

**Costs and checks (not registered).**
- **Isolation at 0 ms: 0.689 vs 0.754 (S0r).** A critic taught that 200-ms offsets are normal is a little less sure which sensor broke.
- **Typical subjects at 0 ms: 57 clean alarm events vs 37.** Almost all of it is subject 102 (9 → 35). Subject 108, the outlier, improves (133 → 92), so the total falls (170 → 149).
- **The lagged IMU is not singled out:** it gets 37–38% of the clean alarms at every lag, the same share as at 0 ms. (S3 did not record alarms per IMU; that field was added for this run.)

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | The new unit test first used critic widths (4, 4, 4, 8), which GroupNorm(8) rejects | Test run | Test widths set to 8; code unchanged |

**What it means for us.**
1. **The clock-lag weakness from X13 is fixed by a one-line training change**, at no accuracy cost. This answers the reviewer question in advance: "lag between sensors is handled by per-sensor shift augmentation; tolerance ≥ 200 ms".
2. **Recommendation:** use the per-sensor shift for every critic trained from now on (it is a default-off option, `critic_shift=20`), and report X13-R1 as the robustness result. The main tables (X3–X5, X11, X12) keep the original critic. Rerunning them is possible (refits are cached per fold), but it is a separate decision. The isolation cost (−0.065) would show up there.
3. Subject 102's rise at 0 ms is one person and the only cost on accuracy-free measures. Worth watching if the augmented critic becomes the default.

### X14 (stretch). Continuous heart rate with a robust Kalman decoder (PPG-DaLiA)

- **What (plain).** Track heart rate (a number, not a category) from a wrist pulse sensor during exercise. The motion that corrupts the sensor is the same exercise that raises heart rate.
- **Why.** Demonstrates the continuous E6 (robust Kalman) and the A2-violated form of T2: here the quality signal (wrist acceleration) also carries information about the answer.
- **How.** A Kalman filter on HR with measurement variance R / w_t, where w_t = posterior clean probability. Compare BeliefPPG and WoLF. Measure how far the corrupted-changing gap stays from the joint-law TV bound.
- **Expected.** Better than WoLF on exercise onsets; the joint-law bound is lower than the A2 version would predict.
- **What it means for us.** Only if W5 ends early: it shows the method is not tied to categories.
- **Time / compute.** 3 days; 2 GPU-hours.

#### X14 lean design: registered 2026-12-07, before any X14 run

> **In plain words.** Track heart rate from a wrist pulse sensor while people walk, cycle and climb stairs. Each 2-s step gets a noisy reading from the pulse signal's spectrum. A Kalman filter smooths those readings. The question is how much each reading should be trusted. Options: always the same (plain Kalman); less when it disagrees with the prediction (WoLF); or less when the wrist is moving *and* it disagrees (ours). Wrist motion is caused by the same exercise that raises heart rate (A2 violated), which is the point of this test.

**Data.**
- PPG-DaLiA (Reiss et al. 2019; UCI, CC BY 4.0, 2.7 GB): 15 subjects; wrist BVP at 64 Hz and ACC at 32 Hz; ECG-derived ground-truth HR per 8-s window with a 2-s shift; activity labels.
- Downloaded and processed only inside a GitHub Actions runner (CPU), cached there; never committed, never on the laptop.
- [FLAG] The per-subject files are Python pickles, and unpickling untrusted data can execute code. They are read with a restricted unpickler that allows only numpy array reconstruction; any other global raises an error.

**Per step (window w).**
- Reading z_w: the BVP periodogram peak in 40–200 bpm (band-pass 0.5–4 Hz, Hann window, zero-padded FFT).
- Quality features, wrist ACC only:
  - log SD of the ACC magnitude;
  - distance of z_w from the ACC fundamental and its 2nd harmonic;
  - BVP peak sharpness.
- Quality model: logistic regression for "clean" = |z_w − HR| ≤ 10 bpm, trained **leave-one-subject-out**, giving π_w = P(clean | quality).

**Decoders** (random-walk HR, Q and R from the training subjects by robust moments; the same for all):

| Decoder | Measurement variance |
|---|---|
| Raw | none: z_w itself |
| Kalman | R |
| WoLF (IMQ; Duran-Martin et al. 2024), c = 1 fixed | R / w², w = (1 + r² / S)^−½ |
| E6, flat prior | R / p, p = posterior clean given the innovation, prior = the training clean rate, outlier law uniform on 40–200 bpm |
| **E6 + quality (ours)** | the same, with prior π_w from the quality model |
| Quality only | R / π_w (no innovation term) |

**Metrics.**
- MAE in bpm: mean over subjects of the per-subject MAE, LOSO.
- **Exercise onsets**: windows whose centre lies in the first 60 s of a stairs, table-soccer, cycling or walking segment.
- Subject-bootstrap CIs.

**Registered criteria.**

| # | Claim | Pass if |
|---|---|---|
| X14-1 | Better than WoLF on exercise onsets | MAE(E6 + quality) − MAE(WoLF) on onset windows < 0, with the subject-bootstrap 95% CI below 0 |
| X14-2 | Overall | MAE(E6 + quality) ≤ min(Kalman, WoLF) (point estimate; CI reported) |
| X14-3 | A2 is violated here | AUROC of log ACC SD for "HR above the subject's median" ≥ 0.6 |

**Dropped (stated).** The joint-law TV bound: it needs a joint density estimate of (quality, HR, corruption), which is out of scope for a stretch. BeliefPPG is not re-implemented. Published MAEs are quoted only after verification.

**Run.** `caf/exp/x14_dalia.py` via `.github/workflows/x14.yml` (GitHub Actions CPU) → artifact → `caf/results/x14/`.

#### X14 status: done (2026-12-07; PPG-DaLiA, 15 subjects, leave-one-subject-out; deterministic, no seeds)

> **In plain words.** Our heart-rate filter lost to the standard robust filter (WoLF): 17.6 vs 15.0 bpm average error, and 28.5 vs 25.6 at exercise onsets. The cause is how our filter decides a reading is junk. When exercise starts, heart rate climbs faster than the filter expects. A correct reading 15 bpm above the prediction then looks like junk, so the filter stops following the readings and loses track. WoLF only turns such readings down and keeps catching up. The wrist-motion quality signal itself is useful: trusting readings by quality alone ties WoLF (15.2). And wrist motion does predict high heart rate (AUROC 0.87), so this is the A2-violated setting the test was built for.

**Run card.**
- GitHub Actions run 47766800072 (commit 8c8b24c), CPU:
  - download from UCI and convert each pickle to npz with the restricted unpickler: 3 min 21 s (cache miss);
  - X14 itself: 9 s.
- The data was never on the laptop and is not in the repo. Artifact `x14-results` → `caf/results/x14/` (`results.json` per subject, `summary.txt`, `SOURCE.txt` with the run link).
- Checks: `caf/tests/test_x14.py` (5, including a malicious `os.system` pickle that must be blocked); `caf/checks/verify_x14.py`.

**Main table** (MAE in bpm, mean over subjects of the per-subject MAE; onsets = first 60 s of stairs, table soccer, cycling or walking; 1,829 onset windows).

| Decoder | MAE all | MAE onsets |
|---|---|---|
| Raw (spectral peak) | 17.38 | 28.13 |
| Kalman | 16.00 | 26.54 |
| **WoLF (IMQ)** | **14.95** | 25.59 |
| E6, flat prior | 17.94 | 28.98 |
| E6 + quality (ours) | 17.62 | 28.49 |
| Quality only (R / π) | 15.15 | **25.55** |

**Verdicts.**

| # | Result | Verdict |
|---|---|---|
| X14-1 | Onsets, E6 + quality − WoLF: **+2.90 bpm [−1.46, +7.40]** (better on 7 of 15 subjects) | **Not met** (wrong sign; CI spans 0) |
| X14-2 | All windows: E6 + quality 17.62 vs min(Kalman, WoLF) 14.95. Differences: vs Kalman +1.62 [−0.64, +4.99]; vs WoLF **+2.66 [+0.47, +6.16]**; vs E6 flat prior −0.32 [−1.17, +0.47] | **Not met.** Significantly worse than WoLF; worse than the raw readings on 5 of 15 subjects |
| X14-3 | AUROC of log ACC SD for "HR above the subject's median": median **0.869** (range 0.809–0.944) | **Met**: A2 is clearly violated |

The quality model scores clean readings (|z − HR| ≤ 10 bpm) on held-out subjects at median AUROC 0.811. The training clean rate is 0.609.

**Post-hoc diagnosis (not registered).**
- **E6's gate is hard; WoLF's is soft.** At the median fitted Q = 2.24 and R = 5.47 bpm² (steady-state predictive SD 3.2 bpm, prior 0.609, outlier law uniform on 40–200 bpm):

  | Innovation | E6 posterior p(clean) | E6 move per step | WoLF move per step |
  |---|---|---|---|
  | 5 bpm | 0.90 | 2.21 bpm | 1.02 bpm |
  | 10 bpm | 0.19 | 1.44 bpm | 0.75 bpm |
  | 15 bpm | 0.0005 | **0.013 bpm** | **0.55 bpm** |

  Once the truth is more than about 12 bpm from the filter, E6 stops updating. It recovers only as the predictive variance grows by Q per step. That is loss of lock.
- **The per-subject pattern fits.** On subject 5 everyone struggles (raw 40.6), and E6 + quality reaches **62.5**, worse than its own inputs. On subject 1, onset MAE is 33.0 against Kalman's 14.7. Where readings stay close to the truth, E6 + quality is best: subject 14, 8.1 against WoLF's 10.5.
- **The quality prior makes onsets worse, not better.** At an onset the wrist moves, so π_w is low *and* the innovation is large. Both point to "outlier" exactly when HR is truly changing. This is the A2 violation acting on the decoder: motion predicts *change* in HR, but E6 only uses it to distrust readings.
- Without subject 5, E6 + quality − WoLF on all windows is still +1.07 bpm. The failure is not one subject.

No published PPG-DaLiA MAEs are quoted: none were verified, as the design requires.

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | The restricted unpickler first blocked `_codecs.encode`, which numpy pickles use for raw bytes | Unit test on a genuine numpy pickle | Allowed (a pure function, no side effects); the malicious-pickle test still blocks `os.system` |
| 2 | The peak-sharpness test threshold was wrong (absolute instead of relative to noise) | Unit test | Fixed before any data run |
| 3 | 19 GB of pickles exceed the 10 GB Actions cache | Inspect run | Each pickle is converted to a compact npz in the runner and deleted (commit 8c8b24c) |
| 4 | [FLAG] E6's contamination posterior was registered without checking its gate against plausible HR slew (a Gaussian clean law against a uniform outlier law is a hard gate). My design error | Results + post-hoc gate table | Reported; fix registered as an option below |
| 5 | One random-walk Q from all training steps (robust MAD) treats rest and exercise onsets alike, so it under-states onset slew for every filter | Diagnosis | Shared by all decoders; part of the option below |

**What it means for us.**
1. **The continuous E6 as registered does not work on PPG.** This is a stretch result and goes in the appendix as an honest negative, or is cut. It does not touch the categorical main results.
2. **The quality signal is fine; the posterior form is the problem.** Quality-only (R / π) ties WoLF (15.15 vs 14.95; onsets 25.55 vs 25.59) without seeing the innovation. So T2's message ("quality tells you when to distrust a reading") survives; E6's Gaussian-vs-uniform likelihood ratio does not.
3. **Under A2 violation, quality belongs in the process model too.** Wrist motion predicts that HR is *about to change*. A decoder that uses motion only to distrust readings throws away half the information. This is the joint-law point of T2, now with data behind it.

**Improve (option X14-R1, not run; needs registration first).** Each variant is cheap: about 10 s of CPU on Actions with the cached npz.
- A heavy-tailed clean component (Student-t, ν = 4) instead of the Gaussian, so the gate stays soft.
- E6 weight combined with WoLF's: R / (p · w²) with p floored at the prior. This combines quality with a soft innovation term.
- **Motion-dependent process noise:** Q_t = Q · (1 + a · ACC rise), with a fit on training subjects. This is the A2-aware decoder.

Pass rule to register: E6 variant ≤ WoLF on onsets with the CI below 0, as X14-1.

**Next.** Plan summary rows and decision log; then the open X10 decision (appendix result vs re-registration as X10-R1).

#### X14-R1: soft gates and a motion-aware process model; registered 2026-12-07 before any run (the X14 verdicts above stand)

> **In plain words.** Three repairs to our heart-rate filter, decided now. (1) Make its "is this reading junk?" test softer, so a correct but surprising reading is not thrown away. (2) Combine its test with WoLF's soft weighting. (3) Let wrist motion tell the filter that heart rate is about to change, by allowing faster changes while the wrist starts moving. To see where any gain comes from, WoLF also gets repair (3).

**Fixed from X14:** data, windows, readings, quality features, the LOSO quality model (π), Q and R, onset windows, metrics, subject bootstrap.

**Decoders** (all random-walk Kalman; t₄ = Student-t with 4 degrees of freedom and scale √S):

| Decoder | Measurement variance | Process noise |
|---|---|---|
| E6-t + quality | R / p, p = posterior clean with a **t₄** clean law, uniform outlier law, prior π | Q |
| E6 × WoLF + quality | R / (max(p, π) · w²), p from X14's Gaussian E6, w = WoLF's IMQ weight | Q |
| **E6-t + quality + motion Q (primary)** | as E6-t + quality | Q_t = Q (1 + a u_t) |
| WoLF + motion Q (control) | WoLF | Q_t = Q (1 + a u_t) |

- u_t = max(0, log ACC SD_t − median of the previous 30 steps' log ACC SD): a causal "the wrist just started moving" signal.
- a is chosen per LOSO fold from {0, 1, 2, 4, 8, 16, 32, 64}, minimising the training subjects' mean MAE, separately for each motion decoder. π on training subjects is in-sample (stated).
- X14's WoLF and E6 + quality are recomputed by the same code as a check (must reproduce 14.95 and 17.62).

**Registered criteria.**

| # | Claim | Pass if |
|---|---|---|
| X14R-1 | The A2-aware decoder beats WoLF at onsets | Onsets: primary − WoLF < 0, subject-bootstrap 95% CI below 0 |
| X14R-2 | Overall | All windows: primary ≤ WoLF (point estimate; CI reported) |
| X14R-3 | Soft gate fixes the loss of lock | E6-t + quality: all-window MAE ≤ Kalman (16.00) and subject 5 ≤ its raw MAE (40.6) |

Reported, no pass rule: primary − (WoLF + motion Q) at onsets, which says whether a gain belongs to E6 or to the motion-aware process model.

*Prediction:* X14R-3 met. X14R-1 not met. WoLF + motion Q about equal to the primary, i.e. the useful part is the process model, not E6.

**Run.** `caf/exp/x14_r1.py` via `.github/workflows/x14.yml` (mode `r1`, cached npz) → artifact → `caf/results/x14/r1/`.

#### X14-R1 status: done (2026-12-07; 15 subjects LOSO; deterministic)

> **In plain words.** The repair worked, but not the way I predicted. Making the "is this reading junk?" test softer (a heavy-tailed law instead of a Gaussian) is what fixed the filter. It now beats WoLF at exercise onsets by 3.2 bpm on average, and the subject where it used to lose track drops from 62.5 to 31.3 bpm error. Letting wrist motion speed up the filter did nothing: training chose to switch it off in 12 of 15 folds. A later check shows the softer test only helps *together with* the wrist-quality signal. With a flat prior it is no better than WoLF.

**Run card.**
- GitHub Actions run 47872374192 (commit 70cf4e2): 57 s, cached npz (no download).
- Post-hoc run 47873315538 (commit 1b7ec35, mode `r1post`). A first post-hoc dispatch, 47873240470, was cancelled (error 1).
- Outputs in `caf/results/x14/r1/`: `results.json`, `summary.txt`, `posthoc.json`, `posthoc_flat_prior.txt`, `SOURCE.txt`.
- Checks: `caf/tests/test_x14_r1.py` (3: the t density integrates to 1; the old decoders are reproduced; the t gate keeps lock on a step change); `caf/checks/verify_x12_r1_x14_r1.py`.
- The recomputed Kalman, WoLF and E6 + quality match X14 per subject exactly.

| Decoder | MAE all | MAE onsets |
|---|---|---|
| Kalman | 16.00 | 26.54 |
| WoLF (IMQ) | 14.95 | 25.59 |
| E6 + quality (X14) | 17.62 | 28.49 |
| **E6-t + quality** | 14.53 | 22.48 |
| E6 × WoLF + quality | **14.01** | 24.11 |
| **E6-t + quality + motion Q (primary)** | 14.56 | **22.40** |
| WoLF + motion Q (control) | 14.95 | 25.59 |

**Verdicts.**

| # | Result | Verdict |
|---|---|---|
| X14R-1 | Onsets, primary − WoLF: **−3.19 bpm [−6.84, −0.45]** | **Met** |
| X14R-2 | All windows, primary − WoLF: −0.40 [−1.48, +0.49] | **Met** (point estimate; CI spans 0) |
| X14R-3 | E6-t + quality 14.53 vs Kalman 16.00; subject 5: 31.3 vs raw 40.6 (X14: 62.5) | **Met** |

Reported (no pass rule):
- primary − (WoLF + motion Q) at onsets: −3.19 [−6.84, −0.45];
- E6-t + quality − WoLF: −3.11 [−6.79, −0.31];
- E6 × WoLF + quality − WoLF: −1.48 [−3.30, +0.03].

**My prediction was wrong on the mechanism.**
- I predicted the motion-aware process model would carry the gain. In fact a = 0 was chosen in 12 of 15 folds for the primary and in all 15 for WoLF.
- The primary equals E6-t + quality on 12 subjects, and WoLF + motion Q equals WoLF.
- The gain is the soft gate.

**Where the gain is.**
- It is concentrated. Subject 5's onset MAE goes from 59.4 (WoLF) to 36.8, and subject 11's from 52.0 to 38.4; WoLF itself loses lock there.
- Over subjects the primary is better at onsets on 11 of 15, with a median difference of only −0.65 bpm. Over all windows it is better on 8 of 15.

**Post hoc (not registered): is it the gate or the quality prior?** E6-t with a *flat* prior (the training clean rate) instead of π:
- E6-t flat prior: MAE all 15.62, onsets 26.92. Against WoLF: all +0.66 [−0.10, +1.28], onsets +1.33 [−1.87, +5.55], so no better than WoLF.
- E6-t + quality − E6-t flat prior: **all −1.09 [−2.16, −0.17]; onsets −4.44 [−9.47, −0.78].**
- So the gain needs both the soft gate and the quality prior. The soft gate alone matches WoLF; the quality prior is what beats it.

**Errors and bugs.**

| # | Error or bug | Found by | Status |
|---|---|---|---|
| 1 | The first post-hoc dispatch would have failed: it reads `r1/results.json`, which was not yet committed | Code read right after dispatch | Cancelled; results committed; re-dispatched |
| 2 | A heredoc turned an escaped `\n` in the post-hoc code into a real newline (syntax error) | Unit-test collection before push | Fixed before any run |
| 3 | [FLAG] X14-R1 is a second round on the same 15 subjects, designed after X14's diagnosis. One primary was fixed in advance and met, but its CI's upper end (−0.45) is close to 0, and the mean is carried by two subjects | Design | Stated; needs a fresh dataset (e.g. WESAD or IEEE SPC 2015) before any headline use |

**What it means for us.**
1. **The continuous E6 works once its gate is heavy-tailed, and the quality prior is what makes it beat WoLF.** That is T2's message ("quality tells you when to distrust a reading") shown on a dataset where A2 is violated. It is a better appendix result than X14 alone.
2. **The motion-as-process-noise idea found no support:** training switched it off. Drop it.
3. **The design rule for the paper:** the contamination posterior must use a heavy-tailed clean law, or it becomes a hard gate under fast state change. This should be checked wherever the method uses a Gaussian contamination posterior.
4. Evidence level: one dataset, second round, two subjects carry the mean. Appendix, labelled; not a headline.

### Summary: what the whole programme means for us

| If… | Then… |
|---|---|
| X1, X2, X3, X6, X10 and X12 pass | Submit the full paper (novelty about 7.5) |
| X3 fails, X6 passes | CinC becomes the main dataset; PAMAP2 moves to the appendix |
| X6 fails, X3 passes | Paper on wearables + TEP; clinical result as a limitation |
| X10 fails | Drop the law figure; novelty about 6.5; still a solid paper |
| X3 and X6 both fail | Theory + synthetic + one honest negative result → workshop or special track |
| Behind schedule | Cut X8, then X9, then X13 (pre-decided) |

---

## 11. Paper scope and outline

> **In plain words.** What goes into the 7-page paper and what waits for later.

**In:**
- Thesis and dictionary.
- T1, T2, T3, P5 in the main text (T4 and P6–P9 in the appendix).
- ERASE v3 with the Kalman syndrome.
- D0, D1, D2 (+ D3 and D4 if time).
- Figures: the 2×2 table, the ladder, the delay law, risk–coverage, one deferral case study.

**Out** (one future-work sentence each): ERASE-L; attribution-gated test-time adaptation; online calibration from deferral feedback; a reliability-gated Kalman memory layer in multimodal SSMs/LLMs (the Gated KalmaNet direction); satellite SAR + optical; PPG-DaLiA (unless X14 runs).

**Outline** (7 pages + 2 for references):
1. **Introduction (1.0 p).** Fig. 1: an ICU alarm where ECG lead-off looks like asystole while the pulse keeps going. Is it the sensor or the world?
2. **Setup and dictionary (0.6 p).**
3. **Theory (1.4 p).**
4. **ERASE v3 (0.8 p).**
5. **Experiments (2.7 p).** Table 1: the 2×2 cells × datasets. Fig. 2: the ladder. Fig. 3: the delay law. Fig. 4: risk–coverage. Table 2: ablations.
6. **Related work (0.4 p).**
7. **Limitations (0.1 p).**

---

## 12. Risks

> **In plain words.** What could go wrong, how likely it is, and what we do about it.

| Risk | Likelihood | Impact | Mitigation | Fallback |
|---|---|---|---|---|
| Common-mode artifacts on Sleep-EDF | high | medium | Predicted by T3b; Sleep-EDF is a case study | Report as a limit |
| A2 violated (PPG) | certain on S1 | low | T2 on the joint law; stretch only | — |
| Learned-critic e-values miscalibrated | medium | high | Per-state conformal; Kalman and model-based exact versions; X12 | Keep the exact versions as the guarantee |
| CinC lacks patient grouping | unknown | medium | Check in X0 | Repeated stratified CV, stated plainly |
| Weak coupling (L̂ ≈ 0) | medium | medium | That is a *prediction* (slow detection), not a failure | — |
| Markov T3d proof does not close | medium | medium | i.i.d. or mixing version + X1 evidence | Novelty 7 |
| Missed prior art on critic-as-parity | low–medium | high | Extended search in W1 (FDI + SSL venues) | Lead with T3 and the law |
| Timing jitter triggers false alarms | medium | medium | Jitter augmentation; X13 | Report the tolerance |
| Deadline | — | high | §13 plan; cut lines | Cut X8 → X9 → X13 |
| Solo bandwidth | high | high | Cuts pre-decided | — |

---

## 13. Timeline and go/no-go gates

> **In plain words.** Six weeks, week by week, each ending with a test. If the test fails, we stop and rethink instead of pushing on.

**The deadline is not confirmed.**
- **IJCAI-ECAI 2026 (official):** abstract Jan 12, 2026; full paper Jan 19, 2026 ([2026 dates](https://2026.ijcai.org/ijcai-ecai-2026-call-for-papers-main-track/)).
- **IJCAI-27 (unofficial trackers):** Jan 4, 2027 ([myhuiban](https://www.myhuiban.com/conference/405?tracker-page=1)) or Jan 15 ([OpenCurious](https://www.opencurious.com/ai-conference-deadlines/ijcai-2027)). No official call as of 2026-11-29.
- **Plan:** abstract-ready by **Jan 4**, full paper by **Jan 11**; the last week is polish if the dates follow the 2026 pattern.

**Honest budget.** The core experiments (X0–X13) need about 28.5 working days; W1–W5 offer about 30. Writing needs another 6–8 days. So either the deadline is mid-January (likely) or X8/X9 are cut.

| Week | Experiments | Gate |
|---|---|---|
| **W1** Nov 30–Dec 6 | X0, X1; proofs of T1, T2, T3a–c, P5, P6; X2 started | **G1:** proofs written; Part C4 keeps ARL ≥ e^h and delay ≈ h / L_cond |
| **W2** Dec 7–13 | X2 finished; X3 | **G2:** v3 beats the gated fused HMM *and* cross-modal reconstruction on corrupted-changing (CI excludes 0); clean macro-F1 within 1 pt; learned-critic ARL ≥ e^h / 2 |
| **W3** Dec 14–20 | X4, X5 (PAMAP2), X6, X7 started | **G3:** CinC TNR ≥ 0.5 at TPR ≥ 0.95, or the predicted isolation pattern; label-free wins on unseen faults |
| **W4** Dec 21–27 | X7 finished, X8, X12, X10 started | **G4:** physical parity > task parity; ARL and LTT checks pass |
| **W5** Dec 28–Jan 3 | X9, X10, X11, X13 (partial); draft begins | **G5:** every ablation moves a number; delay law in band on ≥ 3 datasets |
| **W6** Jan 4–11 | Writing, appendix proofs, reproducibility pass; submit if the deadline is ~Jan 11 | — |

**Cut lines (decided now).** X8 first, then X9, then X13. The paper must stand on D0 + D1 + D2.

---

## 14. Environment, code and data layout

> **In plain words.** How to set up the computer, where every file goes, and how to re-run everything with one command per result.

**Environment.** It is currently broken: torch is a CPU build although an RTX 4060 is present, scikit-learn fails against numpy 2.2.6, and MNE is missing.

```powershell
python -m venv D:\ijcai\.venv
```
```powershell
D:\ijcai\.venv\Scripts\python -m pip install numpy scipy pandas scikit-learn matplotlib mne wfdb pyreadr
```

Take the CUDA torch line from the pytorch.org selector (match `nvidia-smi`) and run it with `D:\ijcai\.venv\Scripts\python -m pip`.

**Layout.**

```
D:\ijcai\
├─ IJCAI27_PLAN.md          this plan
├─ caf\                     code   (exists: synth.py, phase.py, results\)
│  ├─ data\    pamap2.py · cinc2015.py · tep.py · sleepedf.py · inject.py      (to create)
│  ├─ models\  heads.py · critic.py · calibrate.py                             (to create)
│  ├─ decode\  hmm.py · kalman.py · cusum.py · erase.py                        (to create)
│  ├─ eval\    metrics.py · bootstrap.py · ltt.py                              (to create)
│  ├─ exp\     x00_setup.py … x14_ppg.py   (one script per experiment)         (to create)
│  ├─ tests\   decoder identities · ARL on clean data · split leakage          (to create)
│  └─ results\ one folder per experiment: metrics JSON + figures
├─ data\
│  ├─ raw\     pamap2 · cinc2015 · nstdb · tep_rieth · sleepedf   (downloads, read-only)
│  └─ proc\    windows (.npz) · splits (.json) · fault-injection logs
├─ papers\     reference PDFs
└─ archive\    v1 and v2 material
```

**Evidence scripts available today** (numpy only):

```powershell
python D:\ijcai\caf\phase.py
```
```powershell
python D:\ijcai\caf\synth.py
```

- `phase.py`: Parts A, B, C, C2, C3, C4, about 110 s; output saved in `caf/results/phase_output.txt`. `--c3` runs only the Kalman check (about 2 s); `--c4` only the persistent-state check (about 17 s).
- `.venv\Scripts\python caf\exp\x01_theory.py`: the full X1 sweep and the four theory figures (about 4 min); add `--summary-only` to redraw from saved results.
- `.venv\Scripts\python -m pytest`: 41 unit tests (about 5 s).
- `synth.py`: about 13 s.

**Optional cloud compute (Kaggle).**
- **Use:** one Kaggle account as a second machine, for the parallel seed and fold sweeps in X3, X6, X9 and X13 while the RTX 4060 runs development work. Kaggle's free tier gives about 30 GPU-hours per week per account, which by itself covers the whole programme (~27 GPU-hours).
- **One account only:** Kaggle's terms allow one account per person, so spreading jobs over several accounts risks having all of them banned, along with any notebooks and datasets on them.
- **Data:** upload processed `.npz` windows as a *private* Kaggle dataset, never raw files under licences that forbid redistribution. PAMAP2, CinC 2015 and NSTDB are open-access (check each licence page); keep the attribution.
- **Reproducibility:** pin package versions in the notebook and copy every result back into `caf/results/<experiment>/`, so the local repo stays the single source of truth.
- **Credentials:** set up the API token (`kaggle.json`) yourself; it is never stored in the repo.

**Reproducibility target.** One command per table and figure; fixed seeds; splits and fault-injection logs saved to disk.

---

## 15. Scorecard history

> **In plain words.** How the idea improved, version by version. The last column assumes the experiments pass.

Scale: 1–10, where 10 is best-paper level at IJCAI.

| Criterion | v1 BRD | v2 ERASE | **v3 design (now)** | v3 at submission | What moved it |
|---|---|---|---|---|---|
| Novelty | 2 | 5 | **7** | **7.5** | Syndrome ladder; critic = parity check; label-free; delay law |
| Theoretical depth | 1 | 4 | 6 | 7 | T3a under any dependence (SR argument); T3d converse; Markov version needed for 7 |
| Soundness | 2 | 6 | 7.5 | 7.5 | Kalman syndrome restores exact validity under temporal dependence (C3); A2/A3 handled; falsification tests |
| Empirical evidence | 1 | 2 | 2.5 | 6.5 | Synthetic covers every claim; real data not started |
| Significance / impact | 2 | 6 | 7 | 7 | Label-free deployment; ICU false alarms; actionable four-way deferral |
| Generality | 3 | 5 | 7.5 | 7.5 | Four fields; categories *and* continuous targets (Kalman); no A1 for the raw critic |
| Feasibility by the deadline | — | 4 | 4.5 | 6.5 | Big programme, but cut lines are fixed; bottleneck is time, not compute |
| Baseline rigour | 1 | 6 | 7.5 | 7.5 | Kalman/GOS classics, cross-modal reconstruction, domain rules |
| Clarity of story | 3 | 7 | 8 | 8 | One question, one statistic, one rate; plain-language layer |
| Reproducibility | 3 | 8 | 8 | 8 | Public data; cheap compute; one command per result |
| IJCAI fit | 4 | 7 | 7.5 | 7.5 | Principled, cross-disciplinary AI with applications |
| Reviewer attack surface (higher = safer) | 1 | 4 | 6 | 6.5 | Prior art conceded (DCFECC, observer banks, TMR) and differentiated |

**Rough acceptance estimates** (my judgement; recent IJCAI base rates are about one in five or lower):
- synthetic only: under 5%;
- D1 + D2 pass the gates: 30–40%;
- all of §4.3 lands: 40–50%.

---

## 16. Reviewer attacks answered in advance

- **"Parity space and observer banks are textbook FDI."** Yes; cite Chow & Willsky, Clark, Frank, Dunia & Qin. Our delta: a learned nonlinear parity check with a proven optimal form (P5); exact Kalman parity where physics is smooth; task-latent decoding with abstention; rates; label-free use across four fields.
- **"The coding view exists (DCFECC)."** Yes. DCFECC designs codes over local decisions, with no time and no learned parity.
- **"Contrastive multimodal learning is standard."** COCOA and FOCAL discard the critic. We use it as a test statistic with a proven meaning and a guarantee.
- **"Triplex redundancy already says three sensors isolate."** Yes, qualitatively. We give the statistical version with rates, plus the exact M = 2 symmetry.
- **"Channels are not conditionally independent."** The raw critic does not need A1; pooling uses ω; common-mode is a declared limit.
- **"E-values from a learned critic are not valid."** The Kalman and model-based versions are exact; the learned one is conformal-calibrated per state and checked in X12.
- **"The corruptions are synthetic."** CinC has natural artifacts with expert labels; NSTDB noise is real recorded artifact; PAMAP2 dropouts are natural; injected families are held out.
- **"Why not train a robust end-to-end model?"** It is a baseline, and ERASE can wrap its heads.

---

## Appendix A. Diagnosis of the earlier work

### A.1 The original paper (BRD, archived in `archive/v1_brd_edaic_sp500/`)

Old method: α_t = 1/(1+λ_s ψ_t), μ_t = μ_{t−1} + λ_c α_t (y_t − μ_{t−1}), abstain if σ_t > τ.

- **[FLAG 1] Circular headline metric.**
  - *Problem:* abstention is a monotone function of the same ψ used to select the evaluation frames. So "99.6% abstention vs 14.6% error" is true by construction and compares different quantities.
  - *Evidence:* `archive/v1_brd_edaic_sp500/code/4_generate_table.py:5-10`. The "|Δpred| ≤ 0.05" metric also lets a constant predictor score 100%.
  - *Fix:* selective risk at matched coverage against labels.
- **[FLAG 2] The S&P experiment contradicts the introduction.** BRD refuses to follow the COVID crash, which is the corrupted-and-changing failure, and the paper calls it robustness. The current paper is built around this observation.
- **[FLAG 3] Aleatoric and epistemic are swapped** (§1 lines 50–53; §3.1 lines 198–200); "Zero-Order Hold" is misused.
- **[FLAG 4] Contradictory diagnoses.** Patients 308 and 307 have opposite labels in Table 1 and §5.4/Fig. 5; the paper claims "50 sessions" but Table 1 has 12 rows; the BPA mapping is k-means with k = 2 on n = 2 points.
- **[FLAG 5] Code and paper disagree.** λ_f = 2.0 and λ_c = 0.5 in the code vs 8.0 and 1.0 in the paper (`code/models.py:12-13`); no seeds or CIs.
- **[FLAG 6] The baselines are a category error.** LSTM/GRU next-step predictors are scored on "stability".
- **[FLAG 7] The theory is a tautology.** Safety Axiom 1 is the limit of 1/(1+x), and the proof drops an unbounded factor.
- **[FLAG 8] Not novel.** BRD = a fixed-covariance Kalman update with R_t ∝ (1+λψ_t) = WoLF with an exogenous weight. *Its one good idea, scaling measurement noise by evidence of sensor trouble, survives in E6 with a principled weight.*

### A.2 The MELD pivot (archived in `archive/v2_meld_directionA/`)

- MELD sentiment is not a persistent latent state: speakers alternate every turn.
- Video carries little signal there ([arXiv 2611.11987](https://arxiv.org/pdf/2611.11987)).
- The pipeline was expensive.
- It was still a single-channel gate, which T2 caps.

### A.3 What carries forward

| Keep | Cut | Add (v3) |
|---|---|---|
| Fidelity vs content (A2) | Epistemic/aleatoric wording, Safety Axiom 1 | Syndrome ladder, critic = parity check |
| Quality-scaled measurement noise → E6 robust Kalman | E-DAIC, MELD, S&P (except a teaser) | Kalman syndrome (E2b), four-way decision |
| 2×2 cells, matched coverage, go/no-go gates | Tables 1–3 of the old paper, padding references | CinC 2015, TEP, NSTDB |
| v2 pooling, filter and attribution | Supervised quality as the only erasure source | Delay law; label-free mode |

---

## Appendix B. Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-11-29 | Replace the BRD paper | A.1 |
| 2026-11-29 | Archive MELD | A.2 |
| 2026-11-29 | Withdraw v1 Proposition 2 (saturation mimics change) | Wrong: scaled likelihoods are capped; replaced by P6 |
| 2026-11-29 | Demote "quality turns errors into erasures" to one mechanism | Novelty 5: DCFECC and coding-theoretic secure estimation are prior art |
| 2026-11-29 | Add syndromes (T3, P5, E2–E3, four-way E7) | Novelty 7 with a falsifiable path to 7.5 |
| 2026-11-29 | PPG-DaLiA → stretch; OPPORTUNITY → cut; add CinC, TEP, NSTDB | A2 fails on PPG; second field; real labels; real ECG noise |
| 2026-11-29 | Merge the plan and design files into this one | Single source of truth |
| 2026-11-29 | **Restore the Kalman filter** (E2b, continuous E6, GOS/WoLF baselines; KalmanNet as an ablation) | Dropping it was a mistake: T3a needs the exact predictive, which is a Kalman filter for smooth physics (Part C3: about 2× ARL margin, about 19% faster) |
| 2026-11-29 | Add the plain-language layer, glossary and experiments section (X0–X14) | Readability; every claim tied to an experiment with time and compute |
| 2026-11-29 | X0 done; X3 uses 10 fault schedules per subject; X9 transplants real movement epochs; CinC split by record | X0 findings: rare natural dropouts, about 100 PAMAP2 transitions, only 61 movement epochs, no CinC patient IDs |
| 2026-11-29 | X1 done; the delay-law test (§4.3 condition 2, §9.4 criterion 3, X10) changes from the level h/L to the slope d(delay)/dh = 1/L; T3c refined for M = 2 | X1: the slope law holds at every persistence (0.85–1.16), but persistent states add an offset C (Lai's O(1)), so the level ratio reached 16×. Changed before any real-data run, and recorded here |
| 2026-12-07 | User: no reframe; finish all stages, one at a time on the user's go. X8 (TEP) done; X8-1 amended to matched FAR after the smoke; post-hoc stronger PCA (means + SDs) and per-episode isolation added and labelled | X8: c* = 1 everywhere (exchangeable data); false gauge blame in process faults 0.0001 vs PCA 0.44; critic precise but blind (7%); z ties PCA (means + SDs) per episode, −0.005 [−0.072, +0.068]; ladder M ≥ 3 holds, M = 2 0.69 via asymmetric critic |
| 2026-12-07 | X9 (Sleep-EDF) done; X10 and X11 registered and started in parallel at the user's request; GitHub Actions CPU used for the CinC halves (data downloaded in the runner, never committed) | X9: T3b and T3c confirmed on real EEG/EOG with paired controls; movement is a codeword and resembles Wake, so neither syndrome nor content-blind quality sees it; two registered bars missed narrowly |
| 2026-12-07 | X10 and X11 done in parallel (CinC halves on GitHub Actions). X10 registered criteria not met (2 of 4 datasets, Spearman 0.61); X11: A2, A4, A6 earn their place, A1 does not | X10: the pooled estimator is biased by between-state heterogeneity (post-hoc per-episode check 0.81–0.91), and a lag mimic is a near-codeword for a timing syndrome on periodic signals. X11 confirms X3: on PAMAP2 accuracy the syndrome adds nothing over flags-only; its value is validity, isolation and beating the fused gate |
| 2026-12-07 | X12, X13, X14 registered before their runs and done in sequence at the user's request; X14 run on GitHub Actions CPU (PPG-DaLiA downloaded in the runner, pickles read only through a numpy-only unpickler, never committed) | X12: guarantees are exchangeability guarantees and break across people. X13: robust to every hyperparameter but window length; inter-sensor lag is a real weakness. X14: continuous E6 loses lock under fast HR change; quality-only ties WoLF |
| 2026-12-07 | Post-hoc analyses added and labelled for X13 (S7 rescored with time-matched cells; per-subject clean alarms) and X14 (gate table, per-subject losses); registered verdicts unchanged | X13's S7 cell counts windows, not seconds (my design error); X13-2's aggregate is 79% subject 108; X14's E6 gate was never checked against HR slew (my design error) |
| 2026-12-07 | At the user's request: the CinC half of X4 and the options X13-R1, X14-R1, X10-R1, X12-R1, each registered before its run (the original verdicts stand) | X4 CinC: condition 3 met as registered but carried by lead-off; X13-R1: per-sensor shift augmentation fixes clock lag (all met); X14-R1: a t₄ clean law fixes E6 (all met; post hoc, the quality prior is what beats WoLF); X10-R1: per-episode law met on 3 of 4 (TEP undefined as registered, 0.87 post hoc); X12-R1: unit-level LTT valid on TEP, impossible below 22 units |
| 2026-12-08 | Pushkar judged the plan and runs not good enough; audit in `review/upgradation_doc.md`, reviewed in chat. Approved: kill test first; base papers Dunia & Qin 1998 + Kullaa 2011; GDN as competitor; SWaT/WADI request; PDFs to Drive. Scope: Stages 0, K, 1, 2, then re-analyse | New §U (problems, errors, gaps, new plan). Claude's chat review was wrong on one point: the X8 critic was trained on runs with process faults (the audit was right). Stage K registered; its matched-budget rule amended after the smoke, before any full run |
| 2026-12-15 | Stages 0, K, 1, 2 done in sequence (Pushkar: "do till stage 2"; GitHub Actions used for third-party code) | Kill test: K-1 +0.021 (p 0.15), K-2 −0.029 → claim dropped, evaluation-paper framing; K-4 met (dependence tests see mimic/rotation/stuck, residual tests see gain/drift/bias). TranAD MSL row reproduced exactly and is one channel with point-adjust; plain F1 0.06 |
| 2026-12-19 | Direction A checks run; closest papers read (Pushkar: "Read closest papers") | Peer contrast helps, false blame stays 19-97x the bound. The one-sensor-vs-many rule is taken (LaRosa 2022; Kullaa 2011), so novelty must come from where it breaks |
| 2026-12-19 | Deciding check run (Pushkar: "Run the check") | PAMAP2 partly: C2 win 0.812, real changes blamed 100% -> 21%, mimic and rotation invisible. TEP no. Points to a method with two kinds of evidence and a "cannot tell" outcome, on wearables |
| 2026-12-06 | X6-v1 and X7 done. v0's beat-agreement syndrome dropped after its smoke test (it saw rate, not timing); v1 uses the plan's own PTT Kalman with the own-past alternative. The CinC main claim is not supported; the paper's framing is now a user decision | X6: ERASE = flags-only (+0.37 [−1.86, +2.63], same decision on 731/750); validity holds but c* ≤ 0.5 kills power. X7: physical > task, 2× (PAMAP2) and 4–6× (CinC mimics) |
| 2026-12-06 | v3.1 adopted (registered rule: V1, V4 and X5 (3, 1, 0) ≥ +3 met); critic + endo (0.8 / 0.2) not adopted (V7 rotation missed by 0.011) | X12b: subject 108 alarms −65%; X3 +1.8 [+0.9, +2.8]; new regression at (3, 2, 0): two faulty sensors clear each other under explaining away + minimum |
| 2026-12-06 | X12a redesigned before running (scale the e-values by c, chosen by nested LOSO; re-setting h cannot change accuracy); run with X3-R1 and X4-R1. Main variant stays the critic; critic + endo not adopted; X6 registers a robust c rule and a stream-level mismatch check | X12a: 7 of 8 people valid at c*, but one outlier (108, all pairs disagree) forces c = 0.12 and costs detection (0.41 → 0.16); X3 corrupted-stable +2.0 [+0.9, +3.3] survives; endogenous checks: set B −4.0 → −1.7, but rotation −0.10, axis swap −0.06 |
| 2026-11-29 | Next is X12a (h re-calibration on the held-out clean validation subject, cached models, CPU), then X6. Run cards and error tables added to X1–X5 | X12a is the one defect shared by X3 (criterion 1, 6.5× the bound) and X5 (−5.6); X6 uses the same kind of learned critic and would inherit it |
| 2026-11-29 | X5 (PAMAP2 half) done: the ladder holds on real IMUs (M = 1 blind, M = 2 detects but isolates at chance, M = 3 isolates 0.83 and abstains at 2e + s = M); the erased-IMU cost (−5.6) is assigned to the X12 re-calibration | X5 over 8 folds; the smoke run's M = 2 isolation of 0.62 was small-sample noise (full run 0.45 / 0.55) |
| 2026-11-29 | X4 (PAMAP2 half) done: label-free claim not met on unseen families (−4.0 AUROC vs supervised); registered harder-negatives retry not run because per-family data contradict its premise; label-free endogenous conformal checks registered for X11 | X4: the critic wins on every new alignment-breaking family (rotation, axis swap, saturation) and loses on amplitude-only ones (noise burst, gain), which the supervised model catches through a single-sensor jitter feature also raised by set-A spikes |
| 2026-11-29 | X3 done (dev, 1 seed): main gate G2 failed on PAMAP2; criterion 1 triggered for learned syndromes (18.4 false alarms per IMU-hour vs bound 2.81); the anytime-valid claim is restricted to exact model-based e-values; the main empirical claim now rests on CinC (X6); for X6 the changing cell is scored from the observable onset and the fault-induced loss is reported | X3: changing cells floored by a ~5-s onset ambiguity (static PoE 0.08-0.19 in the first 3 steps); most fault families invisible (AUROC 0.52-0.69); fault-induced loss 0.6 (ERASE) vs 2.45 (flags-only) vs 3.8 (HMM) |
| 2026-11-29 | X2 done; E2/E3/E4/E7 revised (flatten encoder, pairwise critic with the minimum over partners, Mondrian + effective-sample-size conformal e-values, Shiryaev burst posterior, CUSUM restarted after alarms, E7 on π); the real-data main variant is ERASE v3 (critic); S6 added post hoc | X2 caught nine design errors on data with known answers (table in X2 status). The z-syndrome on learned heads fails validity (14× the bound), so it becomes an ablation. Real-data hyperparameters fixed before X3 |

---

## Appendix C. Sources

**Verified links (consulted 2026-11-29):**
- *Robust filtering and changepoints:* [WoLF](https://proceedings.mlr.press/v235/duran-martin24a.html) · [BONE](https://arxiv.org/abs/2411.10153) · [Robust BOCPD](https://arxiv.org/pdf/2302.04759) · [Outlier vs drift](https://arxiv.org/abs/2512.12289v1) · [BeliefPPG](https://proceedings.mlr.press/v216/bieri23a.html)
- *Reliability-aware fusion:* [QMF](https://proceedings.mlr.press/v202/zhang23ar.html) · [PDF](https://proceedings.mlr.press/v235/cao24c.html) · [AEMRL](https://www.ijcai.org/proceedings/2026/128) · [PML](https://www.ijcai.org/proceedings/2025/600) · [gPoE](https://arxiv.org/pdf/2211.03587.pdf) · [MMVAE](https://arxiv.org/pdf/1911.03393)
- *Missing and faulty sensors:* [Centaur](https://arxiv.org/abs/2303.04636) · [AnySleep](https://arxiv.org/html/2512.14461) · [MCCF](https://arxiv.org/pdf/2608.07183) · [SensorFault-Bench](https://arxiv.org/html/2605.10822) · [MSC-Bench](https://arxiv.org/pdf/2501.01037) · [Low-quality fusion survey](https://arxiv.org/html/2404.18947v1) · [PHM sensor-fusion review](https://doi.org/10.3390/s26123661)
- *Coding theory and secure estimation:* [DCFECC JSAC 2005](https://ir.lib.nycu.edu.tw/bitstream/11536/13868/1/000228098300005.pdf) · [DCFECC dissertation](https://surface.syr.edu/eecs_etd/91) · [DCFECC TWC 2006](https://unpaywall.org/10.1109%2FTWC.2006.1673081) · [Mishra et al.](https://www.arxiv.org/pdf/1504.05566) · [Diggavi & Tabuada](https://bibbase.org/network/publication/diggavi-tabuada-acodingtheoreticviewofsecurestatereconstruction-2020) · [Mao et al.](https://arxiv.org/abs/2101.01827v1) · [Fawzi et al.](https://pdf.arxiv.org/pdf/1205.5073) · [Fellouris et al.](https://arxiv.org/pdf/1609.02661) · [Probabilistic Byzantine estimation](https://arxiv.org/pdf/1903.05698) · [Corrupted-report fusion](https://arxiv.org/pdf/1503.05829)
- *Fault detection and isolation:* [GOS with particle filters, IFAC 2005](https://skoge.folk.ntnu.no/prost/proceedings/ifac2005/Fullpapers/01438.pdf) · [UIO-based GOS, aircraft 2008](https://emerald.com/insight/content/doi/10.1108/00022660810899919/full/html) · [Multiple-observer sensor FDI](https://sdc-mfg.engin.umich.edu/wp-content/uploads/sites/298/2017/09/Improved-sensor-fault-detection-isolation-and-mitigation-using-multiple-observers-approach.pdf) · [Deep Koopman parity, IET CTA](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/cth2.12366) · [Koopman bilinear parity, CEP](https://www.sciencedirect.com/science/article/abs/pii/S0967066123003131) · [Cross-modal reconstruction FD](https://arxiv.org/abs/2609.16314)
- *Self-supervised multimodal learning:* [COCOA](https://arxiv.org/pdf/2208.00467) · [FOCAL](https://arxiv.org/abs/2310.20071)
- *Sequential testing:* [E-detectors](https://arxiv.org/abs/2203.03532) · [Universality of e-detectors](https://arxiv.org/pdf/2608.12660) · [SAVI survey](https://arxiv.org/pdf/2210.01948)
- *Selective prediction and test-time adaptation:* [LTT](https://arxiv.org/abs/2110.01052) · [Online selective conformal](https://arxiv.org/abs/2508.10336v2) · [aSAGA](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12069739/) · [AdaND](https://arxiv.org/html/2502.14604v2) · [MoTTA](https://ojs.aaai.org/index.php/AAAI/article/view/33179/35334)
- *Datasets:* [CinC 2015 data](https://physionet.org/content/challenge-2015/) · [CinC 2015 overview](https://pmc.ncbi.nlm.nih.gov/articles/PMC4910643) · [MIT-BIH NSTDB](https://physionet.org/content/nstdb/) · [TEP extended data (DTU)](https://data.dtu.dk/articles/dataset/Tennessee_Eastman_Reference_Data_for_Fault-Detection_and_Decision_Support_Systems/13385936) · [PAMAP2 cross-subject study](https://arxiv.org/pdf/2107.12626) · [Cross-subject HAR, IEEE Access](https://acris.aalto.fi/ws/portalfiles/portal/43528914/Leite_Improving_cross_subject_IEEEAccess.pdf)
- *Cross-field:* [CCDC abstract](https://modis.gsfc.nasa.gov/sci_team/pubs/abstract.php?id=10221) · [MELD modality audit](https://arxiv.org/pdf/2611.11987)
- *Deadlines:* [IJCAI-ECAI 2026 dates](https://2026.ijcai.org/ijcai-ecai-2026-call-for-papers-main-track/) · [myhuiban](https://www.myhuiban.com/conference/405?tracker-page=1) · [OpenCurious](https://www.opencurious.com/ai-conference-deadlines/ijcai-2027)

**Verified from the PDF (2026-12-19):** Mehra & Peschon 1971, Automatica 7, 637-640.

**Cited from memory (verify before the .bib):** Kalman 1960; Willsky & Jones 1976; Clark 1978; Frank 1990; Chow & Willsky 1984; Gertler 1998; Dunia, Qin, Edgar & McAvoy 1996; Blom & Bar-Shalom 1988; Lorden 1971; Pollak 1987; Lai 1998; Palomar & Verdú 2008; Gutmann & Hyvärinen 2010; Chung & Zisserman 2016; Owens & Efros 2018; Vovk (conformal test martingales); Vovk & Wang (calibrators); Kendall & Gal 2017; Ghahramani & Hinton 2000; Huber 1964; Bourlard & Morgan 1994; Guo et al. 2017; Julier & Uhlmann 1997; Kemp et al. 2000; Reiss & Stricker 2012; Rieth et al. 2017; Moody, Muldrow & Mark 1984 (NSTDB); Zong et al. 2003 (slope-sum pulse detection).
