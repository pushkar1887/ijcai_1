# Upgradation doc: audit of the IJCAI-27 programme and the evidence-first plan

Session of 2026-12-07/08, in the Claude desktop app (Code tab), working directory `D:\ijcai`. This file summarises that session so the main project chat can pick it up. Nothing in `IJCAI27_PLAN.md` or `caf/` was changed in that session; this file and its folder `review/` are the only new things, uncommitted.

---

## 1. What Pushkar asked for

- The plan "was not good, air tight, or a correct research way". Keep the system and code; upgrade it in a structured, senior-researcher way, for IJCAI.
- First, finalise a **base paper, a main paper (closest competitor) and baselines**, all **published only** (peer-reviewed venue, not arXiv-only), chosen for relevance and usefulness.
- Analyse the papers and the code, and find a **gap and limitations backed by evidence**.
- Then look at the papers, the code and our own results together: where we are failing, what must improve or change.
- **No changes to the plan until Pushkar approves.** Later message: "only plan".
- Working style he chose: evidence first. Get each paper's repo and code, run it, record the gaps and bad numbers (theirs and ours), then design the fix, then build it. One stage per go.

## 2. What was done

| Source | What was done |
|---|---|
| `IJCAI27_PLAN.md` (3,301 lines) | Read §0–9, the X3, X4, X5, X6, X8, X11 and X12 status blocks, §10 summary, §11–16, Appendices A–C |
| `caf/` code | Read `models/nets.py`, `models/train.py` (critic, Recon-FD), `decode/erase.py`, `data/splits.py`, `results/x03/summary.txt`; grepped for which baselines exist |
| Papers | All 49 PDFs from Pushkar's Drive folder (`https://drive.google.com/drive/folders/161m2pVdzlQEBSmKZHV7bZck-hKhBc5Io`, files 01–58 with gaps) extracted to text and read: 4 parallel reader agents with a fixed card template |
| Venues | Checked against the PDF headers, OpenAlex, Crossref and Semantic Scholar |
| Missing prior work | One literature-scout agent searched 7 gaps and verified ~60 published papers by DOI |
| Repos | READMEs of 10 official repos read (read-only), for the plan |

Notes on the inputs:
- File 49 (Lorden 1971) is a scanned PDF with no text layer.
- File 35 is the wrong paper: it holds Chen et al. 2005, an observer, not the observer bank with particle filters the plan cites.
- The text extractions live in the session scratchpad and may be gone. The Drive folder is the source of truth.

## 3. Where the programme stands (first-round results only)

| # | Claim | Experiment | First-round result | Status |
|---|---|---|---|---|
| 1 | Beats gated-fused HMM and Recon-FD on corrupted-changing accuracy | X3, X6, X8-G, X11-A1 | PAMAP2 vs flags-only −0.001 [−0.026, +0.014]; CinC v3.1 − flags-only +0.37 [−1.86, +2.63], same decision on 731/750; TEP 0.000 | **Failed everywhere** |
| 2 | Label-free beats supervised on unseen faults | X4 | PAMAP2 set B −0.040 [−0.069, −0.012]; CinC +11.7, but carried by lead-off (supervised inverts) | Not supported |
| 3 | Sensor alarms with ARL ≥ e^h | X3, X12 | PAMAP2 6.5× the bound (X3); critic / z / Kalman 2.6× / 11.6× / 83.5×; TEP 0.0×, Sleep 0.7× | Holds only under exchangeability |
| 4 | LTT selective risk | X12 | Unit splits: 84 / 28 / 84 violations of 200 (limit 20); window splits 0 / 0 / 15 | Same |
| 5 | Delay law in band on ≥ 3 of 4 datasets | X10 | 2 of 4 (Sleep 1.43, CinC −0.30), Spearman 0.61 | Failed; X10-R1 (second round) passed |
| 6 | Ladder: M=1 blind, M=2 detects, M≥3 isolates | X5, X8-7, X9, X6 | PAMAP2 0.00 / 0.45 / 0.83; TEP M=2 0.691 (registered ≤ 0.6 fails), M≥3 0.97–0.99; Sleep mimics 0.486 / 0.855; CinC M=3 isolation 0.16 | Holds qualitatively on 3 fields |
| 7 | Codeword errors undetectable | X9 | 0.500 vs 0.938 in a paired control | Holds (true by construction) |
| 8 | Physical > task parity | X7 | ~2× on PAMAP2 (predicted ≥ 3×); 4–6× on CinC pulse mimics | Direction holds, smaller than predicted |
| 9 | **Sensor fault vs world change** (the title question) | X8-5, X8-6 | False gauge blame during real process faults 0.0001 per group-hour (critic) vs 0.44 (PCA-RBC) and 0.53 (PCA means+SDs). Unseen process faults: 0.0016 vs Recon-FD 0.125 | **Strongest result**, but the critic detects only 7% of broken gauges |
| 10 | E6 beats WoLF on heart rate | X14 | 17.62 vs 14.95 bpm | Failed; X14-R1 (second round) passed, and the gain needs the quality prior |
| 11 | Clinical headline | X6 | Score 63.3; TNR 0.513 at TPR 0.949 | **18 points below** the CinC 2015 real-time winner (81.39) |

**Reading.** Every claim that the method improves a downstream number failed in its first round. Every claim about the structure of the problem (ladder, codeword wall, physical > task, staying silent on real changes) held at least qualitatively. The evidence supports a paper on when and how a system can tell a broken sensor from a changed world, not a method paper about accuracy.

## 4. Why the programme is not air-tight (the flags)

1. **No real competitor.** The plan's "closest learned competitor" is an unpublished preprint (Jensen et al., arXiv 2609.16314, "Preprint submitted to Elsevier"). Our "Recon-FD" is not that method: `caf/models/train.py:215` feeds a 3-layer MLP four summary statistics per signal (mean, SD, mean |diff|, range), while the critic sees raw waveforms. Even so, the pairwise version matched the critic on PAMAP2 (X11-A8: +0.002 [−0.017, +0.033]).
2. **Seven of the plan's own "must" baselines were never run:** QMF/PDF, TMC, the χ² innovation test, a GOS bank on CinC, an e-detector on the fused stream, a robust GRU/TCN with corruption augmentation and modality dropout, and MSP/energy abstention. Only WoLF (X14), PCA-RBC and GOS-ARX (TEP only), the Recon MLP and HMM variants exist in code.
3. **Three papers in one.** Theory (T1–T4, P5–P9), a 7-block method and a 5-field benchmark. 15 experiments plus 6 second-round re-runs, all with 1 seed (the plan promised 5), most of them run on one day.
4. **The main metric has no headroom.** One silent fault among 3 IMUs costs flags-only only 2.45 points on PAMAP2. Head errors dominate (validation accuracy 0.62–0.75 per IMU).
5. **The "corrupted-changing" cell measures an artefact.** The annotated onset leads the observable behaviour by ~5 s. A memoryless PoE beats every temporal method there (0.461 vs ERASE 0.425), and removing the HMM gains +3.7 on clean-changing (X11-A5).
6. **The theory is mostly known.** T1 / 2e+s<M is in Fawzi et al. 2014 (Props 1–3) and Mishra et al. (§VI). T3c is triplex voting. P5 ("critic logit = PMI") is NCE Theorem 1 (Gutmann & Hyvärinen 2010) with the noise set to the product of marginals. T3d (delay ≈ h/L) is Fellouris et al. 2018 Eq 3.10 with KL renamed Lautum. The coding dictionary is framing, not a theorem.
7. **The guarantees are mis-stated.**
   - Conformal p-values ranked against one fixed held-out subject are not uniform conditional on the past, so the CUSUM is not built on a test martingale (E-detectors Def 2.8; Vovk et al. 2021).
   - ESS tempering (1−ρ)/(1+ρ) has no basis.
   - M per-channel CUSUMs give a system ARL of e^h/M, not e^h.
   - "Anytime-valid" is the wrong word for an ARL bound; the right form is P(false alarm by t) ≤ t·e^−h.
   - The X12-R1 "finding" that a person-level LTT guarantee needs ≥ 22 units is arithmetic: ln 0.1 / ln 0.9 = 21.85.
8. **Saturated beliefs.** 86.6% of PAMAP2 windows sit at ≥ 0.99, with 10.3% of those wrong; TEP is 18.4% wrong. The PoE has no ω tempering (`caf/decode/erase.py:176`) and windows overlap by 50% (256/128), so evidence is double-counted.
9. **The critic's negatives set its blind spots.** Negatives replace a whole window from ≥ 30 s (PAMAP2) or ≥ 2 h (TEP) away. So it sees mimic faults (AUROC 0.95–0.96), but gain, drift and noise score 0.51–0.69, TEP detection is 7%, and 72% of injected CinC faults are missed.
10. **Forking paths.** X3-R1, X4-R1, X10-R1, X12-R1, X13-R1 and X14-R1 re-ran failed criteria on the same data. X6-v1 was redesigned after looking at fold-0 test records.
11. **Statistics.** n = 8 subjects with a percentile bootstrap (anti-conservative); 1 seed; no Holm correction; CinC has no patient IDs, so folds may leak a patient across train and test.
12. **Fault realism.** Mostly synthetic fault families. TEP injection is open-loop, which removes the coupling the method exploits. CinC has no channel-level ground truth. PAMAP2's natural faults are NaN dropouts.
13. **Venue labels in the plan are unreliable.** SensorFault-Bench *is* NeurIPS 2026 (its v2 PDF prints the track; OpenAlex lags). These are preprints: Jensen et al., MCCF, Universality of e-detectors, online selective conformal, Abrardo et al.

**Worth keeping:** the registration discipline (criteria committed before runs, error tables, `caf/checks/`, the leakage fixes); the TEP change-blindness result; the ladder on three fields; the codeword control; all of the data and infrastructure (5 datasets, subject splits, injectors, cached models, the GitHub Actions runner).

## 5. Prior work missing from the plan (verified published; it changes the novelty claim)

| Paper | Venue | What it already does |
|---|---|---|
| **Kullaa 2011**, "Distinguishing between sensor fault, structural damage, and environmental or operational effects in SHM" | Mech. Syst. Signal Process., DOI 10.1016/j.ymssp.2011.05.017 | Estimates each sensor from the others (MMSE) and separates sensor faults (local) from real structural change (global). Linear |
| **Dunia & Qin 1998**, "Joint diagnosis of process and sensor faults using PCA" | Control Eng. Practice, DOI 10.1016/s0967-0661(98)00027-6 | One PCA framework detects, identifies and reconstructs both process faults and sensor faults. Linear; needs fault direction vectors |
| **Li, Mark & Clifford 2008** | Physiol. Meas., DOI 10.1088/0967-3334/29/1/002 | SQI-weighted Kalman fusion of ECG and ABP heart rate in the ICU (437 patients). This is our E6 on ICU data |
| **GDN**, Deng & Hooi 2021 | AAAI, DOI 10.1609/aaai.v35i5.16523, code `d-ailin/GDN` | Learns relations between sensors from normal data, forecasts each sensor, attributes the deviation to sensors |
| **Yang et al. 2021**, "Defending multimodal fusion models against single-source adversaries" | CVPR | Detects the modality that disagrees with the others and gates it out inside deep fusion |
| **Feng, Chen & Owens 2023**, "Self-supervised video forensics by AV anomaly detection" | CVPR | A cross-modal sync model trained on real data only, used as an anomaly detector at test time |
| **Darvishi et al. 2021** | IEEE Sensors J | A bank of learned "virtual sensors" for sensor fault detection, isolation and accommodation |
| **CinC 2015 domain numbers** | Physiol. Meas. 2016 and others | Plešinger 81.39 (real-time winner); Fallet 85.04 (retrospective winner); Kalidas 79.44; Eerikäinen 77.39/81.58; Au-Yeung 2019 (npj Digit Med) 83.08 |
| Also verified | — | OmniAnomaly (KDD'19), TranAD (PVLDB'22), InterFusion (KDD'21), MSCRED (AAAI'19), Garg 2021 (TNNLS, root-cause evaluation), Kim 2022 (AAAI, point-adjust inflates F1), Dunia SVI 1996 (AIChE J), Alcala & Qin RBC 2009 (Automatica), Sagha 2013 (body-sensor anomaly removal) |

Caveat: the Kullaa and Dunia & Qin descriptions come from search snippets and abstract aggregators, because ScienceDirect blocked access with a CAPTCHA. Read the full papers before relying on them.

## 6. Final paper selection (published only)

Under the recommended framing (sensor-fault attribution that stays silent on real changes):

- **Base paper: WoLF**, Duran-Martin et al., ICML 2024, code `gerdm/weighted-likelihood-filter`.
  - ERASE's decoder is WoLF's per-channel weighted-likelihood update (its App. D.2), with the weight coming from a leave-one-channel-out consistency test instead of the channel's own innovation.
  - WoLF's own §5 limitation (it down-weights real state changes) is the gap.
  - State the lineage openly: Chow & Willsky 1984 → Dunia & Qin 1998 → Kullaa 2011.
- **Main competitor: GDN**, AAAI 2021. It is learned, uses normal data only and attributes per sensor, but it uses a forecast residual. That is the design choice we argue against.
- **Must-run baselines:**
  1. Dunia SVI (1996) and Alcala & Qin RBC (2009); RBC already exists in X8.
  2. A leave-one-out regression consistency check using the same encoder as the critic (Kullaa-style), to replace the summary-statistics MLP. This gives the controlled "discriminative vs regression" comparison.
  3. TranAD (PVLDB'22) or OmniAnomaly (KDD'19), with per-dimension diagnosis.
  4. Robust BOCPD per channel (ICML'23), as the persistence-only baseline.
  5. PDF (ICML'24) and QMF (ICML'23) as channel weights inside the same HMM.
  6. WoLF and BeliefPPG (UAI'23) on PPG-DaLiA.
  7. A conformal test martingale with online p-values (Vovk et al., PMLR 152, 2021).
  8. Reported, not re-run: the CinC winners and Li-Mark-Clifford 2008.
- **If the accuracy framing is chosen instead:** the main competitor becomes PDF (ICML 2024), a comparison we lose today (X3, X6, X11-A1).
- **Cite only:**
  - Sequential testing and selective risk: E-detectors (NEJSDS), LTT (AoAS 2025), SAVI (Stat Sci 2023), Lorden 1971.
  - Theory precedents: NCE (AISTATS'10), Fawzi (TAC'14), Mishra (TCNS'16), Fellouris (TIT'18), DCFECC 2005 and 2007, Ren et al. (TAC'20).
  - Contrastive and cross-modal learning: COCOA (IMWUT'22), FOCAL (NeurIPS'23), SyncNet, Owens & Efros.
  - Benchmark and protocol: SensorFault-Bench (NeurIPS'26).
  - The new prior work from §5.
  - Related work: aSAGA (JSR'25), AEMRL (IJCAI-26), PML (IJCAI-25), KalmanNet (TSP'22), Willsky & Jones 1976, CCDC (RSE'14).
- **Drop:**
  - Off-topic: Gated KalmaNet, TD-MPC2, the VLA survey, arXiv 2504.16369, Adaptive KalmanNet, gPoE, MMVAE, MSC-Bench, SoTTA, AdaND.
  - DCFECC 2006 (redundant with 2005 and 2007).
  - BONE (one line at most).
  - File 35 (wrong paper).
  - Preprints: MCCF, Abrardo, Universality of e-detectors, online selective conformal. Jensen et al. get one line as concurrent work.
- **Acquire (not in the Drive folder):** Kullaa 2011, Dunia & Qin 1998, Li-Mark-Clifford 2008, GDN, Yang 2021, Feng 2023, Plešinger 2016, Au-Yeung 2019.

## 7. The gap, with evidence

- **What is known.** Separating sensor faults from real system change by estimating each sensor from the others exists, but only as linear, single-modality, regression-residual methods (Kullaa 2011; Dunia & Qin 1998; Darvishi 2021).
- **The other relevant lines of work each miss part of it:**
  - GDN learns per-sensor attribution, but scores residuals that also move when the regime moves. Jensen et al. (preprint) report that operating-condition shifts mainly raise false positives.
  - QMF, PDF, TMC and AEMRL weight modalities per sample, with no isolation and no memory.
  - SensorFault-Bench (App. B.1) excludes process changes entirely.
  - WoLF §5 down-weights real changes.
- **The open question.** For heterogeneous, nonlinear multimodal streams, can a consistency test learned from normal data alone:
  - stay silent through regime changes it never saw;
  - isolate the faulty channel with known requirements on M;
  - control false blame?
- **Our evidence for yes:** X8-5 (0.0001 vs 0.44), X8-6 (0.0016 vs 0.125), and the ladder on three fields.
- **Our evidence that it is not solved yet:** detection power (7% on TEP, 72% of CinC injected faults missed), validity across people (PAMAP2 2.6×), and X11-A8 (on PAMAP2, where test regimes are the same as in training, a fair regression check matches the critic). **The deciding experiment needs regimes at test time that were never seen in training.**

## 8. What the improved plan must change (direction only; not applied)

1. **One headline claim:** sensor-fault attribution that stays silent on real system change. Accuracy is secondary and reported honestly as small.
2. **Published competitors, actually run** (§6).
3. **Metrics that can show the claim:**
   - false sensor blame per hour during real changes;
   - per-episode detection and isolation at matched clean false-alarm rate ("isolation among alarmed episodes" rewards silence; X8 flag 5);
   - delay.
4. **Held-out regimes:** TEP leave-k-process-faults-out, PAMAP2 leave-activities-out, CinC true alarms as real changes.
5. **Fix critic power once, registered:** partial-channel and fault-matched negatives (the X8 "Improve" note).
6. **Cut the theory to what is new.**
   - One proposition: the density-ratio consistency statistic is the Neyman–Pearson test against an independent mimic, while a residual norm is equivalent only under homoscedastic Gaussian conditionals.
   - The isolation conditions, stated as the stochastic, learned extension of Fawzi and Mishra.
   - Corrected guarantee statements: online conformal within a recording; P(false alarm by t) ≤ t·e^−h; system ARL e^h/M.
7. **Statistics:** ≥ 3 seeds; t-interval or permutation tests at n = 8; Holm correction; only first-round results in the headline (R1 runs go in an exploratory appendix).

## 9. The evidence-first plan (agreed direction; one stage per go; not started)

Facts from the official READMEs:
- **GDN** pins `torch==1.5.1`, `torch-geometric==1.5.0` and CUDA 10.2, so it cannot drive the RTX 4060. Run it on CPU, locally or on GitHub Actions.
  - The repo ships only a demo subset of the NASA MSL dataset. If I remember the paper right, its headline numbers are on SWaT and WADI, which need an access request to iTrust (SUTD) that Pushkar must submit.
  - To verify in Stage 1: whether GDN reports its best F1 over thresholds chosen on test data.
- **WoLF** needs JAX, `rebayes-mini`, `flax` and `bayesian-optimization`. It has standalone scripts for the 2-D tracking experiment (CPU).
- **TranAD's repo** bundles re-implementations of GDN, OmniAnomaly, USAD, MTAD-GAT and MSCRED with diagnosis metrics. Its own README says these are not the original code, so use the original GDN repo for GDN.
- **DSM-BOCD:** Python 3.9, numpy 1.20.3, jax 0.4.1; notebooks and data included.
- **BeliefPPG:** pip package; leave-one-session-out on PPG-DaLiA.
- **QMF and PDF:** image–text and RGB-D data from Kaggle and Google Drive, plus BERT. PDF pins `torch 1.11+cu113`.
- **SensorFault-Bench:** fault operators and a protocol we can reuse on our own data.

| Stage | What | Output | Time |
|---|---|---|---|
| 0. Prerequisites | **Pushkar:** request SWaT/WADI from iTrust; put the 8 PDFs from §6 into Drive; a Kaggle token only if QMF/PDF are reproduced. **Claude:** an `external/` folder ignored by git, one environment per repo, pinned commits, read code before running | Inventory: repo, commit, licence, dependencies, data, entry points | 0.5 d |
| 1. Paper vs code audit (no running) | Map each paper's equations and evaluation to file:line. Hunt hidden choices: thresholds chosen on test data, point-adjust scoring, normalisation fitted on test data, window overlap | One "paper vs code" card per repo | 1 d |
| 2. Reproduce | Tolerance fixed before running; 3 seeds. WoLF 2-D tracking + Table 2; GDN SWaT/WADI (or the MSL demo); TranAD SMD/MSL detection and diagnosis; DSM-BOCD Table 1 (PPV 0.907, TPR 0.883); BeliefPPG DaLiA mean error 3.57 bpm; QMF/PDF on MVSA (optional) | Reproduction table: reproduced or not, and why | 2–3 d |
| 3. Transfer to our problem | One protocol for every method, ours included, registered before running: TEP, PAMAP2, CinC; SensorFault-Bench operators plus our fault families; thresholds from validation only, no point-adjust; seen vs held-out regimes; the primary metrics from §8.3 | Evidence table of failures, theirs and ours | 3–4 d |
| 4. Gap analysis | Sort every failure: baseline failure (= the paper's gap), our failure (= what to fix), or impossible for all methods (= theory). Decide the framing from this evidence | Gap list with numbers and runs | 1 d |
| 5. Fix design | For each of our failures: hypothesis, change, predicted effect, test, kill criterion. Candidates: partial/fault-matched negatives; per-recording online conformal calibration; ω tempering of overlapping windows | Fix registry | 1 d |
| 6. Build and re-test | Re-run the Stage 3 protocol unchanged; first-round results only in the headline | Final tables | 3–5 d |
| 7. Write | — | Draft | 6–8 d |

**Ground rules:**
- a run card for every number;
- never edit the baselines' code except for documented porting patches;
- one environment per repo;
- reproduction tolerance set before running;
- criteria registered (committed) before runs;
- re-runs of failed criteria labelled exploratory.

**Time:** 18–24 working days in total. The only IJCAI-27 deadline found is an unofficial tracker's **4 Jan 2027** (myhuiban), and no official call has been published yet. IJCAI-27 is 7–13 Aug 2027 in Kyoto plus 15–17 Aug in Hengqin. If time runs short, cut in this order: QMF/PDF image reproductions, then Sleep-EDF, then the CinC transfer.

## 10. Open items

- **Decision pending (Pushkar): the framing.** Attribution / analysis paper (recommended, because that is where the evidence is) or accuracy method paper.
- **Next action pending:** the go for Stage 0.
- **Pushkar's actions:** the SWaT/WADI request; the 8 PDFs into Drive; optionally a Kaggle token.
- **Not verified yet:**
  - GDN's SWaT/WADI F1 values;
  - whether GDN tunes its threshold on test data;
  - the full text of Kullaa 2011 and Dunia & Qin 1998.
- **Repo convention (memory):** after each experiment, update its status block in `IJCAI27_PLAN.md` (run card, errors table, improve note, next step); one stage per go; GitHub Actions CPU on `pushkar1887/ijcai_1` is allowed, but never upload data to the public repo.
