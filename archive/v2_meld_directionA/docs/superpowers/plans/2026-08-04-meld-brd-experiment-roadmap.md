# MELD BRD Experiments Technical Roadmap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and evaluate a minimal, reproducible quality-gated temporal post-processor (BRD) for causal three-class sentiment prediction on MELD, using a synthetic benchmark to validate its mathematics and a paired-corruption MELD protocol to evaluate selective risk.

**Architecture:** A causal multimodal GRU produces a three-class probability vector for each dialogue turn. Independent audio, video, and optional text health measures produce a scalar quality signal. BRD applies a bounded probability update and emits or abstains according to its deterministic risk state. The experiment compares this system with confidence-, quality-, smoothing-, and augmentation-based controls at matched coverage.

**Tech Stack:** Python 3.10+, PyTorch, Hugging Face Transformers, OpenSMILE, OpenFace, ffmpeg, NumPy, pandas, scikit-learn, matplotlib/seaborn, pytest.

**Reference specification:** [MELD_BRD_Experimental_Guide_v2.md](../../../MELD_BRD_Experimental_Guide_v2.md) is the governing experiment contract. This roadmap explains why each step exists and how to execute it without changing the scientific scope.

## Global Constraints

- Primary task: MELD three-class sentiment only; seven-class emotion is secondary work after this roadmap succeeds.
- Preserve official MELD train/development/test partitions; never randomly split utterances.
- All inference is causal: no future dialogue turns, labels, normalizers, or quality values may influence a turn's prediction.
- Fit all learned parameters, normalizers, BRD hyperparameters, and abstention thresholds using train/development data only.
- Train the backbone on clean/original training data first. BRD is deterministic and has no trainable parameters.
- Keep state features separate from quality features; detector confidence and quality metadata must not enter the backbone state vector.
- `change_eval` is an evaluation label only and is never an input to BRD or the backbone.
- `v_t` is an internal deterministic risk score, not posterior covariance, calibrated epistemic uncertainty, or a clinical-risk estimate.
- Aggregate statistical results by dialogue, not by individual utterance.
- Keep raw MELD media local unless its license explicitly permits uploading it elsewhere.

---

## 1. What this research is doing

### 1.1 The operational problem

Multimodal dialogue models normally output an emotion or sentiment label at every turn. In real streaming use, the audio may be clipped, the camera may fail, facial tracking may be unstable, or a transcript may be incomplete. A classifier can remain confident while its input evidence is degraded.

The project asks whether a system should always replace its previous belief with the newest model output. BRD supplies a narrow alternative: when observable input quality is poor, make a smaller update to the probability belief and, if the accumulated risk score is too large, defer the output.

The output at turn \(t\) is therefore not merely a class label. It is:

\[
(\mu_t, v_t, d_t),
\]

where \(\mu_t\) is a three-class belief vector, \(v_t\) is a deterministic risk score, and \(d_t\in\{\mathrm{EMIT},\mathrm{ABSTAIN}\}\) is the decision.

### 1.2 The scientific gap

The project does **not** claim that multimodal fusion, missing-modality robustness, uncertainty-aware emotion recognition, or selective classification are new. Existing work addresses each separately. The targeted gap is the combination of:

1. causal, externally observed input-quality evidence;
2. controlled temporal update of a running class belief;
3. an explicit emit/defer interface;
4. evaluation that distinguishes corruption from genuine sentiment change.

The required four experimental regimes are:

| Regime | Input condition | Label condition | Question answered |
|---|---|---|---|
| Clean-stable | No synthetic degradation | No valid change event | Does BRD damage normal predictions? |
| Corrupted-stable | Audio/video degradation | No valid change event | Does BRD suppress unreliable belief movement? |
| Clean-changing | No degradation | Valid sentiment change event | Does BRD cause stale predictions? |
| Corrupted-changing | Degradation overlaps a change event | Valid change event | What is the safety/responsiveness trade-off under ambiguity? |

### 1.3 What success means

The project is successful only if Full BRD, compared at equal coverage, has lower accepted-turn risk in corrupted-stable cases while maintaining clean macro-F1 within one percentage point of Raw GRU and reporting its false-freeze cost in changing cases.

An abstention-rate increase by itself is not success. A method that abstains on nearly every difficult turn has not improved useful reliability.

---

## 2. Data and mathematical objects

### 2.1 MELD input and target

For dialogue turn \(t\):

| Object | Meaning | Source |
|---|---|---|
| \(x_t^{text}\) | Transcript embedding | MELD utterance text |
| \(x_t^{audio}\) | Acoustic state feature vector | MELD audio clip |
| \(x_t^{video}\) | Facial/pose/gaze state feature vector | MELD video clip |
| \(z_t\) | Gold sentiment label | MELD sentiment annotation |
| \(q_t^a,q_t^v,q_t^x\) | Audio, video, text degradation provenance | Observable health features |
| \(\psi_t\) | Global scalar quality/instability input for BRD | Derived from reliability components |

The label is:

\[
z_t\in\{0,1,2\}=\{\mathrm{negative},\mathrm{neutral},\mathrm{positive}\}.
\]

### 2.2 Causal backbone

The backbone consumes only present and past turns:

\[
h_t=\operatorname{GRU}\left(h_{t-1},[e_t^{text};e_t^{audio};e_t^{video}]\right),
\]

\[
p_t=\operatorname{softmax}(Wh_t+b), \qquad p_t\in\Delta^3.
\]

Use frozen RoBERTa sentence embeddings for text, 88-D eGeMAPS for audio, and utterance-level mean plus standard deviation of OpenFace action units, pose, and gaze features for video. Project concatenated modality features to 256 dimensions, use a one-layer 128-hidden-unit GRU with 0.2 dropout, class-weighted cross entropy, AdamW at \(10^{-3}\), and five training seeds.

The use of frozen embeddings is deliberate: it fits an RTX 4060 and keeps the paper focused on reliability control rather than foundation-model fine-tuning.

### 2.3 Quality pathway

State features and quality features must have different jobs. The state path helps predict sentiment; the quality path says whether the current measurement should be trusted.

For each turn, compute reliability \(r_t^{(m)}\in[0,1]\) and provenance \(q_t^{(m)}=1-r_t^{(m)}\).

\[
r_t^v=0.5\operatorname{median}(\text{face confidence})+0.3(1-\text{missing frames})+0.2(1-\text{landmark jitter}),
\]

\[
r_t^a=\operatorname{clip}\left[\sigma\left(\frac{\widehat{\mathrm{SNR}}_t-10}{5}\right)(1-\text{audio clipping}),0,1\right],
\]

\[
r_t^x=1
\]

for intact MELD text. For the secondary ASR-like text-corruption trial, \(r_t^x\) is the observed retained-token fraction.

Combine the reliability values without clipping the final instability score to \([0,1]\):

\[
\bar r_t=\frac{r_t^a+r_t^v+r_t^x}{3},
\qquad
\psi_t=-\log\left(\max(\bar r_t,10^{-3})\right).
\]

This is still Direction A: the deployed gate uses one scalar \(\psi_t\). Logging individual \(q_t^{(m)}\) makes the score inspectable and allows per-modality validation without introducing learned corruption heads.

### 2.4 BRD belief and decision

\[
\alpha_t=\frac{1}{1+\lambda_s\psi_t},
\qquad K_t=\lambda_c\alpha_t,
\]

\[
\mu_t=(1-K_t)\mu_{t-1}+K_tp_t,
\]

\[
v_t=(v_{t-1}+\lambda_f\psi_t)e^{-\alpha_t}.
\]

For each new dialogue:

\[
\mu_0=p_0,\qquad v_0=0.
\]

The decision is:

\[
d_t=\begin{cases}
\mathrm{EMIT}, & v_t\le\tau_v,\\
\mathrm{ABSTAIN}, & v_t>\tau_v.
\end{cases}
\]

When the decision is EMIT, the predicted label is \(\hat z_t=\arg\max_c\mu_{t,c}\).

### 2.5 Why the mathematical result is valid here

Both \(p_t\) and \(\mu_{t-1}\) are probability vectors. Therefore:

\[
\lVert p_t-\mu_{t-1}\rVert_1\le2.
\]

This yields the bounded update theorem without an arbitrary assumption on raw model scores:

\[
\lVert\mu_t-\mu_{t-1}\rVert_1
\le\frac{2\lambda_c}{1+\lambda_s\psi_t}.
\]

If \(\psi_t\ge\psi_0\) over degraded turns \(H\), then:

\[
\sum_{t\in H}\lVert\mu_t-\mu_{t-1}\rVert_1
\le\frac{2\lambda_c|H|}{1+\lambda_s\psi_0}.
\]

If degradation ends so that \(\psi_t=0\), the risk score contracts as:

\[
v_{t^\star+k}=e^{-k}v_{t^\star}.
\]

This is a theorem about update size and deterministic risk-score recovery. It is not a theorem of sentiment correctness, calibrated uncertainty, or general safety.

---

## 3. Deliverables and proposed project structure

The following structure makes every experimental claim traceable to an input manifest, corruption configuration, and per-turn output log.

| Path | Responsibility |
|---|---|
| `data/raw/meld/` | Raw MELD annotations and local media; never committed if licensing forbids it |
| `data/manifests/meld_manifest.csv` | Official-split utterance-to-media mapping |
| `data/manifests/feature_manifest.csv` | Extracted feature paths, shapes, and extraction status |
| `data/manifests/quality_manifest.csv` | \(r^m,q^m,\psi\) values per turn |
| `data/manifests/change_manifest.csv` | Evaluation-only change-event labels |
| `data/manifests/corruption_manifest.csv` | Exact injected corruption intervals, severities, modalities, and seeds |
| `configs/backbone.yaml` | Frozen GRU training configuration |
| `configs/corruption_dev.yaml` | Development corruption families and severities |
| `configs/corruption_test.yaml` | Test/OOD corruption families and severities |
| `configs/brd_grid.yaml` | \(\lambda_s,\lambda_f,\lambda_c\) grid and coverage targets |
| `src/data/` | MELD parsing, manifest validation, and causal dialogue batching |
| `src/features/` | Text, audio, video, and quality extraction modules |
| `src/models/` | Causal GRU and deterministic vector BRD |
| `src/corruptions/` | Paired multimodal corruption transforms |
| `src/evaluation/` | Metrics, matched-coverage evaluation, bootstrap, plots |
| `tests/` | Unit and contract tests |
| `results/runs/` | Immutable per-turn predictions and run configurations |
| `results/tables/` | Paper-ready CSV tables |
| `results/figures/` | Paper-ready plots |

Every per-turn output record must include:

`split, dialogue_id, utterance_id, speaker, seed, condition, label, p_t, mu_t, v_t, emit_t, q_audio, q_video, q_text, psi, corruption_type, corruption_severity, changing_eval`.

---

## 4. Experimental roadmap

### Task 1: Establish the MELD data contract

**Why this exists:** A causal temporal experiment is invalid if clip files, utterance IDs, or official split labels are mismatched. This task prevents the common error of accidentally mixing turns from the same dialogue across partitions.

**Files:**

- Create: `data/manifests/meld_manifest.csv`
- Create: `tests/test_meld_manifest.py`
- Create: `results/data_audit.md`

**Consumes:** MELD annotation CSV files and raw clip archives.

**Produces:** One authoritative utterance-level manifest.

- [x] Read official train, development, and test CSVs without modifying them.
- [x] Build a stable utterance key: `split/dialogue_id/utterance_id`.
- [x] Map every key to its expected audio/video clip path.
- [x] Record `speaker`, transcript, sentiment, emotion, and split in the manifest.
- [x] Test that each key occurs exactly once. `Dialogue_ID` is split-local in MELD, so do not infer a global dialogue identity or require cross-split ID disjointness.
- [x] Test that every manifest row has either an existing clip path or an explicit failure reason. MP4 decode/readability validation is deferred to Task 2.
- [x] Write a data-audit table containing row counts, dialogue counts, missing-media counts, and sentiment-class counts per split.

**Pass gate:** All row counts match the source CSVs; no utterance is silently skipped; all missing media are explicit in the audit.

### Task 2: Build separated state and quality features

**Why this exists:** The central scientific claim requires an external quality signal. If detector confidence or missingness enters the backbone feature vector, the baseline has privileged access to the same quality information and the separation is no longer interpretable.

**Files:**

- Create: `data/manifests/feature_manifest.csv`
- Create: `data/manifests/quality_manifest.csv`
- Create: `tests/test_feature_quality_separation.py`
- Create: `results/feature_audit.md`

**Consumes:** `meld_manifest.csv` and raw audio/video/text.

**Produces:** State-feature matrices and separately logged quality values.

- [ ] Extract one frozen RoBERTa embedding per transcript; save the model version and tokenizer version.
- [ ] Extract one 88-D eGeMAPS vector per audio clip.
- [ ] Extract OpenFace AU, pose, and gaze features per frame; aggregate the state features by utterance mean and standard deviation.
- [ ] Exclude face confidence, frame availability, and landmark jitter from the visual state vector.
- [ ] Compute video reliability from face confidence, missing-frame fraction, and landmark jitter.
- [ ] Compute audio reliability from estimated SNR and clipping fraction.
- [ ] Set text reliability to one for intact text; reserve token-retention reliability for the optional text-degradation experiment.
- [ ] Compute \(q^m=1-r^m\), \(\bar r\), and \(\psi\) for each utterance.
- [ ] Fit any state-feature normalization using training rows only and apply the frozen values to development/test rows.
- [ ] Test that `quality_manifest.csv` does not contain sentiment labels or model outputs.

**Pass gate:** Each retained utterance has finite state features and finite quality values; quality extraction is deterministic for the same raw clip; no test-set statistics influence normalization.

### Task 3: Train and validate the clean causal GRU

**Why this exists:** BRD cannot repair a broken base classifier. A clean, causal baseline establishes the task utility that BRD must preserve.

**Files:**

- Create: `configs/backbone.yaml`
- Create: `src/models/causal_gru.py`
- Create: `src/train/train_backbone.py`
- Create: `tests/test_causal_gru.py`
- Create: `results/tables/clean_backbone.csv`

**Consumes:** training/development state features and dialogue order.

**Produces:** Five frozen causal-GRU checkpoints and clean test predictions \(p_t\).

- [ ] Batch whole dialogues with padding and a valid-turn mask.
- [ ] Feed turns in increasing `utterance_id` order only.
- [ ] Use class-weighted cross entropy, one 128-unit GRU layer, and early stop on development macro-F1.
- [ ] Train five seeds and store the exact seed, checkpoint epoch, and development result.
- [ ] Run the untouched official test set once per seed.
- [ ] Report macro-F1, weighted F1, accuracy, NLL, per-class precision/recall, and a confusion matrix.
- [ ] Test causality by changing a future turn in a dialogue and confirming that earlier \(p_t\) values remain unchanged.

**Pass gate:** Causal test passes; all five checkpoints load; clean test predictions and their run configurations are saved before BRD is introduced.

### Task 4: Generate evaluation-only sentiment-change events

**Why this exists:** A scalar quality gate will sometimes delay a correct response. The paper must quantify that cost without leaking future labels into the method.

**Files:**

- Create: `data/manifests/change_manifest.csv`
- Create: `tests/test_change_events.py`
- Create: `results/change_event_audit.md`

**Consumes:** MELD labels, speakers, and dialogue order.

**Produces:** `changing_eval` flags used only by the evaluator.

- [ ] For each speaker, identify its consecutive relevant turns in chronological dialogue order.
- [ ] Mark a candidate change when that speaker's sentiment differs from its previous relevant sentiment.
- [ ] Retain the event only if the new label persists for at least two of that speaker's subsequent relevant turns.
- [ ] Store the event start, new label, previous label, and follow-up horizon.
- [ ] Verify that the backbone and BRD input interfaces cannot access this manifest.
- [ ] Report count of valid change events by split and class transition.

**Pass gate:** The change-event manifest is reproducible from labels, not used in inference, and contains enough test events to support a confidence interval. If the event count is too low, report the metric as exploratory rather than deleting it.

### Task 5: Build the categorical synthetic benchmark

**Why this exists:** MELD labels assess classification correctness but do not reveal a clean latent belief trajectory. Synthetic sequences provide exact state, corruption, and change labels needed to test the BRD theorem and its failure mode.

**Files:**

- Create: `src/synthetic/categorical_generator.py`
- Create: `configs/synthetic.yaml`
- Create: `tests/test_synthetic_generator.py`
- Create: `results/synthetic/`

**Consumes:** fixed configuration and random seeds.

**Produces:** clean and corrupted categorical sequences with exact \(z_t\), \(p_t\), \(\psi_t\), corruption masks, and change masks.

- [ ] Generate \(z_t\in\{0,1,2\}\) with \(P(z_t=z_{t-1})=0.85\).
- [ ] Generate backbone-like logits \(\ell_t=3\operatorname{onehot}(z_t)+\epsilon_t\), where \(\epsilon_t\sim\mathcal N(0,0.4^2I)\), then calculate \(p_t=\operatorname{softmax}(\ell_t)\).
- [ ] Inject one-, three-, and five-turn corruption episodes that perturb logits toward an incorrect class.
- [ ] Generate quality observations independently of \(z_t\) and prediction error.
- [ ] Generate clean-stable, corrupted-stable, clean-changing, and corrupted-changing cases.
- [ ] Create 10,000 development-style sequences, 2,000 validation sequences, and 2,000 test sequences of 30 turns over 20 seeds.
- [ ] Test that paired clean/corrupted sequences share identical latent labels.
- [ ] Test the bounded-update theorem numerically at each simulated turn.
- [ ] Test the \(e^{-k}\) risk-score recovery relation after every corruption episode.

**Pass gate:** Exact labels and corruption masks are available; theorem tests pass to floating-point tolerance; Full BRD does not appear better only because it has lower coverage.

### Task 6: Implement deterministic vector BRD and post-processing baselines

**Why this exists:** All competing post-processors must consume the same frozen GRU probability output. Otherwise a result could be caused by a stronger backbone rather than the BRD decision rule.

**Files:**

- Create: `src/models/vector_brd.py`
- Create: `src/models/postprocessors.py`
- Create: `tests/test_vector_brd.py`
- Create: `tests/test_postprocessor_baselines.py`

**Consumes:** \(p_t\), \(\psi_t\), and hyperparameters.

**Produces:** \(\mu_t\), \(v_t\), EMIT/ABSTAIN decisions, and baseline post-processed predictions.

- [ ] Implement vector BRD with dialogue-level reset \(\mu_0=p_0,v_0=0\).
- [ ] Implement fixed-probability EMA with one constant development-tuned gain.
- [ ] Implement confidence rejection using \(1-\max_cp_{t,c}\).
- [ ] Implement quality-only rejection using \(\psi_t\).
- [ ] Implement BRD without abstention.
- [ ] Implement shuffled-quality BRD by permuting \(\psi\) values only inside each dialogue.
- [ ] Implement delayed-quality BRD using \(\psi_{t-1}\), with a specified first-turn policy of \(\psi_0=0\).
- [ ] Test that BRD probabilities remain nonnegative and sum to one.
- [ ] Test that a larger \(\psi_t\) cannot increase \(K_t\).
- [ ] Test dialogue reset: state from one dialogue must never affect another.

**Pass gate:** All methods run on a common prediction log, BRD preserves the probability simplex, and shuffled/delayed quality changes only the intended quality input.

### Task 7: Create paired MELD corruption copies

**Why this exists:** The original clean dialogue and its corrupted copy have identical semantic labels. This isolates sensory degradation from genuine sentiment change and avoids calling natural hard examples “corruption.”

**Files:**

- Create: `src/corruptions/audio.py`
- Create: `src/corruptions/video.py`
- Create: `src/corruptions/episodes.py`
- Create: `configs/corruption_dev.yaml`
- Create: `configs/corruption_test.yaml`
- Create: `data/manifests/corruption_manifest.csv`
- Create: `tests/test_paired_corruptions.py`

**Consumes:** raw MELD clips and official dialogue ordering.

**Produces:** paired corrupted media/features and a fully reproducible corruption manifest.

- [ ] Create development corruption episodes for audio noise, audio dropout, video frame loss, and video blur.
- [ ] Use one- and three-turn contiguous episodes; do not independently corrupt arbitrary turns.
- [ ] Use severity values: audio SNR 20/10/0 dB; audio/video loss 25%/50%/100%; blur low/medium/high.
- [ ] Create five fixed corruption seeds per test dialogue.
- [ ] Keep original labels unchanged in every paired copy.
- [ ] Compute \(q^a,q^v,q^x,\psi\) from the corrupted input, not from the injection configuration.
- [ ] Hold out at least one corruption family or severity level from tuning for OOD testing.
- [ ] Reserve text token degradation as a secondary ASR-like trial, not a main result.
- [ ] Test that corruption seeds reproduce identical intervals and that paired copies retain the original dialogue/utterance identifiers.

**Pass gate:** Each test corruption has an explicit type, severity, seed, affected modality, and interval; the quality score can discriminate injected corrupted versus intact turns above chance before BRD claims are made.

### Task 8: Tune fairly on development data

**Why this exists:** Threshold selection after viewing test results can manufacture a safety advantage. Every method must receive equal opportunity to select its own operating point using development data only.

**Files:**

- Create: `configs/brd_grid.yaml`
- Create: `src/evaluation/tune_postprocessors.py`
- Create: `results/tuning/development_selection.csv`
- Create: `tests/test_tuning_split.py`

**Consumes:** development clean/corrupted predictions and manifests.

**Produces:** Frozen BRD parameters and frozen method-specific decision thresholds.

- [ ] Sweep \(\lambda_s\in\{0,0.5,1,2,4,8\}\), \(\lambda_f\in\{0,0.25,0.5,1,2\}\), and \(\lambda_c\in\{0.25,0.5,0.75,1\}\).
- [ ] Calculate development AURC and clean-development macro-F1 for every BRD configuration.
- [ ] Select minimum development AURC subject to clean macro-F1 no more than 0.01 below Raw GRU.
- [ ] Independently tune EMA gain and confidence/quality thresholds on the same development data.
- [ ] Select decision thresholds for every method at target coverage 90%, 80%, and 70%.
- [ ] Serialize all selected parameters before starting test evaluation.
- [ ] Test that no test path or test manifest is readable by tuning code.

**Pass gate:** A single frozen selection file exists for each backbone seed; rerunning test evaluation cannot alter parameters or thresholds.

### Task 9: Run the main MELD factorial experiment

**Why this exists:** Aggregate MELD F1 cannot reveal whether a temporal filter avoids corrupted updates or simply becomes stale. The factorial test measures both sides.

**Files:**

- Create: `src/evaluation/factorial.py`
- Create: `src/evaluation/metrics.py`
- Create: `results/runs/`
- Create: `results/tables/main_factorial.csv`
- Create: `tests/test_metrics.py`

**Consumes:** frozen test predictions, frozen parameters, corruption manifest, change manifest.

**Produces:** Per-turn logs and one result row per method, seed, dialogue, corruption seed, and factorial condition.

- [ ] Label every test turn with `corrupted` from the corruption manifest and `changing_eval` from the evaluation manifest.
- [ ] Partition results into clean-stable, corrupted-stable, clean-changing, and corrupted-changing cells.
- [ ] Calculate clean macro-F1, weighted F1, accuracy, and NLL.
- [ ] Calculate coverage and selective risk for every method.
- [ ] Calculate AURC by sweeping each method's valid risk/confidence score.
- [ ] Calculate accepted risk at matched 90%, 80%, and 70% coverage.
- [ ] Calculate corrupted-stable update magnitude \(\lVert\mu_t-\mu_{t-1}\rVert_1/2\).
- [ ] Calculate false-freeze rate: valid change event is deferred or fails to emit the new label within the predefined horizon.
- [ ] Calculate change delay and risk-score/task recovery latency after corruption ends.
- [ ] Save all quantities before averaging, including zero-denominator flags for rare conditions.

**Pass gate:** Full BRD is compared to Raw GRU, EMA, confidence rejection, quality-only rejection, corruption-augmented GRU, and BRD-without-abstention at matched coverage. Every reported aggregate traces to saved dialogue-level values.

### Task 10: Run causal-validity and robustness ablations

**Why this exists:** A positive main result is not credible unless it is caused by the timing and source of external quality evidence rather than smoothing alone or corruption memorization.

**Files:**

- Create: `src/evaluation/ablations.py`
- Create: `results/tables/ablations.csv`
- Create: `results/tables/quality_detection.csv`
- Create: `results/figures/`

**Consumes:** main experiment logs and frozen development selections.

**Produces:** Ablation and OOD result tables.

- [ ] Run \(\lambda_s=0\) to remove quality-gated suppression.
- [ ] Run \(\lambda_f=0\) to remove risk inflation.
- [ ] Run BRD without abstention to isolate filtering from selection.
- [ ] Run fixed-gain EMA to isolate adaptive gain from ordinary smoothing.
- [ ] Run shuffled-quality BRD to remove quality timing while preserving its distribution.
- [ ] Run delayed-quality BRD to measure one-turn detector latency.
- [ ] Run quality-only rejection to test whether filtering adds value beyond a threshold.
- [ ] Run confidence rejection to test whether external quality adds value beyond model confidence.
- [ ] Run corruption-augmented GRU to test whether training-time robustness removes BRD's value.
- [ ] Run OOD corruptions: at least one family or severity unseen during tuning.
- [ ] Report AUROC/AUPRC separately for audio quality, video quality, and combined \(\psi\) against their injected-corruption labels.

**Pass gate:** The paper does not claim quality-aware control unless Full BRD beats both confidence-based and quality-only controls at matched coverage, and shuffled-quality BRD loses the key benefit.

### Task 11: Dialogue-level statistics and paper artifacts

**Why this exists:** Dialogue turns are correlated. Treating 2,610 test utterances as independent would generate misleadingly narrow confidence intervals.

**Files:**

- Create: `src/evaluation/bootstrap.py`
- Create: `results/tables/final_summary.csv`
- Create: `results/figures/risk_coverage.pdf`
- Create: `results/figures/synthetic_mechanism.pdf`
- Create: `results/figures/tradeoff.pdf`
- Create: `results/reproducibility.md`

**Consumes:** Per-dialogue main and ablation results.

**Produces:** Confidence intervals, effect-size summaries, and paper-ready artifacts.

- [ ] Average the five corruption replicas within each dialogue before inferential resampling.
- [ ] Bootstrap the 280 test dialogues with replacement 10,000 times.
- [ ] For every BRD-baseline comparison, report mean paired difference and 95% confidence interval.
- [ ] Produce one clean-performance table, one four-condition table, one matched-coverage table, and one ablation table.
- [ ] Produce a synthetic trajectory figure containing \(z_t\), corruption interval, \(\psi_t\), \(p_t\), \(\mu_t\), \(v_t\), and EMIT/ABSTAIN state.
- [ ] Produce risk-coverage curves and a corrupted-update-reduction versus false-freeze trade-off plot.
- [ ] Write limitations: scripted-TV data, synthetic corruptions, scalar global quality gate, and no causal corruption-versus-change identification.
- [ ] Save package versions, GPU/CPU description, seeds, source data revision, and checksums for all manifest/config files.

**Pass gate:** Every paper number can be regenerated from a versioned configuration and an immutable per-turn log.

---

## 5. Metrics and how to interpret them

For an emitted prediction, define:

\[
L_t=\mathbb{1}[\hat z_t\ne z_t].
\]

Coverage is:

\[
C=\frac{1}{T}\sum_{t=1}^T\mathbb{1}[d_t=\mathrm{EMIT}].
\]

Selective risk is:

\[
R=\frac{\sum_t\mathbb{1}[d_t=\mathrm{EMIT}]L_t}{\sum_t\mathbb{1}[d_t=\mathrm{EMIT}]}.
\]

| Metric | Scientific meaning | Failure it detects |
|---|---|---|
| Macro-F1 | Class-balanced sentiment utility | A method that succeeds only on neutral turns |
| Clean macro-F1 difference | Cost of adding BRD in normal data | Excessive smoothing/degradation |
| Coverage | Fraction of turns that remain usable | Abstaining on nearly everything |
| Selective risk | Error among emitted turns | High-confidence silent failures |
| AURC | Selective risk across coverage choices | Cherry-picking one threshold |
| Matched-coverage risk | Fair BRD versus baseline comparison | Winning by lower coverage |
| Update magnitude | How much belief moves under corruption | A filter that still chases noise |
| False-freeze rate | Failure to react to real sentiment change | Stale-state behaviour |
| Change delay | Number of turns to reach a new correct output | Responsiveness cost |
| Recovery latency | Time to resume reliable output after degradation | Long-lived unnecessary deferral |
| Quality AUROC/AUPRC | Whether health signals actually detect injected degradation | Circular or useless \(\psi\) |

---

## 6. Expected time and compute

| Phase | Calendar effort | GPU requirement | Main uncertainty |
|---|---:|---|---|
| MELD download, manifest, integrity audit | 0.5-1 day | No | Raw-media availability and licensing |
| Feature extraction and quality audit | 1-3 days | Helpful | OpenFace/OpenSMILE setup and clip processing |
| Clean GRU baseline | 1-2 days | RTX 4060 recommended | Feature dimensions and causal batching bugs |
| Synthetic suite and BRD tests | 1-2 days | No | Metric and reset correctness |
| Corruption generation and tuning | 2-3 days | Helpful | Media-transform throughput |
| Final seeds, ablations, bootstrap, figures | 2-4 days | Helpful | Result analysis and storage |

An RTX 4060 is sufficient because the plan freezes RoBERTa and trains a small GRU. BRD, tuning over cached predictions, metrics, and bootstrap do not require a GPU. Work locally for raw media and feature extraction; use Kaggle only for optional final replication with derived features if licensing allows it.

---

## 7. Go/no-go criteria

Proceed to paper drafting only if all of the following are true:

1. The raw GRU is demonstrably causal and reproducible over five seeds.
2. Quality scores rank synthetic/injected degradation above intact turns better than chance with dialogue-level confidence intervals.
3. Full BRD has lower selective risk than confidence-only and quality-only rejection at at least one predeclared matched coverage.
4. Clean macro-F1 is no more than one percentage point below Raw GRU.
5. The false-freeze and change-delay cost is reported, including the corrupted-changing condition.
6. The key result survives an unseen corruption family or severity.
7. Shuffled-quality BRD loses the key benefit; otherwise the claimed quality pathway is not supported.

If conditions 2, 3, or 7 fail, do not claim that external quality gating is effective. Report the negative result or revise the quality signal before expanding model complexity.

## 8. Explicitly deferred work

The following ideas are scientifically valid but out of scope for this minimal MELD paper:

- learned per-modality corruption probabilities;
- a learned genuine-change head;
- per-modality masking or dynamic fusion;
- KalmanNet, EKF/UKF, adaptive \(Q/R\), or covariance interpretation;
- clinical, financial, robotics, or multi-dataset generalization claims;
- fine-tuning large language, video, or multimodal foundation models;
- calibrated posterior uncertainty claims.

Those additions should be considered only after this roadmap establishes whether a simple external-quality gate is useful at all.

## 9. Implementation Log

### Task 1 — Establish the MELD data contract

- **Status:** complete (2026-08-04); Task 2 has not started.
- **What was done:** Built an authoritative utterance-to-media manifest and a Markdown data audit from the official MELD sentiment CSVs.
- **How:** Added a standard-library parser that preserves the official train/dev/test split, keys each row as `split/dialogue_id/utterance_id`, rejects duplicated keys and schema drift, and records a missing-media reason rather than silently skipping a row. Added test-first coverage for split-local IDs, duplicate detection, schema validation, audit content, and the command-line entry point.
- **Where:** `src/data/meld_manifest.py`, `tests/test_meld_manifest.py`, `data/manifests/meld_manifest.csv`, and `results/data_audit.md`.
- **Source revision:** `external/MELD_metadata` commit `e8cedf27b5d2877e198332c957127e16eb214afe`.
- **Verification:** `python -m pytest tests/test_meld_manifest.py -v` passed 5/5 tests. The real manifest contains 13,708 rows and 13,708 unique keys: 9,989 train, 1,109 dev, and 2,610 test.
- **Observed data result:** No raw MELD MP4s are present under `data/raw/meld`; all 13,708 rows are explicitly marked `missing` with `expected_mp4_not_found`. This is a valid Task 1 audit result but blocks Task 2 feature/quality extraction until the licensed raw media are obtained locally.
- **Data issue found:** `Dialogue_ID` is split-local. In the current train CSV, IDs span 0--1038 but ID 60 is absent, yielding 1,038 observed train dialogue IDs even though the repository README reports 1,039. The manifest correctly uses source-CSV-derived counts and never treats a `Dialogue_ID` as globally unique.
- **Code issue encountered and resolved:** The first CLI version executed its `__main__` guard before helper definitions, causing `NameError: _read_source_rows` only under `python -m`. Moving the guard to the end fixed the real execution path; the CLI integration test now protects it.
- **Workspace issue:** `D:\ijcai` is not a Git repository, so no commit or branch was created.
- **Workspace verification limitation:** Repository-wide `python -m pytest` also collects the unrelated archived script `all codes for ijcai/3_stress_test.py`, which fails at import because PyTorch is not installed. The dedicated Task 1 suite `python -m pytest tests -q` passes; no dependency installation or legacy-script edit was performed merely to silence unrelated collection.
