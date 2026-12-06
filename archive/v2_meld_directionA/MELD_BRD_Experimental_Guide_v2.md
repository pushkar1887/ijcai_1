# MELD + Synthetic Experimental Guide (v2)

## Status and scope

This guide defines the **minimal Direction A** project: quality-gated selective temporal prediction for multimodal dialogue sentiment. It updates the earlier guide with four approved additions:

1. a probability-simplex stability theorem;
2. auditable audio/video/text quality provenance before construction of the scalar gate;
3. external-quality versus model-confidence control experiments;
4. a strict separation between change labels used for *evaluation* and signals used by the method.

The project does **not** implement KalmanNet, a physical state-space model, learned corruption/change heads, covariance adaptation, or modality-specific routing. Those are a different, substantially larger Direction B project.

## 1. Question and permitted claim

### Research question

> Can a causal quality-gated filter reduce incorrect sentiment predictions during degraded multimodal dialogue inputs without unacceptably delaying correct predictions when the speaker's sentiment genuinely changes?

### Permitted claim

BRD is an external, deterministic quality-gated post-processor for streaming multimodal sentiment predictions. It controls the temporal update of a probability belief and can defer output when a deterministic risk score is high.

### Prohibited claims

- generic hallucination prevention;
- clinical diagnosis or therapy safety;
- calibrated posterior covariance or epistemic uncertainty;
- first missing-modality method, first abstention method, or universal model agnosticism;
- a learned separation of corruption from genuine dialogue change.

## 2. Dataset contract

Use **MELD** and preserve its official train/development/test partitions. The official repository documents 1,039/114/280 dialogues and 9,989/1,109/2,610 utterances in train/development/test, respectively. Every turn has text, audio, visual, sentiment, emotion, speaker, dialogue ID, and utterance ID. See the [MELD repository](https://github.com/declare-lab/MELD).

### Primary task

Use the three-class sentiment label:

\[
z_t \in \{\mathrm{negative},\mathrm{neutral},\mathrm{positive}\}.
\]

Seven-class emotion is a secondary task and must not be attempted until the full sentiment protocol is complete.

### Split discipline

- Keep all turns from an official dialogue partition in that partition.
- Do not randomly split utterances.
- Do not use future dialogue turns at inference.
- Fit normalizers, model checkpoints, BRD parameters, and output thresholds on train/development only.
- Report generalization to held-out **dialogues**, not unseen speakers or real-world conversations. MELD contains scripted TV dialogue and does not establish deployment generalization.

## 3. Causal inputs and feature contract

At turn \(t\), the model may consume only \(x_{1:t}\), never \(x_{t+1:T}\).

| Stream | Initial feature choice | Role |
|---|---|---|
| Text | Frozen RoBERTa sentence embedding (768-D), current and past turns | Main language evidence |
| Audio | OpenSMILE eGeMAPS (88-D) from the current clip | Supporting state evidence |
| Video | OpenFace AU, pose, gaze summaries: mean and standard deviation over current clip | Supporting state evidence |
| Quality | Audio/video/text health measures | Produces only quality scores |

OpenFace tracking confidence, missing-frame fraction, landmark jitter, audio clipping, and estimated SNR must **not** enter the state-feature vector. They are reserved for the independent quality pathway.

## 4. Backbone

Use one small causal early-fusion GRU for the initial paper:

\[
h_t=\operatorname{GRU}\left(h_{t-1},[e_t^{text};e_t^{audio};e_t^{video}]\right),
\]

\[
p_t=\operatorname{softmax}(W h_t+b), \qquad p_t\in\Delta^3.
\]

Suggested first configuration:

- project each modality and concatenate into a 256-D input;
- one GRU layer, hidden dimension 128;
- dropout 0.2;
- complete padded dialogues, batch size 16;
- class-weighted cross entropy;
- AdamW, learning rate \(10^{-3}\);
- early stop on development macro-F1, patience 5;
- train five random seeds.

Train this backbone only on original MELD training data. BRD has no learned parameters.

## 5. Quality provenance and scalar gate

### 5.1 Per-modality reliability

Compute and log, for every turn, reliability \(r_t^{(m)}\in[0,1]\) and the corresponding provenance value \(q_t^{(m)}=1-r_t^{(m)}\).

For video:

\[
r_t^{v}=0.5\,\operatorname{median}(\text{face confidence})
+0.3(1-\text{missing-frame fraction})
+0.2(1-\text{normalized landmark jitter}).
\]

For audio:

\[
r_t^{a}=\operatorname{clip}\left[
\sigma\left(\frac{\widehat{\operatorname{SNR}}_t-10}{5}\right)
(1-\text{clipping fraction}),0,1\right].
\]

For text:

\[
r_t^{x}=1
\]

on unmodified MELD transcripts. In the optional text-degradation experiment, use the retained-token fraction or an independently available ASR confidence measure. Never derive it from sentiment labels or prediction error.

### 5.2 Scalar Direction A quality signal

Direction A retains one global gate:

\[
\bar r_t=\frac{r_t^{a}+r_t^{v}+r_t^{x}}{3},
\]

\[
\psi_t=-\log\left(\max(\bar r_t,10^{-3})\right).
\]

Do not clip \(\psi_t\) to \([0,1]\). The numerical floor only prevents an infinite value. Log \(q_t^a,q_t^v,q_t^x\) for analysis, but do not add learned quality heads or modality-specific routing in this project.

## 6. Vector-valued BRD

Filter the probability vector, not a single arbitrary logit:

\[
\alpha_t=\frac{1}{1+\lambda_s\psi_t},
\qquad K_t=\lambda_c\alpha_t,
\]

\[
\mu_t=(1-K_t)\mu_{t-1}+K_tp_t,
\qquad \mu_t\in\Delta^3,
\]

\[
v_t=\left(v_{t-1}+\lambda_f\psi_t\right)e^{-\alpha_t}.
\]

For each new dialogue, set:

\[
\mu_0=p_0,\qquad v_0=0.
\]

The output decision is explicit:

\[
d_t=\begin{cases}
\mathrm{EMIT},&v_t\le \tau_v,\\
\mathrm{ABSTAIN},&v_t>\tau_v.
\end{cases}
\]

When emitted, \(\hat z_t=\arg\max_c\mu_{t,c}\).

## 7. Theory to include

### Proposition 1: Probability-simplex update bound

Since \(p_t\) and \(\mu_{t-1}\) lie in the three-class probability simplex,

\[
\lVert p_t-\mu_{t-1}\rVert_1\le2.
\]

Therefore,

\[
\lVert\mu_t-\mu_{t-1}\rVert_1
=K_t\lVert p_t-\mu_{t-1}\rVert_1
\le\frac{2\lambda_c}{1+\lambda_s\psi_t}.
\]

This is a direct, finite bound on the size of a belief update. It is not a proof that the predicted sentiment is correct.

### Theorem 1: Total variation over degraded turns

For a turn set \(H\) with \(\psi_t\ge\psi_0\) for every \(t\in H\),

\[
\sum_{t\in H}\lVert\mu_t-\mu_{t-1}\rVert_1
\le\frac{2\lambda_c|H|}{1+\lambda_s\psi_0}.
\]

### Corollary 1: Risk-score recovery

If degradation ceases after \(t^\star\), so \(\psi_t=0\) afterwards, then:

\[
v_{t^\star+k}=e^{-k}v_{t^\star}.
\]

Recovery is threshold crossing, not zero recovery lag:

\[
k_{\text{recover}}=
\left\lceil\log\left(\frac{v_{t^\star}}{\tau_v}\right)\right\rceil.
\]

## 8. Required manifests

| File | Required columns |
|---|---|
| `meld_manifest.csv` | split, dialogue_id, utterance_id, speaker, text, sentiment label, audio path, video path |
| `feature_manifest.csv` | utterance key, feature paths, dimensions, extraction success |
| `quality_manifest.csv` | utterance key, \(r^a,r^v,r^x,q^a,q^v,q^x,\psi\) |
| `corruption_manifest.csv` | utterance key, seed, type, severity, modalities, start/end episode |
| `change_manifest.csv` | dialogue key, `change_eval`, same-speaker indicator, persistence rule |
| `run_config.json` | seed, backbone, feature version, BRD parameters, threshold policy |

## 9. Genuine change is evaluation-only

Define \(c_t^{eval}=1\) only when:

1. the same speaker is involved in consecutive relevant turns;
2. that speaker's sentiment label differs from its previous relevant label; and
3. the new label persists for at least two same-speaker turns.

`change_eval` is used only to calculate change delay and false-freeze metrics. It is never given to the backbone or BRD. This prevents target leakage and avoids pretending that Direction A identifies the cause of a disagreement.

## 10. Synthetic benchmark

MELD alone cannot supply a known clean latent belief trajectory. Use a categorical synthetic benchmark first.

Generate \(z_t\in\{0,1,2\}\) with:

\[
P(z_t=z_{t-1})=0.85,
\]

and equal probability for the two alternatives otherwise. Generate clean backbone-like logits:

\[
\ell_t=3\cdot\operatorname{onehot}(z_t)+\epsilon_t,
\qquad \epsilon_t\sim\mathcal N(0,0.4^2I),
\]

\[
p_t=\operatorname{softmax}(\ell_t).
\]

Generate 10,000 development-style sequences, 2,000 validation sequences, and 2,000 test sequences, all 30 turns long, over 20 seeds. Use corruption episodes of one, three, and five turns.

Evaluate the four mandatory cells:

| Condition | State label | Corruption |
|---|---|---|
| Clean-stable | no change | none |
| Corrupted-stable | no change | burst corruption |
| Clean-changing | transition | none |
| Corrupted-changing | transition | overlaps transition |

The synthetic suite establishes bounded update, recovery, matched-coverage risk, and false-freeze behaviour under exact labels.

## 11. MELD paired-corruption protocol

For each official test dialogue, keep the original dialogue as a clean reference and make five paired corrupted copies with fixed seeds.

Corrupt contiguous episodes of one or three turns. Candidate interventions are:

| Family | Intervention | Severity |
|---|---|---|
| Audio noise | white/pink waveform noise | 20, 10, 0 dB SNR |
| Audio dropout | replace waveform region with silence | 25%, 50%, 100% |
| Video loss | delete or repeat frames | 25%, 50%, 100% |
| Video blur | blur faces/frames | low, medium, high |
| Video blackout | replace frames with black frames | 25%, 50%, 100% |
| Text degradation | token masking/dropout | 15%, 30%, 50%; secondary only |

The main study uses audio/video degradation. Text degradation is a separate ASR-like stress test.

Tune on development corruptions. Hold out at least one corruption family or severity level for test-time OOD evaluation. Corruption labels are evaluation labels; the gate must use observable quality features computed from the altered input.

## 12. Baselines

Use the same trained GRU output \(p_t\) for all post-processing baselines.

| Method | Decision evidence or operation |
|---|---|
| Raw GRU | no filtering, no abstention |
| Fixed EMA | one tuned, constant probability smoothing gain |
| Confidence rejector | \(1-\max_c p_{t,c}\) |
| Quality-only rejector | \(\psi_t\) |
| Corruption-augmented GRU | corruption training, no BRD |
| BRD without abstention | BRD belief but always emit |
| Full BRD | external-quality gate, risk state, explicit abstention |
| Shuffled-quality BRD | same \(\psi\) values randomly reassigned within a dialogue |
| Delayed-quality BRD | uses \(\psi_{t-1}\) |

The final two methods are not competitors; they are causal-validity ablations. If shuffled quality performs like Full BRD, the external quality pathway has not demonstrated value.

## 13. Metrics

For emitted turn loss:

\[
L_t=\mathbb{1}[\hat z_t\ne z_t].
\]

Coverage:

\[
C=\frac1T\sum_t\mathbb{1}[d_t=\mathrm{EMIT}].
\]

Selective risk:

\[
R=\frac{\sum_t\mathbb{1}[d_t=\mathrm{EMIT}]L_t}
{\sum_t\mathbb{1}[d_t=\mathrm{EMIT}]}.
\]

Report:

- macro-F1, weighted F1, accuracy, and NLL on clean test data;
- coverage, selective risk, and AURC;
- selective risk at matched 90%, 80%, and 70% coverage;
- corrupted-stable update magnitude \(\lVert\mu_t-\mu_{t-1}\rVert_1/2\);
- false-freeze rate and change delay on `change_eval` events;
- risk-score and task recovery latency after a corruption episode;
- AUROC/AUPRC of \(q^a,q^v,q^x\), and combined \(\psi\), for their corresponding injected corruption labels;
- clean macro-F1 loss relative to Raw GRU.

Never compare BRD abstention rate against another model's ordinary classification error.

## 14. Parameter and threshold protocol

Tune only on development data:

\[
\lambda_s\in\{0,0.5,1,2,4,8\},\qquad
\lambda_f\in\{0,0.25,0.5,1,2\},\qquad
\lambda_c\in\{0.25,0.5,0.75,1\}.
\]

Choose the configuration with minimum development AURC subject to:

\[
\operatorname{MacroF1}_{clean}^{BRD}
\ge
\operatorname{MacroF1}_{clean}^{Raw}-0.01.
\]

For every method, set decision thresholds on development data to matched target coverage of 90%, 80%, and 70%. Freeze parameters and thresholds before test evaluation.

## 15. Required experimental order

1. Download MELD data and verify that every annotation row maps to a raw clip.
2. Build the manifests and preserve official splits.
3. Extract state features and quality-only features separately.
4. Compute and visually inspect \(q^a,q^v,q^x,\psi\) without labels.
5. Train the clean causal GRU and validate chronological processing.
6. Run the categorical synthetic benchmark and theorem checks.
7. Generate development and test paired corruption copies.
8. Tune every method on development data only.
9. Run clean/stable, corrupted/stable, clean/changing, and corrupted/changing test results.
10. Run the external-quality, shuffled-quality, delayed-quality, and corruption-augmentation ablations.
11. Aggregate within dialogue, then run paired bootstrap over the 280 test dialogues with 10,000 resamples.
12. Write the paper only after all tables, manifests, and logs are reproducible.

## 16. Results package

The completed artifact must contain:

- immutable train/development/test manifests;
- feature and quality provenance logs;
- corruption manifests and random seeds;
- per-turn prediction log with `p_t`, `mu_t`, `v_t`, `emit_t`, quality components, corruption labels, and `change_eval`;
- clean-performance table;
- four-condition table;
- matched-coverage risk table;
- ablation table;
- synthetic mechanism figure;
- risk-coverage figure;
- update-suppression versus false-freeze trade-off figure;
- limitations section stating that scalar BRD cannot identify whether a corrupted-changing case reflects degradation or a genuine state change.

## 17. Minimality decision

The only imports from the KalmanNet/provenance discussions are independent quality provenance, bounded updates, factorial evaluation, OOD corruption tests, and causal-validity ablations. No physical Kalman filter, learned gain, covariance interpretation, or corruption-versus-change classifier is included.
