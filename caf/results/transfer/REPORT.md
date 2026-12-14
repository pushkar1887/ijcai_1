# Which parts of published detectors help on Tennessee Eastman?

**Exploratory comparison, 15 December 2026.** The prototype improved average sensor-group isolation across matched false-alarm budgets. It failed at the low false-alarm target. At that budget, only one of 420 injections changed a miss to a correct first alarm. Do not claim reliable separation of process changes from sensor failures.

![Second block results](comparison.png)

## Run card

The [protocol](../../exp/transfer_protocol.md) was recorded before fitting in local commit `a909617`. Commit `1b03ca3` locked the candidate, controls and reference before assessing simulation indices 11–20. This is a separate exploratory study from Stage K. The official GDN and TranAD demo runs remain in [stage2](../stage2). Independent implementations here test selected mechanisms on the same task. No upstream code ran locally.

Train exclusively on fault-free training runs 1–40. Runs 41–45 provide reference score ranks, 46–50 select the smallest stable grid threshold meeting 0.005 alarms per group-hour. Run on the local RTX 4060, PyTorch 2.14.1+cu130. Each block contains 10 simulation indices × 21 conditions × two identical-across-method injections, giving 420 episodes. Development uses test indices 1–10. The second block uses 11–20. This block was held back from prototype design here. Prior project use may limit its independence. This experiment leaves 21–50 unused.

One decision every 12 minutes after a 20-sample window. Only 41 measured variables are eligible for blame, grouped into six plant units. Success means the first alarm in the true injected interval names the affected group alone. It does not require the exact transmitter. False alarms are counted on unmodified streams after process onset, totaling 48,000 group-hours per block. Each neural comparison averages seeds 0–2. These are repeated fits on the same episodes. The first and second passes share weights where intended and come from the same trained model.

The matched score averages nine test-curve budgets from 0.005 through 0.5. These thresholds describe trade-offs. They cannot be used as evidence of a deployable threshold. The clean-validation threshold is reported separately and was identical across blocks. An unmodified paired run is given the same episode times, intended group and random tie draws. A paired hit means that run also wins under the scoring rule, even if the alarm timestamps differ.

## What was transferred

| Source | Component implemented | Scope and changes |
|---|---|---|
| [Deng & Hooi, GDN](https://arxiv.org/abs/2106.06947) | Embedding cosine neighbors, masked attention, five-lag forecast and embedding-gated readout | 15 other nodes plus self, 64 features, per-node layer norm, ten epochs. Compare to a shared forecast network using each node alone. |
| [Tuli et al., TranAD](https://www.vldb.org/pvldb/vol15/p1201-tuli.pdf) | Two decoder passes, residual focus, ten samples including current point, training min/max and five epochs | Native PyTorch Transformer layers, weighted reconstruction losses. No adversarial or meta-learning claim. First-pass output is a diagnostic, not a separately optimized one-pass model. |
| [Dunia & Qin](https://doi.org/10.1016/S0967-0661(98)00027-6) | PCA reconstruction along a single measured coordinate | Reduction in squared prediction error, 90% variance retained. No full fault-direction library. |
| [Kullaa](https://www.sciencedirect.com/science/article/abs/pii/S0888327013002057) | Gaussian conditional prediction of each variable from its peers | Regularized precision matrix. No full GLR decision procedure. |

All eight initial methods use four-tick mean errors, training median and IQR, group maximum, then the common rank transform and reset CUSUM. Independent adaptations cannot establish performance of the upstream packages. The prior Stage K timing, attribution inputs and calibration splits differ. No direct ERASE comparison is valid from these tables.

## Results

| Method | Development ID | Second block ID | Second block fixed false alarms per group-hour |
|---|---:|---:|---:|
| Magnitude | 15.19% | 15.29% | 0.4948 |
| Last value | 16.75% | 16.14% | 0.2128 |
| PCA reconstruction | 15.71% | 15.24% | 1.4181 |
| Gaussian conditional | 16.08% | 16.67% | 1.0909 |
| Self-only forecast, frozen reference | 17.28% | 16.17% | 0.4948 |
| Graph forecast | 14.50% | 13.82% | 0.4441 |
| First pass | 14.81% | 14.38% | 1.2139 |
| Second pass | 14.79% | 14.60% | 1.0503 |
| Maximum of self and last-value errors | 17.51% | 16.49% | 0.5300 |
| Level, 20 ticks | 17.70% | 16.96% | 0.3947 |
| High movement only | 16.90% | 17.14% | 0.1909 |
| High or low movement | 22.80% | 25.11% | 0.2459 |
| Level and two-sided movement | 24.18% | 25.34% | 0.5424 |
| Same combination with peer subtraction | **32.01%** | **33.81%** | **0.1719** |

### What earned a place in the prototype

* Development magnitude isolated 32.06% of bias episodes, versus 8.99% for last value. Last value isolated 42.47% of precision-loss episodes versus 11.49% for magnitude. All eight missed most stuck episodes. Neither learned neighbor aggregation nor a second reconstruction pass added a consistent advantage.
* The [candidate](../../exp/transfer_candidate.py) measures average absolute standardized level and log mean absolute successive differences over 20 ticks. Both scores are scaled by their training medians and IQRs. Take the absolute movement departure to catch abnormal stillness as well as excess movement. Take the larger score, then subtract the median peak of the other five groups to discount plant-wide changes.
* On block two, two-sided movement raised stuck isolation from 6.09% to 48.93% but reduced precision-loss isolation from 43.91% to 36.79%. Adding level alone to two-sided movement gave only +0.24 percentage points overall (descriptive interval −1.67 to +2.20). Its necessity after peer subtraction remains untested.
* Peer subtraction added **8.47 points** over the identical combination without it (7.28 to 9.58). The full candidate gained **17.64 points** over the frozen reference (15.48 to 19.97). Both differences were positive for 10 of 10 simulation indices. Intervals use a paired 20,000-draw percentile bootstrap over ten indices, holding curve thresholds fixed. They exclude threshold-selection uncertainty and do not imply cross-plant generalization. The full gain also includes a change in temporal averaging.
* The full candidate isolated 41.95% of bias, 18.34% of drift, 45.19% of stuck and 29.77% of precision-loss episodes. Last-value error alone did better on precision loss at 44.88%. The synthetic stuck generator repeats an exact value. Results may change for noisy or intermittent failures.

### Why the method still fails

On the second block the prototype scored 33.81% overall. Unmodified runs earned 8.02% under the same rule. Only 25.87% of all episodes earned credit with injection and no credit without it. At the strictest budget, 6 episodes received credit, 5 of them on both versions. At the frozen threshold, 236 received credit and 55 of these also did so without injection. The fixed rate rose from 0.00413 on clean validation to 0.171875 after process changes, **34.375 times the target**. All 14 methods exceeded the target.

Post-hoc diagnosis found 333 of 335 false alarms in condition 14 occurred in the reactor group. Condition 11 had 328 of 330 there. A real simulated process disturbance can appear highly localized. Peer subtraction alone cannot resolve that ambiguity. These counts describe observed alarms and do not establish their physical cause.

**Next discriminating experiment.** On development data only, compare movement alone with and without peer subtraction, level alone with and without subtraction and the combination. Include no-injection controls and vary stuck faults away from perfect flatlines. Assess whether temporal prediction from independent measurements can reject the localized process changes without losing true sensor faults. Freeze the method and validation protocol before using additional runs. Carry the original ERASE and uncertainty-aware regression through this exact evaluator before claiming improvement over them. Reserve a separate domain for replication.

## Verification and files

* [Development table](dev/summary.csv), [second block table](check/summary.csv), [all budgets](check/budgets.csv), [paired differences](check/contrasts.csv), [paired hits](check/overlap.csv), [false alarm counts](check/false_alarms.csv).
* The first scoring attempt ran before all seed files existed. The completed run reused the already computed arrays and evaluated the remaining seeds. No targets, test rows or settings changed. The checker verifies all saved threshold selections, family means, paired hit rates and frozen-threshold consistency. The six transfer tests and five Stage K tests passed.
* From the repository root with the processed TEP files present, run the following in a fresh checkout. Model weights and scaled arrays are local caches under `data/proc/transfer`. Existing files are reused, so changed experiments require independent output paths.

```powershell
.\.venv\Scripts\python.exe -I caf/exp/transfer_tep.py dev
.\.venv\Scripts\python.exe -I caf/exp/transfer_candidate.py dev
.\.venv\Scripts\python.exe -I caf/exp/transfer_tep.py check
.\.venv\Scripts\python.exe -I caf/exp/transfer_candidate.py check
.\.venv\Scripts\python.exe -I caf/checks/verify_transfer.py
.\.venv\Scripts\python.exe -I caf/exp/transfer_diagnosis.py
.\.venv\Scripts\python.exe -I caf/exp/transfer_plot.py
.\.venv\Scripts\python.exe -I -m pytest -q caf/tests/test_transfer.py caf/tests/test_kill.py
```
