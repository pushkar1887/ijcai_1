# Injected versus native: what is real in each dataset and what we added

Built 2026-12-19 from `caf/results/x00/data_report.txt`, `caf/data/inject.py` and the registered designs in `IJCAI27_PLAN.md` (X3, X4, X6-v0/v1, X7, X8, X9, X10, X14, Stage K, exploratory TEP). No loader was re-run; every count is quoted from those files. A cell marked "not measured" has no number in the repo yet.

**Definitions.**
- **Native**: present in the recording or simulator output as downloaded. This includes real state changes (activity, sleep stage, process fault, alarm truth) and real artifacts nobody put there on purpose.
- **Injected**: produced by `caf/data/inject.py` or by an experiment script after loading. The signal underneath is real, the fault is ours.
- **Fully synthetic**: the signal itself is generated (D0 and the TEP plant simulator).

## 1. Per dataset: what the data gives us for free

| Dataset | Signal | Native changes (the thing to track) | Native corruption | Native size used | Per-sensor fault labels? |
|---|---|---|---|---|---|
| D0 synthetic (`caf/synth.py`) | Fully synthetic | Markov switches, rate `rho` | None; all bursts are generated (70% mimic a wrong class, 30% pure noise) | n x T set per scenario | Yes, exact (`c` indicator) |
| PAMAP2 | Real | 12 protocol activities; 107 transitions over 8 subjects | Packet dropouts: NaN in 0.06-0.67% of samples per IMU (hand 0.21-0.67%, chest 0.06-0.32%, ankle 0.21-0.55%) | 8 subjects (101-108), 7.96 h, 22,362 windows; subject 109 excluded (1 of 12 activities) | No |
| CinC 2015 | Real | Alarm truth: 294 true, 456 false (39.2% true) | Real artifacts and lead-off inside the false alarms, but alarm-level labels only | 750 labelled records, 250 Hz, 300 or 330 s each | No (header comment holds alarm type and truth only) |
| TEP (Rieth 2017) | Simulator output | 20 process faults plus normal; documented onset sample 20 (train) and 160 (test) | None: no missing data, no sensor faults | 50 runs per fault (21 states x 50 = 1,050 runs per split) | Not applicable; no sensor faults exist |
| Sleep-EDF-20 | Real | 5 stages: W 8,284, N1 2,804, N2 17,799, N3 5,703, REM 7,717 epochs | 61 real movement epochs (0.15%), forming 57 runs (53 single, 4 pairs) | 39 nights, 20 subjects | Movement epochs only |
| NSTDB | Real noise | None | The noise itself: `em`, `ma`, `bw` | 3 noise recordings used as a bank | Not applicable |
| PPG-DaLiA (X14) | Real | Heart rate from ECG; activity labels | Wrist motion artifact | 15 subjects (Actions runner only) | No; the "clean" label is derived (|reading - HR| <= 10 bpm) |

## 2. Per experiment: what is injected

| Experiment | Dataset | Native part of the test | Injected part of the test | Injected amount |
|---|---|---|---|---|
| Synthetic (X2, X1) | D0 | Nothing | Everything | By scenario |
| X3 main 2x2 | PAMAP2 | Activity transitions; 0.06-0.67% natural dropouts (erasure path only) | 7 families (mimic, stuck, drift, gain, rotation, saturation, spikes), one IMU at a time, bursts of 10-120 s, about 20% coverage, half starting within +/-10 s of a true transition | 10 random schedules per subject |
| X4 PAMAP2 half | PAMAP2 | Transitions | Set A (supervised training) and set B (unseen) fault families | 10 schedules per subject |
| X4 CinC half | CinC | Records, alarm truth | Set A: mimic (own 0-20 s replayed), stuck, spikes. Set B: NSTDB `em`/`ma`/`bw` at 0 dB, lead-off (5% amplitude noise), saturation, gain. One role faulted for 70-90 s inside a 30-90 s segment | 9 injected streams per record x 750 records |
| X6 ICU alarms | CinC | Alarm truth, real beat timing, real ECG-to-pulse lag, 220 two-pulse and 530 one-pulse records | Isolation test only: one role faulted 70-90 s. The detection test (keep or suppress the alarm) uses no injection | Per X6-v1 |
| X7 physical vs task parity | PAMAP2 | Cadence structure | Mimic episodes of 60 s on one IMU | 3 schedules x 8 episodes x 8 subjects = 192 episodes, 23.9 clean IMU-hours |
| X8 TEP | TEP | **All 20 process faults, with honest gauges (the false-blame test)** | One broken gauge per episode (bias, drift, stuck, precision, via `draw_fault`) on top of a real plant state | 500 episodes over 250 test runs |
| X9 Sleep-EDF | Sleep-EDF | 61 natural movement epochs; stage labels | Channel-local faults (electrode pop, flatline, sweat/baseline wander 0.1-0.5 Hz, EMG burst); all-channel replacement by a clean epoch from another time; the 61 real movement epochs **transplanted** into all channels or one channel | Per X9 design |
| X10 delay law | PAMAP2, CinC, TEP, Sleep-EDF | The clean evidence rate per step | Lag mimic: the channel's own signal from a later time (PAMAP2 60 s, TEP 4 h, Sleep-EDF 20 epochs, CinC 3 s beat shift) | 4 datasets, 12 + 3 channels |
| X11-X13 | PAMAP2, CinC | As X3 and X6 | Same schedules as X3 and X6; X13 adds inter-sensor clock jitter of 50-200 ms | Re-uses X3 / X6 schedules |
| X14 | PPG-DaLiA | **Wrist motion artifact and heart rate, both real** | None | 15 subjects, leave-one-subject-out |
| Stage K | PAMAP2, TEP | Unseen activities and unseen process faults (the "real change never seen in training" cell) | PAMAP2: 7 families, 10 faulted copies per test stream. TEP: 2 schedules per run (bias, drift, stuck, precision) | PAMAP2 8 x 3 x 3 = 72 fits; TEP 250 runs |
| Exploratory TEP comparison | TEP | Process faults | Injected episodes | 210 simulations and 420 episodes per block, two blocks |
| Stage 2 (TranAD, GDN) | SMD machine-1-1, MSL C-1 | Fully native, no injection | None | One SMD machine, one MSL channel |

## 3. Reading the two tables together

1. **The native-corruption cells are nearly empty.** PAMAP2 natural dropouts are at most 0.67% of samples and are erasures, so they test the known-erasure path only. Sleep-EDF has 61 native movement epochs. CinC has real artifacts but no per-segment label saying which sensor failed. Only X14 has native corruption at scale, and it is a stretch task with no injection.
2. **Corrupted-and-changing is constructed.** In X3 and Stage K, half the injected bursts are scheduled within +/-10 s of a real transition. The plan has no measurement of how often a native dropout, artifact or movement epoch coincides with a native transition (not measured).
3. **Where native and injected coincide in a useful way.**
   - **TEP process faults with honest gauges** are native and unlabelled by us, so false blame there is a clean native measurement (X8: 0.0001 vs 0.5 per group-hour for PCA).
   - **CinC alarm truth** is native and expert-labelled, so keep/suppress is a native test.
   - **The 61 Sleep-EDF movement epochs** are native, but X9 mostly uses them transplanted.
4. **A detector can learn the injector.** X4 shows the supervised detector beating the label-free check on set A and, with a caveat registered in the plan, even on set B (log mean |diff| rises for set-A spikes and set-B noise bursts). Anything trained on `inject.py` families is at risk of fitting injector signatures, not sensor failure.

## 4. Suggested wording for the datasets section

> Signals are recorded (PAMAP2, CinC 2015, Sleep-EDF-20, PPG-DaLiA) or simulated (Tennessee Eastman). Real state changes (activity, alarm truth, sleep stage, process fault) are native. Natural sensor corruption is rare: PAMAP2 dropouts are at most 0.67% of samples, Sleep-EDF has 61 movement epochs (0.15%), and CinC provides alarm-level labels only. Sensor faults used for isolation are therefore injected (families in Table X) and the corrupted-and-changing condition is scheduled, not observed. Results on native-only cells are reported separately: TEP false blame under process faults, CinC keep/suppress, and the 61 natural movement epochs.
