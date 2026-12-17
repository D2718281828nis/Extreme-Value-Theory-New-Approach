# § 3.16 baseline comparison: does the POT/GPD threshold improve detection at a comparable false-alarm rate?

Section 3.16 (p. 142, v35) states that comparing the method with a naive MAD threshold and cumulative sums on the three systems "was not done". This document describes that comparison. It was developed in the dissertation core (`dissertation-calculations`, R1), copied here unchanged, and re-run in this repository with results identical to R1. Code: `src/baseline_comparison.py` (protocol and detectors) and `src/baseline_report.py` (tables). Tests: `tests/test_baselines.py`. Reference output: `reference_results/baselines/` (`report.md`, one JSON per system, `aviation_per_engine.csv`, `protocol.json`).

## Reproduction

```bash
OMP_NUM_THREADS=1 python src/baseline_comparison.py --out results/baselines
pytest -q tests/test_baselines.py
```

The run takes about 35 s on an Apple-silicon laptop and needs the same data as the three applications (`scripts/fetch_data.py`). It is deterministic: two runs give identical JSON and CSV outputs. The comparison does not change any existing result. As a reference, the script re-runs the published EVT configuration through the pipeline functions themselves (`brain_seeg_pipeline.detection`, `aviation_cmapss_pipeline.detect_engine`, `finance_sp500_pipeline.detect_market`) and checks it against `reference_results`. It matches on all three systems.

## Protocol (fixed in code and written to `protocol.json` before any data are read)

**Score.** Each system uses the anomaly score that its application pipeline already uses:

- sEEG: Mahalanobis distance of the 1–67 Hz band log-power.
- C-MAPSS: Mahalanobis distance of the 14 sensors.
- S&P 500: the daily market loss.

**Detectors.** Every threshold is estimated on the background period only.

| Detector | Threshold or statistic | Tuning knob | Alarm rule |
|---|---|---|---|
| POT/GPD | `common.pot_threshold`; u_q as published (0.8, 0.8, 0.9) | tail probability p = 1 − γ | r exceedances in a row |
| Empirical quantile | quantile 1 − p | p; at p = 0 the threshold is the background maximum | r exceedances in a row |
| Median + k·MAD | median + k·1.4826·MAD | k | r exceedances in a row |
| One-sided CUSUM | S_t = max(0, S_{t−1} + z_t − 0.5), z = (x − median)/(1.4826·MAD) | h | alarm at S_t ≥ h, then reset to 0 |

The three threshold detectors share the published r (3, 3, 1), so they differ only in how the threshold is estimated.

**Emission time.** An alarm counts from the moment it is actually emitted: the r-th exceedance, or the moment the CUSUM crosses h. `common.detect` reports the start of the run instead.

**Alarm counting.** False and early alarms are counted as episodes: alarms no more than D apart are chained into one episode (D = 60 s, 10 cycles, 0 days). A detection is the first alarm inside the event window, whether or not it was merged into an episode.

**Periods.** All periods are fixed in time units, never relative to the event onset. Chronological order is kept.

| System | Background (score + thresholds) | Normal calibration | Held-out |
|---|---|---|---|
| sEEG | 0–3600 s | 3600–7200 s | 7200–10550 s |
| C-MAPSS FD001 | cycles 1–30 of each engine | cycles 31–60 of the 50 calibration engines | the other 50 engines; then the two halves swap (2-fold cross-fitting by engine, seed 2026) |
| S&P 500 | days 0–249 (2013-02-11 – 2014-02-06) | days 250–499 (to 2015-02-04) | days 500+ (2015-02-05 – 2018-02-07, the published test period) |

**Event matching.**

- **sEEG.**
  - Detection: an alarm emitted in [onset − 60 s, 10452 s], where onset is the physician's annotation at 10396.445 s and 10452 s is the published end of the seizure interval. Delay = emission time − onset.
  - Early alarms: alarm episodes in [onset − 300 s, onset − 60 s).
  - False alarms: alarm episodes in [7200 s, onset − 300 s), 0.80 h of held-out normal data. Postictal alarms are not counted.
- **C-MAPSS.**
  - False alarms: alarm episodes in cycles 31–60, per 1000 healthy engine-cycles.
  - Detection: the first alarm emitted at cycle 61 or later. Lead = life − emission cycle.
  - Missed: no alarm before failure.
  - Early: the first alarm comes with RUL > 125, outside the usual piecewise-linear degradation zone.
- **S&P 500.** No event-level metrics are computed. The report gives held-out alarms and episode counts when alarms within 1, 5, 10, 20 and 40 days are merged.

**False-alarm budget.** The target rates are fixed in advance:

- sEEG: 0.2 per hour.
- C-MAPSS: 1 per 1000 healthy cycles.
- S&P 500: 0.002 per day, the published nominal 1 − γ.

The calibration data may allow at most floor(budget × exposure) alarms. Each detector takes the most sensitive setting that stays within that count, walking from the most conservative setting until the first violation.

- *Target too low to resolve.* If budget × exposure < 1, the calibration data cannot tell the target from zero. The smallest resolvable rate, 1 / exposure, is used instead. This happens for sEEG (1 per hour instead of 0.2) and S&P 500 (1 per 250 days instead of 0.5).
- *Budget out of reach.* If even the most conservative setting exceeds the budget, that setting is used and the run is flagged.

Settings are frozen before the held-out data are scored. Achieved false-alarm rates come with exact Poisson 95% intervals. C-MAPSS also has engine-bootstrap intervals (2000 resamples) and paired POT-minus-baseline differences.

**Secondary analyses.**

1. *Nominal settings, no calibration.* p = 1 − γ as published; k = Φ⁻¹(1 − p) for MAD; h = 5 for CUSUM. This isolates the effect of GPD extrapolation alone.
2. *C-MAPSS operating curve.* Descriptive only, computed on held-out data, so these are not valid operating points.
3. *Post-hoc C-MAPSS fallback.* Added after seeing the primary result. When the budget is out of reach, use the setting with the fewest calibration alarms instead of the most conservative grid point.

**"Same cutoff" flag.** Two detectors are flagged as having effectively the same cutoff when the median relative threshold difference is below 1 %, or when their held-out alarms are identical.

## Missing data and labels

- **sEEG.**
  - One recording with a single seizure, so the delay is one case observation.
  - Development and evaluation are contiguous blocks of the same recording. No other recording or seizure-free day is available, so evaluation cannot be independent at the patient or recording level.
  - "Normal" means no annotation. The end of the seizure (10452 s) was estimated from the data, not annotated.
- **C-MAPSS.**
  - There are no degradation-onset labels, so "healthy" for cycles 31–60 is an assumption.
  - Only the training trajectories, `train_FD001`, are used. `test_FD001` and `RUL_FD001` are not in the data folder and are not needed for run-to-failure lead time.
- **S&P 500.** There are no independently defined event dates. The episodes in the finance application come from the detector itself, so they cannot serve as ground truth. Event-level detection, delay and miss metrics are therefore not reported.

## Results (reference run, 18.12.2026)

The full tables are in `reference_results/baselines/report.md`. FA = false alarms.

### C-MAPSS FD001

All 100 engines are held out once. Healthy exposure is 1500 cycles per calibration half and 3000 cycles held out.

| Detector | Budget met on calibration? | Held-out FA / 1000 cycles [95% CI] | Missed | Median lead, cycles [95% CI] |
|---|---|---|---|---|
| POT/GPD | no (most conservative p) | 2.33 [0.94, 4.81] | 13/100 | 86 [74, 102] |
| Empirical quantile | no (threshold = background max) | 2.67 [1.15, 5.25] | 0/100 | 92.5 [80, 101.5] |
| Median + k·MAD | yes | 1.33 [0.36, 3.41] | 0/100 | 86.5 [75, 95] |
| One-sided CUSUM | yes | 1.67 [0.54, 3.89] | 0/100 | 103 [95.5, 109] |

- Paired difference, POT minus CUSUM: median lead −17 cycles [−26, −4].
- With the post-hoc fallback, POT has 0 misses, 3.33 FA / 1000 cycles and a median lead of 90 cycles.
- In the descriptive operating curve, only MAD and CUSUM reach ≤ 2 FA / 1000 cycles. At ≤ 5 FA / 1000 cycles the median leads are 97.5 (POT), 95.5 (quantile), 99.5 (MAD) and 109.5 (CUSUM).
- **Why POT and the quantile cannot meet the budget.** 86 of 100 engines have a bounded GPD fit (ξ < 0, median ξ = −1.59 from 6 exceedances), so the POT threshold cannot rise above its finite endpoint. Meanwhile 12.8 % of healthy cycles 31–60 already exceed the in-sample background maximum.
- Quantile and MAD give different per-engine cutoffs (median relative difference 10.6 %).

### sEEG

- The target of 0.2 FA / h cannot be resolved with 1 h of calibration data, so 1 / h was used.
- After calibration, POT, the empirical quantile and MAD give **effectively the same cutoff**: 14.10–14.11, with identical alarms.
- The seizure was detected 23.6 s after the annotated onset, with no held-out false alarms (0 / h, 95 % upper bound 4.6 / h) and no early alarms.
- CUSUM detected the seizure after 41.6 s, also with no false alarms.
- The published configuration (threshold 17.16) gives 42.6 s counted from emission (39.6 s counted from the start of the run, as in § 7.2).

### S&P 500

- After calibration, the three threshold detectors give **effectively the same cutoff** and identical held-out alarms: 10 alarms in 758 days, i.e. 3.3 per 250 days [1.6, 6.1]. The calibration budget was 1 per 250 days.
- Clustering reduces the 10 alarms to 8 episodes at gaps ≤ 5 days, 7 at ≤ 10 days and 5 at ≤ 20 and ≤ 40 days.
- CUSUM: 9 alarms, 5 episodes at ≤ 20 days.
- With the nominal published level and the 250-day background, POT gives 3 alarms (2015-08-24, 2016-06-24, 2018-02-05).

### Paragraph for the dissertation (English)

> The POT/GPD threshold was compared with an empirical upper quantile and a median-plus-MAD threshold (both with the same r-in-a-row alarm rule) and with a one-sided CUSUM, all on the same anomaly score of each system. Each detector was tuned on normal calibration data to the same prespecified false-alarm budget and frozen before held-out evaluation. On C-MAPSS FD001 (100 engines, engine-level two-fold cross-fitting), the POT and quantile thresholds could not meet the budget of one false alarm per 1000 healthy cycles. With 30 background cycles both are capped near the background maximum: 86 of 100 GPD fits had ξ < 0, and 12.8 % of healthy cycles already exceeded that maximum. The MAD and CUSUM rules met the budget (1.3 and 1.7 false alarms per 1000 held-out cycles) and missed no failure. CUSUM gave the longest median lead time (103 cycles versus 86 for POT; paired difference −17 cycles, 95 % CI −26 to −4). On the stereo-EEG recording, calibration made the three threshold rules coincide. They detected the single seizure 23.6 s after the annotated onset (CUSUM after 41.6 s), with no false alarm in 0.8 h of held-out normal data; this is one case, not an estimate of performance. For the S&P 500 no independently defined event dates are available, and the three threshold rules produced identical held-out alarms (10 in 758 trading days). At a comparable false-alarm rate, the POT/GPD threshold did not shorten detection delay or reduce misses on any of the three systems.
