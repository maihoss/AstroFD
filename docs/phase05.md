# AstroFD — Phase 05: Hybrid detection and explainable alerts

Research prototype on the previously uploaded SMAP/MSL benchmark. Frozen LSTM and Transformer checkpoints from phases 03/04 are reused, not retrained. This phase tests whether causal score fusion and persistence reduce operator alert burden. The target of >90% event recall and <10% point FPR was NOT achieved.

## Reproduce
Install requirements.txt. Use the exact phase 01 processed and phase 03/04 results directories (extract previous archives as needed). From this directory:

```bash
python hybrid.py ../AstroFD_phase01/processed ../AstroFD_phase03/results ../AstroFD_phase04/results results
python -m unittest discover -s tests -v
python plot_results.py
```

The raw data and model checkpoints are not duplicated in this archive. `previous_comparison.csv` is the archived phase 04 comparison. Recomputed validation scores and saved test scores are aligned for every channel; validation thresholds are checked against previous runs; supporting alert windows are reconstructed and checked against saved scores. The entire test inference is not rerun here. Checkpoint SHA256 hashes are recorded.

## Methods
Each channel uses the same causal 16-sample window and training/validation/test split as earlier phases. For each model, set scale to max(validation score q99, 1e-8). Fusion is the equal-weight average of log1p(MSE/scale) across the two models. Compare three fixed rules: (1) raw fusion, validation q99; (2) third largest of the trailing five fusion scores, validation q99; (3) same persistence statistic, validation q99.5 (primary AstroFD Hybrid). Left pad with zeros; use strict score > threshold. The last rule requires three of the previous five (including current) fusion scores above its threshold. Thresholds are channel-specific and fixed during test, not online-adaptive. Test labels are used for evaluation only, not thresholds or priority. No point adjustment. The 16 constant channels use identical mean reconstruction fallbacks; agreement there is not independent evidence.

Priority: normal if no hybrid alert; high if an alert coincides with both individual models above their original validation thresholds on a nonconstant channel; warning otherwise. This is heuristic alert priority, not calibrated confidence, probability, physical fault severity or diagnosis. At onset, choose the window supporting the third-largest statistic. Calculate the equally weighted normalized squared residual per position (before the log transform); report the largest share and corresponding historical sample index. This is a local residual proxy, not a causal explanation, exact attribution of the log-fusion function, or physical root cause. End index, duration, and label overlap are retrospective fields, unavailable at alert onset. All indices are test sample indices, not UTC timestamps.

## Actual benchmark results
81 labeled channels, 508,340 evaluated points, 104 events; T-10 is scored but excluded from metrics. The hybrid detected 84/104 events (80.77%), point F1 40.14%, point FPR 16.49%, precision 31.95%, point recall 54.00%. Transformer F1 42.48%, event recall 92.31%, FPR 14.92%. Hybrid has 772 labeled-channel contiguous alerts versus 2,124 for Transformer; unmatched alert episodes 546 vs 1,676. This does not imply a reduction in false-positive points; hybrid FPR rises. Alarm precision is the fraction of alert episodes overlapping at least one labeled event, not point precision. There are 778 explanations including six alerts on unlabeled T-10; priority counts at onset: 151 high, 627 warning. Transformer remains the stronger point/event detection model on this benchmark, hybrid is an optional lower episode-count operating mode. No independent validation of operational workload or mission readiness. Conditional detected-event delay is not directly comparable on unequal event sets.

## Outputs
`results/comparison.csv` all eight configurations, pooled and per mission; `summary.csv` new variants; `channel_metrics.csv` counts by channel; `calibration.csv` validation parameters and rates; `alert_explanations.csv` per-episode evidence; `scores/*.npz` aligned scores, alert masks, priorities and labels for replay; `checkpoint_verification.csv` checkpoint hashes; `figures/` plots; test/run/verification logs. Six unit tests check causal persistence, isolated spike rejection, 3-of-5, symmetric fusion, zero scale floor and unadjusted evaluation.

## Limitations and next steps
Repeated use of the same benchmark, single seed and univariate model, upstream normalization possibly using test extrema, anonymized channels, no cross-channel context, no physical diagnosis. Channel-specific thresholds are fixed, not online adaptive. Priorities are heuristic and not confidence estimates. A separate holdout is needed for choosing an operational mode; these exploratory results are not a claim of novelty or deployment readiness. Next: offline mission dashboard with separate model choices, episode/point metrics and explicit replay labeling.

## References
- Hundman et al. (2018): https://ntrs.nasa.gov/citations/20210008188
- Telemanom: https://github.com/khundman/telemanom
- Herrmann et al. (2024): https://doi.org/10.1007/s12567-023-00529-5
