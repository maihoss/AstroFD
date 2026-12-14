# AstroFD: Offline Spacecraft Telemetry Anomaly Detection and Explainable Alerting

**Technical report | v1.0 | December 2026**  
Portfolio project: Mai Hossam. AI-assisted engineering prototype; not peer reviewed or flight-qualified.

## Abstract
Eight statistical, machine-learning, neural and fusion configurations were evaluated on the public NASA SMAP/MSL Telemanom benchmark using a fixed chronological split and causal 16-sample windows. The 81 labeled channels provide 508,340 evaluated samples and 104 contiguous recorded anomaly intervals. The Transformer autoencoder attained 42.48% point F1 and 92.31% event recall, with 14.92% point false-positive rate (FPR). A hybrid persistence rule reduced discrete alert episodes from 2,124 to 772, but its event recall fell to 80.77% and FPR rose to 16.49%. These results illustrate a detection-versus-alert-fragmentation trade-off rather than superiority of fusion. The software includes an offline dashboard, archived experiments, checkpoints, explanatory residual evidence and reproducibility tests. Independent validation and physical fault diagnosis remain out of scope.

## Method
The supplied benchmark contains 82 channels. T-10 is unlabeled and scored but not evaluated. The original training split is separated chronologically 80/20; standardization is fitted only on the first part. Only column 0 is used as measured telemetry; command context is omitted. Each model receives a trailing 16-sample window, and the first 15 samples of each split are excluded. Labels are unioned across overlapping inclusive intervals. Test labels are not used for threshold fitting. Upstream benchmark normalization may use test extrema, which limits claims about leakage-free raw telemetry.

Baselines: absolute Z-score, Isolation Forest (64 trees, up to 256 training samples), PCA (four components). LSTM autoencoder uses hidden dimension 12, latent dimension 4. Transformer autoencoder uses embedding dimension 8, two heads and latent dimension 4. Both use Adam, learning rate 0.003, eight epochs, batch size 256, seed 42, MSE loss. Sixteen constant training channels use mean reconstruction fallback. The neural score is mean squared reconstruction error per window. Thresholds are the 99th percentile of validation scores, with a strict greater-than comparison.

Fusion: equal-weight average of log(1 + score / max(validation q99, 1e-8)) for the two neural models. Compare q99 fusion, trailing 3-of-5 persistence with q99, and primary Hybrid using q99.5. All thresholds are fixed during test. Priority is a heuristic based on model agreement, not calibrated confidence. Residual attribution uses the largest normalized per-position squared residual in the supporting window; it does not establish causal or physical failure mechanisms.

## Evaluation
Point precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN); FPR = FP/(FP+TN). Counts are pooled across labeled channels. Event recall is the fraction of contiguous labeled intervals with at least one predicted positive. An alert episode is a contiguous predicted-positive run; unmatched episodes have no overlap with labels. No point adjustment or one-to-one event matching is used. Indices are samples, not clock timestamps. Conditional detected-event delay is not directly comparable across unequal detected-event sets.

## Results
See `docs/results/benchmark_summary.csv` for all eight configurations and mission-level breakdowns. Transformer is the strongest point/event model among these exploratory configurations. Hybrid yields fewer alert episodes, not fewer false-positive points. The proposed simultaneous target (>90% event recall, <10% FPR) was not achieved. MSL is especially challenging: Transformer point F1 21.32% versus 46.34% for SMAP. No independent holdout has been used; repeated comparisons on the same test split must be treated as exploratory.

## Software and verification
Dashboard: offline replay with eight model choices, mission and channel selection, alert evidence, optional retrospective labels, and visible-prefix CSV export. No live feed. Historical model files and all evaluation outputs are preserved. Refer to `docs/validation.md` for a summary of the archived audit, unit tests, baseline refit, numerical sensitivity and browser test status. Threshold ties on nearly constant scores can be sensitive to floating-point reduction order; preserve the exact scoring and calibration path and treat this as a numerical robustness limitation.

## Limitations and follow-up
No cross-channel time synchronization, command context, independent validation, multiple-seed experiments, physical fault diagnosis, calibrated confidence or safety certification. Future work: a separately acquired holdout, command-aware context, robust tolerance/quantile policy, cross-seed uncertainty and operational evaluation. Do not infer a spacecraft's actual health from the benchmark classifications.

## References
1. K. Hundman et al., “Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding,” 2018. https://arxiv.org/abs/1802.04431
2. Telemanom benchmark repository: https://github.com/khundman/telemanom
3. A. Vaswani et al., “Attention Is All You Need,” 2017. https://arxiv.org/abs/1706.03762
4. PyTorch documentation: https://pytorch.org/docs/stable/index.html
