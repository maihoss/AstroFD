# AstroFD — Phase 02: Statistical and ML Baselines
Independent portfolio prototype using the public NASA SMAP/MSL Telemanom benchmark. Not a NASA product or flight-qualified system.

## Reproduce
Python 3.13.5 used for this run. Install `pip install -r requirements.txt`. Use the original `archive.zip` from Kaggle (not bundled) or Phase 01 processed directory:
```
python preprocess.py /path/to/archive.zip processed
python baselines.py processed results
python plot_results.py results
python -m unittest discover -s tests -v
```
On Linux, set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 for this run configuration. No pretrained NASA models were used. Raw and processed data are omitted from this package; the score files contain benchmark-derived values.

## Protocol
- Per-channel models. Column 0 is the measured telemetry; other columns are encoded command context, not independent sensors. This first baseline intentionally omits command features.
- Phase 01 chronological 80/20 train/validation split; scaler fit only on training. Test split separate. Dataset upstream normalization uses test-set min/max (known benchmark limitation; not a fully leakage-free raw-data experiment).
- Independent causal trailing 16-sample windows per split; first 15 samples omitted for all models, including Z-score. Prediction assigned to last window sample. No future samples or label-based point adjustment.
- Z-score = absolute training-standardized current value (unit-scale fallback for constant training). Isolation Forest uses 64 trees, max 256 training windows, seed 42. PCA uses four components and mean squared window reconstruction error; for 16 constant training channels, use rank-zero mean reconstruction rather than arbitrary PCA directions.
- Threshold = 99th percentile of validation scores, alert strictly above threshold. Ties may lower validation alert rate; validation normality is assumed, and test false-alarm rates are not controlled at 1%. No parameter selected using test labels. Parameters are engineering starting choices, not optimized.
- 82 channels scored, 81 evaluated; T-10 has no labels. 508,340 evaluated samples; 104 contiguous labeled events after overlap union. Channels are not assumed synchronized.
- Point metrics are micro-aggregated across channels; AP is mean of per-channel AP. Event recall = labeled contiguous events with at least one overlapping alarm / all events. Alarm precision = contiguous predicted alarm runs with any overlap / all alarm runs (not one-to-one matching). Detection delay is mean first hit offset within detected events only, in samples, not seconds. No guarantee of physical fault diagnosis. Metrics not directly comparable to papers using different event matching or point adjustment.

## Results
| Model | Point F1 | Event recall | Point false positive rate |
|---|---:|---:|---:|
| Z-score | 33.57% | 67.31% | 14.62% |
| Isolation Forest | 19.72% | 63.46% | 11.49% |
| PCA | 31.93% | 84.62% | 17.19% |
PCA detects 88/104 events; Z-score has highest point F1. All models have substantial false alarms. Stronger temporal/context models and better calibration are future work. Four unit tests passed; no flight or real-time latency validation. P-2 visualization is illustrative, not representative of aggregate performance.

## Outputs
`results/summary.csv` overall/mission metrics; `channel_metrics.csv` per-channel counts and AP; `thresholds.csv` calibration details; `scores/*.npz` sample indices, telemetry, labels, scores, thresholds and alerts; `run_metadata.json`, `run.log`, `test.log`; `figures/` plots. Use the fixed protocol for future model comparison. Test results are now observed, so further model selection on this same split is exploratory; a fresh holdout is required for independent final validation.

## References
- Hundman et al. (2018), https://arxiv.org/abs/1802.04431
- Dataset and format: https://github.com/khundman/telemanom
- https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html
- https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
