# AstroFD — Phase 03: LSTM autoencoder
Independent engineering portfolio prototype using the public SMAP/MSL Telemanom benchmark; not a NASA product or flight-qualified system.

## Reproduce
Use Python 3.13.5 (tested), install `pip install -r requirements.txt`, and use the Phase 01 processed directory or regenerate it with `python preprocess.py /path/to/archive.zip processed`. Raw/processed datasets are not included. Run:
```sh
python lstm_autoencoder.py processed results
python plot_results.py results baseline_summary.csv
python -m unittest discover -s tests -v
```
For this CPU run set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. Torch uses one thread, deterministic algorithms and seed 42; exact floating point results may vary across platforms.

## Model and protocol
- Per-channel, column-0 telemetry only; command context omitted. Each split is independently windowed with trailing 16-sample windows; score assigned to the last sample, first 15 samples excluded. No future samples, pretrained models, or test labels for calibration. Channel scalers fit on the chronological first 80% of original training data; remaining 20% validation; original test separate.
- LSTM encoder (12 hidden units), linear bottleneck (4), repeated latent-vector input to LSTM decoder (12), linear output. MSE over all 16 reconstructed samples. Adam, learning rate 0.003, gradient clipping 1, batch 256, fixed 8 epochs. Model sizes and epochs are engineering starting choices, not optimized. 66 trained neural networks; 16 exactly constant training channels use deterministic mean-window reconstruction instead. The reported system is thus an LSTM-plus-constant-fallback hybrid, not 82 trained LSTMs.
- Threshold per channel is validation 99th percentile; alert strictly above threshold. Ties may reduce validation alert rate; validation normality assumed. Upstream normalization of public benchmark reportedly uses test-set min/max, a known dataset limitation; not a fully leakage-free raw-data experiment.
- 82 channels scored, 81 evaluated (T-10 unlabeled); 508,340 labeled points, 104 contiguous labeled events after overlap union. Point metrics micro-aggregated, no point adjustment. Event recall counts each labeled interval with at least one overlapping prediction; alarm precision counts predicted contiguous intervals with any overlap (not one-to-one). Mean delay measured only for detected events in sample units, not seconds. Channels not presumed synchronized.

## Measured results (overall)
| Model | Precision | Recall | Point F1 | Event recall | Point FPR |
|---|---:|---:|---:|---:|---:|
| Z-score | 28.54% | 40.75% | 33.57% | 67.31% | 14.62% |
| Isolation Forest | 19.73% | 19.71% | 19.72% | 63.46% | 11.49% |
| PCA | 25.83% | 41.78% | 31.93% | 84.62% | 17.19% |
| LSTM AE + fallback | 34.98% | 46.94% | 40.09% | 80.77% | 12.51% |
LSTM system detects 84/104 events, four fewer than PCA; improves F1 by 6.51 percentage points over Z-score, reduces FPR by 2.11 points. Alarm precision 20.67%, so false alarm burden remains high; mean detected delay 86.21 samples. Median training MSE across 66 networks declines from 1.0017 to 0.4738; this is not proof of generalization. SMAP F1 44.55%, MSL F1 19.65%. Five unit tests passed. No flight validation, independent holdout, multivariate sensor fusion, real-time latency test, or physical fault diagnosis. Earlier test results were already observed, so this is an exploratory same-benchmark comparison, not independent confirmation; future model selection requires an untouched holdout. No direct numerical comparison with the original paper because evaluation and architecture differ.

## Outputs
`results/models/` 66 learned checkpoints and 16 constant fallback checkpoints; `scores/` all 82 channel arrays; `summary.csv`, `comparison.csv`, `channel_metrics.csv`, `thresholds.csv`, `training_loss.csv`, `run_metadata.json`, `run.log`, `test.log`, `figures/`. Scores contain benchmark-derived values. P-2 is an illustrative example, not representative of aggregate performance. `baseline_summary.csv` is the previous phase's measured comparison.

## References
- Hundman et al. (2018), https://arxiv.org/abs/1802.04431
- https://github.com/khundman/telemanom
- https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html
