# Portfolio presentation

## Suggested CV bullet (only after personally reviewing and reproducing the work)
- Developed and benchmarked an AI-assisted spacecraft telemetry anomaly detection prototype using Python, PyTorch, statistical baselines, LSTM and Transformer autoencoders on the SMAP/MSL public benchmark; evaluated eight configurations across 81 labeled channels and built an interactive offline replay dashboard with alert attribution.
- Exploratory Transformer benchmark: 96/104 events detected (92.31% event recall), 42.48% point F1 and 14.92% point false-positive rate; hybrid mode reduced discrete alert episodes by 63.65% at the cost of increased point false positives and missed events.

## 90-second demo outline
1. Introduce the operational problem: anomalous spacecraft telemetry and the burden of false alarms.
2. Show the offline dashboard on P-2, select Transformer, reset and replay. Explain score versus validation threshold and the causal 16-sample window.
3. Switch to Hybrid and inspect an alert's residual evidence; clarify that residual attribution is not physical root-cause diagnosis.
4. Reveal retrospective labels, show the full benchmark comparison and explain the episode-count/FPR trade-off.
5. Close with limitations and the next research step: a genuinely independent holdout, command-aware inputs and calibrated thresholds.

## GitHub publishing checklist
Review code and results personally. Verify dataset and dependency licenses before posting derived data or weights; the private bundle intentionally includes these for reproducibility. Publish code and documentation first, then link to the original data source. Do not claim flight qualification or peer-reviewed publication. Do not claim solely personal implementation if AI assistance was material; describe your actual contribution honestly.
