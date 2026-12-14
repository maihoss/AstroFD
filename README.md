# AstroFD | Spacecraft Telemetry Anomaly Detection

![Python](https://img.shields.io/badge/Python-3.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-ee4c2c) ![Status](https://img.shields.io/badge/status-research%20prototype-blue)

**AI-assisted aerospace engineering portfolio project by Mai Hossam.** AstroFD investigates anomaly detection and explainable alerting on the NASA SMAP/MSL Telemanom benchmark. It is an independent, offline research prototype, not a NASA product or flight-qualified system.

## Highlights

- 82 telemetry channels processed; 81 labeled channels evaluated, with 508,340 test samples and 104 anomaly intervals.
- Eight detection configurations: Z-score, Isolation Forest, PCA, LSTM AE, Transformer AE, and three fusion/persistence variants.
- Transformer detected 96 of 104 labeled intervals (92.31% event recall), with 42.48% point F1 and 14.92% point false-positive rate.
- Hybrid reduced discrete alert episodes from 2,124 to 772 (63.65%), but event recall fell to 80.77% and point FPR rose to 16.49%.

## Architecture

```mermaid
flowchart TD
    A[Recorded telemetry] --> B[Chronological split and scaling]
    B --> C[Trailing 16-sample windows]
    C --> D[Statistical and ML baselines]
    C --> E[LSTM autoencoder]
    C --> F[Transformer autoencoder]
    E --> G[Score fusion and persistence]
    F --> G
    D --> H[Evaluation and offline replay]
    E --> H
    F --> H
    G --> I[Residual attribution and alert priority]
    I --> H
```

## Benchmark results

| Configuration | Point F1 | Event recall | Point FPR |
|---|---:|---:|---:|
| Z-score | 33.57% | 67.31% | 14.62% |
| Isolation Forest | 19.72% | 63.46% | 11.49% |
| PCA | 31.93% | 84.62% | 17.19% |
| LSTM AE | 40.09% | 80.77% | 12.51% |
| Transformer AE | 42.48% | 92.31% | 14.92% |
| Fusion | 40.11% | 88.46% | 16.58% |
| Fusion + persistence | 40.08% | 83.65% | 16.71% |
| AstroFD Hybrid | 40.14% | 80.77% | 16.49% |

These are exploratory archived results, not independent holdout performance. The combined target (>90% event recall and <10% point FPR) was not achieved. See [full aggregate results](docs/results/benchmark_summary.csv), [technical report](docs/technical_report.md), and [validation notes](docs/validation.md).

## Repository layout

- `pipeline/`: preprocessing, model training, fusion, validation and dashboard generation.
- `dashboard/template.html`: offline replay UI template; not a standalone demo before building.
- `tests/`: unit tests.
- `docs/`: methodology, report, historical phase notes, aggregate results.

## Reproduce locally

Use Python 3.13 (the archived experiments used 3.13.5). Install dependencies with `python -m pip install -r requirements.txt`. For PyTorch installation options see [the official selector](https://pytorch.org/get-started/locally/).

Obtain the original archive from [Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) and review its terms. The expected archive contains `labeled_anomalies.csv` and train/test NPY files. From the repository root, run:

```bash
python pipeline/preprocess.py /path/to/archive.zip data/processed
python pipeline/baselines.py data/processed results/phase02
python pipeline/lstm_autoencoder.py data/processed results/phase03
python pipeline/transformer_autoencoder.py data/processed results/phase04
```

The original hybrid implementation uses an archived comparison CSV. Before combining new runs, regenerate it from the three new summary files (see command below):

```bash
python -c "import pandas as pd; pd.concat([pd.read_csv('results/phase'+p+'/summary.csv') for p in ('02','03','04')],ignore_index=True).to_csv('pipeline/previous_comparison.csv',index=False)"
python pipeline/hybrid.py data/processed results/phase03 results/phase04 results/phase05
python pipeline/build_dashboard.py
```

Open `dashboard/AstroFD_Mission_Control.html` in a modern browser to replay recorded data, select models, inspect alert evidence and export CSV. If local file restrictions apply, use `python -m http.server 8000 --directory dashboard` and visit `http://localhost:8000/AstroFD_Mission_Control.html`. This is offline replay, not live inference.

Run tests from the root with `PYTHONPATH=pipeline python -m unittest discover -s tests -v` (PowerShell: set `$env:PYTHONPATH = "pipeline"` first, then run the Python command). For generated data and checkpoints, `python pipeline/validate_final.py` checks consistency. Results can differ across hardware and library versions; archived verification evidence is summarized in [validation notes](docs/validation.md).

## Limitations

Single-seed, per-channel univariate models; 16 constant-channel fallbacks; no command context, independent holdout or physical root-cause diagnosis. Upstream normalization may use test extrema. Repeated test-set comparisons are exploratory. A threshold tie in channel G-3 makes Hybrid results sensitive to floating-point reduction order. Alert priority is heuristic, not a calibrated probability. The prototype is not safety certified.

## Data and licensing

Raw/processed telemetry, per-sample results, checkpoints and the generated data-bearing dashboard are deliberately omitted from this source distribution pending redistribution-rights review. Obtain data from the original provider. No open-source license has been selected for this project; third-party assets retain their own terms.

## References

- [Hundman et al. (2018), Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding](https://arxiv.org/abs/1802.04431)
- [Telemanom repository](https://github.com/khundman/telemanom)
- [Vaswani et al. (2017), Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html)
