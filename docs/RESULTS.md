# DriftMER V1 results

All values below come from independent single-model seeds 1111/1112/1113. No prediction or logit ensemble is used.

## IEMOCAP accuracy (%)

| Dataset | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IEMOCAP4 | 79.41 | 78.78 | 78.43 | 77.61 | 76.44 | 75.48 | 75.25 | 74.35 | 72.89 | 72.59 |
| IEMOCAP6 | 62.52 | 61.61 | 61.46 | 60.55 | 59.63 | 58.35 | 58.64 | 56.83 | 55.79 | 56.11 |

## MELD

| Missing rate | Accuracy | Weighted F1 | Macro F1 |
|---:|---:|---:|---:|
| 0.0 | 57.27±1.86 | 57.33±1.31 | 39.74±0.73 |
| 0.5 | 44.76±0.75 | 46.35±0.46 | 31.45±0.50 |
| 0.7 | 40.64±0.51 | 42.53±0.30 | 28.56±0.30 |
| 0.9 | 38.69±0.72 | 40.69±0.47 | 27.22±0.19 |

Complete machine-readable seed rows, standard deviations, ablations, and efficiency results are committed under `results/v1/`.

## Interpretation

V1 provides competitive robustness and a one-step efficiency advantage, but the repository deliberately avoids a blanket cross-protocol SOTA claim. Missing text is the largest remaining failure mode.
