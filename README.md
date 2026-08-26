# DriftMER

Official V1 reference implementation of **DriftMER**, a one-step latent-drift framework for multimodal emotion recognition with missing modalities.

> All multi-seed numbers in this repository are means and standard deviations over independently trained single models. DriftMER does **not** use prediction averaging, logit averaging, or checkpoint ensembles.

![Missing-rate accuracy](assets/missing_rate_accuracy.png)

## Overview

Missing-modality recovery is often implemented with iterative generative models. DriftMER instead performs a single latent residual update conditioned on the observed modalities and missing pattern, then combines observed and completed evidence with reliability-aware routing. V1 is designed around four properties:

- one-step latent completion rather than iterative diffusion sampling;
- explicit missing-pattern and modality evidence modeling;
- strict train/validation/test isolation and train-only normalization;
- independently trained single-model reporting under severe missingness.

This repository contains the frozen V1 implementation used for the reported experiments. The current evidence supports competitive recognition with a substantially cheaper generation path; it should not be interpreted as a blanket cross-protocol SOTA claim.

## Repository layout

```text
driftmer/              Frozen V1 model and strict data utilities
configs/               Locked experiment configurations
scripts/               Training, ablation, analysis, and profiling entry points
tests/                 Leakage, masking, and release-contract tests
docs/                  Data, protocol, and reproducibility documentation
results/v1/            Lightweight single-model statistics and ablations
assets/                Figures generated from finalized artifacts
```

## Quick Start

Follow these steps in order from a fresh clone. Run every command from the repository root.

### 1. Clone

```bash
git clone git@github.com:MaitreChen/DriftMER.git
cd DriftMER
```

HTTPS alternative:

```bash
git clone https://github.com/MaitreChen/DriftMER.git
cd DriftMER
```

### 2. Create the environment

```bash
conda env create -f environment.yml
conda activate driftmer
python -m pip install -e .
python -c "from driftmer import HyperDriftMER; print('DriftMER import: OK')"
```

### 3. Prepare a dataset

Obtain IEMOCAP and/or MELD from their official providers. Their licenses do not permit redistribution of the original media. Arrange prepared features as described in [docs/DATASETS.md](docs/DATASETS.md).

Example IEMOCAP root:

```text
/path/to/iemocap_features/
├── IEMOCAP_features_raw_4way.pkl
├── IEMOCAP_features_raw_6way.pkl
└── features/
    ├── deberta-large-4-UTT/
    ├── wav2vec-large-c-UTT/
    └── manet_UTT/
```

### 4. Validate the installation

These tests do not require the complete datasets:

```bash
python -m unittest discover -s tests -v
```

Expected result: every test passes, including held-out-session isolation and the guarantee that each random mask retains at least one observed modality.

Validate the prepared feature layout before training:

```bash
python scripts/verify_data.py --dataset iemocap4 \
  --feature-root /path/to/iemocap_features
```

Continue only when the command reports `"ok": true`.

### 5. Run a one-epoch smoke test

```bash
python scripts/train_iemocap.py \
  --feature-root /path/to/iemocap_features \
  --task 4way --folds 1 --epochs 1 \
  --proj-dim 32 --hidden-dim 64 \
  --selection-repeats 1 --random-eval-repeats 1 \
  --ablate-condition --output learned \
  --output-dir outputs/smoke
```

Expected output: a CSV and a JSON provenance file under `outputs/smoke/`. The JSON must record `prediction_ensemble: false`, train-only normalization, validation-only checkpoint selection, and no test-based selection.

### 6. Train the locked IEMOCAP V1 configurations

IEMOCAP4:

```bash
python scripts/train_iemocap.py \
  --feature-root /path/to/iemocap_features \
  --task 4way --folds 1 2 3 4 5 \
  --epochs 80 --proj-dim 256 --hidden-dim 512 \
  --seed 1111 --gpu 0 --ablate-condition \
  --output learned --save-checkpoints \
  --output-dir outputs/iemocap4/seed1111
```

IEMOCAP6:

```bash
python scripts/train_iemocap.py \
  --feature-root /path/to/iemocap_features \
  --task 6way --folds 1 2 3 4 5 \
  --epochs 100 --proj-dim 384 --hidden-dim 768 \
  --seed 1111 --gpu 0 \
  --output learned --save-checkpoints \
  --output-dir outputs/iemocap6/seed1111
```

The locked settings are also documented in `configs/iemocap4_v1.yaml` and `configs/iemocap6_v1.yaml`.

### 7. Train on MELD

```bash
python scripts/train_meld.py \
  --manifest /path/to/meld_manifest.csv \
  --feature-root /path/to/meld_features \
  --seed 1111 --gpu 0 \
  --output-dir outputs/meld/seed1111
```

MELD uses train-only normalization, dev-only checkpoint selection, and one final test evaluation.

### 8. Reproduce independent three-seed statistics

Repeat Step 6 or 7 with seeds `1111`, `1112`, and `1113`. Each invocation trains a separate model. Then summarize the generated CSV files:

```bash
python scripts/summarize_single_models.py \
  --inputs outputs/iemocap4/seed1111/RUN.csv \
           outputs/iemocap4/seed1112/RUN.csv \
           outputs/iemocap4/seed1113/RUN.csv \
  --output outputs/iemocap4/single_model_stats.csv
```

Replace `RUN.csv` with the filename printed by each training command. The summarizer combines metrics only; it never loads or combines predictions.

### 9. Reproduce an ablation

Print and inspect the command first:

```bash
python scripts/run_ablation.py --python python \
  --task 4way --stage smoke --only no_drift
```

Then execute it:

```bash
python scripts/run_ablation.py --python python \
  --task 4way --stage smoke --only no_drift --execute
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for full five-fold experiments and efficiency profiling.

## V1 results

Accuracy in percent, reported as independent single-model seed mean ± standard deviation:

| Dataset | MR=0.0 | MR=0.5 | MR=0.7 | MR=0.8 | MR=0.9 | Mean 0.0–0.9 |
|---|---:|---:|---:|---:|---:|---:|
| IEMOCAP4 | 79.41±0.22 | 75.48±0.24 | 74.35±0.03 | 72.89±0.26 | 72.59±0.33 | 76.12 |
| IEMOCAP6 | 62.52±0.63 | 58.35±0.28 | 56.83±0.66 | 55.79±0.24 | 56.11±0.31 | 59.15 |

MELD and complete missing-rate results are in [docs/RESULTS.md](docs/RESULTS.md) and `results/v1/`.

## Experimental protocol

- IEMOCAP uses leave-one-session-out five-fold evaluation.
- Validation dialogues are sampled only from the four training sessions.
- Feature normalization is fitted on the training split only.
- The held-out session is used only for final evaluation.
- Evaluation masks are fixed by missing rate and policy across model seeds.
- Seed statistics average metrics, never predictions or logits.
- Literature-reported and local unified-protocol results must remain separate.

Full details: [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md).

## Known limitations

- V1 does not establish blanket cross-protocol SOTA.
- Missing text remains substantially harder than missing audio or video.
- IEMOCAP4 uses the evidence-selected `no_condition` configuration; IEMOCAP6 retains the full V1 model.
- Original datasets, features, and checkpoints are not distributed here.

## Citation

The paper citation will be added when a public preprint identifier is available. Until then, cite this software using [CITATION.cff](CITATION.cff).

## Acknowledgements

The experimental environment was developed alongside the [MMSA](https://github.com/thuiar/MMSA) ecosystem. We thank the authors of IEMOCAP, MELD, and the public missing-modality baselines. Third-party datasets and code remain governed by their original licenses.

## License

Released under the MIT License. See [LICENSE](LICENSE).
