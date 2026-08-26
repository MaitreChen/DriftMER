# Reproducibility guide

## Locked configurations

- IEMOCAP4: five folds, 80 epochs, projection 256, hidden 512, `no_condition`, output `learned`.
- IEMOCAP6: five folds, 100 epochs, projection 384, hidden 768, full V1, output `learned`.
- MELD: 60 epochs, projection 256, hidden 512, official train/dev/test isolation.

The YAML files under `configs/` are human-readable records of the locked settings. The CLI commands in the README are the executable reference.

## Independent seeds

Run 1111, 1112, and 1113 in separate output directories. Do not reuse a selected checkpoint across seeds. Use `scripts/summarize_single_models.py` only after all runs complete.

## Formal ablations

The locked ablation matrix contains:

- full;
- no condition interaction;
- no drift;
- no pattern head;
- no evidence fusion;
- no knowledge distillation;
- no gate;
- observed-only, zero, observed-mean, learned-token, and direct-MLP baselines.

Use `scripts/run_ablation.py --stage full --execute` for five-fold runs. Its default is smoke mode and command printing, preventing accidental long jobs.

## Efficiency

`scripts/profile_efficiency.py` profiles parameter count, latency, throughput, and CUDA peak memory at configurable batch sizes. A HyperDiff checkout is optional and must be obtained separately under its original license.

## Verification

Before comparing a reproduction with `results/v1/`, verify:

1. feature dimensions and dataset splits;
2. train-only normalization;
3. validation-only checkpoint selection;
4. identical evaluation mask policy;
5. independent seed training;
6. no prediction or logit ensemble.
