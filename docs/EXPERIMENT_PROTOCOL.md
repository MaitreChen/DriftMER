# Experiment protocol

## Missingness

Training samples missing patterns from the locked training policy. Evaluation uses Bernoulli modality dropping at rates 0.0–0.9 while guaranteeing at least one observed modality per utterance. Evaluation-mask generators are fixed by missing rate and policy across model seeds so model comparisons see the same masks.

## IEMOCAP isolation

For each held-out session:

1. keep the held-out session entirely outside training and validation;
2. sample whole validation dialogues from the remaining four sessions;
3. fit feature normalization on training utterances only;
4. select checkpoints using validation dialogues;
5. evaluate the selected checkpoint on the held-out session.

The test session is never consulted for checkpoint selection.

## MELD isolation

Use the official train/dev/test split. Fit normalization on train, select on dev, and evaluate the selected checkpoint on test.

## Seed reporting

The public V1 seeds are 1111, 1112, and 1113. Each seed trains an independent model. We first aggregate folds within a seed and then report mean ± standard deviation across seed-level metrics. Predictions and logits are never averaged.

## Comparisons

Literature-reported values and local unified-protocol reproductions must be shown separately. Cross-protocol values may provide context but cannot establish a direct SOTA ranking.
