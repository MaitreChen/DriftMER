# Dataset preparation

DriftMER does not redistribute IEMOCAP, MELD, their media, or extracted features. Obtain each dataset under its original license.

## IEMOCAP

Pass the directory below as `--feature-root`:

```text
iemocap_features/
├── IEMOCAP_features_raw_4way.pkl
├── IEMOCAP_features_raw_6way.pkl
└── features/
    ├── deberta-large-4-UTT/
    │   └── <utterance-id>.npy
    ├── wav2vec-large-c-UTT/
    │   └── <utterance-id>.npy
    └── manet_UTT/
        └── <utterance-id>/
            └── *.npy
```

Expected dimensions are text/audio/video = 1024/512/1024. The released protocol uses dialogue-grouped validation inside the four training sessions and reserves the fifth session for final testing.

## MELD

The MELD runner expects a CSV manifest with:

```text
utt_id,dialog_id,split,speaker,label
```

where `split` is one of `train`, `dev`, or `test`. Prepared feature files use a split-prefixed identifier:

```text
meld_features/
├── feature_manifest.json
├── text/<split>_<utt_id>.npy
├── audio/<split>_<utt_id>.npy
└── video/<split>_<utt_id>.npy
```

The finalized feature dimensions are 768/768/1024. Normalization is fitted on train only; dev selects the checkpoint; test is evaluated once after selection.

## Integrity expectations

- Never copy test examples into train or validation.
- Do not calculate normalization statistics over the full dataset.
- Preserve dialogue boundaries and utterance order.
- Store features as finite float arrays.
- Record any deterministic decoding fallback in feature provenance.
