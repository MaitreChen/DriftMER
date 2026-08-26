"""Aggregate independent DriftMER runs without ensembling predictions.

Each input CSV must contain one ``mean`` row produced by
``scripts/train_iemocap.py``. The script first extracts the fold mean for
each independently trained seed, then reports mean/std across seeds.  It never
loads checkpoints or logits, so its output cannot accidentally become an
ensemble result.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ID_COLUMNS = {"fold", "best_epoch"}
STRICT_SPLIT_METADATA = {
    "normalization_split": "train_only",
    "checkpoint_selection_split": "validation_dialogues",
    "final_evaluation_split": "held_out_session_test",
    "test_used_for_checkpoint_selection": False,
    "validation_grouping": "dialog_id",
    "prediction_ensemble": False,
    "evaluation_mask_seed_policy": "fixed_by_missing_rate_and_policy_across_model_seeds",
    "feature_fallback_counts": {"text": 1, "audio": 0, "video": 0},
    "feature_fallback_policy": "zero_raw_vector_before_train_only_normalization",
}


def read_seed_result(path: Path) -> tuple[dict[str, float], dict]:
    if "ensemble" in path.name.lower():
        raise ValueError(f"Ensemble result is forbidden: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    matches = [row for row in rows if str(row.get("fold", "")).lower() == "mean"]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one fold=mean row in {path}, found {len(matches)}")
    values = {}
    for key, value in matches[0].items():
        if key in ID_COLUMNS or value in (None, ""):
            continue
        try:
            values[key] = float(value)
        except ValueError:
            continue
    meta_path = path.with_suffix(".json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return values, metadata


def aggregate(paths: list[Path]) -> tuple[list[dict], dict]:
    if len(paths) < 2:
        raise ValueError("At least two independent seed CSVs are required")
    seed_rows = []
    seed_ids = []
    reference_keys = None
    for path in paths:
        values, metadata = read_seed_result(path)
        split_mismatches = {
            key: {"expected": expected, "actual": metadata.get(key)}
            for key, expected in STRICT_SPLIT_METADATA.items()
            if metadata.get(key) != expected
        }
        if split_mismatches:
            raise ValueError(f"Non-strict train/validation/test metadata in {path}: {split_mismatches}")
        keys = set(values)
        if reference_keys is None:
            reference_keys = keys
        elif keys != reference_keys:
            raise ValueError(f"Metric columns differ in {path}")
        seed = metadata.get("seed")
        if seed is None:
            raise ValueError(f"Missing seed metadata in {path.with_suffix('.json')}")
        if seed in seed_ids:
            raise ValueError(f"Duplicate seed {seed}")
        seed_ids.append(seed)
        seed_rows.append({"row_type": "seed", "seed": seed, "source": str(path), **values})

    metric_keys = sorted(reference_keys)
    aggregate_rows = []
    for row_type, reducer in (("mean", np.mean), ("std", lambda x: np.std(x, ddof=1))):
        row = {"row_type": row_type, "seed": "", "source": ""}
        for key in metric_keys:
            row[key] = float(reducer([row[key] for row in seed_rows]))
        aggregate_rows.append(row)
    manifest = {
        "aggregation": "independent_single_model_seed_statistics",
        "prediction_ensemble": False,
        "seeds": seed_ids,
        "sources": [str(path) for path in paths],
        **STRICT_SPLIT_METADATA,
    }
    return seed_rows + aggregate_rows, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows, manifest = aggregate(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved_statistics={args.output}")
    print(f"prediction_ensemble={manifest['prediction_ensemble']}")
    print(f"seeds={manifest['seeds']}")


if __name__ == "__main__":
    main()
