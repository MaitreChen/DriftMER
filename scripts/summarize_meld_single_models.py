"""Aggregate MELD independent model metrics without prediction ensembling."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/meld/driftmer_single_models"))
    parser.add_argument("--output", type=Path, default=Path("results/meld/driftmer_single_model_stats.csv"))
    args = parser.parse_args()
    runs = []
    source_metadata = []
    for path in sorted(args.root.glob("driftmer_meld_seed*.csv")):
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        strict = (
            metadata.get("prediction_ensemble") is False
            and metadata.get("normalization_split") == "train_only"
            and metadata.get("checkpoint_selection_split") == "dev"
            and metadata.get("final_evaluation_split") == "test"
            and metadata.get("test_used_for_checkpoint_selection") is False
            and metadata.get("evaluation_mask_seed_policy") == "fixed_by_missing_rate_and_policy_across_model_seeds"
        )
        if not strict:
            raise ValueError(f"Invalid strict split or ensemble metadata: {path}")
        seed = int(metadata["seed"])
        source_metadata.append({"seed": seed, "csv": str(path), "strict_split": True})
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                runs.append({"seed": seed, **{key: float(value) for key, value in row.items()}})
    seeds = sorted({row["seed"] for row in runs})
    if seeds != [1111, 1112, 1113] or len(source_metadata) != 3:
        raise ValueError(f"Need exactly three independent seeds [1111, 1112, 1113], found {seeds}")
    rates = sorted({row["missing_rate"] for row in runs})
    if rates != [x / 10 for x in range(10)]:
        raise ValueError(f"Expected missing rates 0.0..0.9, found {rates}")
    rows = []
    for rate in rates:
        selected = [row for row in runs if row["missing_rate"] == rate]
        if sorted(row["seed"] for row in selected) != seeds:
            raise ValueError(f"Missing or duplicate seed rows at missing_rate={rate}")
        row = {"missing_rate": rate, "seeds": len(selected), "prediction_ensemble": False}
        for metric in ("acc", "f1_weighted", "f1_macro", "infer_seconds", "samples_per_second"):
            values = [item[metric] for item in selected]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1))
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps({
        "prediction_ensemble": False,
        "source_seeds": seeds,
        "strict_source_runs": True,
        "normalization_split": "train_only",
        "checkpoint_selection_split": "dev",
        "final_evaluation_split": "test",
        "test_used_for_checkpoint_selection": False,
        "evaluation_mask_seed_policy": "fixed_by_missing_rate_and_policy_across_model_seeds",
        "sources": source_metadata,
    }, indent=2), encoding="utf-8")
    print(f"saved_statistics={args.output}")
    print(f"seeds={seeds}")


if __name__ == "__main__":
    main()
