"""Quantify completion quality, routing, calibration, and missing patterns."""

import argparse
import csv
import json
import subprocess
import time
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from driftmer.data.iemocap import FeatureCache, compute_normalization, leave_one_session_train_val_test_split, load_iemocap_items
from driftmer.data.dialog import DialogDataset, collate, flatten_valid, group_dialogs
from driftmer.v1 import HyperDriftMER, make_mask, set_seed


SETTINGS = {
    "full": ("complete", 0.0),
    "missing_text": ("missing_text", 0.0),
    "missing_audio": ("missing_audio", 0.0),
    "missing_video": ("missing_video", 0.0),
    "mr0.5": ("random", 0.5),
    "mr0.7": ("random", 0.7),
    "mr0.9": ("random", 0.9),
}


def expected_calibration_error(probabilities, targets, bins=15):
    confidence, predictions = probabilities.max(dim=-1)
    correct = predictions.eq(targets)
    edges = torch.linspace(0, 1, bins + 1, device=probabilities.device)
    value = probabilities.new_tensor(0.0)
    for low, high in zip(edges[:-1], edges[1:]):
        selected = (confidence > low) & (confidence <= high)
        if selected.any():
            value += selected.float().mean() * (confidence[selected].mean() - correct[selected].float().mean()).abs()
    return float(value)


def safe_corr(first, second):
    if len(first) < 2 or np.std(first) == 0 or np.std(second) == 0:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def analyze_setting(model, loader, device, mode, rate, repeats):
    logits_all, labels_all = [], []
    errors, similarities, gates, qualities, correctness = [], [], [], [], []
    mask_generator = torch.Generator(device=device)
    mask_generator.manual_seed(41000 + int(round(float(rate) * 1000)))
    model.eval()
    with torch.inference_mode():
        for _ in range(repeats if mode == "random" else 1):
            for batch in loader:
                labels = batch["label"].to(device)
                mask = make_mask(batch, device, mode, rate, "bernoulli", generator=mask_generator)
                output = model(
                    batch["text"].to(device), batch["audio"].to(device), batch["video"].to(device),
                    batch["speaker"].to(device), batch["lengths"].to(device), mask, 0.5, "hybrid",
                )
                logits, valid_labels = flatten_valid(output["learned"], labels)
                valid = labels != -100
                logits_all.append(logits.cpu())
                labels_all.append(valid_labels.cpu())
                prediction_correct = output["learned"].argmax(dim=-1).eq(labels)
                for batch_idx, time_idx in valid.nonzero(as_tuple=False):
                    missing = mask[batch_idx, time_idx] < 0.5
                    if not missing.any():
                        continue
                    item_errors, item_cosines, item_qualities = [], [], []
                    for modality in missing.nonzero(as_tuple=False).flatten().tolist():
                        predicted = output["completed"][modality][batch_idx, time_idx]
                        target = output["latents"][modality][batch_idx, time_idx]
                        item_errors.append(float(F.smooth_l1_loss(predicted, target)))
                        item_cosines.append(float(F.cosine_similarity(predicted[None], target[None])))
                        item_qualities.append(float(output["qualities"][modality][batch_idx, time_idx]))
                    errors.append(float(np.mean(item_errors)))
                    similarities.append(float(np.mean(item_cosines)))
                    qualities.append(float(np.mean(item_qualities)))
                    gates.append(float(output["gate"][batch_idx, time_idx]))
                    correctness.append(float(prediction_correct[batch_idx, time_idx]))
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    probabilities = F.softmax(logits, dim=-1)
    predictions = logits.argmax(dim=-1).numpy()
    targets = labels.numpy()
    return {
        "accuracy": accuracy_score(targets, predictions),
        "f1_weighted": f1_score(targets, predictions, average="weighted", zero_division=0),
        "f1_macro": f1_score(targets, predictions, average="macro", zero_division=0),
        "ece": expected_calibration_error(probabilities, labels),
        "completion_l1": float(np.mean(errors)) if errors else float("nan"),
        "completion_cosine": float(np.mean(similarities)) if similarities else float("nan"),
        "gate_mean": float(np.mean(gates)) if gates else float("nan"),
        "quality_mean": float(np.mean(qualities)) if qualities else float("nan"),
        "gate_error_corr": safe_corr(gates, errors),
        "quality_error_corr": safe_corr(qualities, errors),
        "gate_correct_corr": safe_corr(gates, correctness),
        "missing_utterances": len(errors),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--task", choices=["4way", "6way"], default="4way")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/driftmer_mechanism_summary.csv"))
    parser.add_argument("--wait-pid", type=int, default=0)
    args = parser.parse_args()
    while args.wait_pid:
        if not psutil.pid_exists(args.wait_pid):
            break
        print(f"waiting_for_pid={args.wait_pid}", flush=True)
        time.sleep(30)
    set_seed(1111)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    saved = checkpoint.get("args", {})
    expected_protocol = {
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
    protocol = checkpoint.get("protocol", {})
    if any(protocol.get(key) != value for key, value in expected_protocol.items()):
        raise ValueError(f"Mechanism analysis requires a strict checkpoint, found protocol={protocol}")
    model = HyperDriftMER(
        4 if args.task == "4way" else 6,
        saved.get("proj_dim", 256 if args.task == "4way" else 384),
        saved.get("hidden_dim", 512 if args.task == "4way" else 768),
        saved.get("dropout", 0.3),
        use_condition_graph=not saved.get("ablate_condition", False),
        use_drift=not saved.get("ablate_drift", False),
        use_pattern=not saved.get("ablate_pattern", False),
        use_evidence=not saved.get("ablate_evidence", False),
        use_gate=not saved.get("ablate_gate", False),
        use_hyperedge_attn=saved.get("hyperedge_attn", False),
        use_prior_net=saved.get("prior_net", False),
        completion_prior=saved.get("completion_prior", "learned_token"),
        input_dims=saved.get("input_dims", (1024, 512, 1024)),
    )
    model.load_state_dict(checkpoint["state"])
    model.to(device).eval()
    items = load_iemocap_items(args.feature_root, args.task)
    train_idx, _, test_idx = leave_one_session_train_val_test_split(
        items,
        args.fold,
        seed=int(saved.get("seed", 1111)),
        val_fraction=float(saved.get("validation_fraction", 0.1)),
    )
    cache = FeatureCache(args.feature_root)
    norm = compute_normalization(items, train_idx, cache)
    dataset = DialogDataset(items, group_dialogs(items, test_idx), cache, norm)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    rows = []
    active = [
        name for name in ("condition", "drift", "pattern", "evidence", "kd", "gate")
        if saved.get(f"ablate_{name}", False)
    ]
    configuration = "full" if not active else "no_" + "_no_".join(active)
    for name, (mode, rate) in SETTINGS.items():
        row = {"configuration": configuration, "setting": name, "mode": mode, "missing_rate": rate}
        row.update(analyze_setting(model, loader, device, mode, rate, args.repeats))
        rows.append(row)
        print(f"completed={name}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint),
        "checkpoint_fold": checkpoint.get("fold", args.fold),
        "requested_fold": args.fold,
        "task": args.task,
        "seed": int(saved.get("seed", 1111)),
        "configuration": configuration,
        **expected_protocol,
    }, indent=2), encoding="utf-8")
    print(f"saved_analysis={args.output}")


if __name__ == "__main__":
    main()
