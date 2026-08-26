"""Strict train/dev/test MELD runner for DriftMER."""

import argparse
import copy
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from driftmer.data.meld import (
    MeldDialogDataset,
    MeldFeatureCache,
    compute_normalization,
    group_dialogs,
    load_meld_items,
    make_collate,
    split_indices,
)
from driftmer.data.dialog import flatten_valid
from driftmer.v1 import (
    HyperDriftMER,
    evaluate,
    make_mask,
    reconstruction_loss,
    router_oracle_loss,
    set_seed,
    uncertainty_loss,
)


def class_weights(items, indices, num_classes):
    counts = np.bincount([items[idx].label for idx in indices], minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def train_epoch(model, loader, optimizer, criterion, args, device):
    model.train()
    losses = []
    for batch in loader:
        labels_full = batch["label"].to(device)
        tensors = [batch[name].to(device) for name in ("text", "audio", "video")]
        speaker, lengths = batch["speaker"].to(device), batch["lengths"].to(device)
        full_mask = make_mask(batch, device, "complete", 0.0, args.train_mask_policy)
        random_mask = make_mask(batch, device, "random", random.choice(args.train_missing_rates), args.train_mask_policy)
        low_mask = make_mask(batch, device, "random", 0.1, args.eval_mask_policy)
        pattern_mask = make_mask(batch, device, "random", 0.7, "pattern_uniform")
        full = model(*tensors, speaker, lengths, full_mask, args.theta_alpha, "hybrid")
        missing = model(*tensors, speaker, lengths, random_mask, args.theta_alpha, "hybrid")
        low = model(*tensors, speaker, lengths, low_mask, args.theta_alpha, "hybrid")
        pattern = model(*tensors, speaker, lengths, pattern_mask, args.theta_alpha, "hybrid")

        full_base, labels = flatten_valid(full["base"], labels_full)
        full_hybrid, _ = flatten_valid(full["hybrid"], labels_full)
        missing_hybrid, _ = flatten_valid(missing["hybrid"], labels_full)
        missing_base, _ = flatten_valid(missing["base"], labels_full)
        missing_completed, _ = flatten_valid(missing["completed_logits"], labels_full)
        missing_learned, _ = flatten_valid(missing["learned"], labels_full)
        low_hybrid, _ = flatten_valid(low["hybrid"], labels_full)
        low_completed, _ = flatten_valid(low["completed_logits"], labels_full)
        low_learned, _ = flatten_valid(low["learned"], labels_full)
        pattern_logits, _ = flatten_valid(pattern["pattern"], labels_full)
        evidence_logits, _ = flatten_valid(missing["evidence"], labels_full)
        temperature = 2.0
        kd = F.kl_div(
            F.log_softmax(missing_hybrid / temperature, dim=-1),
            F.softmax(full_base.detach() / temperature, dim=-1),
            reduction="batchmean",
        ) * temperature * temperature
        loss = (
            1.5 * criterion(full_base, labels)
            + 0.5 * criterion(full_hybrid, labels)
            + criterion(missing_hybrid, labels)
            + 0.5 * criterion(missing_base, labels)
            + 0.5 * criterion(missing_completed, labels)
            + 0.5 * criterion(missing_learned, labels)
            + 0.5 * criterion(low_hybrid, labels)
            + 0.25 * criterion(low_completed, labels)
            + 0.25 * criterion(low_learned, labels)
            + 0.3 * criterion(pattern_logits, labels)
            + 0.3 * criterion(evidence_logits, labels)
            + 0.5 * kd
            + 0.03 * reconstruction_loss(missing, random_mask, labels_full)
            + 0.03 * uncertainty_loss(missing, random_mask, labels_full)
            + 0.2 * router_oracle_loss(missing, labels_full)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


def evaluate_rates(model, loader, args, device, rates, repeats):
    results = {}
    for rate in rates:
        results[rate] = evaluate(
            model, loader, device, "random", rate, args.eval_mask_policy,
            repeats, "learned", args.theta_alpha, "hybrid",
        )
    return results


def write_results(path, results, args, best_epoch, input_dims):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for rate, metrics in results.items():
        rows.append({"missing_rate": rate, **metrics})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        **vars(args),
        "manifest": str(args.manifest),
        "feature_root": str(args.feature_root),
        "input_dims": input_dims,
        "best_epoch": best_epoch,
        "prediction_ensemble": False,
        "evaluation_mask_seed_policy": "fixed_by_missing_rate_and_policy_across_model_seeds",
        "normalization_split": "train_only",
        "checkpoint_selection_split": "dev",
        "checkpoint_selection_metric": "mean_weighted_f1_over_selection_missing_rates",
        "final_evaluation_split": "test",
        "test_used_for_checkpoint_selection": False,
        "result_csv": str(path),
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("results/meld/manifest.csv"))
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/meld/driftmer"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--train-missing-rates", nargs="+", type=float, default=[0.7, 0.8, 0.9])
    parser.add_argument("--eval-missing-rates", nargs="+", type=float, default=[x / 10 for x in range(10)])
    parser.add_argument("--selection-missing-rates", nargs="+", type=float, default=[0.0, 0.5, 0.9])
    parser.add_argument("--train-mask-policy", choices=["single_or_full", "bernoulli", "pattern_uniform"], default="single_or_full")
    parser.add_argument("--eval-mask-policy", choices=["single_or_full", "bernoulli", "pattern_uniform"], default="bernoulli")
    parser.add_argument("--theta-alpha", type=float, default=0.5)
    parser.add_argument("--eval-repeats", type=int, default=3)
    parser.add_argument("--log-every", type=int, default=5)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    items = load_meld_items(args.manifest)
    train_idx, dev_idx, test_idx = (split_indices(items, split) for split in ("train", "dev", "test"))
    cache = MeldFeatureCache(args.feature_root)
    if cache.input_dims is None:
        sample = items[train_idx[0]]
        cache.input_dims = tuple(cache.get(name, sample.feature_id).shape[0] for name in ("text", "audio", "video"))
    norm = compute_normalization(items, train_idx, cache)
    collate = make_collate(cache.input_dims)
    loaders = {}
    for split, indices, shuffle in (("train", train_idx, True), ("dev", dev_idx, False), ("test", test_idx, False)):
        dataset = MeldDialogDataset(items, group_dialogs(items, indices), cache, norm)
        loaders[split] = DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=0, collate_fn=collate)

    model = HyperDriftMER(
        7, args.proj_dim, args.hidden_dim, args.dropout,
        completion_prior="learned_token", input_dims=cache.input_dims,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(items, train_idx, 7).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    best = None
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, criterion, args, device)
        scheduler.step()
        validation = evaluate_rates(model, loaders["dev"], args, device, args.selection_missing_rates, 1)
        score = float(np.mean([metrics["f1_weighted"] for metrics in validation.values()]))
        if best is None or score > best["score"]:
            best = {"score": score, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(f"epoch={epoch}/{args.epochs} loss={loss:.4f} val_score={score:.4f}", flush=True)
    model.load_state_dict(best["state"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": best["state"],
        "epoch": best["epoch"],
        "args": vars(args),
        "input_dims": cache.input_dims,
        "protocol": {
            "normalization_split": "train_only",
            "checkpoint_selection_split": "dev",
            "final_evaluation_split": "test",
            "test_used_for_checkpoint_selection": False,
            "prediction_ensemble": False,
            "evaluation_mask_seed_policy": "fixed_by_missing_rate_and_policy_across_model_seeds",
        },
    }, args.output_dir / f"driftmer_meld_seed{args.seed}.pt")
    test_results = evaluate_rates(model, loaders["test"], args, device, args.eval_missing_rates, args.eval_repeats)
    output = args.output_dir / f"driftmer_meld_seed{args.seed}.csv"
    write_results(output, test_results, args, best["epoch"], cache.input_dims)
    print(f"saved_results={output}", flush=True)


if __name__ == "__main__":
    main()
