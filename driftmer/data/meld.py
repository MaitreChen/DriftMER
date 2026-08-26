"""Strict MELD manifest and feature loader for DriftMER."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class MeldItem:
    utt_id: str
    feature_id: str
    dialog_id: str
    split: str
    speaker: str
    label: int
    position: int


def load_meld_items(manifest):
    with Path(manifest).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    items = []
    dialog_positions = {}
    for row in rows:
        dialog_id = row["dialog_id"]
        position = dialog_positions.get(dialog_id, 0)
        dialog_positions[dialog_id] = position + 1
        items.append(
            MeldItem(
                utt_id=row["utt_id"],
                feature_id=f"{row['split']}_{row['utt_id']}",
                dialog_id=dialog_id,
                split=row["split"],
                speaker=row.get("speaker", "0"),
                label=int(row["label"]),
                position=position,
            )
        )
    return items


def split_indices(items, split):
    indices = [idx for idx, item in enumerate(items) if item.split == split]
    if not indices:
        raise ValueError(f"No MELD items for split={split}")
    return indices


class MeldFeatureCache:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}
        self.missing = {name: 0 for name in ("text", "audio", "video")}
        manifest = self.root / "feature_manifest.json"
        self.input_dims = None
        if manifest.exists():
            import json
            report = json.loads(manifest.read_text(encoding="utf-8"))
            self.input_dims = tuple(report["modalities"][name]["dims"][0] for name in ("text", "audio", "video"))

    def get(self, modality, feature_id):
        key = (modality, feature_id)
        if key not in self.cache:
            path = self.root / modality / f"{feature_id}.npy"
            if not path.exists():
                self.missing[modality] += 1
                raise FileNotFoundError(path)
            self.cache[key] = np.load(path).reshape(-1).astype(np.float32, copy=False)
        return self.cache[key]


def compute_normalization(items, indices, cache):
    stats = {}
    for modality in ("text", "audio", "video"):
        values = np.stack([cache.get(modality, items[idx].feature_id) for idx in indices]).astype(np.float32)
        stats[modality] = (values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6))
    return stats


def group_dialogs(items, indices):
    grouped = {}
    for idx in indices:
        grouped.setdefault(items[idx].dialog_id, []).append(idx)
    return [sorted(values, key=lambda idx: items[idx].position) for _, values in sorted(grouped.items())]


class MeldDialogDataset(Dataset):
    def __init__(self, items, dialog_indices, cache, norm):
        self.items = items
        self.dialog_indices = dialog_indices
        self.cache = cache
        self.norm = norm

    def __len__(self):
        return len(self.dialog_indices)

    def __getitem__(self, index):
        indices = self.dialog_indices[index]
        features = {name: [] for name in ("text", "audio", "video")}
        labels, speakers = [], []
        for idx in indices:
            item = self.items[idx]
            for modality in features:
                mean, std = self.norm[modality]
                value = (self.cache.get(modality, item.feature_id).copy() - mean) / std
                features[modality].append(torch.from_numpy(value.astype(np.float32, copy=False)))
            labels.append(item.label)
            # DriftMER's current IEMOCAP backbone has a binary speaker embedding.
            # MELD is multi-party, so using an arbitrary modulo mapping would leak
            # dataset-order artifacts. Keep a neutral speaker token instead.
            speakers.append(0)
        return {
            **{name: torch.stack(values) for name, values in features.items()},
            "label": torch.tensor(labels, dtype=torch.long),
            "speaker": torch.tensor(speakers, dtype=torch.long),
            "length": len(indices),
        }


def make_collate(input_dims):
    def collate(batch):
        batch_size, max_len = len(batch), max(item["length"] for item in batch)
        output = {}
        for name, dim in zip(("text", "audio", "video"), input_dims):
            value = torch.zeros(batch_size, max_len, dim)
            for idx, item in enumerate(batch):
                value[idx, : item["length"]] = item[name]
            output[name] = value
        output["label"] = torch.full((batch_size, max_len), -100, dtype=torch.long)
        output["speaker"] = torch.zeros(batch_size, max_len, dtype=torch.long)
        lengths = []
        for idx, item in enumerate(batch):
            length = item["length"]
            output["label"][idx, :length] = item["label"]
            output["speaker"][idx, :length] = item["speaker"]
            lengths.append(length)
        output["lengths"] = torch.tensor(lengths, dtype=torch.long)
        return output
    return collate
