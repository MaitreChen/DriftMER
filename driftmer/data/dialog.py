"""Shared dialogue batching helpers used by standalone DriftMER scripts."""

import numpy as np
import torch
from torch.utils.data import Dataset


MODALITIES = ("text", "audio", "video")
FEATURE_DIMS = {"text": 1024, "audio": 512, "video": 1024}
SPEAKER_MAP = {"F": 0, "M": 1}


def group_dialogs(items, indices):
    grouped = {}
    for idx in indices:
        grouped.setdefault(items[idx].dialog_id, []).append(idx)
    return [sorted(values, key=lambda idx: items[idx].utt_id) for _, values in sorted(grouped.items())]


class DialogDataset(Dataset):
    def __init__(self, items, dialog_indices, cache, norm):
        self.items = items
        self.dialog_indices = dialog_indices
        self.cache = cache
        self.norm = norm

    def __len__(self):
        return len(self.dialog_indices)

    def __getitem__(self, index):
        indices = self.dialog_indices[index]
        features = {name: [] for name in MODALITIES}
        labels, speakers = [], []
        for idx in indices:
            item = self.items[idx]
            for modality in MODALITIES:
                mean, std = self.norm[modality]
                value = (self.cache.get(modality, item.utt_id).copy() - mean) / std
                features[modality].append(torch.from_numpy(value.astype(np.float32, copy=False)))
            labels.append(item.label)
            speakers.append(SPEAKER_MAP.get(item.speaker, 0))
        return {
            **{name: torch.stack(features[name]) for name in MODALITIES},
            "label": torch.tensor(labels, dtype=torch.long),
            "speaker": torch.tensor(speakers, dtype=torch.long),
            "length": len(indices),
        }


def collate(batch):
    batch_size = len(batch)
    max_len = max(item["length"] for item in batch)
    output = {}
    for name, dim in FEATURE_DIMS.items():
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


def flatten_valid(logits, labels):
    valid = labels.reshape(-1) != -100
    return logits.reshape(-1, logits.shape[-1])[valid], labels.reshape(-1)[valid]
