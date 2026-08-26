"""Feature loading utilities for the standalone DriftMER experiments."""

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np


FEATURE_DIMS = {"text": 1024, "audio": 512, "video": 1024}
FEATURE_DIRS = {
    "text": "deberta-large-4-UTT",
    "audio": "wav2vec-large-c-UTT",
    "video": "manet_UTT",
}


@dataclass(frozen=True)
class IemocapItem:
    utt_id: str
    dialog_id: str
    session: int
    speaker: str
    label: int


def _load_pickle(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def load_iemocap_items(feature_root, task="4way"):
    if task not in {"4way", "6way"}:
        raise ValueError(f"Unsupported task: {task}")
    data = _load_pickle(Path(feature_root) / f"IEMOCAP_features_raw_{task}.pkl")
    video_ids, video_labels, video_speakers = data[:3]
    items = []
    for dialog_id in sorted(video_ids):
        session = int(dialog_id[3:5])
        for utt_id, label, speaker in zip(video_ids[dialog_id], video_labels[dialog_id], video_speakers[dialog_id]):
            items.append(IemocapItem(utt_id, dialog_id, session, speaker, int(label)))
    return items


def leave_one_session_split(items, test_session):
    train_idx, test_idx = [], []
    for idx, item in enumerate(items):
        (test_idx if item.session == test_session else train_idx).append(idx)
    if not train_idx or not test_idx:
        raise ValueError(f"Invalid split for session {test_session}")
    return train_idx, test_idx


def leave_one_session_train_val_test_split(items, test_session, seed=1111, val_fraction=0.1):
    """Hold out one session for test and whole training dialogues for validation."""
    train_pool, test_idx = leave_one_session_split(items, test_session)
    dialogs = {}
    for idx in train_pool:
        dialogs.setdefault(items[idx].dialog_id, []).append(idx)
    dialog_ids = sorted(dialogs)
    if len(dialog_ids) < 2:
        raise ValueError("At least two training dialogues are required for train/validation isolation")

    labels = sorted({items[idx].label for idx in train_pool})
    target_size = max(1, round(len(train_pool) * val_fraction))
    target_hist = np.array([sum(items[idx].label == label for idx in train_pool) for label in labels], dtype=float)
    target_hist = target_hist / target_hist.sum()
    best = None
    for attempt in range(256):
        rng = np.random.default_rng(seed + 1009 * test_session + attempt)
        order = list(rng.permutation(dialog_ids))
        chosen, size = [], 0
        for dialog_id in order:
            if size >= target_size and chosen:
                break
            chosen.append(dialog_id)
            size += len(dialogs[dialog_id])
        val_idx = [idx for dialog_id in chosen for idx in dialogs[dialog_id]]
        train_idx = [idx for dialog_id in dialog_ids if dialog_id not in chosen for idx in dialogs[dialog_id]]
        if not train_idx or not val_idx:
            continue
        train_labels = {items[idx].label for idx in train_idx}
        val_labels = {items[idx].label for idx in val_idx}
        if train_labels != set(labels) or val_labels != set(labels):
            continue
        val_hist = np.array([sum(items[idx].label == label for idx in val_idx) for label in labels], dtype=float)
        val_hist = val_hist / val_hist.sum()
        score = abs(len(val_idx) - target_size) / len(train_pool) + float(np.abs(val_hist - target_hist).mean())
        if best is None or score < best[0]:
            best = (score, train_idx, val_idx)
    if best is None:
        raise ValueError(f"Could not create label-complete dialogue validation split for session {test_session}")
    _, train_idx, val_idx = best
    return train_idx, val_idx, test_idx


class FeatureCache:
    def __init__(self, feature_root):
        self.base = Path(feature_root) / "features"
        self.cache = {}
        self.missing = {name: 0 for name in FEATURE_DIMS}

    def get(self, modality, utt_id):
        key = (modality, utt_id)
        if key not in self.cache:
            value = self._load_video(utt_id) if modality == "video" else self._load_vector(modality, utt_id)
            self.cache[key] = value.astype(np.float32, copy=False)
        return self.cache[key]

    def _load_vector(self, modality, utt_id):
        path = self.base / FEATURE_DIRS[modality] / f"{utt_id}.npy"
        if not path.exists():
            self.missing[modality] += 1
            return np.zeros(FEATURE_DIMS[modality], dtype=np.float32)
        value = np.load(path, allow_pickle=True).squeeze()
        return value.mean(axis=0) if value.ndim > 1 else value

    def _load_video(self, utt_id):
        path = self.base / FEATURE_DIRS["video"] / utt_id
        arrays = []
        if path.exists():
            for file in sorted(path.glob("*.npy")):
                value = np.load(file, allow_pickle=True).squeeze()
                arrays.append(value.mean(axis=0) if value.ndim > 1 else value)
        if not arrays:
            self.missing["video"] += 1
            return np.zeros(FEATURE_DIMS["video"], dtype=np.float32)
        return np.mean(arrays, axis=0)


def compute_normalization(items, indices, cache):
    stats = {}
    for modality in FEATURE_DIMS:
        values = np.stack([cache.get(modality, items[idx].utt_id) for idx in indices]).astype(np.float32)
        stats[modality] = (values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6))
    return stats


def summarize_items(items):
    labels, sessions = {}, {}
    for item in items:
        labels[item.label] = labels.get(item.label, 0) + 1
        sessions[item.session] = sessions.get(item.session, 0) + 1
    return {"num_items": len(items), "labels": dict(sorted(labels.items())), "sessions": dict(sorted(sessions.items()))}
