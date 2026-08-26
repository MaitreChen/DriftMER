"""Validate the public feature layouts before a training run."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from driftmer.data.iemocap import FEATURE_DIMS, FeatureCache, load_iemocap_items
from driftmer.data.meld import MeldFeatureCache, load_meld_items


def verify_iemocap(root: Path, task: str) -> dict:
    items = load_iemocap_items(root, task)
    cache = FeatureCache(root)
    sample = items[0]
    shapes = {name: list(cache.get(name, sample.utt_id).shape) for name in FEATURE_DIMS}
    expected = {name: [dim] for name, dim in FEATURE_DIMS.items()}
    return {"dataset": f"iemocap-{task}", "items": len(items), "sample_shapes": shapes, "ok": shapes == expected}


def verify_meld(root: Path, manifest: Path) -> dict:
    items = load_meld_items(manifest)
    cache = MeldFeatureCache(root)
    sample = items[0]
    shapes = {name: list(cache.get(name, sample.feature_id).shape) for name in ("text", "audio", "video")}
    finite = all(np.isfinite(cache.get(name, sample.feature_id)).all() for name in shapes)
    return {"dataset": "meld", "items": len(items), "sample_shapes": shapes, "finite": finite, "ok": finite}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["iemocap4", "iemocap6", "meld"], required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.dataset == "meld":
        if args.manifest is None:
            parser.error("--manifest is required for MELD")
        report = verify_meld(args.feature_root, args.manifest)
    else:
        report = verify_iemocap(args.feature_root, "4way" if args.dataset == "iemocap4" else "6way")
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
