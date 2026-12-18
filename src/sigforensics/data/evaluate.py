"""Measure genuine-pair and impostor distances on a prepared manifest.

The threshold, when one is fit, belongs to this subset and this feature
backend only. It is a dataset experiment, not a case threshold.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from sigforensics.disclaimers import DISCLAIMER
from sigforensics.errors import EmptyInk
from sigforensics.signet.features import get_backend
from sigforensics.signet.verify import euclidean


def evaluate_manifest(manifest_path: Path, split: str = "train", source: str | None = None, backend_name: str = "auto", max_genuine: int = 6, max_forgeries: int = 6) -> dict:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    records = [
        row for row in manifest["records"]
        if row.get("split") == split and (source is None or row.get("source") == source)
    ]
    by_writer = defaultdict(lambda: {"genuine": [], "skilled_forgery": []})
    for row in records:
        label = row.get("label")
        if label in by_writer[row["writer_id"]]:
            by_writer[row["writer_id"]][label].append(root / row["relpath"])
    backend = get_backend(backend_name)
    features = {}

    def embed(path: Path):
        key = str(path)
        if key not in features:
            try:
                features[key] = backend.embed_gray(_gray(path))
            except EmptyInk:
                features[key] = None
        return features[key]

    genuine_distances = []
    random_distances = []
    skilled_distances = []
    writers = sorted(by_writer)
    for writer in writers:
        genuines = [embed(path) for path in by_writer[writer]["genuine"][:max_genuine]]
        genuines = [vec for vec in genuines if vec is not None]
        for i in range(len(genuines)):
            for j in range(i + 1, len(genuines)):
                genuine_distances.append(euclidean(genuines[i], genuines[j]))
        forgeries = [embed(path) for path in by_writer[writer]["skilled_forgery"][:max_forgeries]]
        forgeries = [vec for vec in forgeries if vec is not None]
        for genuine in genuines:
            for forged in forgeries:
                skilled_distances.append(euclidean(genuine, forged))
    # Random impostors: one genuine from each other writer in the same split.
    for index, writer in enumerate(writers):
        genuines = [embed(path) for path in by_writer[writer]["genuine"][:max_genuine]]
        genuines = [vec for vec in genuines if vec is not None]
        for other in writers[index + 1:]:
            other_paths = by_writer[other]["genuine"][:1]
            if not other_paths:
                continue
            other_vec = embed(other_paths[0])
            if other_vec is None:
                continue
            for genuine in genuines[:2]:
                random_distances.append(euclidean(genuine, other_vec))

    def _mean(values):
        if not values:
            return None
        return float(np.mean(values))

    threshold = _youden(genuine_distances, random_distances + skilled_distances)
    return {
        "disclaimer": DISCLAIMER,
        "split": split,
        "source": source,
        "backend": backend.name,
        "backend_detail": backend.detail,
        "writers": len(writers),
        "genuine_pairs": len(genuine_distances),
        "random_pairs": len(random_distances),
        "skilled_pairs": len(skilled_distances),
        "genuine_mean_distance": _mean(genuine_distances),
        "random_mean_distance": _mean(random_distances),
        "skilled_mean_distance": _mean(skilled_distances),
        "threshold_youden": threshold,
        "note": (
            "Distances are a dataset experiment on this split. A threshold fit here "
            "does not transfer to a new writer, a new scanner, or Arabic script."
        ),
    }


def _youden(positives: list[float], negatives: list[float]) -> float | None:
    """A distance threshold: accept (call same-writer) when distance is below it."""
    if not positives or not negatives:
        return None
    candidates = sorted(set(positives + negatives))
    best_j = -1.0
    best = None
    pos = np.asarray(positives)
    neg = np.asarray(negatives)
    for threshold in candidates:
        tpr = float(np.mean(pos <= threshold))
        fpr = float(np.mean(neg <= threshold))
        score = tpr - fpr
        if score > best_j:
            best_j = score
            best = float(threshold)
    return best


def _gray(path: Path):
    from sigforensics.signet.preprocess import to_gray_u8
    with Image.open(path) as image:
        return to_gray_u8(image)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate reference-spread separation on a manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--source", default="")
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()
    result = evaluate_manifest(
        Path(args.manifest),
        split=args.split,
        source=args.source or None,
        backend_name=args.backend,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
