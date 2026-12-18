"""Compare questioned signature crops with genuine references.

The report is a distance, set next to the spread among the references themselves.
It is not a probability and not a determination of authorship.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image

from sigforensics.disclaimers import (
    ARABIC_NOTE,
    SIGNET_TRAINING_NOTE,
    SPREAD_RULE,
    SYNTHETIC_NOTE,
    UNCERTAIN_SCRIPT_NOTE,
)
from sigforensics.errors import EmptyInk, UserError
from sigforensics.signet.features import FeatureBackend, get_backend
from sigforensics.signet.preprocess import to_gray_u8

# Descriptive default only. See SPREAD_RULE.
REFERENCE_MAX_FACTOR = 1.10
REFERENCE_MEAN_FACTOR = 1.25
DISTANCE_FLOOR = 0.08

SCRIPTS = ("latin", "arabic", "bengali", "hindi", "chinese", "dutch", "other", "unknown", "synthetic")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _stats(values: list[float]) -> dict | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {"min": float(arr.min()), "mean": float(arr.mean()), "max": float(arr.max()), "count": int(arr.size)}


def _notices(script: str, backend: FeatureBackend) -> list[str]:
    notes = [SIGNET_TRAINING_NOTE, SPREAD_RULE]
    if backend.name == "classical":
        notes.append(backend.detail)
    else:
        notes.append(backend.detail)
    if script == "arabic":
        notes.append(ARABIC_NOTE)
    elif script == "synthetic":
        notes.append(SYNTHETIC_NOTE)
    elif script != "latin":
        notes.append(UNCERTAIN_SCRIPT_NOTE)
    else:
        notes.append(
            "Even on Latin script, this distance is not a case-specific error rate. "
            "A reviewer still has to look at the writing."
        )
    return notes


def _screening(nearest: float, spread_mean: float | None, spread_max: float | None, references: int, empty: bool) -> dict:
    if empty:
        return {
            "label": "empty_ink",
            "text": "No stroke was found, so there is no distance to interpret.",
        }
    if references < 2 or spread_mean is None or spread_max is None:
        return {
            "label": "insufficient_references",
            "text": (
                "Only one genuine reference was supplied, so the signer's own variation "
                "cannot be estimated. The distance is reported without a spread comparison."
            ),
        }
    limit = max(spread_max * REFERENCE_MAX_FACTOR, spread_mean * REFERENCE_MEAN_FACTOR, DISTANCE_FLOOR)
    ratio = nearest / max(spread_mean, DISTANCE_FLOOR)
    if nearest <= limit:
        return {
            "label": "within_reference_spread",
            "limit": limit,
            "ratio_to_reference_mean": ratio,
            "text": (
                "The questioned crop is about as close to a reference as the references "
                "are to each other. That is a screening observation, not a finding of authorship."
            ),
        }
    return {
        "label": "beyond_reference_spread",
        "limit": limit,
        "ratio_to_reference_mean": ratio,
        "text": (
            "The questioned crop sits farther from the references than the references "
            "sit from each other. A reviewer should look at it. This is not a finding "
            "that the signature was written by someone else."
        ),
    }


def embed_image(image: Image.Image, backend: FeatureBackend) -> np.ndarray:
    return backend.embed_gray(to_gray_u8(image))


def verify_images(
    references: Iterable[tuple[str, Image.Image]],
    questioned: Iterable[tuple[str, Image.Image]],
    script: str = "unknown",
    backend: FeatureBackend | None = None,
) -> dict:
    script = (script or "unknown").lower()
    if script not in SCRIPTS:
        raise UserError(f"Script must be one of: {', '.join(SCRIPTS)}.")
    backend = backend or get_backend("auto")
    ref_list = list(references)
    q_list = list(questioned)
    if not ref_list or not q_list:
        raise UserError("Provide at least one reference crop and one questioned crop.")
    if len(ref_list) > 12 or len(q_list) > 12:
        raise UserError("At most 12 reference crops and 12 questioned crops can be compared at once.")

    def _embed_all(items):
        vectors = []
        for name, image in items:
            try:
                vectors.append((name, embed_image(image, backend), None))
            except EmptyInk as exc:
                vectors.append((name, None, str(exc)))
        return vectors

    ref_vecs = _embed_all(ref_list)
    q_vecs = _embed_all(q_list)
    usable_refs = [(name, vec) for name, vec, err in ref_vecs if vec is not None]
    pair_eu, pair_cos = [], []
    pair_rows = []
    for i in range(len(usable_refs)):
        for j in range(i + 1, len(usable_refs)):
            dist = euclidean(usable_refs[i][1], usable_refs[j][1])
            sim = cosine(usable_refs[i][1], usable_refs[j][1])
            pair_eu.append(dist)
            pair_cos.append(sim)
            pair_rows.append({
                "a": usable_refs[i][0],
                "b": usable_refs[j][0],
                "euclidean": dist,
                "cosine": sim,
            })
    spread_eu = _stats(pair_eu)
    questioned_rows = []
    for name, vec, err in q_vecs:
        if vec is None or not usable_refs:
            screening = _screening(0.0, None, None, len(usable_refs), empty=True)
            if vec is None:
                screening["text"] = err or screening["text"]
            questioned_rows.append({
                "name": name,
                "empty": True,
                "screening": screening,
                "against_references": [],
            })
            continue
        against = []
        for ref_name, ref_vec in usable_refs:
            against.append({
                "reference": ref_name,
                "euclidean": euclidean(vec, ref_vec),
                "cosine": cosine(vec, ref_vec),
            })
        against.sort(key=lambda row: row["euclidean"])
        nearest = against[0]["euclidean"]
        mean_dist = float(np.mean([row["euclidean"] for row in against]))
        mean_cos = float(np.mean([row["cosine"] for row in against]))
        screening = _screening(
            nearest,
            None if spread_eu is None else spread_eu["mean"],
            None if spread_eu is None else spread_eu["max"],
            len(usable_refs),
            empty=False,
        )
        questioned_rows.append({
            "name": name,
            "empty": False,
            "nearest_reference": against[0]["reference"],
            "euclidean_nearest": nearest,
            "euclidean_mean": mean_dist,
            "cosine_nearest": against[0]["cosine"],
            "cosine_mean": mean_cos,
            "against_references": against,
            "screening": screening,
        })

    return {
        "script": script,
        "arabic_uncalibrated": script == "arabic",
        "backend": backend.name,
        "backend_detail": backend.detail,
        "feature_dim": backend.dimension,
        "references": [{"name": name, "empty": vec is None, "note": err} for name, vec, err in ref_vecs],
        "reference_spread": {"euclidean": spread_eu, "cosine": _stats(pair_cos), "pairs": pair_rows},
        "questioned": questioned_rows,
        "notices": _notices(script, backend),
    }
