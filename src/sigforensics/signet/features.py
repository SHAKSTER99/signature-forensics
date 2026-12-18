"""Feature backends.

SigNet is used when its weights and PyTorch are both available. Otherwise a
script-agnostic visual descriptor is used: projections, a density grid, and
stroke-transition energy on the same 150x220 white-on-black canvas. That
fallback does not pretend to be SigNet. It only gives the verifier a stable
vector so the reference-spread comparison still runs offline.
"""

from __future__ import annotations

import threading

import numpy as np

from sigforensics.signet.preprocess import preprocess_signature
from sigforensics.signet.weights import backend_inventory, load_signet

_LOCK = threading.Lock()
_MODELS: dict[str, object] = {}


def classical_embed(preprocessed_u8: np.ndarray) -> np.ndarray:
    """L2-normalised visual descriptor. Shape is fixed at 63 dimensions."""
    if preprocessed_u8.shape != (150, 220):
        raise ValueError("Classical features expect the 150x220 SigNet canvas.")
    image = preprocessed_u8.astype(np.float64) / 255.0
    ink = image > 0.2
    row_bins = image.reshape(15, 10, 220).mean(axis=(1, 2))
    col_bins = image.reshape(150, 11, 20).mean(axis=(0, 2))
    grid = image.reshape(5, 30, 5, 44).mean(axis=(1, 3)).reshape(-1)
    height, width = image.shape
    ys, xs = np.nonzero(ink)
    if ys.size == 0:
        centroid = np.array([0.5, 0.5])
        area = 0.0
        shape = np.zeros(3)
    else:
        centroid = np.array([xs.mean() / width, ys.mean() / height])
        area = float(ink.mean())
        box_h = float(ys.max() - ys.min() + 1)
        box_w = float(xs.max() - xs.min() + 1)
        shape = np.array([
            box_w / max(box_h, 1.0),
            float(ink.sum()) / (box_h * box_w),
            box_h / height,
        ])
    transitions = np.array([
        float(np.abs(np.diff(image, axis=1)).mean()),
        float(np.abs(np.diff(image, axis=0)).mean()),
    ])
    balance = np.array([
        float(ink[: height // 2].mean()),
        float(ink[height // 2:].mean()),
        float(ink[:, : width // 2].mean()),
        float(ink[:, width // 2:].mean()),
    ])
    feature = np.concatenate([
        row_bins, col_bins, grid, centroid, [area], shape, transitions, balance,
    ]).astype(np.float64)
    norm = float(np.linalg.norm(feature))
    if norm < 1e-8:
        return feature
    return feature / norm


CLASSICAL_DIM = 63


class FeatureBackend:
    def __init__(self, name: str, detail: str, model=None) -> None:
        self.name = name
        self.detail = detail
        self.model = model
        self.dimension = 2048 if model is not None else CLASSICAL_DIM

    def embed_gray(self, gray_u8: np.ndarray) -> np.ndarray:
        canvas = preprocess_signature(gray_u8)
        if self.model is None:
            return classical_embed(canvas)
        import torch
        tensor = torch.from_numpy(np.ascontiguousarray(canvas)).view(1, 1, 150, 220).float().div(255)
        with _LOCK:
            with torch.no_grad():
                features = self.model(tensor)
        if isinstance(features, (tuple, list)):
            features = features[0]
        return features.squeeze(0).detach().cpu().numpy().astype(np.float64)


def get_backend(prefer: str = "auto") -> FeatureBackend:
    """``prefer`` is ``auto``, ``classical``, ``signet``, or ``signet-f``."""
    inventory = backend_inventory()
    choice = prefer
    if choice == "auto":
        choice = inventory["active"]
    if choice == "classical":
        return FeatureBackend("classical", inventory["detail"] if prefer == "auto" else (
            "Classical visual features were requested. SigNet is not being used."
        ))
    if choice not in ("signet", "signet-f"):
        raise ValueError("Backend must be auto, classical, signet, or signet-f.")
    if not inventory["torch"]["installed"] or not inventory["weights"].get(choice):
        # Explicit request that cannot be honoured falls back and says why.
        reason = inventory["detail"]
        if prefer != "auto":
            reason = (
                f"{choice} was requested but is not available ({inventory['detail']}) "
                "Visual features are being used instead."
            )
        return FeatureBackend("classical", reason)
    if choice not in _MODELS:
        _MODELS[choice] = load_signet(choice)
    detail = inventory["detail"] if choice == inventory["active"] else (
        f"{choice} weights loaded. " + inventory["detail"]
    )
    if choice == "signet":
        detail = "SigNet pretrained weights are active (GPDS Latin-script training, non-commercial restriction)."
    elif choice == "signet-f":
        detail = (
            "SigNet-F (lambda 0.95) pretrained weights are active. Same architecture as SigNet; "
            "the features were trained with a forgery term. GPDS non-commercial restriction applies. "
            "This does not create forgeries."
        )
    return FeatureBackend(choice, detail, model=_MODELS[choice])
