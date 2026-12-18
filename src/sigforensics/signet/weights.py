"""Locate and download the official SigNet checkpoints.

The files are the author's Google Drive releases, documented in
https://github.com/luizgh/sigver . They are not committed here: the weights
were trained on GPDS, which Hafemann's README restricts to non-commercial use,
and they are too large to ship inside the web app. If a download fails, or
PyTorch is not installed, verification continues with classical visual features
and says so.
"""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from pathlib import Path

from sigforensics.paths import weights_dir

WEIGHTS = {
    "signet": {
        "filename": "signet.pth",
        "drive_id": "1l8NFdxSvQSLb2QTv71E6bKcTgvShKPpx",
        "description": "SigNet, genuine-only feature learning (Hafemann et al. 2017)",
    },
    "signet-f": {
        "filename": "signet_f_lambda0.95.pth",
        "drive_id": "1ifaUiPtP1muMjt8Tkrv7yJj7we8ttncW",
        "description": "SigNet-F, lambda 0.95 forgery-aware feature learning (same architecture)",
    },
}

_USER_AGENT = "sigforensics-weight-fetch"
_MAX_WEIGHT_BYTES = 250 * 1024 * 1024


def weight_path(kind: str) -> Path:
    spec = WEIGHTS[kind]
    return weights_dir() / spec["filename"]


def find_weights(kind: str) -> Path | None:
    path = weight_path(kind)
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    return None


def torch_status() -> dict:
    try:
        import torch
    except ImportError:
        return {"installed": False, "version": None}
    return {"installed": True, "version": torch.__version__}


def backend_inventory() -> dict:
    torch_info = torch_status()
    available = {kind: find_weights(kind) is not None for kind in WEIGHTS}
    if available["signet"] and torch_info["installed"]:
        active = "signet"
        detail = "SigNet weights are loaded from the local cache. " + WEIGHTS["signet"]["description"]
    elif available["signet-f"] and torch_info["installed"]:
        active = "signet-f"
        detail = "SigNet-F weights are loaded from the local cache. SigNet weights were not found."
    else:
        active = "classical"
        if not torch_info["installed"]:
            detail = (
                "PyTorch is not installed, so the SigNet network cannot run. "
                "Verification is using script-agnostic visual features of the ink."
            )
        elif not any(available.values()):
            detail = (
                "PyTorch is installed, but the SigNet weights are not in the cache. "
                "Verification is using script-agnostic visual features until "
                "`sigforensics download-weights` succeeds."
            )
        else:
            detail = "SigNet weights are present but could not be selected. Using visual features."
    return {
        "active": active,
        "detail": detail,
        "torch": torch_info,
        "weights": available,
        "weights_dir": str(weights_dir()),
    }


def _drive_download(drive_id: str, dest: Path, timeout: int = 120) -> None:
    """Download a Google Drive file. Follows the large-file confirmation page."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    first = f"https://drive.google.com/uc?export=download&id={drive_id}"
    request = urllib.request.Request(first, headers={"User-Agent": _USER_AGENT})
    try:
        response = opener.open(request, timeout=timeout)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach the SigNet weight host: {exc.reason}") from exc
    payload = response.read(2_000_000)
    content_type = response.headers.get("Content-Type", "")
    text = payload.decode("utf-8", errors="ignore")
    confirm = re.search(r"confirm=([0-9A-Za-z_]+)", text)
    if "text/html" in content_type or payload[:1] == b"<" or payload[:15].lower().startswith(b"<!doctype html"):
        token = confirm.group(1) if confirm else None
        if token is None:
            # Newer Drive pages put the token in a download form.
            token_match = re.search(r"name=\"confirm\" value=\"([^\"]+)\"", text) or re.search(
                r"id=\"downloadForm\".*?confirm=([0-9A-Za-z_]+)", text, re.S
            )
            token = token_match.group(1) if token_match else "t"
        url = f"https://drive.google.com/uc?export=download&confirm={token}&id={drive_id}"
        request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            response = opener.open(request, timeout=timeout)
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not download SigNet weights: {exc.reason}") from exc
        payload = b""
    total = 0
    with partial.open("wb") as handle:
        if payload:
            handle.write(payload)
            total += len(payload)
        while True:
            chunk = response.read(1 << 16)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_WEIGHT_BYTES:
                raise RuntimeError("The weight file is larger than expected, so the download was stopped.")
            handle.write(chunk)
    if total < 100_000:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            "The weight host returned a page instead of a checkpoint. "
            "Download is unavailable from this network. Place the official file at "
            f"{dest} yourself. The file is the sigver checkpoint tuple "
            "(state_dict, classification_layer, forgery_layer)."
        )
    partial.replace(dest)


def download_weights(kinds: list[str] | None = None) -> list[dict]:
    selected = kinds or list(WEIGHTS)
    reports = []
    for kind in selected:
        if kind not in WEIGHTS:
            raise ValueError(f"Unknown weight set {kind!r}. Choose from {', '.join(WEIGHTS)}.")
        dest = weight_path(kind)
        if find_weights(kind):
            reports.append({"kind": kind, "path": str(dest), "status": "cached"})
            continue
        try:
            _drive_download(WEIGHTS[kind]["drive_id"], dest)
        except Exception as exc:  # noqa: BLE001 - reported to the operator, not swallowed silently
            reports.append({"kind": kind, "path": str(dest), "status": "unavailable", "error": str(exc)})
            continue
        reports.append({"kind": kind, "path": str(dest), "status": "downloaded"})
    return reports


def load_signet(kind: str):
    """Load a cached checkpoint. Returns ``(model, note)`` or raises."""
    path = find_weights(kind)
    if path is None:
        raise FileNotFoundError(f"No cached {kind} checkpoint at {weight_path(kind)}.")
    import torch
    from sigforensics.signet.model import SigNet

    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    state = _state_dict(obj)
    model = SigNet()
    fixed = {}
    for key, value in state.items():
        fixed[key[7:] if key.startswith("module.") else key] = value
    incompatible = model.load_state_dict(fixed, strict=False)
    missing = [key for key in incompatible.missing_keys if not key.endswith("num_batches_tracked")]
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            "This file is not an official SigNet feature checkpoint "
            f"(missing {missing[:6]}, unexpected {unexpected[:6]})."
        )
    model.eval()
    return model


def _state_dict(obj):
    if isinstance(obj, tuple) and obj and isinstance(obj[0], dict):
        return obj[0]
    if isinstance(obj, dict) and "conv_layers.conv1.conv.weight" in obj:
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("state_dict"), dict):
        return obj["state_dict"]
    raise RuntimeError(
        "Unrecognised SigNet checkpoint. Expected the sigver tuple "
        "(state_dict, classification_layer, forgery_layer)."
    )
