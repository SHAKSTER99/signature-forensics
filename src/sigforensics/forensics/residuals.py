"""Noise, wavelet energy, JPEG blockiness, and Error Level Analysis.

These are triage pictures and region statistics. A difference means the two
regions do not share the same high-frequency or compression appearance. It
does not by itself name the cause.
"""

from __future__ import annotations

import io

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image


def median_filter(gray: np.ndarray, size: int = 3) -> np.ndarray:
    if size % 2 != 1:
        raise ValueError("Median filter size must be odd.")
    radius = size // 2
    padded = np.pad(gray.astype(np.float32), radius, mode="reflect")
    windows = sliding_window_view(padded, (size, size))
    return np.median(windows, axis=(-1, -2))


def noise_residual(gray: np.ndarray) -> np.ndarray:
    """High-frequency residual after a 3x3 median. Float32, same shape as ``gray``."""
    return gray.astype(np.float32) - median_filter(gray, 3)


def haar_detail_energy(gray: np.ndarray) -> np.ndarray:
    """One-level Haar detail energy, one value per 2x2 block."""
    values = gray.astype(np.float32)
    if values.shape[0] % 2:
        values = values[:-1]
    if values.shape[1] % 2:
        values = values[:, :-1]
    a = values[0::2, 0::2]
    b = values[0::2, 1::2]
    c = values[1::2, 0::2]
    d = values[1::2, 1::2]
    lh = a - b
    hl = a - c
    hh = a - b - c + d
    return lh * lh + hl * hl + hh * hh


def paper_block_mask(paper: np.ndarray) -> np.ndarray:
    """True where a whole 2x2 block lies on paper."""
    mask = paper
    if mask.shape[0] % 2:
        mask = mask[:-1]
    if mask.shape[1] % 2:
        mask = mask[:, :-1]
    return mask[0::2, 0::2] & mask[0::2, 1::2] & mask[1::2, 0::2] & mask[1::2, 1::2]


def jpeg_blockiness(gray: np.ndarray) -> float:
    """How much stronger 8-pixel boundaries are than other neighbour gaps.

    Positive means the 8x8 lattice carries extra difference, which is what a
    JPEG leaves behind. Uniform or heavily textured regions make this noisy.
    """
    values = gray.astype(np.float32)
    if values.shape[0] < 24 or values.shape[1] < 24:
        return 0.0
    scores = []
    for axis in (0, 1):
        gaps = np.abs(np.diff(values, axis=axis))
        length = gaps.shape[axis]
        index = np.arange(length)
        boundary = (index % 8) == 7
        # Drop the outer cells, where padding and page edges dominate.
        if axis == 1:
            boundary[:8] = False
            boundary[-8:] = False
            chosen = gaps[:, boundary]
            other = gaps[:, ~boundary]
        else:
            boundary[:8] = False
            boundary[-8:] = False
            chosen = gaps[boundary, :]
            other = gaps[~boundary, :]
        if chosen.size == 0 or other.size == 0:
            continue
        scores.append(float(chosen.mean() - other.mean()))
    if not scores:
        return 0.0
    return float(np.mean(scores))


def ela_map(rgb: np.ndarray, quality: int = 90) -> np.ndarray:
    """Mean absolute error after a JPEG round-trip at ``quality``. H x W float32."""
    image = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32)
    original = rgb.astype(np.float32)
    return np.abs(original - recompressed).mean(axis=2)


def ela_display_png(ela: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> bytes:
    """A paper-to-seal rendering of the ELA map, with the region outlined."""
    finite = ela[np.isfinite(ela)]
    scale = float(np.percentile(finite, 99)) if finite.size else 1.0
    scale = max(scale, 1e-3)
    strength = np.clip(ela / scale, 0, 1)
    paper = np.array([243, 239, 228], dtype=np.float32)
    seal = np.array([143, 61, 50], dtype=np.float32)
    rgb = paper * (1.0 - strength[..., None]) + seal * strength[..., None]
    image = Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), mode="RGB")
    if roi is not None:
        x, y, w, h = roi
        outline = image.copy()
        pixels = outline.load()
        accent = (20, 90, 80)
        for px in range(x, min(x + w, outline.width)):
            for py in (y, min(outline.height - 1, y + h - 1)):
                if 0 <= py < outline.height:
                    pixels[px, py] = accent
        for py in range(y, min(y + h, outline.height)):
            for px in (x, min(outline.width - 1, x + w - 1)):
                if 0 <= px < outline.width:
                    pixels[px, py] = accent
        image = outline
    # Keep the report image small enough to embed.
    if max(image.size) > 900:
        ratio = 900 / max(image.size)
        image = image.resize((max(1, int(image.width * ratio)), max(1, int(image.height * ratio))), Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()
