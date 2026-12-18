"""Compare a signature region with the rest of the same page.

Thresholds are triage defaults for a reviewer. They are not a legal standard
and they are not a probability of splicing.
"""

from __future__ import annotations

import numpy as np

from sigforensics.forensics.colorlab import delta_e, mean_lab, rgb_to_lab
from sigforensics.forensics.masks import ink_and_paper
from sigforensics.forensics.residuals import (
    ela_map,
    haar_detail_energy,
    jpeg_blockiness,
    noise_residual,
    paper_block_mask,
)

# Review when the gap is hard to explain as ordinary page texture.
DELTA_E_REVIEW = 4.0
RATIO_REVIEW = 1.75
ELA_RATIO_REVIEW = 1.60
ILLUMINATION_REVIEW = 5.0
BLOCKINESS_REVIEW = 1.25
MIN_PAPER_PIXELS = 200


def _ratio(a: float, b: float) -> float:
    lo = min(abs(a), abs(b))
    hi = max(abs(a), abs(b))
    if lo < 1e-6:
        return hi / 1e-6 if hi > 0 else 1.0
    return hi / lo


def _clip_box(height: int, width: int, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))
    w = max(1, min(width - x, w))
    h = max(1, min(height - y, h))
    return x, y, w, h


def region_masks(shape: tuple[int, int], roi: tuple[int, int, int, int], band: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Paper-comparison masks: inner region, and the page outside a guard band."""
    height, width = shape
    x, y, w, h = _clip_box(height, width, roi)
    inner = np.zeros(shape, dtype=bool)
    y0, y1 = y + band, y + h - band
    x0, x1 = x + band, x + w - band
    if y1 > y0 and x1 > x0:
        inner[y0:y1, x0:x1] = True
    else:
        inner[y:y + h, x:x + w] = True
    outer = np.ones(shape, dtype=bool)
    oy0, oy1 = max(0, y - band), min(height, y + h + band)
    ox0, ox1 = max(0, x - band), min(width, x + w + band)
    outer[oy0:oy1, ox0:ox1] = False
    return inner, outer


def _fit_plane(gray: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if ys.size < 30:
        return None
    if ys.size > 8000:
        step = int(np.ceil(ys.size / 8000))
        ys, xs = ys[::step], xs[::step]
    design = np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(xs.size)], axis=1)
    values = gray[ys, xs].astype(np.float64)
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    return coef


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> float | None:
    if int(mask.sum()) == 0:
        return None
    return float(values[mask].mean())


def compare_region(
    rgb: np.ndarray,
    roi: tuple[int, int, int, int],
    source_format: str,
) -> dict:
    height, width = rgb.shape[:2]
    roi = _clip_box(height, width, roi)
    gray, ink, paper = ink_and_paper(rgb)
    inner, outer = region_masks((height, width), roi)
    roi_paper = inner & paper
    ctx_paper = outer & paper
    lab = rgb_to_lab(rgb)
    roi_lab = mean_lab(lab, roi_paper)
    ctx_lab = mean_lab(lab, ctx_paper)
    colour_distance = None if roi_lab is None or ctx_lab is None else delta_e(roi_lab, ctx_lab)

    residual = noise_residual(gray)
    roi_noise = _masked_std(residual, roi_paper)
    ctx_noise = _masked_std(residual, ctx_paper)
    energy = haar_detail_energy(gray)
    roi_blocks = paper_block_mask(roi_paper)
    ctx_blocks = paper_block_mask(ctx_paper)
    # energy is half-resolution; crop masks were built at full resolution and then reduced together.
    if roi_blocks.shape != energy.shape:
        roi_blocks = roi_blocks[:energy.shape[0], :energy.shape[1]]
        ctx_blocks = ctx_blocks[:energy.shape[0], :energy.shape[1]]
    roi_wave = _masked_mean(energy, roi_blocks)
    ctx_wave = _masked_mean(energy, ctx_blocks)

    ela = ela_map(rgb, 90)
    roi_ela = _masked_mean(ela, roi_paper)
    ctx_ela = _masked_mean(ela, ctx_paper)

    roi_block = jpeg_blockiness(_masked_gray(gray, inner))
    ctx_block = jpeg_blockiness(_masked_gray(gray, outer))

    plane = _fit_plane(gray, ctx_paper)
    illumination_offset = None
    illumination_rmse = None
    if plane is not None and int(roi_paper.sum()) > 0:
        ys, xs = np.nonzero(roi_paper)
        predicted = plane[0] * xs + plane[1] * ys + plane[2]
        observed = gray[ys, xs].astype(np.float64)
        illumination_offset = float(np.mean(observed - predicted))
        illumination_rmse = float(np.sqrt(np.mean((observed - predicted) ** 2)))

    measurements = {
        "roi": {"x": roi[0], "y": roi[1], "w": roi[2], "h": roi[3]},
        "paper_pixels_roi": int(roi_paper.sum()),
        "paper_pixels_context": int(ctx_paper.sum()),
        "ink_pixels_roi": int((inner & ink).sum()),
        "mean_lab_roi": None if roi_lab is None else [float(v) for v in roi_lab],
        "mean_lab_context": None if ctx_lab is None else [float(v) for v in ctx_lab],
        "delta_e_ab": colour_distance,
        "noise_std_roi": roi_noise,
        "noise_std_context": ctx_noise,
        "noise_ratio": None if roi_noise is None or ctx_noise is None else _ratio(roi_noise, ctx_noise),
        "wavelet_energy_roi": roi_wave,
        "wavelet_energy_context": ctx_wave,
        "wavelet_ratio": None if roi_wave is None or ctx_wave is None else _ratio(roi_wave, ctx_wave),
        "ela_mean_roi": roi_ela,
        "ela_mean_context": ctx_ela,
        "ela_ratio": None if roi_ela is None or ctx_ela is None else _ratio(roi_ela, ctx_ela),
        "blockiness_roi": roi_block,
        "blockiness_context": ctx_block,
        "blockiness_gap": None if roi_block is None or ctx_block is None else abs(roi_block - ctx_block),
        "illumination_offset": illumination_offset,
        "illumination_rmse": illumination_rmse,
        "source_format": source_format,
    }
    flags = _flags(measurements, source_format)
    return {"measurements": measurements, "flags": flags, "ela": ela, "roi": roi}


def _masked_std(values: np.ndarray, mask: np.ndarray) -> float | None:
    if int(mask.sum()) < 10:
        return None
    return float(values[mask].std())


def _masked_gray(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Gray image with the ignored area replaced by a local blur of the kept area.

    Blockiness is computed on a rectangle. Filling the hole with the median of
    the kept pixels avoids a hard edge at the region boundary dominating the score.
    """
    filled = gray.copy()
    if int(mask.sum()) == 0:
        return filled
    filled[~mask] = float(np.median(gray[mask]))
    return filled


def _flags(m: dict, source_format: str) -> list[dict]:
    flags = []
    thin = m["paper_pixels_roi"] < MIN_PAPER_PIXELS or m["paper_pixels_context"] < MIN_PAPER_PIXELS
    if thin:
        flags.append({
            "id": "low_paper_sample",
            "severity": "info",
            "value": min(m["paper_pixels_roi"], m["paper_pixels_context"]),
            "threshold": MIN_PAPER_PIXELS,
            "text": (
                "Too little bare paper in the region or around it to compare tone and noise. "
                "Draw the box so it includes paper, not only the stroke."
            ),
        })
        return flags

    def add(flag_id: str, severity: str, value: float, threshold: float, text: str) -> None:
        flags.append({
            "id": flag_id,
            "severity": severity,
            "value": float(value),
            "threshold": float(threshold),
            "text": text,
        })

    if m["delta_e_ab"] is not None and m["delta_e_ab"] >= DELTA_E_REVIEW:
        add(
            "paper_tone", "review", m["delta_e_ab"], DELTA_E_REVIEW,
            f"Mean paper colour inside the region and on the surrounding page differs by {m['delta_e_ab']:.1f} ΔE*ab. "
            "A paste, a stain, or a lighting patch can all do that. It is not proof of any one of them.",
        )
    if m["noise_ratio"] is not None and m["noise_ratio"] >= RATIO_REVIEW:
        add(
            "noise_residual", "review", m["noise_ratio"], RATIO_REVIEW,
            f"Median-filter noise in the region and on the surrounding paper differ by a factor of {m['noise_ratio']:.2f}. "
            "That can be a different source image, a different blur, or just a textured patch of paper.",
        )
    if m["wavelet_ratio"] is not None and m["wavelet_ratio"] >= RATIO_REVIEW:
        add(
            "wavelet_energy", "review", m["wavelet_ratio"], RATIO_REVIEW,
            f"Haar high-frequency energy differs by a factor of {m['wavelet_ratio']:.2f} between the region and the page.",
        )
    if source_format not in {"jpeg", "jpg"}:
        flags.append({
            "id": "ela_unreliable",
            "severity": "info",
            "value": None,
            "threshold": None,
            "text": (
                "This file is not a JPEG, so Error Level Analysis has no original compression lattice to compare. "
                "The heatmap is still shown, and it mostly traces edges and texture."
            ),
        })
    if m["ela_ratio"] is not None and m["ela_ratio"] >= ELA_RATIO_REVIEW:
        severity = "info" if source_format not in {"jpeg", "jpg"} else "review"
        add(
            "ela_mismatch", severity, m["ela_ratio"], ELA_RATIO_REVIEW,
            f"Error Level Analysis energy in the region and on the surrounding paper differ by a factor of {m['ela_ratio']:.2f}. "
            "Edges and earlier compression both raise this. It is a picture for review, not a tamper map.",
        )
    if m["illumination_offset"] is not None and abs(m["illumination_offset"]) >= ILLUMINATION_REVIEW:
        add(
            "illumination", "review", m["illumination_offset"], ILLUMINATION_REVIEW,
            f"Paper lightness inside the region misses the lighting plane of the surrounding page by {m['illumination_offset']:+.1f} gray levels. "
            "A pasted patch often sits off that plane. A shadow or a fold can do the same.",
        )
    if m["blockiness_gap"] is not None and m["blockiness_gap"] >= BLOCKINESS_REVIEW:
        add(
            "jpeg_blockiness", "review", m["blockiness_gap"], BLOCKINESS_REVIEW,
            f"8-pixel JPEG blockiness differs by {m['blockiness_gap']:.2f} between the region and the rest of the page.",
        )
    if not any(flag["severity"] == "review" for flag in flags):
        flags.append({
            "id": "no_review_flag",
            "severity": "info",
            "value": None,
            "threshold": None,
            "text": (
                "None of the tone, noise, wavelet, illumination, or blockiness checks crossed its review line. "
                "That does not establish that the region belongs to the page."
            ),
        })
    return flags
