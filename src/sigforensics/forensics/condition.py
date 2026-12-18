"""Visual-condition indicators for one page.

Every figure describes this scan. None of them is a calendar age.
"""

from __future__ import annotations

import numpy as np

from sigforensics.forensics.colorlab import mean_lab, rgb_to_lab
from sigforensics.forensics.masks import count_small_components, erode, ink_and_paper
from sigforensics.forensics.residuals import median_filter


def _metric(value: float | None, unit: str, about: str) -> dict:
    return {"value": None if value is None else float(value), "unit": unit, "about": about}


def visual_condition(rgb: np.ndarray) -> dict:
    gray, ink, paper = ink_and_paper(rgb)
    lab = rgb_to_lab(rgb)
    paper_lab = mean_lab(lab, paper)
    ink_lab = mean_lab(lab, ink)
    paper_pixels = int(paper.sum())
    ink_pixels = int(ink.sum())
    if paper_lab is None:
        yellow = light = a_star = uniformity = None
    else:
        light = float(paper_lab[0])
        a_star = float(paper_lab[1])
        yellow = float(paper_lab[2])
        uniformity = float(lab[..., 0][paper].std())
    if paper_lab is None or ink_lab is None or ink_pixels < 20:
        contrast = None
        sharpness = None
    else:
        contrast = float(paper_lab[0] - ink_lab[0])
        boundary = dilate_boundary(ink)
        gy, gx = np.gradient(gray.astype(np.float32))
        magnitude = np.hypot(gx, gy)
        sharpness = float(magnitude[boundary].mean()) if int(boundary.sum()) else None

    residual = gray.astype(np.float32) - median_filter(gray, 3)
    if paper_pixels:
        grain = float(residual[paper].std())
        local = median_filter(gray, 5)
        darker = (paper) & ((local - gray) > 18.0)
        specks = count_small_components(darker, 2, 40)
        speckle_density = 1_000_000.0 * specks / paper_pixels
    else:
        grain = None
        speckle_density = None

    return {
        "paper_pixels": paper_pixels,
        "ink_pixels": ink_pixels,
        "yellowing_b_star": _metric(
            yellow, "CIE b*",
            "Higher means the paper pixels in this file sit further toward yellow. It is not a chemical yellowing index.",
        ),
        "paper_lightness_l_star": _metric(
            light, "CIE L*",
            "Higher means the paper pixels look lighter in this file.",
        ),
        "paper_a_star": _metric(
            a_star, "CIE a*",
            "Positive is toward red and negative toward green, in this file's colour.",
        ),
        "ink_contrast": _metric(
            contrast, "L* paper minus L* ink",
            "A smaller gap means the writing looks fainter against the paper in this scan.",
        ),
        "ink_sharpness": _metric(
            sharpness, "mean edge gradient",
            "Higher means a crisper ink edge in this scan. Blur, bleed, and low resolution all lower it.",
        ),
        "speckle_per_million": _metric(
            speckle_density, "small dark specks per million paper pixels",
            "A count of small dark spots on the paper. It can be foxing, dust, halftone, or sensor noise. It is not a chemical foxing test.",
        ),
        "grain": _metric(
            grain, "std. dev. of the median-filter residual on paper",
            "High-frequency grain of the paper area in this scan.",
        ),
        "paper_uniformity_std_l": _metric(
            uniformity, "std. dev. of paper L*",
            "Lower means the paper tone in this scan is more even.",
        ),
    }


def dilate_boundary(ink: np.ndarray) -> np.ndarray:
    return ink & ~erode(ink, 1)


def condition_delta(reference: dict, questioned: dict) -> dict:
    """Questioned minus reference, for the numeric indicators."""
    deltas = {}
    for key, ref_metric in reference.items():
        if not isinstance(ref_metric, dict) or "value" not in ref_metric:
            continue
        q_metric = questioned.get(key) or {}
        rv, qv = ref_metric.get("value"), q_metric.get("value")
        if rv is None or qv is None:
            delta = None
        else:
            delta = float(qv) - float(rv)
        deltas[key] = {
            "reference": rv,
            "questioned": qv,
            "questioned_minus_reference": delta,
            "unit": ref_metric.get("unit"),
            "about": ref_metric.get("about"),
        }
    return deltas


def interpret_condition_delta(deltas: dict, same_format: bool) -> list[str]:
    """Cautious sentences. They never call a page older or younger."""
    lines = []
    light = (deltas.get("paper_lightness_l_star") or {}).get("questioned_minus_reference")
    if light is not None and abs(light) > 12:
        lines.append(
            f"Overall paper lightness differs by {light:+.1f} L*. Exposure or the scanner can do that on their own, "
            "so the other gaps below should not be read as a change in the paper."
        )
    yellow = (deltas.get("yellowing_b_star") or {}).get("questioned_minus_reference")
    if yellow is not None and abs(yellow) > 3:
        direction = "higher" if yellow > 0 else "lower"
        lines.append(
            f"The questioned scan has a {direction} CIE b* by {abs(yellow):.1f}. "
            "That is a difference in the file's yellow-blue balance, not an age."
        )
    contrast = (deltas.get("ink_contrast") or {}).get("questioned_minus_reference")
    if contrast is not None and abs(contrast) > 8:
        lines.append(
            f"Ink contrast differs by {contrast:+.1f} L*. Fainter writing in the file can be the pen, the scan, or a faint original."
        )
    speckle = (deltas.get("speckle_per_million") or {}).get("questioned_minus_reference")
    if speckle is not None and abs(speckle) > 40:
        lines.append(
            f"The speckle count differs by {speckle:+.0f} per million paper pixels. "
            "Dust, paper texture, and compression can all move this count."
        )
    grain = (deltas.get("grain") or {}).get("questioned_minus_reference")
    if grain is not None and abs(grain) > 1.5:
        lines.append(
            f"High-frequency paper grain differs by {grain:+.2f}. Different scanners and JPEG settings do this."
        )
    if not same_format:
        lines.append("The two files are not the same image format, so compression history is not matched.")
    if not lines:
        lines.append("No large visual-condition gap showed up between these two scans. That is not a finding that they match in age or origin.")
    return lines
