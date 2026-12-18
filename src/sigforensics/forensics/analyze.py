"""Page consistency, two-document condition comparison, and shared loading."""

from __future__ import annotations

import base64

from sigforensics.disclaimers import CONDITION_DISCLAIMER, ELA_NOTE
from sigforensics.errors import UserError
from sigforensics.forensics.condition import condition_delta, interpret_condition_delta, visual_condition
from sigforensics.forensics.consistency import compare_region
from sigforensics.forensics.metadata import file_kind, inspect_bytes
from sigforensics.forensics.raster import (
    analysis_image,
    open_raster,
    preview_jpeg,
    scale_roi,
    suggest_signature_roi,
)
from sigforensics.forensics.residuals import ela_display_png


def display_name(name: str | None) -> str:
    text = (name or "upload").replace("\\", "/").split("/")[-1].replace("\x00", "")
    text = text.strip() or "upload"
    return text[:180]


def _roi_tuple(roi: dict | tuple | None) -> tuple[int, int, int, int] | None:
    if roi is None:
        return None
    if isinstance(roi, dict):
        values = (roi.get("x"), roi.get("y"), roi.get("w"), roi.get("h"))
    else:
        values = tuple(roi)
    if any(v is None or v == "" for v in values):
        return None
    try:
        x, y, w, h = (int(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise UserError("The region must be four whole numbers: x, y, width, height.") from exc
    if w < 8 or h < 8:
        raise UserError("The region is too small. Draw a box at least 8 by 8 pixels.")
    return x, y, w, h


def render_preview(data: bytes, page: int = 0) -> dict:
    opened = open_raster(data, page)
    rgb, _scale = analysis_image(opened)
    suggestion = suggest_signature_roi(rgb)
    return {
        "kind": opened["kind"],
        "page": opened["page"],
        "page_count": opened["page_count"],
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "coordinate_space": "preview",
        "suggested_roi": suggestion,
        "preview_jpeg_base64": base64.b64encode(preview_jpeg(rgb)).decode("ascii"),
        "note": "The preview is the raster that will be analysed. Region coordinates are pixels of this preview.",
    }


def analyze_document(data: bytes, filename: str, page: int = 0, roi=None, coordinate_space: str | None = None, now=None) -> dict:
    opened = open_raster(data, page)
    rgb, scale = analysis_image(opened)
    requested = _roi_tuple(roi)
    auto = requested is None
    if auto:
        suggestion = suggest_signature_roi(rgb)
        if suggestion is None:
            raise UserError("No signature region stood out on this page. Draw a box around the signature, including some of the surrounding paper.")
        roi_analysis = (suggestion["x"], suggestion["y"], suggestion["w"], suggestion["h"])
    else:
        space = coordinate_space or "natural"
        if opened["kind"] != "pdf" and space == "natural":
            roi_analysis = scale_roi(requested, scale, rgb.shape[1], rgb.shape[0])
        else:
            roi_analysis = scale_roi(requested, 1.0, rgb.shape[1], rgb.shape[0])
    source_format = "pdf" if opened["kind"] == "pdf" else opened["kind"]
    compared = compare_region(rgb, roi_analysis, source_format)
    ela = compared.pop("ela")
    png = ela_display_png(ela, compared["roi"])
    meta = inspect_bytes(data, display_name(filename), now=now)
    page_condition = visual_condition(rgb)
    return {
        "filename": display_name(filename),
        "kind": opened["kind"],
        "page": opened["page"],
        "page_count": opened["page_count"],
        "analysis_width": int(rgb.shape[1]),
        "analysis_height": int(rgb.shape[0]),
        "coordinate_space": "rendered" if opened["kind"] == "pdf" else "natural",
        "scale_from_natural": scale if opened["kind"] != "pdf" else 1.0,
        "roi_auto": auto,
        "roi": {
            "x": compared["roi"][0],
            "y": compared["roi"][1],
            "w": compared["roi"][2],
            "h": compared["roi"][3],
            "space": "analysis_pixels",
        },
        "consistency": {"measurements": compared["measurements"], "flags": compared["flags"]},
        "page_condition": page_condition,
        "condition_disclaimer": CONDITION_DISCLAIMER,
        "ela_note": ELA_NOTE,
        "ela_png_base64": base64.b64encode(png).decode("ascii"),
        "metadata": meta,
    }


def compare_documents(reference: bytes, reference_name: str, questioned: bytes, questioned_name: str, reference_page: int = 0, questioned_page: int = 0) -> dict:
    ref_open = open_raster(reference, reference_page)
    q_open = open_raster(questioned, questioned_page)
    ref_rgb, _ = analysis_image(ref_open)
    q_rgb, _ = analysis_image(q_open)
    ref_condition = visual_condition(ref_rgb)
    q_condition = visual_condition(q_rgb)
    deltas = condition_delta(ref_condition, q_condition)
    same_format = file_kind(reference) == file_kind(questioned)
    return {
        "reference": {"filename": display_name(reference_name), "kind": ref_open["kind"], "page": ref_open["page"], "condition": ref_condition},
        "questioned": {"filename": display_name(questioned_name), "kind": q_open["kind"], "page": q_open["page"], "condition": q_condition},
        "deltas": deltas,
        "same_format": same_format,
        "interpretation": interpret_condition_delta(deltas, same_format),
        "condition_disclaimer": CONDITION_DISCLAIMER,
    }
