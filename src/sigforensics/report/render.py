"""Turn an analysis dict into JSON-safe data and a standalone HTML report."""

from __future__ import annotations

import html
import math
import re
from datetime import datetime, timezone

from sigforensics import __version__
from sigforensics.disclaimers import DISCLAIMER

_B64 = re.compile(r"^[A-Za-z0-9+/=\s]+$")


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, 4)
    # numpy scalars
    if hasattr(value, "item"):
        return json_safe(value.item())
    return str(value)


def envelope(payload: dict, notices: list[str] | None = None, fixture: bool = False) -> dict:
    body = {
        "tool": "sigforensics",
        "version": __version__,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "disclaimer": DISCLAIMER,
        "fixture": fixture,
        "notices": notices or [],
    }
    body.update(payload)
    safe = json_safe(body)
    safe["report_html"] = render_html(safe)
    return safe


def render_html(report: dict) -> str:
    parts = [
        "<!DOCTYPE html>",
        "<html lang=\"en\"><head><meta charset=\"utf-8\">",
        "<title>Signature forensics report</title>",
        "<style>",
        "body{margin:0;background:#f3efe4;color:#1b1914;font:16px/1.5 Georgia,serif;}",
        "main{max-width:880px;margin:0 auto;padding:32px 20px 64px;}",
        "h1,h2{font-weight:600;letter-spacing:-0.02em;}",
        "h1{font-size:32px;margin:0 0 8px;}",
        ".banner{border:1px solid #8f3d32;padding:12px 14px;margin:16px 0;}",
        ".note{border-top:1px solid #ddd4c3;padding:8px 0;color:#3f3a32;}",
        "table{border-collapse:collapse;width:100%;margin:8px 0 20px;}",
        "th,td{text-align:left;vertical-align:top;border-bottom:1px solid #ddd4c3;padding:6px 8px;font-variant-numeric:tabular-nums;}",
        "th{font:12px/1.4 ui-monospace,monospace;letter-spacing:.04em;text-transform:uppercase;color:#5e584c;}",
        ".review{color:#8a5a12;}",
        "img{max-width:100%;height:auto;border:1px solid #ddd4c3;}",
        "footer{margin-top:28px;color:#5e584c;font-size:14px;}",
        "</style></head><body><main>",
        "<h1>Signature forensics report</h1>",
        f"<p>Generated {_e(report.get('generated_utc'))} · sigforensics {_e(report.get('version'))}</p>",
        f"<div class=\"banner\">{_e(report.get('disclaimer'))}</div>",
    ]
    if report.get("fixture"):
        parts.append("<p class=\"note\">This report was run on a synthetic fixture, not on a real person's document.</p>")
    for note in report.get("notices") or []:
        parts.append(f"<p class=\"note\">{_e(note)}</p>")
    if "verification" in report:
        parts.extend(_verification(report["verification"]))
    if "document" in report:
        parts.extend(_document(report["document"]))
    if "comparison" in report:
        parts.extend(_comparison(report["comparison"]))
    if "metadata" in report and "document" not in report:
        parts.extend(_metadata(report["metadata"]))
    parts.append("<footer>Screening aid only. Do not treat this page as a determination.</footer>")
    parts.append("</main></body></html>")
    return "".join(parts)


def _e(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _verification(data: dict) -> list[str]:
    spread = (data.get("reference_spread") or {}).get("euclidean") or {}
    rows = [
        "<h2>Signature comparison</h2>",
        f"<p>Backend: {_e(data.get('backend'))}. Feature dimension {_e(data.get('feature_dim'))}. Script {_e(data.get('script'))}.</p>",
        f"<p>{_e(data.get('backend_detail'))}</p>",
        "<table><tr><th>Reference spread</th><th>Min</th><th>Mean</th><th>Max</th></tr>",
        "<tr><td>Euclidean, reference to reference</td>"
        f"<td>{_num(spread.get('min'))}</td><td>{_num(spread.get('mean'))}</td><td>{_num(spread.get('max'))}</td></tr></table>",
        "<table><tr><th>Questioned</th><th>Nearest reference</th><th>Euclidean</th><th>Cosine</th><th>Screening</th></tr>",
    ]
    for item in data.get("questioned") or []:
        screening = item.get("screening") or {}
        rows.append(
            "<tr>"
            f"<td>{_e(item.get('name'))}</td>"
            f"<td>{_e(item.get('nearest_reference'))}</td>"
            f"<td>{_num(item.get('euclidean_nearest'))}</td>"
            f"<td>{_num(item.get('cosine_nearest'))}</td>"
            f"<td>{_e(screening.get('label'))}. {_e(screening.get('text'))}</td>"
            "</tr>"
        )
    rows.append("</table>")
    return rows


def _document(data: dict) -> list[str]:
    rows = ["<h2>Page consistency</h2>", f"<p>{_e(data.get('filename'))}, {_e(data.get('kind'))}, page {_e(data.get('page'))}.</p>"]
    measurements = (data.get("consistency") or {}).get("measurements") or {}
    rows.append("<table><tr><th>Measurement</th><th>Value</th></tr>")
    for key in (
        "delta_e_ab", "noise_std_roi", "noise_std_context", "noise_ratio",
        "wavelet_ratio", "ela_ratio", "illumination_offset", "blockiness_gap",
        "paper_pixels_roi", "paper_pixels_context",
    ):
        if key in measurements:
            rows.append(f"<tr><td>{_e(key)}</td><td>{_num(measurements.get(key))}</td></tr>")
    rows.append("</table>")
    rows.extend(_flags((data.get("consistency") or {}).get("flags") or []))
    rows.extend(_condition_table("Page condition", data.get("page_condition") or {}))
    image = data.get("ela_png_base64")
    if isinstance(image, str) and _B64.fullmatch(image):
        rows.append("<h2>Error Level Analysis</h2>")
        rows.append(f"<img alt=\"Error level analysis heatmap\" src=\"data:image/png;base64,{image}\">")
    if data.get("metadata"):
        rows.extend(_metadata(data["metadata"]))
    return rows


def _comparison(data: dict) -> list[str]:
    rows = ["<h2>Visual condition comparison</h2>"]
    for line in data.get("interpretation") or []:
        rows.append(f"<p>{_e(line)}</p>")
    rows.append("<table><tr><th>Indicator</th><th>Reference</th><th>Questioned</th><th>Difference</th></tr>")
    for key, item in (data.get("deltas") or {}).items():
        rows.append(
            "<tr>"
            f"<td>{_e(key)}</td>"
            f"<td>{_num(item.get('reference'))}</td>"
            f"<td>{_num(item.get('questioned'))}</td>"
            f"<td>{_num(item.get('questioned_minus_reference'))}</td>"
            "</tr>"
        )
    rows.append("</table>")
    return rows


def _condition_table(title: str, condition: dict) -> list[str]:
    rows = [f"<h2>{_e(title)}</h2>", "<table><tr><th>Indicator</th><th>Value</th><th>What it describes</th></tr>"]
    for key, item in condition.items():
        if not isinstance(item, dict) or "value" not in item:
            continue
        rows.append(
            f"<tr><td>{_e(key)}</td><td>{_num(item.get('value'))} {_e(item.get('unit'))}</td><td>{_e(item.get('about'))}</td></tr>"
        )
    rows.append("</table>")
    return rows


def _flags(flags: list) -> list[str]:
    rows = ["<h2>Review flags</h2>", "<ul>"]
    for flag in flags:
        css = "review" if flag.get("severity") == "review" else ""
        rows.append(f"<li class=\"{css}\"><strong>{_e(flag.get('severity'))}</strong> · {_e(flag.get('id'))}. {_e(flag.get('text'))}</li>")
    rows.append("</ul>")
    return rows


def _metadata(meta: dict) -> list[str]:
    rows = ["<h2>File metadata</h2>", f"<p>{_e(meta.get('filename'))} · {_e(meta.get('kind'))} · {_e(meta.get('size_bytes'))} bytes</p>"]
    rows.extend(_flags(meta.get("flags") or []))
    pdf = meta.get("pdf") or {}
    if pdf:
        rows.append("<table><tr><th>PDF field</th><th>Value</th></tr>")
        for key, value in (pdf.get("info") or {}).items():
            rows.append(f"<tr><td>{_e(key)}</td><td>{_e(value)}</td></tr>")
        rows.append(f"<tr><td>%%EOF markers</td><td>{_e(pdf.get('eof_markers'))}</td></tr>")
        rows.append(f"<tr><td>/Prev markers</td><td>{_e(pdf.get('prev_markers'))}</td></tr>")
        rows.append("</table>")
    tags = (meta.get("exif") or {}).get("tags") or {}
    if tags:
        rows.append("<table><tr><th>EXIF</th><th>Value</th></tr>")
        for key, value in tags.items():
            rows.append(f"<tr><td>{_e(key)}</td><td>{_e(value)}</td></tr>")
        rows.append("</table>")
    return rows


def _num(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return _e(value)
