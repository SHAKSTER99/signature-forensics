"""Open an uploaded page as an RGB array, including one rendered PDF page."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from sigforensics.errors import EncryptedPdf, UserError
from sigforensics.forensics.metadata import file_kind

MAX_EDGE = 1400
MAX_PIXELS = 24_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def suggest_signature_roi(rgb: np.ndarray) -> dict | None:
    """A wide dark mark, preferably low on the page. Returns None when nothing stands out."""
    gray = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
    height, width = gray.shape
    scale = min(1.0, 480.0 / max(height, width))
    if scale < 1:
        small = np.asarray(
            Image.fromarray(gray.astype(np.uint8)).resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.BILINEAR,
            ),
            dtype=np.float32,
        )
    else:
        small = gray
    level = float(np.percentile(small, 60))
    ink = small < (level - 25)
    sh, sw = ink.shape
    seen = np.zeros_like(ink, dtype=bool)
    best = None
    best_score = 0.0
    ys, xs = np.nonzero(ink)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if seen[y, x]:
            continue
        stack = [(y, x)]
        seen[y, x] = True
        miny = maxy = y
        minx = maxx = x
        area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            miny, maxy = min(miny, cy), max(maxy, cy)
            minx, maxx = min(minx, cx), max(maxx, cx)
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < sh and 0 <= nx < sw and ink[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        box_h = maxy - miny + 1
        box_w = maxx - minx + 1
        if box_h < 4 or box_w < 8:
            continue
        aspect = box_w / box_h
        frac = area / float(ink.size)
        if not (1.4 <= aspect <= 8.0 and 0.004 <= frac <= 0.18):
            continue
        cy = (miny + maxy) / 2 / sh
        lower = 1.0 if cy > 0.45 else 0.45
        score = frac * lower * (1.0 - min(abs(aspect - 3.0) / 6.0, 0.8))
        if score > best_score:
            best_score = score
            best = (minx, miny, box_w, box_h)
    if best is None:
        return None
    x, y, w, h = best
    pad_x = int(w * 0.08)
    pad_y = int(h * 0.12)
    x = max(0, x - pad_x)
    y = max(0, y - pad_y)
    w = min(sw - x, w + 2 * pad_x)
    h = min(sh - y, h + 2 * pad_y)
    inv = 1.0 / scale
    return {
        "x": int(round(x * inv)),
        "y": int(round(y * inv)),
        "w": int(round(w * inv)),
        "h": int(round(h * inv)),
        "score": float(best_score),
    }


def downscale(rgb: np.ndarray, max_edge: int = MAX_EDGE) -> tuple[np.ndarray, float]:
    height, width = rgb.shape[:2]
    long_edge = max(height, width)
    if long_edge <= max_edge:
        return rgb, 1.0
    scale = max_edge / long_edge
    resized = Image.fromarray(rgb).resize(
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        Image.Resampling.LANCZOS,
    )
    return np.asarray(resized.convert("RGB")), scale


def scale_roi(roi: tuple[int, int, int, int], scale: float, width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = [int(round(v * scale)) for v in roi]
    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))
    w = max(1, min(width - x, w))
    h = max(1, min(height - y, h))
    return x, y, w, h


def open_raster(data: bytes, page: int = 0) -> dict:
    """Return the analysis image and how its pixels map back to the source."""
    kind = file_kind(data)
    if kind == "pdf":
        rgb, page_count = render_pdf_page(data, page)
        return {
            "rgb": rgb,
            "kind": "pdf",
            "page": page,
            "page_count": page_count,
            "coordinate_space": "rendered",
            "natural_width": rgb.shape[1],
            "natural_height": rgb.shape[0],
            "scale_from_natural": 1.0,
        }
    if kind not in {"png", "jpeg", "tiff"}:
        raise UserError("Use a PNG, JPEG, TIFF, or PDF.")
    try:
        image = Image.open(io.BytesIO(data))
        frames = int(getattr(image, "n_frames", 1) or 1)
        if page < 0 or page >= frames:
            raise UserError(f"This image has {frames} frame(s); frame {page} is outside that range.")
        if page:
            image.seek(page)
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, (255, 255, 255))
            background.paste(image, mask=image.getchannel("A"))
            image = background
        else:
            image = image.convert("RGB")
        rgb = np.asarray(image)
    except UserError:
        raise
    except Image.DecompressionBombError as exc:
        raise UserError("That image expands to more pixels than this tool will decode.") from exc
    except Exception as exc:  # noqa: BLE001
        raise UserError("Could not read that image.") from exc
    if rgb.shape[0] * rgb.shape[1] > MAX_PIXELS:
        raise UserError("That image has more pixels than this tool will analyse.")
    return {
        "rgb_natural": rgb,
        "kind": kind,
        "page": page,
        "page_count": frames,
        "coordinate_space": "natural",
        "natural_width": int(rgb.shape[1]),
        "natural_height": int(rgb.shape[0]),
    }


def analysis_image(opened: dict) -> tuple[np.ndarray, float]:
    if opened["kind"] == "pdf":
        return opened["rgb"], 1.0
    return downscale(opened["rgb_natural"], MAX_EDGE)


def render_pdf_page(data: bytes, page: int) -> tuple[np.ndarray, int]:
    try:
        import pymupdf
    except ImportError as exc:
        raise UserError("PDF rendering needs PyMuPDF, which is not installed. Metadata inspection still works.") from exc
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise UserError("Could not open that PDF.") from exc
    try:
        if document.page_count <= 0:
            raise UserError("The PDF has no pages.")
        if page < 0 or page >= document.page_count:
            raise UserError(f"This PDF has {document.page_count} page(s); page {page} is outside that range.")
        pdf_page = document.load_page(page)
        rect = pdf_page.rect
        long_edge = max(float(rect.width), float(rect.height), 1.0)
        zoom = min(3.0, MAX_EDGE / long_edge)
        matrix = pymupdf.Matrix(zoom, zoom)
        try:
            pixmap = pdf_page.get_pixmap(matrix=matrix, alpha=False, colorspace=pymupdf.csRGB)
        except Exception as exc:  # noqa: BLE001
            if document.is_encrypted:
                raise EncryptedPdf("This PDF is encrypted. This tool does not remove passwords.") from exc
            raise UserError("Could not render that PDF page.") from exc
        if pixmap.width * pixmap.height > MAX_PIXELS:
            raise UserError("That PDF page renders to more pixels than this tool will analyse.")
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        return np.asarray(image), int(document.page_count)
    finally:
        document.close()


def preview_jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()
