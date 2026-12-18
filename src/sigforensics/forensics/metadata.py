"""EXIF, PDF Info/XMP, and incremental-save inspection.

Timestamps are read, not trusted. A clock, a converter, and an editor can all
write a date that does not match when the page was created.
"""

from __future__ import annotations

import io
import re
from datetime import datetime, timedelta, timezone

from PIL import Image, ExifTags

from sigforensics.errors import UserError

_PDF_DATE = re.compile(
    r"D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?([Zz]|[+\-]\d{2}'\d{2}')?"
)
_EXIF_ALLOW = {
    "Make", "Model", "Software", "DateTime", "DateTimeOriginal", "DateTimeDigitized",
    "Orientation", "XResolution", "YResolution", "Artist", "ImageDescription",
    "HostComputer", "LensModel",
}


def file_kind(data: bytes) -> str:
    if data.startswith(b"%PDF"):
        return "pdf"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"II*\x00") or data.startswith(b"MM\x00*"):
        return "tiff"
    return "unknown"


def parse_pdf_date(value: str | None) -> datetime | None:
    if not value:
        return None
    match = _PDF_DATE.search(str(value).strip())
    if not match:
        return None
    parts = []
    for index, default in enumerate((1, 1, 1, 0, 0, 0), start=1):
        raw = match.group(index)
        parts.append(int(raw) if raw else default)
    year, month, day, hour, minute, second = parts
    month = min(max(month, 1), 12)
    day = min(max(day, 1), 28 if month == 2 else 30 if month in {4, 6, 9, 11} else 31)
    tz = timezone.utc
    zone = match.group(7)
    if zone and zone not in {"Z", "z"}:
        sign = 1 if zone[0] == "+" else -1
        zh = int(zone[1:3])
        zm = int(zone[4:6])
        tz = timezone(sign * timedelta(hours=zh, minutes=zm))
    try:
        return datetime(year, month, day, hour, minute, second, tzinfo=tz)
    except ValueError:
        return None


def parse_exif_date(value: str | None) -> datetime | None:
    if not value:
        return None
    text = str(value).strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d"):
        try:
            return datetime.strptime(text[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _flag(flag_id: str, severity: str, text: str, **extra) -> dict:
    item = {"id": flag_id, "severity": severity, "text": text}
    item.update(extra)
    return item


def inspect_bytes(data: bytes, filename: str, now: datetime | None = None) -> dict:
    if not data:
        raise UserError("The file is empty.")
    now = now or datetime.now(timezone.utc)
    kind = file_kind(data)
    result = {
        "filename": filename,
        "kind": kind,
        "size_bytes": len(data),
        "flags": [],
        "pdf": None,
        "exif": None,
    }
    if kind == "pdf":
        result["pdf"] = _inspect_pdf(data, result["flags"], now)
    elif kind in {"jpeg", "tiff", "png"}:
        result["exif"] = _inspect_image(data, result["flags"], now, kind)
    else:
        raise UserError("Use a PNG, JPEG, TIFF, or PDF.")
    return result


def _inspect_image(data: bytes, flags: list, now: datetime, kind: str) -> dict:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:  # noqa: BLE001
        raise UserError("Could not read that image.") from exc
    info = {
        "format": image.format,
        "mode": image.mode,
        "width": image.width,
        "height": image.height,
        "frames": int(getattr(image, "n_frames", 1) or 1),
        "tags": {},
        "gps_present": False,
        "gps": None,
    }
    exif = image.getexif()
    if exif:
        for tag_id, value in exif.items():
            name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if name in _EXIF_ALLOW and not isinstance(value, bytes):
                info["tags"][name] = _short(value)
        gps_ifd = None
        try:
            gps_ifd = exif.get_ifd(0x8825)
        except Exception:
            gps_ifd = None
        if gps_ifd:
            info["gps_present"] = True
            info["gps"] = _gps_dict(gps_ifd)
            flags.append(_flag(
                "exif_gps", "info",
                "EXIF GPS tags are present. They describe the file, which may be the scanner rather than the document.",
            ))
    for key in ("DateTime", "DateTimeOriginal", "DateTimeDigitized"):
        parsed = parse_exif_date(info["tags"].get(key))
        if parsed and parsed > now + timedelta(days=2):
            flags.append(_flag(
                "future_timestamp", "review",
                f"EXIF {key} ({info['tags'].get(key)}) is after the current time. "
                "A wrong clock or an edited tag both look like this.",
                field=key,
            ))
    if kind == "png" and not info["tags"]:
        flags.append(_flag(
            "no_exif", "info",
            "This image has no EXIF dates or device tags. Many scanners and PNG exports omit them. Absence is not a finding.",
        ))
    return info


def _gps_dict(gps_ifd: dict) -> dict:
    names = {ExifTags.GPSTAGS.get(key, str(key)): value for key, value in gps_ifd.items() if not isinstance(value, bytes)}
    lat = _dms_to_degrees(names.get("GPSLatitude"), names.get("GPSLatitudeRef"))
    lon = _dms_to_degrees(names.get("GPSLongitude"), names.get("GPSLongitudeRef"))
    out = {"latitude": lat, "longitude": lon}
    if "GPSAltitude" in names:
        out["altitude"] = _short(names["GPSAltitude"])
    return out


def _dms_to_degrees(dms, ref) -> float | None:
    if not dms or not isinstance(dms, (tuple, list)) or len(dms) < 3:
        return None
    try:
        degrees = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
    except (TypeError, ValueError):
        return None
    if ref in {"S", "W", b"S", b"W"}:
        degrees = -degrees
    return degrees


def _inspect_pdf(data: bytes, flags: list, now: datetime) -> dict:
    eof_count = data.count(b"%%EOF")
    prev_count = len(re.findall(br"/Prev\b", data))
    info = {
        "eof_markers": int(eof_count),
        "prev_markers": int(prev_count),
        "incremental_update": eof_count > 1 or prev_count > 0,
        "encrypted": False,
        "page_count": None,
        "info": {},
        "xmp": {},
        "embedded_images": [],
        "embedded_image_scan_truncated": False,
    }
    if prev_count > 0:
        flags.append(_flag(
            "incremental_update", "review",
            "The PDF trailer chain contains /Prev, which is how an incremental save records an earlier version. "
            "Ordinary editors do this when they save changes. It is a reason to look, not a finding of alteration.",
        ))
    elif eof_count > 1:
        flags.append(_flag(
            "multiple_eof", "info",
            f"The file contains {eof_count} %%EOF markers. Linearized PDFs and incremental saves both do this.",
        ))

    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        flags.append(_flag("pdf_parse", "info", "The PDF structure could not be fully read. Byte-level markers above are still reported."))
        info["parse_error"] = exc.__class__.__name__
        return info

    try:
        info["encrypted"] = bool(reader.is_encrypted)
    except Exception:
        info["encrypted"] = False
    if info["encrypted"]:
        flags.append(_flag(
            "encrypted_pdf", "info",
            "The PDF reports encryption. This tool does not remove passwords. Metadata may be incomplete.",
        ))
    try:
        info["page_count"] = len(reader.pages)
    except Exception:
        info["page_count"] = None

    raw_info = {}
    try:
        meta = reader.metadata
        if meta:
            for key, value in meta.items():
                raw_info[str(key).lstrip("/")] = _short(value)
    except Exception:
        raw_info = {}
    info["info"] = raw_info
    created = parse_pdf_date(raw_info.get("CreationDate"))
    modified = parse_pdf_date(raw_info.get("ModDate"))
    info["creation_parsed"] = created.isoformat() if created else None
    info["modification_parsed"] = modified.isoformat() if modified else None
    if created and modified and modified + timedelta(minutes=1) < created:
        flags.append(_flag(
            "mod_before_creation", "review",
            "The modification time is earlier than the creation time. Clock skew and edited metadata both produce this.",
            creation=info["creation_parsed"],
            modification=info["modification_parsed"],
        ))
    for label, parsed in (("CreationDate", created), ("ModDate", modified)):
        if parsed and parsed > now + timedelta(days=2):
            flags.append(_flag(
                "future_timestamp", "review",
                f"PDF {label} is after the current time. A wrong clock or an edited date both look like this.",
                field=label,
            ))
    creator = raw_info.get("Creator") or ""
    producer = raw_info.get("Producer") or ""
    if creator and producer and _norm_tool(creator) != _norm_tool(producer):
        flags.append(_flag(
            "creator_producer_differ", "info",
            f"Creator ({creator}) and Producer ({producer}) name different tools. "
            "That is common when one program writes a file another program saves. It is not, by itself, a mismatch that proves editing.",
        ))
    if not created and not modified:
        flags.append(_flag(
            "missing_pdf_dates", "info",
            "The PDF Info dictionary has no creation or modification time. Many generators omit them.",
        ))

    info["xmp"] = _xmp(reader)
    xmp_created = parse_pdf_date(info["xmp"].get("CreateDate")) or parse_exif_date(info["xmp"].get("CreateDate"))
    if created and xmp_created and abs((created - xmp_created).total_seconds()) > 2 * 86400:
        flags.append(_flag(
            "xmp_info_date_gap", "review",
            "PDF Info creation time and XMP CreateDate differ by more than two days.",
        ))

    images, truncated = _embedded_images(reader)
    info["embedded_images"] = images
    info["embedded_image_scan_truncated"] = truncated
    if truncated:
        flags.append(_flag(
            "image_scan_truncated", "info",
            "Embedded-image listing stopped after the first 30 pages.",
        ))
    resolutions = {(item.get("width"), item.get("height")) for item in images if item.get("width")}
    if len(resolutions) > 1:
        flags.append(_flag(
            "mixed_image_resolutions", "info",
            f"Embedded images have more than one pixel size ({len(resolutions)} sizes). "
            "A page assembled from different pictures can look like this, and so can a normal illustrated document.",
        ))
    return info


def _xmp(reader) -> dict:
    out = {}
    try:
        xmp = reader.xmp_metadata
    except Exception:
        return out
    if not xmp:
        return out
    for attr in ("dc_creator", "dc_title", "pdf_producer", "xmp_create_date", "xmp_modify_date", "xmp_creator_tool"):
        if hasattr(xmp, attr):
            try:
                value = getattr(xmp, attr)
            except Exception:
                continue
            if value:
                out[attr] = _short(value)
    # Common raw names, when the helper properties are empty.
    raw = getattr(xmp, "rdf_root", None) or getattr(xmp, "xml", None)
    if raw is not None and not out:
        text = _short(raw, limit=1500)
        out["raw_excerpt"] = text
    return out


def _embedded_images(reader) -> tuple[list[dict], bool]:
    found = []
    truncated = False
    pages = list(reader.pages)[:30]
    if len(reader.pages) > 30:
        truncated = True
    for index, page in enumerate(pages):
        images = getattr(page, "images", None)
        if not images:
            continue
        for image in images:
            item = {"page": index}
            for attr, key in (("name", "name"), ("width", "width"), ("height", "height")):
                if hasattr(image, attr):
                    try:
                        item[key] = _jsonish(getattr(image, attr))
                    except Exception:
                        continue
            found.append(item)
            if len(found) >= 40:
                return found, True
    return found, truncated


def _norm_tool(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _short(value, limit: int = 300) -> str:
    text = str(value).replace("\x00", "")
    if len(text) > limit:
        return text[:limit] + "…"
    return text


def _jsonish(value):
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return _short(value)
