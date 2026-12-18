"""Abstract pen-stroke fixtures and synthetic pages.

This module rebuilds the bundled demo set. It does not take a reference
signature, and it has no operation that imitates someone else's writing.
The strokes are labeled synthetic. They are not Arabic writing and they are
not a stand-in for an Arabic corpus.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sigforensics.data.splits import assign_splits

PAGE_SIZE = (1100, 800)  # height, width
SIGNATURE_ROI = (120, 760, 520, 180)  # x, y, w, h on the page


def render_signature(writer: int, variant: int, size: tuple[int, int] = (200, 480)) -> Image.Image:
    """Return an RGB image of dark abstract strokes for ``writer`` (1..6)."""
    if writer < 1 or writer > 6:
        raise ValueError("Synthetic writers are numbered 1 through 6.")
    height, width = size
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(10_000 * writer + variant)
    jitter = rng.integers(-8, 9, size=2)
    thickness = int(6 + (variant % 2))
    ink = int(10 + rng.integers(0, 30))
    points = _points(writer, width, height)
    # A small shape change between genuine samples of the same writer.
    index = int(variant % len(points))
    px, py = points[index]
    points = list(points)
    points[index] = (int(px + rng.integers(-14, 15)), int(py + rng.integers(-12, 13)))
    shifted = [(int(x + jitter[0]), int(y + jitter[1])) for x, y in points]
    draw.line(shifted, fill=ink, width=thickness, joint="curve")
    extra = _extra_stroke(writer, width, height, jitter, rng)
    if extra:
        draw.line(extra, fill=ink, width=max(2, thickness - 1), joint="curve")
    return image.convert("RGB")


def _points(writer: int, width: int, height: int) -> list[tuple[int, int]]:
    def scale(pairs):
        return [(int(x * width), int(y * height)) for x, y in pairs]

    shapes = {
        1: [(0.06, 0.55), (0.22, 0.32), (0.40, 0.68), (0.58, 0.30), (0.76, 0.62), (0.94, 0.42)],
        2: [(0.06, 0.72), (0.14, 0.18), (0.24, 0.78), (0.34, 0.16), (0.46, 0.76), (0.58, 0.18), (0.70, 0.74), (0.82, 0.20), (0.94, 0.70)],
        3: [(0.05, 0.70), (0.16, 0.28), (0.28, 0.72), (0.40, 0.26), (0.52, 0.74), (0.64, 0.24), (0.76, 0.76), (0.90, 0.30)],
        4: [(0.18, 0.50), (0.32, 0.22), (0.62, 0.22), (0.82, 0.50), (0.62, 0.78), (0.32, 0.78), (0.28, 0.50), (0.48, 0.40), (0.58, 0.55)],
        5: [(0.08, 0.62), (0.92, 0.58)],
        6: [(0.12, 0.62), (0.20, 0.28), (0.32, 0.62), (0.44, 0.28), (0.56, 0.62), (0.68, 0.28), (0.80, 0.62), (0.90, 0.36)],
    }
    return scale(shapes[writer])


def _extra_stroke(writer: int, width: int, height: int, jitter, rng) -> list[tuple[int, int]] | None:
    if writer == 2:
        return [(int(0.08 * width + jitter[0]), int(0.82 * height)), (int(0.92 * width + jitter[0]), int(0.80 * height))]
    if writer == 5:
        crest = [
            (0.08, 0.62), (0.14, 0.16), (0.22, 0.62),
            (0.30, 0.40), (0.92, 0.42),
        ]
        return [(int(x * width + jitter[0]), int(y * height + jitter[1])) for x, y in crest]
    if writer == 6:
        # A second, flatter band so the row of loops is not the only structure.
        return [(int(0.10 * width), int(0.78 * height)), (int(0.88 * width), int(0.76 * height + rng.integers(-4, 5)))]
    return None


def _paper(height: int, width: int, color: tuple[int, int, int], noise: float, seed: int, specks: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:] = np.array(color, dtype=np.float32)
    if noise:
        base += rng.normal(0, noise, size=base.shape)
    image = np.clip(base, 0, 255).astype(np.uint8)
    if specks:
        ys = rng.integers(0, height, size=specks)
        xs = rng.integers(0, width, size=specks)
        image[ys, xs] = (110, 70, 45)
        # A few slightly larger spots.
        for _ in range(specks // 20):
            y = int(rng.integers(2, height - 2))
            x = int(rng.integers(2, width - 2))
            image[y - 1:y + 2, x - 1:x + 2] = (130, 85, 50)
    return image


def _paint(page: np.ndarray, signature: Image.Image, x: int, y: int) -> None:
    strokes = np.asarray(signature.convert("RGB"))
    sh, sw = strokes.shape[:2]
    sh = min(sh, page.shape[0] - y)
    sw = min(sw, page.shape[1] - x)
    strokes = strokes[:sh, :sw]
    region = np.array(page[y:y + sh, x:x + sw])
    ink = strokes.mean(axis=2) < 210
    region[ink] = strokes[ink]
    page[y:y + sh, x:x + sw] = region


def _jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.array(Image.open(buffer).convert("RGB"))


def _blur(rgb: np.ndarray, sigma: float = 1.1) -> np.ndarray:
    from sigforensics.signet.preprocess import gaussian_blur
    channels = [gaussian_blur(rgb[..., i].astype(np.float64), sigma) for i in range(3)]
    return np.clip(np.stack(channels, axis=-1), 0, 255).astype(np.uint8)


def make_pages() -> dict[str, np.ndarray]:
    height, width = PAGE_SIZE
    x, y, rw, rh = SIGNATURE_ROI
    signature = render_signature(1, 1, size=(rh - 20, rw - 40))

    consistent = _paper(height, width, (232, 220, 196), noise=2.2, seed=11)
    _paint(consistent, signature, x + 20, y + 10)

    background = _paper(height, width, (232, 220, 196), noise=2.2, seed=11)
    background = _jpeg_roundtrip(background, 88)
    patch = _paper(rh, rw, (196, 214, 232), noise=13.0, seed=19)
    patch = np.clip(patch.astype(np.float32) * 0.78, 0, 255).astype(np.uint8)
    patch = _jpeg_roundtrip(patch, 25)
    _paint(patch, signature, 20, 10)
    spliced = background.copy()
    spliced[y:y + rh, x:x + rw] = patch

    bright = _paper(height, width, (248, 246, 242), noise=1.2, seed=3)
    _paint(bright, render_signature(1, 2, size=(rh - 20, rw - 40)), x + 20, y + 10)

    yellow = _paper(height, width, (214, 190, 142), noise=2.6, seed=5, specks=400)
    faint = render_signature(1, 3, size=(rh - 20, rw - 40))
    faint_arr = np.asarray(faint).astype(np.float32)
    # Still clearly ink, but fainter than the crisp black writing on the bright page.
    faint_arr = 255 - (255 - faint_arr) * 0.72
    _paint(yellow, Image.fromarray(faint_arr.astype(np.uint8)), x + 20, y + 10)
    yellow = _blur(yellow, 1.05)

    return {
        "consistent.png": consistent,
        "spliced.png": spliced,
        "bright.png": bright,
        "yellowed.png": yellow,
    }


def build_pdf(incremental: bool, bad_dates: bool) -> bytes:
    """A tiny PDF. The incremental fixture has a /Prev chain and a backwards modification time."""
    if bad_dates:
        created, modified = "D:20220315143000Z", "D:20191101090000Z"
    else:
        created, modified = "D:20220315143000Z", "D:20220316101500Z"
    producer = "Fixture Scanner"
    return _pdf_bytes(
        creator="Fixture Scanner",
        producer=producer,
        created=created,
        modified=modified,
        incremental=incremental,
        second_producer="Fixture PDF Editor" if incremental else None,
    )


def _pdf_bytes(creator: str, producer: str, created: str, modified: str, incremental: bool, second_producer: str | None) -> bytes:
    def info_dict(prod: str) -> bytes:
        return (
            f"<< /Creator ({creator}) /Producer ({prod}) "
            f"/CreationDate ({created}) /ModDate ({modified}) >>"
        ).encode("ascii")

    objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
        4: b"<< /Length 0 >>\nstream\nendstream",
        5: info_dict(producer),
    }
    first, xref_pos = _write_revision(objects, info_object=5, prev=None, start=b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    if not incremental:
        return first
    second_objects = {6: info_dict(second_producer or producer)}
    extra, _ = _write_revision(second_objects, info_object=6, prev=xref_pos, start=first, root_size=7)
    return extra


def _write_revision(objects: dict[int, bytes], info_object: int, prev: int | None, start: bytes, root_size: int | None = None) -> tuple[bytes, int]:
    body = bytearray()
    offsets = {}
    base = len(start)
    for number in sorted(objects):
        offsets[number] = base + len(body)
        body.extend(f"{number} 0 obj\n".encode("ascii"))
        body.extend(objects[number])
        if not objects[number].endswith(b"\n"):
            body.extend(b"\n")
        body.extend(b"endobj\n")
    xref_pos = base + len(body)
    numbers = sorted(objects)
    if prev is None:
        xref = bytearray(b"xref\n0 6\n")
        xref.extend(b"0000000000 65535 f \n")
        for number in range(1, 6):
            xref.extend(f"{offsets[number]:010d} 00000 n \n".encode("ascii"))
        size = 6
    else:
        first_number = numbers[0]
        xref = bytearray(f"xref\n{first_number} {len(numbers)}\n".encode("ascii"))
        for number in numbers:
            xref.extend(f"{offsets[number]:010d} 00000 n \n".encode("ascii"))
        size = root_size or (max(numbers) + 1)
    trailer = {
        "Size": size,
        "Root": "1 0 R",
        "Info": f"{info_object} 0 R",
    }
    trailer_body = f"<< /Size {trailer['Size']} /Root {trailer['Root']} /Info {trailer['Info']}"
    if prev is not None:
        trailer_body += f" /Prev {prev}"
    trailer_body += " >>"
    ending = (
        xref
        + b"trailer\n"
        + trailer_body.encode("ascii")
        + f"\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return start + bytes(body) + bytes(ending), xref_pos


def build_exif_jpeg(rgb: np.ndarray) -> bytes:
    image = Image.fromarray(rgb)
    exif = Image.Exif()
    exif[271] = "FixtureCam"
    exif[272] = "Labscan"
    exif[305] = "FixtureScanner 1.0"
    exif[306] = "2030:05:01 09:30:00"
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90, exif=exif.tobytes())
    return buffer.getvalue()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_bundled(dest: Path) -> dict:
    """Write the demo set and its manifest. Returns the manifest dict."""
    dest = Path(dest)
    sig_dir = dest / "signatures"
    doc_dir = dest / "documents"
    sig_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for writer in range(1, 7):
        for variant in range(1, 5):
            image = render_signature(writer, variant)
            name = f"w{writer:02d}_g{variant}.png"
            rel = f"signatures/{name}"
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            payload = buffer.getvalue()
            (dest / rel).write_bytes(payload)
            records.append({
                "sample_id": f"synthetic-w{writer:02d}-g{variant}",
                "relpath": rel,
                "writer_id": f"synthetic-w{writer:02d}",
                "label": "genuine",
                "script": "synthetic",
                "source": "bundled-synthetic",
                "licence": "CC0-1.0",
                "sha256": _sha256(payload),
                "width": image.width,
                "height": image.height,
                "notes": "Abstract pen stroke. Not a real person and not a forgery of one.",
            })
    splits = assign_splits([row["writer_id"] for row in records], seed=2026)
    for row in records:
        row["split"] = splits[row["writer_id"]]

    documents = []
    pages = make_pages()
    notes = {
        "consistent.png": "Same paper and noise under the stroke and around it. Known negative for a paste.",
        "spliced.png": "The signature box was pasted from a cooler, noisier, differently compressed patch. Known positive for a consistency review.",
        "bright.png": "Light paper, dark crisp ink. A visual-condition reference, not a new document.",
        "yellowed.png": "Higher b*, fainter ink, more specks. A visual-condition comparison, not a calendar age.",
    }
    rois = {
        "consistent.png": list(SIGNATURE_ROI),
        "spliced.png": list(SIGNATURE_ROI),
        "bright.png": list(SIGNATURE_ROI),
        "yellowed.png": list(SIGNATURE_ROI),
    }
    for name, rgb in pages.items():
        rel = f"documents/{name}"
        payload_buf = io.BytesIO()
        Image.fromarray(rgb).save(payload_buf, format="PNG")
        payload = payload_buf.getvalue()
        (dest / rel).write_bytes(payload)
        documents.append({
            "relpath": rel,
            "sha256": _sha256(payload),
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "roi": rois[name],
            "notes": notes[name],
            "source": "bundled-synthetic",
            "licence": "CC0-1.0",
        })

    incremental = build_pdf(incremental=True, bad_dates=True)
    clean = build_pdf(incremental=False, bad_dates=False)
    exif_jpg = build_exif_jpeg(pages["bright.png"])
    for rel, payload, note in (
        ("documents/incremental.pdf", incremental, "Synthetic PDF with an incremental /Prev update and a modification time before the creation time."),
        ("documents/clean.pdf", clean, "Synthetic PDF with consistent dates and a single save."),
        ("documents/exif.jpg", exif_jpg, "Synthetic JPEG whose EXIF DateTime is in 2030, so the future-date check has a known positive."),
    ):
        (dest / rel).write_bytes(payload)
        documents.append({
            "relpath": rel,
            "sha256": _sha256(payload),
            "notes": note,
            "source": "bundled-synthetic",
            "licence": "CC0-1.0",
        })

    manifest = {
        "protocol": {
            "name": "writer-independent",
            "seed": 2026,
            "description": (
                "Each synthetic writer is placed entirely in train, validation, or test. "
                "The strokes are abstract fixtures under CC0, not biometric samples."
            ),
        },
        "records": records,
        "documents": documents,
        "demos": {
            "same-writer": {
                "references": ["signatures/w01_g1.png", "signatures/w01_g2.png"],
                "questioned": ["signatures/w01_g3.png"],
                "script": "synthetic",
            },
            "other-writer": {
                "references": ["signatures/w01_g1.png", "signatures/w01_g2.png"],
                "questioned": ["signatures/w02_g1.png"],
                "script": "synthetic",
            },
            "arabic-notice": {
                "references": ["signatures/w01_g1.png", "signatures/w01_g2.png"],
                "questioned": ["signatures/w02_g1.png"],
                "script": "arabic",
                "note": (
                    "The strokes are synthetic, not Arabic writing. "
                    "The script field is set to arabic so the uncalibrated-script notice can be reviewed."
                ),
            },
            "spliced": {"file": "documents/spliced.png", "roi": list(SIGNATURE_ROI)},
            "consistent": {"file": "documents/consistent.png", "roi": list(SIGNATURE_ROI)},
            "condition": {"reference": "documents/bright.png", "questioned": "documents/yellowed.png"},
            "pdf": {"file": "documents/incremental.pdf"},
            "exif": {"file": "documents/exif.jpg"},
        },
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_csv(dest / "manifest.csv", records)
    return manifest


def _write_csv(path: Path, records: list[dict]) -> None:
    import csv
    fields = ["source", "licence", "writer_id", "sample_id", "label", "script", "split", "relpath", "sha256", "width", "height", "notes"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def load_manifest(root: Path | None = None) -> dict:
    from sigforensics.paths import bundled_dir
    root = Path(root) if root else bundled_dir()
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Rebuild the bundled synthetic fixtures.")
    parser.add_argument("--out", default="data/bundled")
    args = parser.parse_args()
    manifest = build_bundled(Path(args.out))
    print(f"Wrote {len(manifest['records'])} signature fixtures and {len(manifest['documents'])} documents to {args.out}")


if __name__ == "__main__":
    main()
