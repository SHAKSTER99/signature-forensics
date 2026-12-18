"""Operations shared by the command line and the web API."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from sigforensics.data.fixtures import load_manifest
from sigforensics.errors import UserError
from sigforensics.forensics.analyze import analyze_document, compare_documents
from sigforensics.forensics.metadata import inspect_bytes
from sigforensics.paths import bundled_dir
from sigforensics.report.render import envelope, render_html
from sigforensics.signet.features import get_backend
from sigforensics.signet.verify import verify_images

DEMOS = ("same-writer", "other-writer", "arabic-notice", "spliced", "consistent", "condition", "pdf", "exif")


def _image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def run_verification(references: list[tuple[str, Image.Image]], questioned: list[tuple[str, Image.Image]], script: str, backend_name: str, fixture: bool = False) -> dict:
    backend = get_backend(backend_name)
    result = verify_images(references, questioned, script=script, backend=backend)
    return envelope({"verification": result}, notices=result["notices"], fixture=fixture)


def run_document(data: bytes, filename: str, page: int, roi, coordinate_space: str | None, fixture: bool = False) -> dict:
    result = analyze_document(data, filename, page=page, roi=roi, coordinate_space=coordinate_space)
    notices = [result["condition_disclaimer"], result["ela_note"]]
    return envelope({"document": result}, notices=notices, fixture=fixture)


def run_comparison(reference: bytes, reference_name: str, questioned: bytes, questioned_name: str, reference_page: int = 0, questioned_page: int = 0, fixture: bool = False) -> dict:
    result = compare_documents(reference, reference_name, questioned, questioned_name, reference_page, questioned_page)
    return envelope({"comparison": result}, notices=[result["condition_disclaimer"]], fixture=fixture)


def run_metadata(data: bytes, filename: str, fixture: bool = False) -> dict:
    result = inspect_bytes(data, filename)
    return envelope({"metadata": result}, fixture=fixture)


def run_demo(name: str, backend_name: str = "auto") -> dict:
    if name not in DEMOS:
        raise UserError(f"Unknown demo {name!r}. Choose one of: {', '.join(DEMOS)}.")
    root = bundled_dir()
    demo = load_manifest(root)["demos"][name]
    if name in {"same-writer", "other-writer", "arabic-notice"}:
        references = [(Path(rel).name, _image(root / rel)) for rel in demo["references"]]
        questioned = [(Path(rel).name, _image(root / rel)) for rel in demo["questioned"]]
        report = run_verification(references, questioned, demo["script"], backend_name, fixture=True)
        if demo.get("note"):
            report["notices"] = [demo["note"], *report["notices"]]
            report["report_html"] = render_html(report)
        return report
    if name in {"spliced", "consistent"}:
        path = root / demo["file"]
        return run_document(path.read_bytes(), path.name, 0, demo["roi"], "natural", fixture=True)
    if name == "condition":
        ref = root / demo["reference"]
        questioned = root / demo["questioned"]
        return run_comparison(ref.read_bytes(), ref.name, questioned.read_bytes(), questioned.name, fixture=True)
    path = root / demo["file"]
    return run_metadata(path.read_bytes(), path.name, fixture=True)
