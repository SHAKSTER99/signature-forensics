"""FastAPI interface. Sign-in, when this is published, is the platform's, not a login page here."""

from __future__ import annotations

import io
import logging
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request

from sigforensics import __version__
from sigforensics.disclaimers import CONDITION_DISCLAIMER, DISCLAIMER
from sigforensics.errors import UserError
from sigforensics.forensics.analyze import display_name, render_preview
from sigforensics.paths import bundled_dir, public_dir
from sigforensics.signet.weights import backend_inventory
from sigforensics.workflows import DEMOS, run_comparison, run_demo, run_document, run_metadata, run_verification

app = FastAPI(title="Signature Forensics", version=__version__, docs_url="/docs", redoc_url=None)
logger = logging.getLogger("sigforensics")

_UNSAFE = {"POST", "PUT", "PATCH", "DELETE"}


def max_upload_bytes() -> int:
    return int(os.environ.get("SIGFORENSICS_MAX_BYTES", str(20 * 1024 * 1024)))


@app.middleware("http")
async def same_origin(request: Request, call_next):
    if request.method in _UNSAFE and request.url.path.startswith("/api/"):
        site = request.headers.get("sec-fetch-site")
        if site is not None:
            if site.lower() not in {"same-origin", "none"}:
                return JSONResponse({"error": "Cross-site request refused."}, status_code=403)
        else:
            origin = request.headers.get("origin")
            if origin is None or origin.lower() == "null":
                return JSONResponse({"error": "Origin missing."}, status_code=403)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["cache-control"] = "private, no-store"
    return response


@app.exception_handler(UserError)
async def user_error(_request: Request, exc: UserError):
    return JSONResponse({"error": str(exc)}, status_code=400)


@app.exception_handler(HTTPException)
async def http_error(_request: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse({"error": detail}, status_code=exc.status_code)


@app.exception_handler(Exception)
async def unexpected(_request: Request, exc: Exception):
    logger.exception("analysis failed: %s", exc.__class__.__name__)
    return JSONResponse({"error": "The file could not be analysed."}, status_code=500)


async def _read(upload: UploadFile) -> bytes:
    data = await upload.read(max_upload_bytes() + 1)
    if len(data) > max_upload_bytes():
        raise HTTPException(status_code=413, detail="File exceeds the 20 MB limit.")
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty.")
    return data


def _optional_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise UserError("Coordinates must be whole numbers.") from exc


@app.get("/api/status")
def status():
    inventory = backend_inventory()
    return {
        "version": __version__,
        "disclaimer": DISCLAIMER,
        "condition_disclaimer": CONDITION_DISCLAIMER,
        "backend": inventory,
        "demos": list(DEMOS),
        "max_upload_bytes": max_upload_bytes(),
    }


@app.post("/api/demo/{name}")
async def demo(name: str, backend: str = "auto"):
    if backend not in {"auto", "classical", "signet", "signet-f"}:
        raise UserError("Unknown feature backend.")
    return await run_in_threadpool(run_demo, name, backend)


@app.post("/api/verify")
async def verify(
    references: list[UploadFile] = File(...),
    questioned: list[UploadFile] = File(...),
    script: str = Form("unknown"),
    backend: str = Form("auto"),
):
    if backend not in {"auto", "classical", "signet", "signet-f"}:
        raise UserError("Unknown feature backend.")
    if len(references) > 12 or len(questioned) > 12:
        raise UserError("At most 12 reference crops and 12 questioned crops.")

    def _load(upload_name: str, data: bytes):
        try:
            with Image.open(io.BytesIO(data)) as image:
                return image.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise UserError(f"Could not read {upload_name}.") from exc

    ref_payloads = [(display_name(item.filename), await _read(item)) for item in references]
    q_payloads = [(display_name(item.filename), await _read(item)) for item in questioned]

    def _plain():
        refs = [(name, _load(name, data)) for name, data in ref_payloads]
        qs = [(name, _load(name, data)) for name, data in q_payloads]
        return run_verification(refs, qs, script, backend, fixture=False)

    return await run_in_threadpool(_plain)


@app.post("/api/render")
async def render(file: UploadFile = File(...), page: int = Form(0)):
    data = await _read(file)
    return await run_in_threadpool(render_preview, data, page)


@app.post("/api/document")
async def document(
    file: UploadFile = File(...),
    page: int = Form(0),
    x: str = Form(""),
    y: str = Form(""),
    w: str = Form(""),
    h: str = Form(""),
    coordinate_space: str = Form(""),
):
    data = await _read(file)
    coords = [_optional_int(x), _optional_int(y), _optional_int(w), _optional_int(h)]
    if all(value is None for value in coords):
        roi = None
    elif any(value is None for value in coords):
        raise UserError("Provide all four region values, or leave them all empty for an automatic box.")
    else:
        roi = tuple(coords)
    space = coordinate_space or None
    return await run_in_threadpool(run_document, data, display_name(file.filename), page, roi, space, False)


@app.post("/api/compare")
async def compare(
    reference: UploadFile = File(...),
    questioned: UploadFile = File(...),
    reference_page: int = Form(0),
    questioned_page: int = Form(0),
):
    ref = await _read(reference)
    q = await _read(questioned)
    return await run_in_threadpool(
        run_comparison,
        ref,
        display_name(reference.filename),
        q,
        display_name(questioned.filename),
        reference_page,
        questioned_page,
        False,
    )


@app.post("/api/metadata")
async def metadata(file: UploadFile = File(...)):
    data = await _read(file)
    return await run_in_threadpool(run_metadata, data, display_name(file.filename), False)


@app.get("/")
def index():
    page = public_dir() / "index.html"
    if not page.is_file():
        raise HTTPException(status_code=404, detail="The interface is not installed.")
    return FileResponse(page)


_samples = bundled_dir()
if _samples.is_dir():
    app.mount("/samples", StaticFiles(directory=_samples), name="samples")

_public = public_dir()
if _public.is_dir():
    app.mount("/assets", StaticFiles(directory=_public), name="assets")
