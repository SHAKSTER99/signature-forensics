import io

from fastapi.testclient import TestClient

from sigforensics.data.fixtures import render_signature
from sigforensics.web.server import app

HEADERS = {"sec-fetch-site": "same-origin"}
client = TestClient(app)


def _png(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_status_and_cross_site_refusal():
    status = client.get("/api/status")
    assert status.status_code == 200
    body = status.json()
    assert body["backend"]["active"] in {"classical", "signet", "signet-f"}
    assert "not" in body["disclaimer"].lower() or "does not" in body["disclaimer"]
    refused = client.post(
        "/api/demo/same-writer",
        headers={"sec-fetch-site": "cross-site", "origin": "https://evil.example"},
    )
    assert refused.status_code == 403


def test_same_writer_demo_and_arabic_notice():
    response = client.post("/api/demo/same-writer", headers=HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["fixture"] is True
    assert body["verification"]["questioned"][0]["screening"]["label"] == "within_reference_spread"
    assert "<script>" not in body["report_html"]
    arabic = client.post("/api/demo/arabic-notice", headers=HEADERS)
    assert arabic.status_code == 200
    assert arabic.json()["verification"]["arabic_uncalibrated"] is True
    assert "uncalibrated" in arabic.json()["report_html"].lower()


def test_other_writer_demo_is_beyond_spread():
    response = client.post("/api/demo/other-writer", headers=HEADERS)
    assert response.status_code == 200, response.text
    assert response.json()["verification"]["questioned"][0]["screening"]["label"] == "beyond_reference_spread"


def test_document_demos_and_metadata_demo():
    spliced = client.post("/api/demo/spliced", headers=HEADERS)
    assert spliced.status_code == 200, spliced.text
    flags = [flag["id"] for flag in spliced.json()["document"]["consistency"]["flags"] if flag["severity"] == "review"]
    assert "paper_tone" in flags
    consistent = client.post("/api/demo/consistent", headers=HEADERS)
    assert consistent.status_code == 200
    calm = [flag["id"] for flag in consistent.json()["document"]["consistency"]["flags"] if flag["severity"] == "review"]
    assert "paper_tone" not in calm
    pdf = client.post("/api/demo/pdf", headers=HEADERS)
    assert pdf.status_code == 200
    assert "incremental_update" in [flag["id"] for flag in pdf.json()["metadata"]["flags"]]


def test_upload_verify_and_traversal():
    files = [
        ("references", ("a.png", _png(render_signature(5, 1)), "image/png")),
        ("references", ("b.png", _png(render_signature(5, 2)), "image/png")),
        ("questioned", ("q.png", _png(render_signature(5, 3)), "image/png")),
    ]
    response = client.post("/api/verify", headers=HEADERS, files=files, data={"script": "latin", "backend": "classical"})
    assert response.status_code == 200, response.text
    assert response.json()["verification"]["backend"] == "classical"
    missing = client.get("/samples/signatures/../../pyproject.toml")
    assert missing.status_code in {404, 400, 422}


def test_oversized_upload(monkeypatch):
    monkeypatch.setenv("SIGFORENSICS_MAX_BYTES", "100")
    response = client.post(
        "/api/metadata",
        headers=HEADERS,
        files={"file": ("big.png", b"\x89PNG" + b"x" * 200, "image/png")},
    )
    assert response.status_code == 413


def test_index_served():
    page = client.get("/")
    assert page.status_code == 200
    assert "Signature Forensics" in page.text
    assert "uncalibrated" in page.text.lower()
