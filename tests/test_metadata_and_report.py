from datetime import datetime, timezone

from sigforensics.data.fixtures import build_exif_jpeg, build_pdf, make_pages
from sigforensics.forensics.metadata import inspect_bytes, parse_pdf_date
from sigforensics.report.render import render_html


def _ids(report):
    return [flag["id"] for flag in report["flags"]]


def test_incremental_pdf_has_prev_and_backwards_clock():
    data = build_pdf(incremental=True, bad_dates=True)
    report = inspect_bytes(data, "incremental.pdf", now=datetime(2026, 12, 18, tzinfo=timezone.utc))
    assert report["kind"] == "pdf"
    assert report["pdf"]["prev_markers"] >= 1
    assert report["pdf"]["eof_markers"] >= 2
    assert "incremental_update" in _ids(report)
    assert "mod_before_creation" in _ids(report)
    assert report["pdf"]["info"].get("Creator")


def test_clean_pdf_has_no_incremental_review():
    data = build_pdf(incremental=False, bad_dates=False)
    report = inspect_bytes(data, "clean.pdf", now=datetime(2026, 12, 18, tzinfo=timezone.utc))
    assert "incremental_update" not in _ids(report)
    assert "mod_before_creation" not in _ids(report)


def test_future_exif_is_flagged_and_not_a_verdict():
    pages = make_pages()
    data = build_exif_jpeg(pages["bright.png"])
    report = inspect_bytes(data, "exif.jpg", now=datetime(2026, 12, 18, tzinfo=timezone.utc))
    assert "future_timestamp" in _ids(report)
    flag = next(item for item in report["flags"] if item["id"] == "future_timestamp")
    assert "proof" not in flag["text"].lower()
    assert report["exif"]["tags"]["Software"] == "FixtureScanner 1.0"


def test_pdf_date_parser():
    parsed = parse_pdf_date("D:20220315143000Z")
    assert parsed.year == 2022 and parsed.month == 3 and parsed.day == 15


def test_html_report_escapes_filenames():
    html = render_html({
        "generated_utc": "2026-12-18T00:00:00Z",
        "version": "0.1.0",
        "disclaimer": "Screening only.",
        "notices": [],
        "verification": {
            "backend": "classical",
            "backend_detail": "visual",
            "feature_dim": 63,
            "script": "arabic",
            "reference_spread": {"euclidean": {"min": 0.1, "mean": 0.2, "max": 0.3}},
            "questioned": [{
                "name": "<script>alert(1)</script>",
                "nearest_reference": "ref.png",
                "euclidean_nearest": 0.2,
                "cosine_nearest": 0.9,
                "screening": {"label": "within_reference_spread", "text": "A <b>note</b>"},
            }],
        },
    })
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    assert "<b>note</b>" not in html
