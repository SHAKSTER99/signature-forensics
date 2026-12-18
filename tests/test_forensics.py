import numpy as np
import pytest

from sigforensics.data.fixtures import SIGNATURE_ROI, load_manifest, make_pages
from sigforensics.forensics.colorlab import delta_e, rgb_to_lab
from sigforensics.forensics.condition import visual_condition
from sigforensics.forensics.consistency import compare_region
from sigforensics.forensics.raster import suggest_signature_roi
from sigforensics.paths import bundled_dir


def _review_ids(flags):
    return [flag["id"] for flag in flags if flag["severity"] == "review"]


def test_white_is_neutral_and_yellow_is_positive_b():
    white = np.full((6, 6, 3), 255, np.uint8)
    lab = rgb_to_lab(white)
    assert lab[..., 0].mean() == pytest.approx(100, abs=0.05)
    assert lab[..., 1].mean() == pytest.approx(0, abs=0.05)
    assert lab[..., 2].mean() == pytest.approx(0, abs=0.05)
    yellow = np.zeros((6, 6, 3), np.uint8)
    yellow[:] = (220, 190, 70)
    blue = np.zeros((6, 6, 3), np.uint8)
    blue[:] = (70, 120, 210)
    assert rgb_to_lab(yellow)[..., 2].mean() > rgb_to_lab(blue)[..., 2].mean()
    assert delta_e(rgb_to_lab(white)[0, 0], rgb_to_lab(white)[0, 0]) == pytest.approx(0)


def test_spliced_page_flags_tone_and_consistent_page_does_not():
    pages = make_pages()
    roi = SIGNATURE_ROI
    spliced = compare_region(pages["spliced.png"], roi, "png")
    consistent = compare_region(pages["consistent.png"], roi, "png")
    assert "paper_tone" in _review_ids(spliced["flags"])
    assert "noise_residual" in _review_ids(spliced["flags"])
    assert "paper_tone" not in _review_ids(consistent["flags"])
    assert spliced["measurements"]["delta_e_ab"] > consistent["measurements"]["delta_e_ab"] + 3
    assert spliced["measurements"]["noise_ratio"] > consistent["measurements"]["noise_ratio"]


def test_yellow_scan_is_not_described_as_older_but_b_star_is_higher():
    pages = make_pages()
    bright = visual_condition(pages["bright.png"])
    yellow = visual_condition(pages["yellowed.png"])
    assert yellow["yellowing_b_star"]["value"] > bright["yellowing_b_star"]["value"] + 5
    assert bright["ink_contrast"]["value"] > yellow["ink_contrast"]["value"]
    assert "age" not in yellow["yellowing_b_star"]["about"].lower() or "not a chemical" in yellow["yellowing_b_star"]["about"]


def test_suggest_roi_finds_the_low_wide_mark():
    pages = make_pages()
    box = suggest_signature_roi(pages["consistent.png"])
    assert box is not None
    x, y, w, h = SIGNATURE_ROI
    # The suggestion should overlap the drawn signature rather than the empty top of the page.
    assert box["y"] + box["h"] > y
    assert box["x"] < x + w and box["x"] + box["w"] > x


def test_bundled_manifest_matches_files():
    import hashlib
    manifest = load_manifest()
    root = bundled_dir()
    assert len(manifest["records"]) == 24
    for record in manifest["records"]:
        payload = (root / record["relpath"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == record["sha256"]
    splits = {row["writer_id"]: row["split"] for row in manifest["records"]}
    assert set(splits.values()) <= {"train", "validation", "test"}
    # A writer has one split.
    by_writer = {}
    for row in manifest["records"]:
        by_writer.setdefault(row["writer_id"], set()).add(row["split"])
    assert all(len(values) == 1 for values in by_writer.values())
