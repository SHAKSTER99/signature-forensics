import json
from pathlib import Path

import pytest

from sigforensics.data.catalog import SOURCES
from sigforensics.data.evaluate import evaluate_manifest
from sigforensics.data.prepare import parse_cedar_filename, prepare
from sigforensics.data.splits import assign_splits
from sigforensics.paths import bundled_dir, cache_dir


def test_splits_are_writer_independent_and_repeatable():
    writers = [f"w{i:02d}" for i in range(10)]
    first = assign_splits(writers, seed=2026)
    assert first == assign_splits(list(reversed(writers)), seed=2026)
    assert set(first.values()) == {"train", "validation", "test"}
    assert sum(split == "train" for split in first.values()) >= 1
    six = assign_splits([f"synthetic-w{i:02d}" for i in range(1, 7)])
    assert list(six.values()).count("train") == 4


def test_cedar_names():
    genuine = parse_cedar_filename("full_org/original_12_3.png")
    forged = parse_cedar_filename("full_forg/forgeries_12_3.png")
    assert genuine["writer_id"] == "cedar-012" and genuine["label"] == "genuine"
    assert forged["label"] == "skilled_forgery" and forged["writer_id"] == genuine["writer_id"]
    assert parse_cedar_filename("readme.txt") is None


def test_gated_sources_are_not_downloaded(tmp_path):
    report = prepare(tmp_path, ["asvar", "latis", "sigcomp2011", "hf-signature-similarity", "bhsig260"], yes=True)
    assert report["record_count"] == 0
    for source in ("asvar", "latis", "sigcomp2011", "hf-signature-similarity", "bhsig260"):
        assert report["sources"][source]["status"].startswith("skipped")
        assert SOURCES[source]["gated"] is True
    assert list(tmp_path.rglob("*.png")) == []


def test_cedar_without_a_zip_is_a_dry_run(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGFORENSICS_CACHE", str(tmp_path / "empty-cache"))
    report = prepare(tmp_path / "out", ["cedar"], yes=False)
    assert report["sources"]["cedar"]["status"] == "dry_run"
    assert report["record_count"] == 0
    assert list((tmp_path / "out").rglob("*.png")) == []


def test_prepare_copies_bundled_manifest(tmp_path):
    report = prepare(tmp_path, ["bundled-synthetic"], yes=False)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert report["record_count"] == 24
    assert (tmp_path / "manifest.csv").is_file()
    assert (tmp_path / "LICENCES.json").is_file()
    writers = {}
    for row in manifest["records"]:
        writers.setdefault(row["writer_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in writers.values())


def test_evaluate_bundled_train_separates_writers():
    manifest = bundled_dir() / "manifest.json"
    metrics = evaluate_manifest(manifest, split="train", source="bundled-synthetic", backend_name="classical")
    assert metrics["genuine_pairs"] > 0
    assert metrics["random_pairs"] > 0
    assert metrics["genuine_mean_distance"] < metrics["random_mean_distance"]
    assert "not a case threshold" in metrics["note"] or "does not transfer" in metrics["note"]


@pytest.mark.skipif(not (cache_dir() / "cedar_dataset.zip").is_file(), reason="CEDAR mirror is not in the local cache")
def test_cedar_subset_is_writer_independent(tmp_path):
    report = prepare(
        tmp_path,
        ["cedar"],
        yes=False,
        max_writers=3,
        max_per_class=2,
        cedar_zip=cache_dir() / "cedar_dataset.zip",
    )
    assert report["sources"]["cedar"]["status"] == "extracted"
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    writers = {row["writer_id"] for row in manifest["records"]}
    assert len(writers) == 3
    labels = {row["label"] for row in manifest["records"]}
    assert "genuine" in labels and "skilled_forgery" in labels
    # Images stay in the output directory and are not the archive's own paths.
    for row in manifest["records"]:
        assert ".." not in row["relpath"]
        assert (tmp_path / row["relpath"]).is_file()
        assert row["script"] == "latin"
    by_writer = {}
    for row in manifest["records"]:
        by_writer.setdefault(row["writer_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in by_writer.values())
