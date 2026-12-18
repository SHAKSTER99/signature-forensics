"""Build a writer-independent manifest from the bundled set and public sources.

Network fetches happen only with ``--yes`` and only for catalog ids that have
an anonymous URL. Gated datasets are recorded and skipped. Extracted biometric
images stay under the output directory, which is gitignored when that directory
is ``data/prepared``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

from sigforensics.data.catalog import SOURCES
from sigforensics.data.fixtures import load_manifest
from sigforensics.data.splits import assign_splits
from sigforensics.paths import bundled_dir, cache_dir

CEDAR_MIRROR = SOURCES["cedar"]["urls"]["mirror"]
CEDAR_NAME = re.compile(r"^(original|forgeries)_(\d+)_(\d+)\.(png|tif|tiff|jpg|jpeg)$", re.I)
MAX_DOWNLOAD_BYTES = 400 * 1024 * 1024

_FIELDS = [
    "source", "licence", "writer_id", "sample_id", "label", "script", "split",
    "relpath", "sha256", "width", "height", "notes",
]


def parse_cedar_filename(path: str) -> dict | None:
    match = CEDAR_NAME.match(Path(path).name)
    if not match:
        return None
    kind, writer, sample, _ext = match.groups()
    label = "genuine" if kind.lower() == "original" else "skilled_forgery"
    writer_num = int(writer)
    return {
        "writer_id": f"cedar-{writer_num:03d}",
        "sample_index": int(sample),
        "label": label,
        "script": "latin",
        "source": "cedar",
    }


def prepare(
    output: Path,
    sources: list[str],
    yes: bool = False,
    max_writers: int = 8,
    max_per_class: int = 8,
    cedar_zip: Path | None = None,
    seed: int = 2026,
) -> dict:
    unknown = [item for item in sources if item not in SOURCES]
    if unknown:
        raise ValueError(f"Unknown source(s): {', '.join(unknown)}. Known: {', '.join(SOURCES)}.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {"output": str(output), "sources": {}, "record_count": 0}
    records: list[dict] = []
    for source in sources:
        spec = SOURCES[source]
        if source == "bundled-synthetic":
            rows = _bundled_records()
            report["sources"][source] = {"status": "copied", "records": len(rows), "licence": spec["licence"]}
            records.extend(rows)
            continue
        if spec["fetch"] == "none" or spec.get("gated"):
            report["sources"][source] = {
                "status": "skipped_gated" if spec.get("gated") else "skipped",
                "licence": spec["licence"],
                "notes": spec["notes"],
            }
            continue
        if source == "cedar":
            cached = Path(cedar_zip) if cedar_zip else cache_dir() / "cedar_dataset.zip"
            if not yes and not cached.is_file():
                report["sources"][source] = {
                    "status": "dry_run",
                    "notes": "Re-run with --yes to download the mirror, or pass --cedar-zip.",
                    "licence": spec["licence"],
                }
                continue
            rows = _cedar_records(output, max_writers, max_per_class, cedar_zip, seed, yes)
            report["sources"][source] = {
                "status": "extracted",
                "records": len(rows),
                "writers": len({row["writer_id"] for row in rows}),
                "licence": spec["licence"],
                "citation": spec["citation"],
            }
            records.extend(rows)
            continue
        report["sources"][source] = {"status": "skipped", "notes": spec["notes"]}

    manifest = {
        "protocol": {
            "name": "writer-independent",
            "seed": seed,
            "description": (
                "Within each source, every writer is assigned wholly to train, validation, or test. "
                "A writer is never in two splits. Skilled-forgery samples stay with the writer they depict."
            ),
        },
        "licences": {source: SOURCES[source]["licence"] for source in sources},
        "sources": report["sources"],
        "records": records,
    }
    report["record_count"] = len(records)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    (output / "LICENCES.json").write_text(
        json.dumps({
            source: {key: SOURCES[source][key] for key in ("title", "licence", "citation", "notes", "urls", "script") if key in SOURCES[source]}
            for source in sources
        }, indent=2),
        encoding="utf-8",
    )
    return report


def _bundled_records() -> list[dict]:
    root = bundled_dir()
    manifest = load_manifest(root)
    rows = []
    for record in manifest["records"]:
        path = root / record["relpath"]
        if not path.is_file():
            raise FileNotFoundError(f"Bundled fixture missing: {path}. Run python -m sigforensics.data.fixtures.")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record["sha256"]:
            raise RuntimeError(f"Hash mismatch for {record['relpath']}. Rebuild the bundled fixtures.")
        rows.append(dict(record))
    return rows


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "sigforensics-dataset-fetch"})
    total = 0
    with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as handle:
        while True:
            chunk = response.read(1 << 16)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
                raise RuntimeError("Download exceeded the size cap.")
            handle.write(chunk)


def _cedar_records(output: Path, max_writers: int, max_per_class: int, cedar_zip: Path | None, seed: int, yes: bool) -> list[dict]:
    zip_path = Path(cedar_zip) if cedar_zip else cache_dir() / "cedar_dataset.zip"
    if not zip_path.is_file():
        if not yes:
            raise FileNotFoundError(f"No CEDAR zip at {zip_path}.")
        _download(CEDAR_MIRROR, zip_path)
    chosen = _select_cedar(zip_path, max_writers, max_per_class)
    image_root = output / "images" / "cedar"
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        for info, meta in chosen:
            # The output name is ours. The archive path is never used as a destination.
            filename = f"{meta['label']}_{meta['sample_index']:02d}.png"
            rel = Path("images") / "cedar" / meta["writer_id"] / filename
            target = output / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = archive.read(info)
            image = Image.open(io.BytesIO(payload))
            image = image.convert("L")
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            written = buffer.getvalue()
            target.write_bytes(written)
            rows.append({
                "source": "cedar",
                "licence": SOURCES["cedar"]["licence"],
                "writer_id": meta["writer_id"],
                "sample_id": f"{meta['writer_id']}-{meta['label']}-{meta['sample_index']:02d}",
                "label": meta["label"],
                "script": "latin",
                "relpath": rel.as_posix(),
                "sha256": hashlib.sha256(written).hexdigest(),
                "width": image.width,
                "height": image.height,
                "notes": "CEDAR biometric sample, fetched locally, not redistributed by this repository.",
            })
    splits = assign_splits([row["writer_id"] for row in rows], seed=seed)
    for row in rows:
        row["split"] = splits[row["writer_id"]]
    return rows


def _select_cedar(zip_path: Path, max_writers: int, max_per_class: int) -> list[tuple]:
    with zipfile.ZipFile(zip_path) as archive:
        parsed = []
        for info in archive.infolist():
            if info.is_dir():
                continue
            meta = parse_cedar_filename(info.filename)
            if meta:
                parsed.append((info, meta))
    writers = sorted({meta["writer_id"] for _, meta in parsed})
    keep = set(writers[:max_writers] if max_writers else writers)
    counts: dict[tuple, int] = {}
    chosen = []
    for info, meta in sorted(parsed, key=lambda item: (item[1]["writer_id"], item[1]["label"], item[1]["sample_index"])):
        if meta["writer_id"] not in keep:
            continue
        key = (meta["writer_id"], meta["label"])
        if max_per_class and counts.get(key, 0) >= max_per_class:
            continue
        counts[key] = counts.get(key, 0) + 1
        chosen.append((info, meta))
    if not chosen:
        raise RuntimeError(f"No CEDAR signature names were recognised in {zip_path}.")
    return chosen


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Prepare signature manifests and a local subset of public data.")
    parser.add_argument("--out", default="data/prepared")
    parser.add_argument("--sources", default="bundled-synthetic", help="Comma-separated catalog ids.")
    parser.add_argument("--yes", action="store_true", help="Allow the network fetch for sources that have an anonymous URL.")
    parser.add_argument("--max-writers", type=int, default=8)
    parser.add_argument("--max-per-class", type=int, default=8)
    parser.add_argument("--cedar-zip", default="")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    sources = [item.strip() for item in args.sources.split(",") if item.strip()]
    report = prepare(
        Path(args.out),
        sources,
        yes=args.yes,
        max_writers=args.max_writers,
        max_per_class=args.max_per_class,
        cedar_zip=Path(args.cedar_zip) if args.cedar_zip else None,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
