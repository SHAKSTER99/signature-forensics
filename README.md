# Signature Forensics

A defensive screening bench for offline signature comparison and document-image review. It compares questioned signature crops with genuine references, checks a signature region against the rest of a page, and reads file and PDF metadata. Distances and flags are for a human reviewer. They are not a finding of authorship, alteration, or calendar age.

The tool does not generate, imitate, or forge signatures. The bundled samples are abstract pen strokes, and the fixture generator does not accept a reference image.

## What a result means

A scan cannot prove who wrote a mark, whether a page was edited, or how old the paper is. Yellowing, lightness, contrast, speckle, and grain describe the file in front of the tool. They move with the illuminant, the scanner profile, JPEG history, and exposure. Laboratory analysis of the paper and the ink is a different task.

SigNet and SigNet-F, when their weights are cached, are the writer-independent stroke CNNs from Hafemann, Sabourin, and Oliveira (*Pattern Recognition*, 2017). The published weights were trained on Latin-script signatures from GPDS. GPDS is restricted to non-commercial use, and that restriction applies to those weights. The network reads ink geometry and texture. It is not an Arabic-script model. On Arabic script the distance is an uncalibrated screening signal, not forensic proof and not a writer-identification result. The same sentence is shown in the interface, the CLI, and the HTML report.

Without those weights, or without PyTorch, comparison uses a 63-dimensional visual descriptor of the same 150×220 ink canvas: ink-mass bins, a coarse grid, the centroid, and a few shape counts. The interface says which backend ran.

“Beyond the reference spread” means the nearest Euclidean distance is larger than the largest of 1.10 times the farthest reference-to-reference distance, 1.25 times the mean reference-to-reference distance, and a small floor. That rule describes the uploaded references. It is not an equal-error-rate threshold.

## Research the measurements come from

Offline verification follows the SigNet pipeline in [luizgh/sigver](https://github.com/luizgh/sigver) (BSD-3-Clause, copyright Luiz Gustavo Hafemann, 2019). The feature-extractor module names match that checkpoint. Preprocessing is an independent implementation of the published steps: centre the ink on a 952×1360 canvas, wipe the background, invert to white ink on black, resize without stretch, and centre-crop to 150×220. A crop with no stroke is reported as empty ink rather than scored.

Page-versus-signature checks are screening signals for copy-paste, not a detector with a legal threshold:

- CIELAB mean of the paper inside the box versus the paper on the rest of the page (ΔE\*ab).
- Median-filter noise residual and Haar detail energy of those two paper regions.
- JPEG blockiness, and Error Level Analysis at JPEG quality 90. ELA lights up edges, texture, and earlier compression. A bright patch is a region to review.
- Illumination: the mean gray level of the paper in the box versus the surrounding page.

The box should include some bare paper, not only the ink. Ink is excluded from the paper statistics, with a small dilation so the stroke edge does not leak into the paper sample.

Visual-condition numbers are relative indicators of the scan: paper b\* (yellow–blue), L\*, ink contrast, edge sharpness, speckle density, grain, and paper uniformity. Comparing two documents reports questioned minus reference. A large lightness gap is described as an exposure confound. The wording never says older, younger, or a year.

Metadata inspection reads EXIF (an allow-list, not maker notes), PDF Info and XMP, `%%EOF` and `/Prev` counts, and embedded-image sizes. Encrypted PDFs are refused. The tool does not try passwords. It does not fetch URLs from an upload.

## Layout

The Python package is the implementation. The CLI and the web API call the same functions.

| Path | Role |
| --- | --- |
| `src/sigforensics/signet/` | Preprocess, optional SigNet, classical features, reference-spread comparison |
| `src/sigforensics/forensics/` | Colour, residuals, ELA, condition, metadata, PDF raster |
| `src/sigforensics/data/` | Bundled fixtures, source catalogue, writer-independent splits, prepare and evaluate |
| `src/sigforensics/web/` | FastAPI app |
| `public/` | The single-page interface |
| `data/bundled/` | CC0 synthetic fixtures the tests and the demos run on |
| `app.py` | ASGI entry (`app`) for local use and for the Python host |

`data/cache/`, `data/prepared/`, and `*.pth` are gitignored. Real biometric images and SigNet weights are not committed.

## Install

Python 3.11 or newer.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

PyTorch is optional and is not installed by the line above. The published web app uses the classical features because the GPDS-trained weights are not shipped.

```bash
pip install -e ".[signet]"
sigforensics download-weights
```

`download-weights` caches the official Drive files under `data/cache/weights/`. If the host returns a page instead of a checkpoint, verification keeps running on the visual features and the status line says so. Checkpoints are loaded only from that cache, never from an upload.

## Web

```bash
sigforensics serve
```

Open `http://127.0.0.1:8765`. Four tabs:

- **Signature comparison.** Genuine crops and questioned crops, or the same-writer, other-writer, and Arabic-notice fixtures.
- **Page consistency.** PNG, JPEG, TIFF, or PDF. Draw a box on the preview (those pixels are the ones the analysis uses) or accept the suggested box. The result includes measurements, review flags, visual-condition numbers, and an ELA picture.
- **Two documents.** Relative visual condition. The bright-against-yellow fixture is the demo.
- **File metadata.** Incremental-PDF and future-EXIF fixtures, or your own file.

Each result can be downloaded as JSON (without the HTML) or as an HTML report. User-supplied names are escaped in the HTML. Uploads are limited to 20 MB (`SIGFORENSICS_MAX_BYTES`). State-changing `/api` requests accept `Sec-Fetch-Site: same-origin` or `none`. When that header is absent, a missing or `null` Origin is refused.

When the app is published, sign-in is the host’s. This page does not ask for a password.

## Command line

```bash
sigforensics verify --demo same-writer
sigforensics verify --demo other-writer
sigforensics verify -r genuine-a.png genuine-b.png -q questioned.png --script arabic
sigforensics document --demo spliced
sigforensics document -i page.png --roi 120,760,520,180
sigforensics compare-docs --demo
sigforensics metadata --demo pdf
sigforensics prepare-data --sources bundled-synthetic --out data/prepared
sigforensics evaluate --manifest data/bundled/manifest.json --split train --source bundled-synthetic --backend classical
```

`--json` and `--html` write reports. A screening result that asks for review still exits 0. A file the tool cannot read exits 1.

Dataset sources, licences, and the prepare commands are in [DATASETS.md](DATASETS.md).

## Tests

```bash
python -m sigforensics.data.fixtures --out data/bundled
python -m pytest
```

The fixture command rebuilds the CC0 set. The CEDAR subset test runs only when `data/cache/cedar_dataset.zip` is already present, and it writes into a temporary directory.
