# Datasets

Checked on 18 December 2026. The catalogue in `src/sigforensics/data/catalog.py` is the same list the prepare command uses. The tool never fetches a URL that a user types in. A gated source is recorded and skipped, including when `--yes` is passed.

Real biometric images are not committed. The only samples in git are the synthetic fixtures under `data/bundled/`.

## Splits

Writers are assigned wholly to `train`, `validation`, or `test` with seed `2026`. A writer is never in two splits. Skilled-forgery samples, when a source has them, stay with the writer they depict. The shuffle is over the sorted writer ids, so the order of the input does not change the split.

- 1 writer: train
- 2 writers: train and test
- 3 or more: about 15% test, 15% validation, and the rest train, with at least one writer held out for test and one for validation when the set is large enough

The six synthetic writers therefore land as four train, one validation, and one test. `prepare-data` writes `manifest.json`, `manifest.csv`, and `LICENCES.json`.

`evaluate` measures genuine-pair distances, random impostor distances, and skilled-forgery distances on one split. It can fit a Youden threshold on that split. The report says the threshold does not transfer to a new writer, a new scanner, or Arabic script. It does not train a network.

## Bundled synthetic fixtures

| | |
| --- | --- |
| Id | `bundled-synthetic` |
| Licence | CC0-1.0 |
| What it is | 6 abstract writers × 4 genuine variants, plus page and file fixtures |
| People | None. The strokes are not a signature of a real person and not Arabic writing. |
| Rebuild | `python -m sigforensics.data.fixtures --out data/bundled` |

The generator paints fixed stroke families and a small control-point jitter. It does not take a reference image, and it is not a web or forge command.

Page fixtures, all CC0, with the signature box at x=120, y=760, width=520, height=180 on an 800×1100 page:

| File | Role |
| --- | --- |
| `documents/consistent.png` | Same paper and noise under the stroke and around it |
| `documents/spliced.png` | Cooler, noisier, more heavily compressed patch pasted into the box |
| `documents/bright.png` | Light paper, dark ink |
| `documents/yellowed.png` | Higher b\*, fainter ink, more specks |
| `documents/incremental.pdf` | Incremental `/Prev` save and a modification time before creation |
| `documents/clean.pdf` | Single save, consistent dates |
| `documents/exif.jpg` | EXIF DateTime in 2030, Software `FixtureScanner 1.0` |

The web demos and `sigforensics verify --demo` read these files. Tests and the interface run without a network fetch.

## CEDAR

| | |
| --- | --- |
| Id | `cedar` |
| Citation | M. K. Kalera, S. Srihari, and A. Xu, “Offline signature verification and identification using distance statistics,” *International Journal of Pattern Recognition and Artificial Intelligence*, vol. 18, no. 7, pp. 1339–1360, 2004. |
| Script | Latin |
| Licence | Research use. Collected at the Center of Excellence for Document Analysis and Recognition, University at Buffalo. The images are real writers’ biometrics. This repository does not redistribute them. The zip the fetcher uses is a community mirror and did not contain its own licence file when it was inspected. |
| Official URL | `http://www.cedar.buffalo.edu/NIJ/data/signatures.rar` |
| Mirror | `https://github.com/nikostsagk/signature-verification/releases/download/cedar/cedar_dataset.zip` |

On 18 December 2026 the official Buffalo host redirected and then failed TLS verification because its certificate had expired. The fetcher does not disable certificate checks. It uses the public GitHub release mirror (about 242 MB). Names inside the zip are `full_org/original_{writer}_{n}.png` and `full_forg/forgeries_{writer}_{n}.png`.

The prepare step keeps the lowest writer ids, caps writers and samples per class, and writes PNG files under the output directory with generated names (`images/cedar/{writer}/{label}_{sample}.png`). Archive paths are not used as destinations. Output under `data/prepared/` is gitignored.

```bash
# Download the mirror into data/cache/ and write a small subset.
sigforensics prepare-data --sources cedar --yes --max-writers 8 --max-per-class 8 --out data/prepared

# The zip is already cached, so --yes is unnecessary.
sigforensics prepare-data --sources cedar --cedar-zip data/cache/cedar_dataset.zip --out data/prepared

sigforensics evaluate --manifest data/prepared/manifest.json --split train --source cedar --backend classical
```

`--yes` is the network permission. Without it, and without a zip already on disk, the source is a dry run and no images are written.

## Sources that are not fetched

These rows are in the catalogue so a later run can see the licence and the reason. `prepare-data --sources asvar,latis,sigcomp2011,bhsig260,hf-signature-similarity` writes the attribution into `LICENCES.json` and writes no images.

### ICDAR 2011 SigComp (Dutch and Chinese)

| | |
| --- | --- |
| Id | `sigcomp2011` |
| Citation | M. Liwicki et al., “Signature Verification Competition for Online and Offline Skilled Forgeries (SigComp2011),” Proc. ICDAR, 2011. |
| Licence | Research use only. The SigComp 2011 disclaimer says the images may not be displayed in publications or hand-outs. |
| Description | `http://www.iapr-tc11.org/mediawiki/index.php/ICDAR_2011_Signature_Verification_Competition_(SigComp2011)` |
| Disclaimer | `http://www.iapr-tc11.org/dataset/ICDAR_SignatureVerification/SigComp2011/disclaimer.pdf` |

The historical training zip at `http://www.iapr-tc11.org/dataset/ICDAR_SignatureVerification/SigComp2011/trainingSet.zip` returned HTTP 404 on 18 December 2026. The published access method is a zip whose password is the disclaimer sentence. That is an acceptance of their terms, not an account login. Because the file was not available and the disclaimer forbids displaying the images, this pipeline does not download or show SigComp samples.

### ASVAR / HandSign-Arabia (Arabic)

| | |
| --- | --- |
| Id | `asvar` |
| Citation | M. Balat et al., ASVAR: Arabic signature verification and recognition dataset. Kaggle, 3471 images from 70 individuals. See also the Scientific Reports description, 2026. |
| Licence | Not stated on the Kaggle page (listed as Unknown). |
| URL | `https://www.kaggle.com/datasets/mazenmahmoud79/handsign` |

Requires a Kaggle login. Not downloaded. No anonymous mirror was used.

### LATIS (Arabic)

| | |
| --- | --- |
| Id | `latis` |
| Citation | A. Ben Khalifa and N. Essoukri Ben Amara, “Bimodal biometric verification with different fusion levels,” IEEE SSD, 2009. |
| Licence | CC BY-NC-ND 4.0. Non-commercial, no derivatives, with the required citation. |
| URL | `https://www.kaggle.com/datasets/anouarbenkhalifa/latis-off-line-handwriting-and-signature-database` |

Arabic signatures plus handwriting, 100 people. Kaggle login required. The NoDerivatives term is a further reason not to repackage it here.

### BHSig260 (Bengali and Hindi)

| | |
| --- | --- |
| Id | `bhsig260` |
| Citation | S. Pal et al., Bengali and Hindi offline signature datasets (BHSig260), commonly cited from the Indian Statistical Institute offline-signature releases. |
| Licence | Research release. Redistribution terms are not a stable public licence. |

Usually obtained from a Google Drive folder or a Kaggle repack. No stable anonymous URL was confirmed, so it is not fetched. It is not an Arabic corpus.

### Hugging Face `izamscientist/signature-similarity-data`

| | |
| --- | --- |
| Id | `hf-signature-similarity` |
| URL | `https://huggingface.co/datasets/izamscientist/signature-similarity-data` |
| Script labels | Bengali, English, and an additional HMS label |
| Licence | other. The images keep the licences of CEDAR and of the Mendeley HMS source. |

An anonymous request to the Hugging Face dataset API returned HTTP 401 on 18 December 2026. Not downloaded.

## Not a signature dataset

ArabSign (Hamzah Luqman) is a continuous Arabic sign-language corpus. It is not in the catalogue, so it cannot be mixed into a signature split.

## SigNet weights are not a dataset

`sigforensics download-weights` caches the official SigNet and SigNet-F checkpoints from the Drive ids published in luizgh/sigver. Those weights were trained on GPDS. Hafemann’s README restricts GPDS to non-commercial use, and this repository does not redistribute the files. The architecture in `src/sigforensics/signet/model.py` is a feature extractor only, and it keeps the BSD-3-Clause notice from that project.
