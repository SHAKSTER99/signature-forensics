"""Command-line entry for signature screening, document checks, and dataset prep."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from sigforensics import __version__
from sigforensics.errors import UserError
from sigforensics.workflows import DEMOS, run_comparison, run_demo, run_document, run_metadata, run_verification


def _open_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise UserError(f"Could not read image {path}.") from exc


def _write_outputs(report: dict, json_path: str, html_path: str) -> None:
    text = json.dumps({key: value for key, value in report.items() if key != "report_html"}, indent=2)
    if json_path:
        Path(json_path).write_text(text, encoding="utf-8")
    if html_path:
        Path(html_path).write_text(report.get("report_html") or "", encoding="utf-8")


def _print_verify(report: dict) -> None:
    data = report["verification"]
    print(f"Backend: {data['backend']}")
    print(data["backend_detail"])
    spread = (data.get("reference_spread") or {}).get("euclidean")
    if spread:
        print(
            "Reference-to-reference Euclidean: "
            f"min {spread['min']:.2f}, mean {spread['mean']:.2f}, max {spread['max']:.2f}"
        )
    else:
        print("Only one usable reference; no reference-to-reference spread.")
    for item in data["questioned"]:
        screening = item["screening"]
        if item.get("empty"):
            print(f"{item['name']}: {screening['text']}")
            continue
        print(
            f"{item['name']}: nearest {item['euclidean_nearest']:.2f} ({item['nearest_reference']}), "
            f"mean {item['euclidean_mean']:.2f}, cosine nearest {item['cosine_nearest']:.3f}"
        )
        print(f"  {screening['label']}: {screening['text']}")
    if data.get("arabic_uncalibrated"):
        print("Arabic script: uncalibrated screening signal, not forensic proof.")


def _cmd_verify(args) -> dict:
    if args.demo:
        return run_demo(args.demo, args.backend)
    if not args.reference or not args.questioned:
        raise UserError("Pass --reference and --questioned, or use --demo.")
    references = [(path.name, _open_image(Path(path))) for path in args.reference]
    questioned = [(path.name, _open_image(Path(path))) for path in args.questioned]
    return run_verification(references, questioned, args.script, args.backend)


def _roi(text: str | None):
    if not text:
        return None
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 4:
        raise UserError("--roi must be x,y,width,height.")
    return tuple(int(part) for part in parts)


def _cmd_document(args) -> dict:
    if args.demo:
        return run_demo(args.demo)
    if not args.image:
        raise UserError("Pass --image, or --demo spliced.")
    path = Path(args.image)
    return run_document(path.read_bytes(), path.name, args.page, _roi(args.roi), "natural")


def _cmd_compare(args) -> dict:
    if args.demo:
        return run_demo("condition")
    if not args.reference or not args.questioned:
        raise UserError("Pass --reference and --questioned, or --demo.")
    ref, questioned = Path(args.reference), Path(args.questioned)
    return run_comparison(ref.read_bytes(), ref.name, questioned.read_bytes(), questioned.name, args.reference_page, args.questioned_page)


def _cmd_metadata(args) -> dict:
    if args.demo:
        return run_demo(args.demo)
    if not args.file:
        raise UserError("Pass --file, or --demo pdf.")
    path = Path(args.file)
    return run_metadata(path.read_bytes(), path.name)


def _cmd_serve(args) -> None:
    import uvicorn
    uvicorn.run("sigforensics.web.server:app", host=args.host, port=args.port, factory=False)


def _cmd_weights(args) -> None:
    from sigforensics.signet.weights import download_weights
    kinds = [item.strip() for item in args.kinds.split(",") if item.strip()] or None
    print(json.dumps(download_weights(kinds), indent=2))


def _cmd_prepare(args) -> None:
    from sigforensics.data.prepare import prepare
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


def _cmd_evaluate(args) -> None:
    from sigforensics.data.evaluate import evaluate_manifest
    result = evaluate_manifest(Path(args.manifest), split=args.split, source=args.source or None, backend_name=args.backend)
    print(json.dumps(result, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sigforensics",
        description="Defensive signature screening and document-image forensics. Distances and flags are not findings.",
    )
    parser.add_argument("--version", action="version", version=f"sigforensics {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="Compare questioned signature crops with genuine references.")
    verify.add_argument("--reference", "-r", nargs="+", help="Genuine reference crops.")
    verify.add_argument("--questioned", "-q", nargs="+", help="Questioned crops.")
    verify.add_argument("--script", default="unknown", help="latin, arabic, bengali, hindi, chinese, dutch, other, unknown, or synthetic.")
    verify.add_argument("--backend", default="auto", choices=["auto", "classical", "signet", "signet-f"])
    verify.add_argument("--demo", choices=[name for name in DEMOS if name in {"same-writer", "other-writer", "arabic-notice"}])
    verify.add_argument("--json", default="")
    verify.add_argument("--html", default="")
    verify.set_defaults(func=_cmd_verify, text=_print_verify)

    document = sub.add_parser("document", help="Compare a signature region with the rest of a page.")
    document.add_argument("--image", "-i")
    document.add_argument("--page", type=int, default=0)
    document.add_argument("--roi", help="x,y,width,height in original image pixels, or rendered PDF pixels.")
    document.add_argument("--demo", choices=["spliced", "consistent"])
    document.add_argument("--json", default="")
    document.add_argument("--html", default="")
    document.set_defaults(func=_cmd_document, text=None)

    compare = sub.add_parser("compare-docs", help="Compare visual condition of two scans. Not a calendar age.")
    compare.add_argument("--reference", "-r")
    compare.add_argument("--questioned", "-q")
    compare.add_argument("--reference-page", type=int, default=0)
    compare.add_argument("--questioned-page", type=int, default=0)
    compare.add_argument("--demo", action="store_true")
    compare.add_argument("--json", default="")
    compare.add_argument("--html", default="")
    compare.set_defaults(func=_cmd_compare, text=None)

    meta = sub.add_parser("metadata", help="Read EXIF or PDF metadata and timestamp anomalies.")
    meta.add_argument("--file", "-f")
    meta.add_argument("--demo", choices=["pdf", "exif"])
    meta.add_argument("--json", default="")
    meta.add_argument("--html", default="")
    meta.set_defaults(func=_cmd_metadata, text=None)

    prepare = sub.add_parser("prepare-data", help="Write a writer-independent manifest. Public biometric sets stay outside git.")
    prepare.add_argument("--out", default="data/prepared")
    prepare.add_argument("--sources", default="bundled-synthetic")
    prepare.add_argument("--yes", action="store_true")
    prepare.add_argument("--max-writers", type=int, default=8)
    prepare.add_argument("--max-per-class", type=int, default=8)
    prepare.add_argument("--cedar-zip", default="")
    prepare.add_argument("--seed", type=int, default=2026)
    prepare.set_defaults(func=_cmd_prepare, text=None, raw=True)

    evaluate = sub.add_parser("evaluate", help="Measure distances on a prepared manifest. A dataset experiment, not a case result.")
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--split", default="train")
    evaluate.add_argument("--source", default="")
    evaluate.add_argument("--backend", default="auto")
    evaluate.set_defaults(func=_cmd_evaluate, text=None, raw=True)

    weights = sub.add_parser("download-weights", help="Cache official SigNet / SigNet-F weights. Fails soft when the host is unreachable.")
    weights.add_argument("--kinds", default="signet,signet-f")
    weights.set_defaults(func=_cmd_weights, text=None, raw=True)

    serve = sub.add_parser("serve", help="Run the local web interface.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(func=_cmd_serve, text=None, raw=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if getattr(args, "raw", False):
            args.func(args)
            return 0
        report = args.func(args)
        json_path = getattr(args, "json", "") or ""
        html_path = getattr(args, "html", "") or ""
        if json_path or html_path:
            _write_outputs(report, json_path, html_path)
        if getattr(args, "text", None):
            args.text(report)
        elif not json_path:
            print(json.dumps({key: value for key, value in report.items() if key != "report_html"}, indent=2))
        return 0
    except UserError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
