"""Command-line entry point for end-to-end sheet-music annotation.

Usage::

    python main.py samples/score.png --output output

The detection work lives in ``src/``. This module validates CLI arguments,
builds an optional :class:`~src.config.DetectionConfig`, calls
:func:`src.annotate_sheet_music` once, and prints a short result summary.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from src import PipelineError, annotate_sheet_music
from src.config import DEFAULT_CONFIG, DetectionConfig

DEFAULT_IMAGE = "samples/score.png"
DEFAULT_OUTPUT = "output"


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser without executing it."""
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description=(
            "Detect noteheads, identify pitches and accidentals, annotate a "
            "sheet-music image, and export notes.json."
        ),
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=DEFAULT_IMAGE,
        help=f"input score image (default: {DEFAULT_IMAGE})",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_OUTPUT,
        help=(
            "output directory for annotated_score.png and notes.json "
            f"(default: {DEFAULT_OUTPUT})"
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="write Phase 01-07 debug artifacts under <output>/debug",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing pipeline outputs",
    )
    parser.add_argument(
        "--font",
        default=None,
        help="optional TrueType font path for note labels",
    )
    parser.add_argument(
        "--leader-lines",
        action="store_true",
        default=None,
        help="draw leader lines from displaced labels to their noteheads",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        metavar="0-255",
        help="override the fixed binarization threshold",
    )
    parser.add_argument(
        "--otsu",
        action="store_true",
        help="use Otsu binarization instead of the fixed threshold",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> DetectionConfig:
    config = DEFAULT_CONFIG
    if args.threshold is not None:
        if not 0 <= args.threshold <= 255:
            raise ValueError("--threshold must be between 0 and 255")
        config = replace(config, threshold=args.threshold)
    if args.otsu:
        config = replace(config, use_otsu=True)
    return config


def _print_result(result) -> None:  # PipelineResult, kept loose for CLI output
    summary = result.summary
    print(f"Input: {result.source}")
    print(
        f"Page: {summary['systems']} systems, {summary['staves']} staves, "
        f"{summary['noteheads']} noteheads"
    )
    print(
        f"Pitches: {summary['identified_pitches']} identified, "
        f"{summary['unresolved_pitches']} unresolved"
    )
    print(
        f"Accidentals: {summary['accidental_glyphs']} glyph candidates, "
        f"{summary['annotations']} labels placed"
    )
    print(f"Annotated image: {result.annotated_image_path}")
    print(f"JSON: {result.json_path}")
    if result.debug_paths:
        print("Debug artifacts:")
        for name, path in sorted(result.debug_paths.items()):
            print(f"  {name}: {path}")


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return an exit status instead of raising."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = _config_from_args(args)
        result = annotate_sheet_music(
            args.image,
            args.output,
            config,
            debug=args.debug,
            font_path=args.font,
            leader_lines=args.leader_lines,
            overwrite=args.overwrite,
        )
    except (
        FileNotFoundError,
        IsADirectoryError,
        NotADirectoryError,
        FileExistsError,
        PipelineError,
        ValueError,
        TypeError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    _print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
