"""Evaluate Phase 05 pitch predictions against a human-reviewed set.

The script refuses a pending, draft or incomplete validation file and prints
``PENDING`` with exit code 2 instead of inventing accuracy.  On a complete file
it re-runs the production pipeline and checks that the stored predictions still
match the current code before computing metrics from the human-reviewed
``expected_pitch`` values.

Usage::

    python tools/evaluate_pitches.py
    python tools/evaluate_pitches.py --validation path/to/file.json
    python tools/evaluate_pitches.py --output-dir output/evaluation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clef_detector import detect_clefs
from src.image_processor import preprocess_image
from src.notehead_detector import detect_noteheads_debug
from src.pitch_detector import identify_pitches
from src.pitch_evaluation import (
    evaluate_pitch_validation,
    format_pitch_evaluation,
    load_pitch_validation,
    verify_stored_predictions,
)
from src.staff_detector import detect_staff_geometry

DEFAULT_VALIDATION = (
    PROJECT_ROOT / "tests" / "ground_truth" / "pitch_validation.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "evaluation"


def run(args: argparse.Namespace) -> int:
    validation_path = Path(args.validation)
    validation = load_pitch_validation(validation_path)

    if not validation.is_ready_for_evaluation:
        print("Phase 05 pitch evaluation: PENDING")
        print(f"Validation file: {validation_path}")
        print(
            f"Status: {validation.status} | entries: "
            f"{len(validation.entries)} | reviewed: "
            f"{validation.reviewed_count}"
        )
        print(
            "No accuracy is reported. A human must read the original score, "
            "record an expected pitch for every entry with "
            "tools/validate_pitches.py record, and mark the file complete "
            "with `finish`."
        )
        print("Expected pitches are never generated from predictions.")
        return 2
    if not validation.image:
        raise ValueError("the validation file does not name an image")

    image_path = Path(args.image) if args.image else Path(validation.image)
    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")

    processed = preprocess_image(str(image_path))
    binary = processed["binary"]
    page = detect_staff_geometry(binary)
    detect_clefs(binary, page)
    image = processed["original"]
    noteheads = detect_noteheads_debug(binary, page).noteheads
    pitches = identify_pitches(noteheads, page.iter_staves())

    if (
        validation.image_width is not None
        and validation.image_width != image.shape[1]
    ):
        raise ValueError(
            f"validation image_width {validation.image_width} does not match "
            f"the loaded image width {image.shape[1]}"
        )
    if (
        validation.image_height is not None
        and validation.image_height != image.shape[0]
    ):
        raise ValueError(
            f"validation image_height {validation.image_height} does not "
            f"match the loaded image height {image.shape[0]}"
        )

    verify_stored_predictions(validation.entries, pitches)
    evaluation = evaluate_pitch_validation(validation.entries)
    text = format_pitch_evaluation(evaluation)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = args.name
    metrics_path = output_dir / f"{name}_metrics.json"
    report_path = output_dir / f"{name}_report.txt"

    payload = {
        "status": "complete",
        "image": str(image_path),
        "validation": str(validation_path),
        "annotator": validation.annotator,
        "annotated_at": validation.annotated_at,
        "pipeline_order": [
            "preprocess_image",
            "detect_staff_geometry",
            "detect_clefs",
            "detect_noteheads_debug",
            "identify_pitches",
        ],
        "report": evaluation.to_dict(),
    }
    metrics_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    header = (
        f"Image: {image_path}\n"
        f"Validation: {validation_path}\n"
        f"Annotator: {validation.annotator or '-'}\n"
        f"Annotated at: {validation.annotated_at or '-'}\n"
        f"Pipeline: preprocess -> staff -> clefs -> noteheads -> pitches\n\n"
    )
    report_path.write_text(header + text + "\n", encoding="utf-8")

    print(header + text)
    print()
    print(f"Metrics JSON: {metrics_path}")
    print(f"Text report:  {report_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate pitch predictions against a manually reviewed "
            "validation set. Refuses pending or incomplete files."
        )
    )
    parser.add_argument(
        "--validation",
        default=str(DEFAULT_VALIDATION),
        help=f"manual validation JSON (default: {DEFAULT_VALIDATION})",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="override the image path stored in the validation file",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"report directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--name",
        default="pitch_validation",
        help="output file stem (default: pitch_validation)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(run(args))
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
