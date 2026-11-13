"""Run the real-image notehead evaluation against manual annotations.

The script refuses to evaluate a pending, draft or empty annotation file.
When a genuinely completed file exists it runs the production pipeline
(``preprocess_image`` -> ``detect_staff_geometry`` -> ``detect_clefs`` ->
``detect_noteheads``), keeps only predictions in the annotated systems and
compares them with the manual centres using the independent evaluator in
``src/notehead_evaluation.py``.

Usage::

    python tools/evaluate_noteheads.py
    python tools/evaluate_noteheads.py --tolerance 4.0
    python tools/evaluate_noteheads.py --annotations path/to/other.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.notehead_evaluation import (
    DEFAULT_TOLERANCE_PX,
    EvaluationReport,
    GroundTruthSet,
    evaluate_noteheads,
    format_evaluation_report,
    load_ground_truth,
)

DEFAULT_ANNOTATIONS = (
    PROJECT_ROOT / "tests" / "ground_truth" / "score_systems_1_2.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "evaluation"


def _available_scope(ground_truth: GroundTruthSet) -> list[int]:
    if ground_truth.scope_systems:
        return list(ground_truth.scope_systems)
    return sorted({note.system_id for note in ground_truth.notes})


def _validate_annotations_against_page(
    ground_truth: GroundTruthSet,
    page: Any,
    scope: list[int],
) -> None:
    staff_system = {
        int(staff.staff_id): int(staff.system_id)
        for system in page.systems
        for staff in system.staves
    }
    scope_set = set(scope)
    for index, note in enumerate(ground_truth.notes):
        if note.system_id not in scope_set:
            raise ValueError(
                f"note[{index}] system {note.system_id} is outside the "
                f"evaluation scope {scope}"
            )
        if note.staff_id not in staff_system:
            raise ValueError(
                f"note[{index}] refers to staff {note.staff_id}, which does "
                f"not exist in the image geometry"
            )
        actual_system = staff_system[note.staff_id]
        if actual_system != note.system_id:
            raise ValueError(
                f"note[{index}] claims system {note.system_id} but staff "
                f"{note.staff_id} belongs to system {actual_system}"
            )


def _run_pipeline(image_path: Path):
    """Run the production order and return image, page and predictions."""
    from src.clef_detector import detect_clefs
    from src.image_processor import preprocess_image
    from src.notehead_detector import detect_noteheads
    from src.staff_detector import detect_staff_geometry

    processed = preprocess_image(str(image_path))
    binary = processed["binary"]
    page = detect_staff_geometry(binary)
    detect_clefs(binary, page)
    noteheads = detect_noteheads(binary, page)
    return processed["original"], page, noteheads


def _draw_overlay(
    image: np.ndarray,
    report: EvaluationReport,
    ground_truth: GroundTruthSet,
    scope: list[int],
) -> np.ndarray:
    """Draw GT, matched pairs, false positives and misses on the original."""
    canvas = image.copy()
    match_by_gt = {pair.ground_truth_index: pair for pair in report.matches}

    for index, note in enumerate(ground_truth.notes):
        centre = (int(round(note.center_x)), int(round(note.center_y)))
        if index in match_by_gt:
            pair = match_by_gt[index]
            prediction_centre = (
                int(round(pair.prediction_x)),
                int(round(pair.prediction_y)),
            )
            cv2.line(canvas, centre, prediction_centre, (255, 160, 0), 1,
                     cv2.LINE_AA)
            cv2.circle(canvas, centre, 4, (0, 170, 0), 1, cv2.LINE_AA)
            cv2.drawMarker(
                canvas, prediction_centre, (255, 120, 0),
                cv2.MARKER_CROSS, 5, 1, cv2.LINE_AA,
            )
        else:
            cv2.circle(canvas, centre, 5, (0, 140, 255), 1, cv2.LINE_AA)
            cv2.drawMarker(
                canvas, centre, (0, 140, 255),
                cv2.MARKER_TILTED_CROSS, 7, 1, cv2.LINE_AA,
            )

    for record in report.false_positives:
        centre = (int(round(record.center_x)), int(round(record.center_y)))
        cv2.circle(canvas, centre, 4, (0, 0, 230), 1, cv2.LINE_AA)
        cv2.drawMarker(
            canvas, centre, (0, 0, 230),
            cv2.MARKER_TILTED_CROSS, 7, 1, cv2.LINE_AA,
        )

    for pair in report.type_errors:
        centre = (
            int(round(pair.prediction_x)),
            int(round(pair.prediction_y)),
        )
        cv2.circle(canvas, centre, 6, (0, 215, 255), 2, cv2.LINE_AA)

    legend = [
        ("green circle + blue cross: matched pair", (0, 170, 0)),
        ("red cross: false positive", (0, 0, 230)),
        ("orange cross: missed ground truth", (0, 140, 255)),
        ("yellow ring: filled/hollow type error", (0, 215, 255)),
    ]
    y = 16
    cv2.putText(
        canvas,
        f"Scope systems {scope} | tolerance {report.tolerance:.1f} px | "
        f"detection P={report.detection.precision:.3f} "
        f"R={report.detection.recall:.3f} F1={report.detection.f1:.3f}",
        (6, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    y += 17
    for text, colour in legend:
        cv2.putText(
            canvas, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            colour, 1, cv2.LINE_AA,
        )
        y += 14
    return cv2.resize(
        canvas, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
    )


def run(args: argparse.Namespace) -> int:
    annotations_path = Path(args.annotations)
    ground_truth = load_ground_truth(annotations_path)

    if not ground_truth.is_ready_for_evaluation:
        print("Real-image notehead evaluation: PENDING")
        print(f"Annotation file: {annotations_path}")
        print(
            f"Status: {ground_truth.status} | "
            f"notes: {len(ground_truth.notes)}"
        )
        print(
            "No metrics are reported. A human must annotate every staff in "
            "the scoped systems and press 'c' in tools/annotate_noteheads.py "
            "to mark the file complete."
        )
        print("Ground truth is never generated from detector predictions.")
        return 2

    scope = _available_scope(ground_truth)
    if not scope:
        raise ValueError(
            "completed annotation file has no scope_systems and no notes"
        )

    image_path = Path(args.image) if args.image else Path(
        ground_truth.image or ""
    )
    if not str(image_path) or str(image_path) == ".":
        raise ValueError(
            "the annotation file does not name an image; pass --image"
        )
    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")

    image, page, predictions = _run_pipeline(image_path)
    if (
        ground_truth.image_width is not None
        and ground_truth.image_width != image.shape[1]
    ):
        raise ValueError(
            f"annotation image_width {ground_truth.image_width} does not "
            f"match the loaded image width {image.shape[1]}"
        )
    if (
        ground_truth.image_height is not None
        and ground_truth.image_height != image.shape[0]
    ):
        raise ValueError(
            f"annotation image_height {ground_truth.image_height} does not "
            f"match the loaded image height {image.shape[0]}"
        )

    _validate_annotations_against_page(ground_truth, page, scope)
    scoped_predictions = [
        notehead
        for notehead in predictions
        if int(notehead.system_id) in set(scope)
    ]

    report = evaluate_noteheads(
        ground_truth.notes,
        scoped_predictions,
        tolerance=args.tolerance,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = args.name
    metrics_path = output_dir / f"{name}_metrics.json"
    report_path = output_dir / f"{name}_report.txt"
    overlay_path = output_dir / f"{name}_overlay.png"

    payload = {
        "status": "complete",
        "image": str(image_path),
        "annotations": str(annotations_path),
        "scope_systems": scope,
        "pipeline_order": [
            "preprocess_image",
            "detect_staff_geometry",
            "detect_clefs",
            "detect_noteheads",
        ],
        "prediction_scope_count": len(scoped_predictions),
        "report": report.to_dict(),
    }
    metrics_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    text_report = format_evaluation_report(report)
    header = (
        f"Image: {image_path}\n"
        f"Annotations: {annotations_path}\n"
        f"Scope systems: {scope}\n"
        f"Pipeline: preprocess -> staff -> clefs -> noteheads\n"
        f"Predictions in scope: {len(scoped_predictions)} "
        f"(of {len(predictions)} on page)\n\n"
    )
    report_path.write_text(header + text_report + "\n", encoding="utf-8")

    if not args.no_overlay:
        cv2.imwrite(
            str(overlay_path),
            _draw_overlay(image, report, ground_truth, scope),
        )

    print(text_report)
    print()
    print(f"Metrics JSON: {metrics_path}")
    print(f"Text report:  {report_path}")
    if not args.no_overlay:
        print(f"Overlay:      {overlay_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate notehead predictions against manually verified "
            "annotations. Refuses pending or empty annotation files."
        )
    )
    parser.add_argument(
        "--image",
        default=None,
        help="override the image path stored in the annotation file",
    )
    parser.add_argument(
        "--annotations",
        default=str(DEFAULT_ANNOTATIONS),
        help=f"manual annotation JSON (default: {DEFAULT_ANNOTATIONS})",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE_PX,
        help=(
            "maximum centre distance in pixels for a match "
            f"(default: {DEFAULT_TOLERANCE_PX})"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"report directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--name",
        default="score_systems_1_2",
        help="output file stem (default: score_systems_1_2)",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="skip the overlay PNG",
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
