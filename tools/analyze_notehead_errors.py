"""Read-only error analysis for the notehead evaluation.

Runs the production pipeline exactly like ``tools/evaluate_noteheads.py``,
matches the predictions against a completed manual annotation file, and
writes one record per false positive / false negative with:

* the page coordinates, staff/system, predicted or annotated type,
* confidence, detection source and detector evidence when the error is a
  prediction,
* the shape of the connected ink component under the error,
* nearby raw proposals and rejected candidates with their rejection reason,
* a numbered, page-coordinate preserving crop for visual review.

Nothing here writes ground truth, changes the detector, or alters the
evaluation artefacts. The script only reads the pipeline and writes
diagnostics into ``output/evaluation/errors_<name>/``.

Usage::

    python tools/analyze_notehead_errors.py \
        --annotations tests/ground_truth/score_systems_3_5.json \
        --name systems_3_5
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
    load_ground_truth,
)

DEFAULT_IMAGE = PROJECT_ROOT / "samples" / "score.png"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "evaluation" / "errors"


def _run_pipeline(image_path: Path):
    """Production order, plus the debug result (read-only)."""
    from src.clef_detector import detect_clefs
    from src.image_processor import preprocess_image
    from src.notehead_detector import detect_noteheads_debug
    from src.staff_detector import detect_staff_geometry

    processed = preprocess_image(str(image_path))
    binary = processed["binary"]
    page = detect_staff_geometry(binary)
    detect_clefs(binary, page)
    debug = detect_noteheads_debug(binary, page)
    return processed["original"], binary, page, debug


def _component_table(mask: np.ndarray):
    """Label one band copy so local component shapes are not clipped."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    return count, labels, stats, centroids


def _component_at(
    bbox: tuple[int, int, int, int],
    labels: np.ndarray,
    stats: np.ndarray,
    centroids: np.ndarray,
    origin: tuple[int, int],
) -> dict[str, Any] | None:
    """Describe the component with the largest overlap with ``bbox``.

    ``bbox`` and the returned bbox are page coordinates; ``labels``/``stats``
    belong to the band whose top-left is ``origin``. This mirrors the
    detector's own ``_component_shape`` measurement.
    """
    ox, oy = origin
    left = max(0, int(bbox[0]) - ox)
    top = max(0, int(bbox[1]) - oy)
    right = min(labels.shape[1] - 1, int(bbox[2]) - ox)
    bottom = min(labels.shape[0] - 1, int(bbox[3]) - oy)
    if right < left or bottom < top:
        return None
    region = labels[top:bottom + 1, left:right + 1]
    values, counts = np.unique(region[region > 0], return_counts=True)
    if values.size == 0:
        return None
    label = int(values[int(np.argmax(counts))])
    if label <= 0 or label >= len(stats):
        return None
    x, y, comp_w, comp_h, area = (int(v) for v in stats[label][:5])
    fill = float(area) / float(max(1, comp_w * comp_h))
    return {
        "label": label,
        "bbox": [x + ox, y + oy, x + comp_w - 1 + ox, y + comp_h - 1 + oy],
        "width": comp_w,
        "height": comp_h,
        "area": area,
        "fill": round(fill, 3),
        "aspect": round(float(comp_w) / float(max(1, comp_h)), 3),
        "centroid": [
            round(float(centroids[label][0]) + ox, 2),
            round(float(centroids[label][1]) + oy, 2),
        ],
    }


def _band_ink(
    band, bbox: tuple[int, int, int, int], pad: int = 1
) -> dict[str, Any]:
    """Ink counts in the original and restored band under ``bbox``."""
    ox, oy = band.origin
    left = max(0, int(bbox[0]) - ox - pad)
    top = max(0, int(bbox[1]) - oy - pad)
    right = min(band.band.shape[1], int(bbox[2]) - ox + 1 + pad)
    bottom = min(band.band.shape[0], int(bbox[3]) - oy + 1 + pad)
    if right <= left or bottom <= top:
        return {}
    return {
        "window_page": [left + ox, top + oy, right - 1 + ox, bottom - 1 + oy],
        "original_px": int((band.band[top:bottom, left:right] > 0).sum()),
        "restored_px": int((band.restored[top:bottom, left:right] > 0).sum()),
        "line_mask_px": int((band.line_mask[top:bottom, left:right] > 0).sum()),
        "stem_mask_px": int((band.stem_mask[top:bottom, left:right] > 0).sum()),
        "beam_mask_px": int((band.beam_mask[top:bottom, left:right] > 0).sum()),
    }



def _staff_info(page, staff_id: int) -> dict[str, Any]:
    for staff in page.iter_staves():
        if int(staff.staff_id) != int(staff_id):
            continue
        return {
            "system_id": int(staff.system_id),
            "position": staff.position,
            "staff_space": round(float(staff.staff_space), 2),
            "line_y": [round(float(y), 2) for y in staff.line_y],
            "bbox": [int(v) for v in staff.bbox],
            "ledger_lines": [
                {
                    "y": round(float(line.y), 2),
                    "x_start": int(line.x_start),
                    "x_end": int(line.x_end),
                }
                for line in staff.ledger_lines
            ],
        }
    return {}


def _nearby(
    center_x: float,
    center_y: float,
    proposals,
    rejected,
    fused,
    radius: float = 10.0,
) -> dict[str, list[dict[str, Any]]]:
    def distance(x: float, y: float) -> float:
        return float(np.hypot(x - center_x, y - center_y))

    prop_rows = []
    for proposal in proposals:
        d = distance(proposal.center_x, proposal.center_y)
        if d <= radius:
            prop_rows.append(
                {
                    "distance": round(d, 2),
                    "center_x": round(float(proposal.center_x), 2),
                    "center_y": round(float(proposal.center_y), 2),
                    "bbox": [int(v) for v in proposal.bbox],
                    "kind": proposal.kind,
                    "channel": proposal.channel,
                    "score": round(float(proposal.score), 3),
                    "diagnostics": {
                        key: round(float(value), 3)
                        for key, value in proposal.diagnostics.items()
                    },
                }
            )
    rej_rows = []
    for item in rejected:
        d = distance(item.center_x, item.center_y)
        if d <= radius:
            rej_rows.append(
                {
                    "distance": round(d, 2),
                    "center_x": round(float(item.center_x), 2),
                    "center_y": round(float(item.center_y), 2),
                    "bbox": [int(v) for v in item.bbox],
                    "reason": item.reason,
                    "source": item.source,
                    "score": round(float(item.score), 3),
                    "kind": item.kind,
                }
            )
    fused_rows = []
    for candidate in fused:
        d = distance(candidate.center_x, candidate.center_y)
        if d <= radius:
            fused_rows.append(
                {
                    "distance": round(d, 2),
                    "center_x": round(float(candidate.center_x), 2),
                    "center_y": round(float(candidate.center_y), 2),
                    "bbox": [int(v) for v in candidate.bbox],
                    "kind": candidate.kind,
                    "source": candidate.source,
                    "channels": list(candidate.channels),
                    "confidence": round(float(candidate.confidence), 3),
                    "scores": {
                        key: round(float(value), 3)
                        for key, value in candidate.scores.items()
                    },
                }
            )
    prop_rows.sort(key=lambda row: row["distance"])
    rej_rows.sort(key=lambda row: row["distance"])
    fused_rows.sort(key=lambda row: row["distance"])
    return {
        "proposals": prop_rows,
        "rejected": rej_rows,
        "fused_candidates": fused_rows,
    }


def _label_colour(notehead_type: str | None) -> tuple[int, int, int]:
    if notehead_type == "hollow":
        return (200, 60, 0)
    if notehead_type == "filled":
        return (30, 140, 30)
    return (0, 0, 220)


def _error_crop(
    original: np.ndarray,
    record: dict[str, Any],
    path: Path,
    scale: int = 14,
    context: int = 18,
) -> None:
    """Write an enlarged crop with the error centre marked and labelled."""
    height, width = original.shape[:2]
    cx = int(round(record["center_x"]))
    cy = int(round(record["center_y"]))
    left = max(0, cx - context)
    top = max(0, cy - context)
    right = min(width - 1, cx + context)
    bottom = min(height - 1, cy + context)
    crop = original[top:bottom + 1, left:right + 1]
    big = cv2.resize(
        crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
    )
    if big.ndim == 2:
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)

    colour = _label_colour(record.get("notehead_type"))
    marker_x = int(round((record["center_x"] - left) * scale))
    marker_y = int(round((record["center_y"] - top) * scale))
    cv2.drawMarker(
        big, (marker_x, marker_y), colour, cv2.MARKER_CROSS, 9 * 2, 2,
        cv2.LINE_AA,
    )
    cv2.circle(big, (marker_x, marker_y), 7 * scale, colour, 1, cv2.LINE_AA)
    bbox = record.get("bbox")
    if bbox:
        x1 = int(round((bbox[0] - left) * scale))
        y1 = int(round((bbox[1] - top) * scale))
        x2 = int(round((bbox[2] - left) * scale))
        y2 = int(round((bbox[3] - top) * scale))
        cv2.rectangle(big, (x1, y1), (x2, y2), (255, 140, 0), 1, cv2.LINE_AA)

    caption = (
        f"{record['error_id']} {record['kind']} "
        f"({record['center_x']:.1f},{record['center_y']:.1f})"
    )
    cv2.putText(
        big, caption, (4, big.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
        colour, 1, cv2.LINE_AA,
    )
    cv2.putText(
        big,
        f"page x={left}..{right} y={top}..{bottom} scale={scale}x",
        (4, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (0, 0, 200),
        1,
        cv2.LINE_AA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), big)


def _montage(
    crop_paths: list[tuple[str, Path]],
    output: Path,
    columns: int = 5,
) -> None:
    """Tile labelled crops into one sheet, preserving each origin caption."""
    images = []
    for label, path in crop_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        tile = np.full((image.shape[0] + 22, image.shape[1], 3), 255, np.uint8)
        tile[: image.shape[0], :] = image
        cv2.putText(
            tile, label, (3, image.shape[0] + 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA,
        )
        images.append(tile)
    if not images:
        return
    tile_h = max(image.shape[0] for image in images)
    tile_w = max(image.shape[1] for image in images)
    rows = (len(images) + columns - 1) // columns
    sheet = np.full((rows * tile_h, columns * tile_w, 3), 255, np.uint8)
    for index, image in enumerate(images):
        row, column = divmod(index, columns)
        sheet[
            row * tile_h : row * tile_h + image.shape[0],
            column * tile_w : column * tile_w + image.shape[1],
        ] = image
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)


def _overlay(
    original: np.ndarray,
    records: list[dict[str, Any]],
    title: str,
    output: Path,
    points_per_label: bool = True,
) -> None:
    """Full-page overlay: numbered errors at page coordinates.

    A side panel lists every ID with its page coordinate so dense clusters
    stay cross-referenceable even when the labels overlap on the page.
    """
    canvas = original.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    for record in records:
        colour = _label_colour(record.get("notehead_type"))
        x = int(round(record["center_x"]))
        y = int(round(record["center_y"]))
        cv2.drawMarker(
            canvas, (x, y), colour, cv2.MARKER_TILTED_CROSS, 9, 1, cv2.LINE_AA
        )
        cv2.circle(canvas, (x, y), 7, colour, 1, cv2.LINE_AA)
        if points_per_label:
            cv2.putText(
                canvas, record["error_id"], (x + 8, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, colour, 1, cv2.LINE_AA,
            )

    panel_width = 250
    panel = np.full((canvas.shape[0], panel_width, 3), 255, np.uint8)
    cv2.putText(
        panel, "ID   sys/staff  type    x       y", (5, 14),
        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (20, 20, 20), 1, cv2.LINE_AA,
    )
    cv2.line(panel, (4, 18), (panel_width - 4, 18), (150, 150, 150), 1)
    row_y = 30
    for record in sorted(records, key=lambda item: item["error_id"]):
        colour = _label_colour(record.get("notehead_type"))
        text = (
            f"{record['error_id']:6s} {record['system_id']}/{record['staff_id']:<5d}"
            f" {record.get('notehead_type', '?')[:6]:<7s}"
            f" {record['center_x']:6.1f} {record['center_y']:6.1f}"
        )
        cv2.putText(
            panel, text, (5, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
            colour, 1, cv2.LINE_AA,
        )
        row_y += 12
        if row_y > panel.shape[0] - 6:
            break
    canvas = np.hstack([canvas, panel])

    header = np.full((46, canvas.shape[1], 3), 255, np.uint8)
    canvas = np.vstack([header, canvas])
    cv2.putText(
        canvas, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
        (20, 20, 20), 1, cv2.LINE_AA,
    )
    legend = (
        "red = hollow error, green = filled error, label = error ID "
        "(page coordinates, x right, y down); right panel lists every ID"
    )
    cv2.putText(
        canvas, legend, (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
        (60, 60, 60), 1, cv2.LINE_AA,
    )
    canvas = cv2.resize(
        canvas, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)


def _load_scope(ground_truth: GroundTruthSet) -> list[int]:
    if ground_truth.scope_systems:
        return list(ground_truth.scope_systems)
    return sorted({note.system_id for note in ground_truth.notes})


def _signed_bias(report: EvaluationReport) -> dict[str, Any]:
    if not report.matches:
        return {}
    dx = [pair.prediction_x - pair.ground_truth_x for pair in report.matches]
    dy = [pair.prediction_y - pair.ground_truth_y for pair in report.matches]
    return {
        "count": len(dx),
        "mean_dx": round(float(np.mean(dx)), 3),
        "mean_dy": round(float(np.mean(dy)), 3),
        "median_dx": round(float(np.median(dx)), 3),
        "median_dy": round(float(np.median(dy)), 3),
        "min_dx": round(float(np.min(dx)), 3),
        "max_dx": round(float(np.max(dx)), 3),
        "min_dy": round(float(np.min(dy)), 3),
        "max_dy": round(float(np.max(dy)), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        default="tests/ground_truth/score_systems_3_5.json",
    )
    parser.add_argument("--image", default=None)
    parser.add_argument("--name", default="systems_3_5")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE_PX)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)

    annotations_path = Path(args.annotations)
    ground_truth = load_ground_truth(annotations_path)
    if not ground_truth.is_ready_for_evaluation:
        print(f"annotation file is not complete: {annotations_path}")
        return 2
    scope = _load_scope(ground_truth)
    image_path = Path(args.image) if args.image else Path(
        ground_truth.image or str(DEFAULT_IMAGE)
    )
    original, binary, page, debug = _run_pipeline(image_path)
    predictions = [
        head for head in debug.noteheads if int(head.system_id) in set(scope)
    ]
    report = evaluate_noteheads(
        ground_truth.notes, predictions, tolerance=args.tolerance
    )

    band_by_staff = {
        int(staff.staff_id): band for staff, band in debug.bands
    }
    band_components = {
        staff_id: _component_table(band.restored)
        for staff_id, band in band_by_staff.items()
    }
    output_dir = Path(args.output_dir) if args.output_dir else (
        DEFAULT_OUTPUT / args.name
    )
    crop_dir = output_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    gt_by_index = {index: note for index, note in enumerate(ground_truth.notes)}
    pred_by_index = {index: head for index, head in enumerate(predictions)}
    matched_gt = {pair.ground_truth_index for pair in report.matches}
    matched_pred = {pair.prediction_index for pair in report.matches}

    records: list[dict[str, Any]] = []

    for number, fp in enumerate(report.false_positives, start=1):
        head = pred_by_index[fp.prediction_index]
        error_id = f"FP-{number:02d}"
        nearest_gt = None
        for index, note in enumerate(ground_truth.notes):
            if int(note.staff_id) != int(head.staff_id):
                continue
            distance = float(
                np.hypot(note.center_x - head.center_x, note.center_y - head.center_y)
            )
            if nearest_gt is None or distance < nearest_gt[0]:
                nearest_gt = (distance, index, note)
        record: dict[str, Any] = {
            "error_id": error_id,
            "kind": "false_positive",
            "prediction_index": int(fp.prediction_index),
            "notehead_id": int(head.notehead_id),
            "system_id": int(head.system_id),
            "staff_id": int(head.staff_id),
            "measure_index": head.measure_index,
            "center_x": round(float(head.center_x), 2),
            "center_y": round(float(head.center_y), 2),
            "bbox": [int(v) for v in head.bbox],
            "notehead_type": head.notehead_type,
            "confidence": round(float(head.confidence), 3),
            "source": head.source,
            "evidence": {
                key: round(float(value), 3)
                for key, value in head.evidence.items()
            },
            "staff": _staff_info(page, head.staff_id),
            "component": _component_at(
                tuple(int(v) for v in head.bbox),
                *band_components[int(head.staff_id)][1:],
                band_by_staff[int(head.staff_id)].origin,
            ),
            "band_ink": _band_ink(
                band_by_staff[int(head.staff_id)],
                tuple(int(v) for v in head.bbox),
            ),
            "nearby": _nearby(
                head.center_x, head.center_y, debug.proposals, debug.rejected,
                debug.fused,
            ),
            "nearest_ground_truth": (
                {
                    "ground_truth_index": nearest_gt[1],
                    "distance": round(nearest_gt[0], 2),
                    "center_x": nearest_gt[2].center_x,
                    "center_y": nearest_gt[2].center_y,
                    "notehead_type": nearest_gt[2].notehead_type,
                    "staff_id": nearest_gt[2].staff_id,
                }
                if nearest_gt
                else None
            ),
        }
        records.append(record)

    for number, missed in enumerate(report.missed, start=1):
        note = gt_by_index[missed.ground_truth_index]
        error_id = f"FN-{number:02d}"
        candidates = []
        for index, head in enumerate(predictions):
            distance = float(
                np.hypot(head.center_x - note.center_x, head.center_y - note.center_y)
            )
            if distance <= 10.0:
                candidates.append(
                    {
                        "prediction_index": index,
                        "notehead_id": int(head.notehead_id),
                        "distance": round(distance, 2),
                        "center_x": round(float(head.center_x), 2),
                        "center_y": round(float(head.center_y), 2),
                        "staff_id": int(head.staff_id),
                        "system_id": int(head.system_id),
                        "notehead_type": head.notehead_type,
                        "confidence": round(float(head.confidence), 3),
                        "source": head.source,
                    }
                )
        candidates.sort(key=lambda row: row["distance"])
        record = {
            "error_id": error_id,
            "kind": "false_negative",
            "ground_truth_index": int(missed.ground_truth_index),
            "system_id": int(note.system_id),
            "staff_id": int(note.staff_id),
            "center_x": round(float(note.center_x), 2),
            "center_y": round(float(note.center_y), 2),
            "bbox": [
                int(round(note.center_x)) - 4,
                int(round(note.center_y)) - 3,
                int(round(note.center_x)) + 4,
                int(round(note.center_y)) + 3,
            ],
            "notehead_type": note.notehead_type,
            "staff": _staff_info(page, note.staff_id),
            "component": _component_at(
                (
                    int(round(note.center_x)) - 4,
                    int(round(note.center_y)) - 3,
                    int(round(note.center_x)) + 4,
                    int(round(note.center_y)) + 3,
                ),
                *band_components[int(note.staff_id)][1:],
                band_by_staff[int(note.staff_id)].origin,
            ),
            "band_ink": _band_ink(
                band_by_staff[int(note.staff_id)],
                (
                    int(round(note.center_x)) - 4,
                    int(round(note.center_y)) - 3,
                    int(round(note.center_x)) + 4,
                    int(round(note.center_y)) + 3,
                ),
            ),
            "nearby": _nearby(
                note.center_x, note.center_y, debug.proposals, debug.rejected,
                debug.fused,
            ),
            "nearby_predictions": candidates,
        }
        band = band_by_staff.get(int(note.staff_id))
        if band is not None:
            record["band_ink"] = _band_ink(
                band,
                (
                    int(round(note.center_x)) - 4,
                    int(round(note.center_y)) - 3,
                    int(round(note.center_x)) + 4,
                    int(round(note.center_y)) + 3,
                ),
            )
        records.append(record)

    for record in records:
        crop_path = crop_dir / f"{record['error_id']}.png"
        _error_crop(original, record, crop_path)
        record["crop"] = str(crop_path)

    false_positives = [r for r in records if r["kind"] == "false_positive"]
    false_negatives = [r for r in records if r["kind"] == "false_negative"]
    filled_errors = [
        r
        for r in records
        if (
            (r["kind"] == "false_positive" and r.get("notehead_type") == "filled")
            or (r["kind"] == "false_negative" and r.get("notehead_type") == "filled")
        )
    ]
    hollow_errors = [
        r
        for r in records
        if (
            (r["kind"] == "false_positive" and r.get("notehead_type") == "hollow")
            or (r["kind"] == "false_negative" and r.get("notehead_type") == "hollow")
        )
    ]

    _montage(
        [(r["error_id"], Path(r["crop"])) for r in false_positives],
        output_dir / "false_positives_montage.png",
    )
    _montage(
        [(r["error_id"], Path(r["crop"])) for r in false_negatives],
        output_dir / "false_negatives_montage.png",
        columns=4,
    )
    _montage(
        [(r["error_id"], Path(r["crop"])) for r in filled_errors],
        output_dir / "filled_errors_montage.png",
    )
    _montage(
        [(r["error_id"], Path(r["crop"])) for r in hollow_errors],
        output_dir / "hollow_errors_montage.png",
        columns=3,
    )
    _overlay(
        original, false_positives, f"FALSE POSITIVES ({args.name})",
        output_dir / "false_positives_overlay.png",
    )
    _overlay(
        original, false_negatives, f"FALSE NEGATIVES ({args.name})",
        output_dir / "false_negatives_overlay.png",
    )
    _overlay(
        original, filled_errors, f"FILLED NOTEHEAD ERRORS ({args.name})",
        output_dir / "filled_errors_overlay.png",
    )
    _overlay(
        original, hollow_errors, f"HOLLOW NOTEHEAD ERRORS ({args.name})",
        output_dir / "hollow_errors_overlay.png",
    )

    payload = {
        "analysis": "read-only error analysis; detector, config and ground truth untouched",
        "image": str(image_path),
        "annotations": str(annotations_path),
        "scope_systems": scope,
        "tolerance_px": args.tolerance,
        "metrics": report.to_dict(),
        "signed_match_bias": _signed_bias(report),
        "counts": {
            "false_positives": len(false_positives),
            "false_negatives": len(false_negatives),
            "filled_errors": len(filled_errors),
            "hollow_errors": len(hollow_errors),
        },
        "errors": records,
        "artefacts": {
            "false_positives_overlay": str(output_dir / "false_positives_overlay.png"),
            "false_negatives_overlay": str(output_dir / "false_negatives_overlay.png"),
            "filled_errors_overlay": str(output_dir / "filled_errors_overlay.png"),
            "hollow_errors_overlay": str(output_dir / "hollow_errors_overlay.png"),
            "false_positives_montage": str(output_dir / "false_positives_montage.png"),
            "false_negatives_montage": str(output_dir / "false_negatives_montage.png"),
            "filled_errors_montage": str(output_dir / "filled_errors_montage.png"),
            "hollow_errors_montage": str(output_dir / "hollow_errors_montage.png"),
            "crops": str(crop_dir),
        },
    }
    json_path = output_dir / "errors.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"false positives: {len(false_positives)}")
    print(f"false negatives: {len(false_negatives)}")
    print(f"filled errors:   {len(filled_errors)}")
    print(f"hollow errors:   {len(hollow_errors)}")
    print(f"error records:   {json_path}")
    print(f"visuals:         {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
