"""Independent ground-truth evaluation for Phase 04 noteheads.

This module deliberately does **not** import the detector. Predictions only
need the attributes ``center_x``, ``center_y``, ``staff_id`` and
``notehead_type`` (the public :class:`src.models.Notehead` already satisfies
this contract).

Matching is one-to-one and location based:

* a ground-truth note and a prediction may match only when they have the same
  ``staff_id``;
* their centre distance must be at most the configured tolerance;
* candidate pairs are consumed in ascending distance order, so each ground
  truth and each prediction takes part in at most one match and the closest
  available pair always wins;
* matching ignores ``notehead_type``. Type differences are reported as
  classification errors and are never counted as correctly classified.

The annotation file format is documented in
``tests/ground_truth/README.md``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

SCHEMA_VERSION = 1
NOTEHEAD_TYPES = frozenset({"filled", "hollow"})
ANNOTATION_STATUSES = frozenset(
    {"pending_manual_annotation", "draft", "complete"}
)
DEFAULT_COORDINATE_SYSTEM = (
    "page pixels; origin top-left; x increases right; y increases down; "
    "coordinates are notehead centres"
)
DEFAULT_TOLERANCE_PX = 3.5


class PredictionLike(Protocol):
    """Minimal prediction contract accepted by :func:`evaluate_noteheads`."""

    center_x: float
    center_y: float
    staff_id: int
    notehead_type: str


# ---------------------------------------------------------------------------
# Annotation format
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GroundTruthNote:
    """One manually verified notehead in original-page coordinates."""

    system_id: int
    staff_id: int
    center_x: float
    center_y: float
    notehead_type: str
    comment: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "system_id": int(self.system_id),
            "staff_id": int(self.staff_id),
            "center_x": round(float(self.center_x), 2),
            "center_y": round(float(self.center_y), 2),
            "notehead_type": self.notehead_type,
        }
        if self.comment:
            payload["comment"] = self.comment
        return payload


@dataclass
class GroundTruthSet:
    """A scoped manual annotation set plus its file metadata."""

    image: str = ""
    image_width: int | None = None
    image_height: int | None = None
    notes: list[GroundTruthNote] = field(default_factory=list)
    scope_systems: tuple[int, ...] = ()
    status: str = "pending_manual_annotation"
    annotator: str | None = None
    annotated_at: str | None = None
    schema_version: int = SCHEMA_VERSION
    coordinate_system: str = DEFAULT_COORDINATE_SYSTEM

    @property
    def is_ready_for_evaluation(self) -> bool:
        """True only for an explicitly completed, non-empty annotation set."""
        return self.status == "complete" and bool(self.notes)

    @property
    def counts_by_type(self) -> dict[str, int]:
        return {
            note_type: sum(
                note.notehead_type == note_type for note in self.notes
            )
            for note_type in sorted(NOTEHEAD_TYPES)
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "status": self.status,
            "image": self.image,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "coordinate_system": self.coordinate_system,
            "scope_systems": [int(value) for value in self.scope_systems],
            "annotator": self.annotator,
            "annotated_at": self.annotated_at,
            "note_count": len(self.notes),
            "notes": [note.to_dict() for note in self.notes],
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GroundTruthSet":
        """Validate and parse an annotation document."""
        if not isinstance(payload, dict):
            raise ValueError("ground truth must be a JSON object")
        if "schema_version" not in payload:
            raise ValueError("schema_version is required")
        if "status" not in payload:
            raise ValueError("status is required")

        schema_version = _as_int(
            payload["schema_version"],
            "schema_version",
            minimum=1,
        )
        if schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version {schema_version}; "
                f"expected {SCHEMA_VERSION}"
            )

        status = payload["status"]
        if not isinstance(status, str) or status not in ANNOTATION_STATUSES:
            raise ValueError(
                "status must be one of "
                + ", ".join(sorted(ANNOTATION_STATUSES))
            )

        image = payload.get("image", "")
        if not isinstance(image, str):
            raise ValueError("image must be a string path")

        image_width = _optional_positive_int(
            payload.get("image_width"), "image_width"
        )
        image_height = _optional_positive_int(
            payload.get("image_height"), "image_height"
        )

        raw_scope = payload.get("scope_systems", [])
        if not isinstance(raw_scope, list):
            raise ValueError("scope_systems must be a list of staff-system ids")
        scope = tuple(
            sorted({_as_int(value, "scope_systems[]", minimum=1)
                    for value in raw_scope})
        )

        raw_notes = payload.get("notes", [])
        if not isinstance(raw_notes, list):
            raise ValueError("notes must be a list")

        notes: list[GroundTruthNote] = []
        staff_to_system: dict[int, int] = {}
        seen_locations: set[tuple[int, float, float]] = set()
        for index, raw_note in enumerate(raw_notes):
            note = _parse_note(raw_note, index)
            if scope and note.system_id not in scope:
                raise ValueError(
                    f"note[{index}] system {note.system_id} is outside "
                    f"scope_systems {list(scope)}"
                )
            previous_system = staff_to_system.setdefault(
                note.staff_id, note.system_id
            )
            if previous_system != note.system_id:
                raise ValueError(
                    f"note[{index}] staff {note.staff_id} is assigned to both "
                    f"system {previous_system} and system {note.system_id}"
                )
            location_key = (
                note.staff_id,
                round(note.center_x, 2),
                round(note.center_y, 2),
            )
            if location_key in seen_locations:
                raise ValueError(
                    f"note[{index}] duplicates the location of an earlier note "
                    f"on staff {note.staff_id}"
                )
            seen_locations.add(location_key)
            if (
                image_width is not None
                and not 0.0 <= note.center_x < image_width
            ):
                raise ValueError(
                    f"note[{index}] center_x {note.center_x} is outside "
                    f"0..{image_width - 1}"
                )
            if (
                image_height is not None
                and not 0.0 <= note.center_y < image_height
            ):
                raise ValueError(
                    f"note[{index}] center_y {note.center_y} is outside "
                    f"0..{image_height - 1}"
                )
            notes.append(note)

        coordinate_system = payload.get(
            "coordinate_system", DEFAULT_COORDINATE_SYSTEM
        )
        if not isinstance(coordinate_system, str):
            raise ValueError("coordinate_system must be a string")

        annotator = payload.get("annotator")
        if annotator is not None and not isinstance(annotator, str):
            raise ValueError("annotator must be a string or null")
        annotated_at = payload.get("annotated_at")
        if annotated_at is not None and not isinstance(annotated_at, str):
            raise ValueError("annotated_at must be a string or null")

        return cls(
            image=image,
            image_width=image_width,
            image_height=image_height,
            notes=notes,
            scope_systems=scope,
            status=status,
            annotator=annotator,
            annotated_at=annotated_at,
            schema_version=schema_version,
            coordinate_system=coordinate_system,
        )


def load_ground_truth(path: str | Path) -> GroundTruthSet:
    """Read and validate a manual annotation JSON file."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"annotation file not found: {source}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid annotation JSON in {source}: {exc}") from exc
    return GroundTruthSet.from_dict(payload)


def _parse_note(raw_note: Any, index: int) -> GroundTruthNote:
    if not isinstance(raw_note, dict):
        raise ValueError(f"note[{index}] must be a JSON object")
    for key in ("system_id", "staff_id", "center_x", "center_y",
                "notehead_type"):
        if key not in raw_note:
            raise ValueError(f"note[{index}] is missing required key {key!r}")
    notehead_type = raw_note["notehead_type"]
    if notehead_type not in NOTEHEAD_TYPES:
        raise ValueError(
            f"note[{index}].notehead_type must be 'filled' or 'hollow', "
            f"got {notehead_type!r}"
        )
    comment = raw_note.get("comment", "")
    if not isinstance(comment, str):
        raise ValueError(f"note[{index}].comment must be a string")
    return GroundTruthNote(
        system_id=_as_int(raw_note["system_id"], f"note[{index}].system_id",
                          minimum=1),
        staff_id=_as_int(raw_note["staff_id"], f"note[{index}].staff_id",
                         minimum=1),
        center_x=_as_float(raw_note["center_x"], f"note[{index}].center_x"),
        center_y=_as_float(raw_note["center_y"], f"note[{index}].center_y"),
        notehead_type=notehead_type,
        comment=comment,
    )


def _as_int(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    result = _as_int(value, name, minimum=1)
    return result


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


# ---------------------------------------------------------------------------
# Matching and metrics
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MetricBlock:
    """Detection or classification counts and derived metrics."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": int(self.tp),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "precision": round(float(self.precision), 6),
            "recall": round(float(self.recall), 6),
            "f1": round(float(self.f1), 6),
        }


@dataclass(frozen=True)
class MatchedPair:
    """One accepted ground-truth/prediction pair."""

    ground_truth_index: int
    prediction_index: int
    staff_id: int
    ground_truth_type: str
    prediction_type: str
    ground_truth_x: float
    ground_truth_y: float
    prediction_x: float
    prediction_y: float
    distance: float

    @property
    def type_match(self) -> bool:
        return self.ground_truth_type == self.prediction_type

    def to_dict(self) -> dict[str, Any]:
        return {
            "ground_truth_index": int(self.ground_truth_index),
            "prediction_index": int(self.prediction_index),
            "staff_id": int(self.staff_id),
            "ground_truth_type": self.ground_truth_type,
            "prediction_type": self.prediction_type,
            "ground_truth": {
                "center_x": round(float(self.ground_truth_x), 2),
                "center_y": round(float(self.ground_truth_y), 2),
            },
            "prediction": {
                "center_x": round(float(self.prediction_x), 2),
                "center_y": round(float(self.prediction_y), 2),
            },
            "distance": round(float(self.distance), 3),
            "type_match": bool(self.type_match),
        }


@dataclass(frozen=True)
class PredictionRecord:
    """An unmatched prediction (a detection false positive)."""

    prediction_index: int
    staff_id: int
    center_x: float
    center_y: float
    notehead_type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction_index": int(self.prediction_index),
            "staff_id": int(self.staff_id),
            "center_x": round(float(self.center_x), 2),
            "center_y": round(float(self.center_y), 2),
            "notehead_type": self.notehead_type,
        }


@dataclass(frozen=True)
class MissedAnnotation:
    """An unmatched ground-truth notehead (a detection false negative)."""

    ground_truth_index: int
    system_id: int
    staff_id: int
    center_x: float
    center_y: float
    notehead_type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ground_truth_index": int(self.ground_truth_index),
            "system_id": int(self.system_id),
            "staff_id": int(self.staff_id),
            "center_x": round(float(self.center_x), 2),
            "center_y": round(float(self.center_y), 2),
            "notehead_type": self.notehead_type,
        }


@dataclass
class EvaluationReport:
    """Complete, JSON-ready evaluation result."""

    tolerance: float
    ground_truth_count: int
    prediction_count: int
    ground_truth_by_type: dict[str, int]
    prediction_by_type: dict[str, int]
    detection: MetricBlock
    classification: MetricBlock
    filled: MetricBlock
    hollow: MetricBlock
    matches: list[MatchedPair]
    type_errors: list[MatchedPair]
    false_positives: list[PredictionRecord]
    missed: list[MissedAnnotation]

    @property
    def mean_match_distance(self) -> float | None:
        if not self.matches:
            return None
        return sum(pair.distance for pair in self.matches) / len(self.matches)

    @property
    def max_match_distance(self) -> float | None:
        if not self.matches:
            return None
        return max(pair.distance for pair in self.matches)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tolerance_px": round(float(self.tolerance), 3),
            "ground_truth_count": int(self.ground_truth_count),
            "prediction_count": int(self.prediction_count),
            "ground_truth_by_type": dict(self.ground_truth_by_type),
            "prediction_by_type": dict(self.prediction_by_type),
            "detection": self.detection.to_dict(),
            "classification": self.classification.to_dict(),
            "filled": self.filled.to_dict(),
            "hollow": self.hollow.to_dict(),
            "match_statistics": {
                "matched": len(self.matches),
                "type_errors": len(self.type_errors),
                "mean_distance_px": (
                    None
                    if self.mean_match_distance is None
                    else round(self.mean_match_distance, 3)
                ),
                "max_distance_px": (
                    None
                    if self.max_match_distance is None
                    else round(self.max_match_distance, 3)
                ),
            },
            "matched_pairs": [pair.to_dict() for pair in self.matches],
            "type_errors": [pair.to_dict() for pair in self.type_errors],
            "false_positives": [record.to_dict()
                                for record in self.false_positives],
            "missed_ground_truth": [record.to_dict()
                                    for record in self.missed],
        }


def _metric_block(tp: int, fp: int, fn: int) -> MetricBlock:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return MetricBlock(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _prediction_values(prediction: PredictionLike, index: int) -> tuple[
    float, float, int, str
]:
    try:
        center_x = float(prediction.center_x)
        center_y = float(prediction.center_y)
        staff_id = int(prediction.staff_id)
        notehead_type = str(prediction.notehead_type)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"prediction[{index}] must expose center_x, center_y, "
            f"staff_id and notehead_type"
        ) from exc
    if not math.isfinite(center_x) or not math.isfinite(center_y):
        raise ValueError(f"prediction[{index}] has a non-finite centre")
    if staff_id < 1:
        raise ValueError(f"prediction[{index}] has staff_id < 1")
    if notehead_type not in NOTEHEAD_TYPES:
        raise ValueError(
            f"prediction[{index}].notehead_type must be 'filled' or "
            f"'hollow', got {notehead_type!r}"
        )
    return center_x, center_y, staff_id, notehead_type


def _ground_truth_values(note: GroundTruthNote, index: int) -> None:
    try:
        center_x = float(note.center_x)
        center_y = float(note.center_y)
        staff_id = int(note.staff_id)
        notehead_type = str(note.notehead_type)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"ground_truth[{index}] must expose center_x, center_y, "
            f"staff_id and notehead_type"
        ) from exc
    if not math.isfinite(center_x) or not math.isfinite(center_y):
        raise ValueError(f"ground_truth[{index}] has a non-finite centre")
    if staff_id < 1:
        raise ValueError(f"ground_truth[{index}] has staff_id < 1")
    if notehead_type not in NOTEHEAD_TYPES:
        raise ValueError(
            f"ground_truth[{index}].notehead_type must be 'filled' or "
            f"'hollow', got {notehead_type!r}"
        )


def evaluate_noteheads(
    ground_truth: Sequence[GroundTruthNote] | Iterable[GroundTruthNote],
    predictions: Sequence[PredictionLike] | Iterable[PredictionLike],
    tolerance: float = DEFAULT_TOLERANCE_PX,
) -> EvaluationReport:
    """Match predictions to annotations and compute detection metrics.

    ``tolerance`` is the maximum centre distance in original-page pixels.
    Matching never crosses staff IDs. Every ground truth and every prediction
    is used at most once, and candidate pairs are accepted in ascending
    distance order.
    """
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be a positive finite number")

    notes = list(ground_truth)
    predicted = list(predictions)
    for index, note in enumerate(notes):
        _ground_truth_values(note, index)

    snapshots = [
        (*_prediction_values(prediction, index), index)
        for index, prediction in enumerate(predicted)
    ]

    candidates: list[tuple[float, int, int]] = []
    for gt_index, note in enumerate(notes):
        for pred_x, pred_y, pred_staff, _pred_type, pred_index in snapshots:
            if int(note.staff_id) != pred_staff:
                continue
            distance = math.hypot(
                float(note.center_x) - pred_x,
                float(note.center_y) - pred_y,
            )
            if distance <= tolerance:
                candidates.append((distance, gt_index, pred_index))
    # Ascending distance, then stable indices for deterministic tie handling.
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[MatchedPair] = []
    for distance, gt_index, pred_index in candidates:
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        note = notes[gt_index]
        pred_x, pred_y, pred_staff, pred_type, _ = snapshots[pred_index]
        matches.append(
            MatchedPair(
                ground_truth_index=gt_index,
                prediction_index=pred_index,
                staff_id=int(note.staff_id),
                ground_truth_type=note.notehead_type,
                prediction_type=pred_type,
                ground_truth_x=float(note.center_x),
                ground_truth_y=float(note.center_y),
                prediction_x=pred_x,
                prediction_y=pred_y,
                distance=distance,
            )
        )

    matches.sort(
        key=lambda pair: (pair.distance, pair.ground_truth_index,
                          pair.prediction_index)
    )
    matched_count = len(matches)
    detection = _metric_block(
        tp=matched_count,
        fp=len(predicted) - matched_count,
        fn=len(notes) - matched_count,
    )

    correct_type = sum(pair.type_match for pair in matches)
    classification = _metric_block(
        tp=correct_type,
        fp=len(predicted) - correct_type,
        fn=len(notes) - correct_type,
    )

    by_type: dict[str, MetricBlock] = {}
    for note_type in sorted(NOTEHEAD_TYPES):
        true_positive = sum(
            pair.type_match and pair.ground_truth_type == note_type
            for pair in matches
        )
        gt_count = sum(note.notehead_type == note_type for note in notes)
        pred_count = sum(
            pred_type == note_type
            for _x, _y, _staff, pred_type, _index in snapshots
        )
        by_type[note_type] = _metric_block(
            tp=true_positive,
            fp=pred_count - true_positive,
            fn=gt_count - true_positive,
        )

    false_positives = [
        PredictionRecord(
            prediction_index=pred_index,
            staff_id=pred_staff,
            center_x=pred_x,
            center_y=pred_y,
            notehead_type=pred_type,
        )
        for pred_x, pred_y, pred_staff, pred_type, pred_index in snapshots
        if pred_index not in used_pred
    ]
    missed = [
        MissedAnnotation(
            ground_truth_index=gt_index,
            system_id=int(note.system_id),
            staff_id=int(note.staff_id),
            center_x=float(note.center_x),
            center_y=float(note.center_y),
            notehead_type=note.notehead_type,
        )
        for gt_index, note in enumerate(notes)
        if gt_index not in used_gt
    ]

    gt_by_type = {
        note_type: sum(note.notehead_type == note_type for note in notes)
        for note_type in sorted(NOTEHEAD_TYPES)
    }
    pred_by_type = {
        note_type: sum(
            pred_type == note_type
            for _x, _y, _staff, pred_type, _index in snapshots
        )
        for note_type in sorted(NOTEHEAD_TYPES)
    }

    return EvaluationReport(
        tolerance=tolerance,
        ground_truth_count=len(notes),
        prediction_count=len(predicted),
        ground_truth_by_type=gt_by_type,
        prediction_by_type=pred_by_type,
        detection=detection,
        classification=classification,
        filled=by_type["filled"],
        hollow=by_type["hollow"],
        matches=matches,
        type_errors=[pair for pair in matches if not pair.type_match],
        false_positives=false_positives,
        missed=missed,
    )


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def format_evaluation_report(report: EvaluationReport) -> str:
    """Return a readable, deterministic text report."""
    lines = [
        "Ground-truth notehead evaluation",
        f"Tolerance: {report.tolerance:.2f} px "
        "(one-to-one, same staff only)",
        f"Ground truth: {report.ground_truth_count} "
        f"({report.ground_truth_by_type['filled']} filled, "
        f"{report.ground_truth_by_type['hollow']} hollow)",
        f"Predictions:  {report.prediction_count} "
        f"({report.prediction_by_type['filled']} filled, "
        f"{report.prediction_by_type['hollow']} hollow)",
        "",
        f"{'Metric set':<16}{'TP':>5}{'FP':>5}{'FN':>5}"
        f"{'Precision':>12}{'Recall':>9}{'F1':>8}",
    ]
    for label, block in (
        ("Detection", report.detection),
        ("Classification", report.classification),
        ("Filled", report.filled),
        ("Hollow", report.hollow),
    ):
        lines.append(
            f"{label:<16}{block.tp:>5}{block.fp:>5}{block.fn:>5}"
            f"{block.precision:>12.3f}{block.recall:>9.3f}{block.f1:>8.3f}"
        )

    mean_distance = report.mean_match_distance
    max_distance = report.max_match_distance
    if mean_distance is None:
        lines.extend(["", "Matched pairs: none"])
    else:
        lines.extend(
            [
                "",
                f"Matched pairs: {len(report.matches)} "
                f"(mean distance {mean_distance:.2f} px, "
                f"max {max_distance:.2f} px)",
            ]
        )
        for pair in report.matches:
            suffix = " TYPE MISMATCH" if not pair.type_match else ""
            lines.append(
                f"  GT[{pair.ground_truth_index}] staff={pair.staff_id} "
                f"{pair.ground_truth_type} "
                f"({pair.ground_truth_x:.2f}, {pair.ground_truth_y:.2f}) "
                f"-> pred[{pair.prediction_index}] {pair.prediction_type} "
                f"({pair.prediction_x:.2f}, {pair.prediction_y:.2f}) "
                f"d={pair.distance:.2f} px{suffix}"
            )

    if report.type_errors:
        lines.extend(["", f"Type errors: {len(report.type_errors)}"])
        for pair in report.type_errors:
            lines.append(
                f"  staff={pair.staff_id} GT[{pair.ground_truth_index}] "
                f"{pair.ground_truth_type} vs "
                f"pred[{pair.prediction_index}] {pair.prediction_type} "
                f"at ({pair.prediction_x:.2f}, {pair.prediction_y:.2f})"
            )

    if report.false_positives:
        lines.extend(["", f"False positives: {len(report.false_positives)}"])
        for record in report.false_positives:
            lines.append(
                f"  pred[{record.prediction_index}] staff={record.staff_id} "
                f"{record.notehead_type} "
                f"({record.center_x:.2f}, {record.center_y:.2f})"
            )

    if report.missed:
        lines.extend(["", f"Missed ground truth: {len(report.missed)}"])
        for record in report.missed:
            lines.append(
                f"  GT[{record.ground_truth_index}] system="
                f"{record.system_id} staff={record.staff_id} "
                f"{record.notehead_type} "
                f"({record.center_x:.2f}, {record.center_y:.2f})"
            )

    return "\n".join(lines)
