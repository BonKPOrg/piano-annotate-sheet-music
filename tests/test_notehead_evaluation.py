"""Tests for the independent Phase 04 notehead evaluator.

Fixtures here are defined independently of the detector: predictions are plain
dataclasses with only the four contract attributes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.notehead_evaluation import (
    GroundTruthNote,
    GroundTruthSet,
    evaluate_noteheads,
    format_evaluation_report,
    load_ground_truth,
)


@dataclass
class Prediction:
    center_x: float
    center_y: float
    staff_id: int
    notehead_type: str


def note(
    x: float,
    y: float,
    *,
    staff_id: int = 1,
    system_id: int = 1,
    notehead_type: str = "filled",
) -> GroundTruthNote:
    return GroundTruthNote(
        system_id=system_id,
        staff_id=staff_id,
        center_x=x,
        center_y=y,
        notehead_type=notehead_type,
    )


def prediction(
    x: float,
    y: float,
    *,
    staff_id: int = 1,
    notehead_type: str = "filled",
) -> Prediction:
    return Prediction(
        center_x=x,
        center_y=y,
        staff_id=staff_id,
        notehead_type=notehead_type,
    )


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def test_exact_coordinates_match() -> None:
    report = evaluate_noteheads(
        [note(10.0, 20.0, notehead_type="filled")],
        [prediction(10.0, 20.0, notehead_type="filled")],
    )

    assert report.detection.tp == 1
    assert report.detection.fp == 0
    assert report.detection.fn == 0
    assert report.matches[0].distance == pytest.approx(0.0)
    assert report.matches[0].type_match is True
    assert report.type_errors == []


def test_match_within_tolerance() -> None:
    report = evaluate_noteheads(
        [note(10.0, 20.0)],
        [prediction(12.0, 22.0)],
        tolerance=3.5,
    )

    assert report.detection.tp == 1
    assert report.matches[0].distance == pytest.approx(math.hypot(2.0, 2.0))
    assert report.mean_match_distance == pytest.approx(math.hypot(2.0, 2.0))


def test_match_outside_tolerance_is_fp_and_fn() -> None:
    report = evaluate_noteheads(
        [note(10.0, 20.0)],
        [prediction(14.0, 20.0)],
        tolerance=3.5,
    )

    assert report.detection.tp == 0
    assert report.detection.fp == 1
    assert report.detection.fn == 1
    assert report.matches == []
    assert report.false_positives[0].center_x == pytest.approx(14.0)
    assert report.missed[0].center_x == pytest.approx(10.0)


def test_tolerance_boundary_is_inclusive() -> None:
    report = evaluate_noteheads(
        [note(10.0, 20.0)],
        [prediction(13.5, 20.0)],
        tolerance=3.5,
    )
    assert report.detection.tp == 1


def test_tolerance_is_configurable() -> None:
    ground_truth = [note(10.0, 20.0)]
    predictions = [prediction(15.0, 20.0)]

    default_report = evaluate_noteheads(ground_truth, predictions)
    wider_report = evaluate_noteheads(
        ground_truth, predictions, tolerance=6.0
    )

    assert default_report.detection.tp == 0
    assert wider_report.detection.tp == 1
    assert wider_report.matches[0].distance == pytest.approx(5.0)


def test_duplicate_predictions_are_one_to_one() -> None:
    report = evaluate_noteheads(
        [note(10.0, 20.0)],
        [prediction(10.0, 20.0), prediction(11.0, 20.0)],
        tolerance=3.5,
    )

    assert report.detection.tp == 1
    assert report.detection.fp == 1
    assert len(report.matches) == 1
    # The exact prediction wins; the near duplicate is the false positive.
    assert report.matches[0].prediction_index == 0
    assert report.false_positives[0].prediction_index == 1


def test_multiple_possible_matches_prefer_minimum_distance() -> None:
    report = evaluate_noteheads(
        [note(10.0, 10.0), note(10.0, 20.0)],
        [prediction(10.0, 19.0)],
        tolerance=3.5,
    )

    assert report.detection.tp == 1
    assert report.matches[0].ground_truth_index == 1
    assert report.matches[0].distance == pytest.approx(1.0)
    assert [item.ground_truth_index for item in report.missed] == [0]


def test_one_prediction_cannot_match_two_annotations() -> None:
    report = evaluate_noteheads(
        [note(10.0, 10.0), note(10.0, 14.0)],
        [prediction(10.0, 12.0)],
        tolerance=3.5,
    )

    assert report.detection.tp == 1
    assert report.detection.fp == 0
    assert report.detection.fn == 1
    assert len(report.matches) == 1


def test_equal_distance_tie_is_deterministic() -> None:
    report = evaluate_noteheads(
        [note(10.0, 10.0)],
        [prediction(10.0, 12.0), prediction(10.0, 8.0)],
        tolerance=3.5,
    )

    assert len(report.matches) == 1
    assert report.matches[0].prediction_index == 0
    assert report.false_positives[0].prediction_index == 1


def test_different_staff_ids_never_match() -> None:
    report = evaluate_noteheads(
        [note(10.0, 20.0, staff_id=1)],
        [prediction(10.0, 20.0, staff_id=2)],
    )

    assert report.detection.tp == 0
    assert report.detection.fp == 1
    assert report.detection.fn == 1
    assert report.matches == []


def test_staff_scoped_match_uses_the_correct_staff() -> None:
    report = evaluate_noteheads(
        [
            note(10.0, 20.0, staff_id=1),
            note(10.0, 24.0, staff_id=2, system_id=1),
        ],
        [
            prediction(10.0, 20.0, staff_id=2),
            prediction(10.0, 24.0, staff_id=2),
        ],
        tolerance=3.5,
    )

    assert report.detection.tp == 1
    assert report.matches[0].ground_truth_index == 1
    assert report.matches[0].staff_id == 2
    assert [item.ground_truth_index for item in report.missed] == [0]


# ---------------------------------------------------------------------------
# Classification and per-type metrics
# ---------------------------------------------------------------------------

def test_type_mismatch_is_not_a_correct_classification() -> None:
    report = evaluate_noteheads(
        [note(10.0, 20.0, notehead_type="filled")],
        [prediction(10.0, 20.0, notehead_type="hollow")],
    )

    assert report.detection.tp == 1
    assert report.detection.fp == 0
    assert report.detection.fn == 0
    assert report.classification.tp == 0
    assert report.classification.fp == 1
    assert report.classification.fn == 1
    assert len(report.type_errors) == 1
    assert report.type_errors[0].type_match is False
    assert report.matches[0].type_match is False
    assert report.matches[0].ground_truth_type == "filled"
    assert report.matches[0].prediction_type == "hollow"


def test_per_type_metrics_treat_mistyped_head_as_wrong_class() -> None:
    report = evaluate_noteheads(
        [
            note(10.0, 20.0, notehead_type="filled"),
            note(20.0, 20.0, notehead_type="hollow"),
        ],
        [
            prediction(10.0, 20.0, notehead_type="filled"),
            prediction(20.0, 20.0, notehead_type="filled"),
        ],
    )

    assert report.detection.tp == 2
    assert report.classification.tp == 1
    assert report.classification.fp == 1
    assert report.classification.fn == 1

    assert report.filled.tp == 1
    assert report.filled.fp == 1
    assert report.filled.fn == 0

    assert report.hollow.tp == 0
    assert report.hollow.fp == 0
    assert report.hollow.fn == 1


def test_filled_and_hollow_metrics_for_perfect_matches() -> None:
    report = evaluate_noteheads(
        [
            note(10.0, 20.0, notehead_type="filled"),
            note(20.0, 20.0, notehead_type="hollow"),
        ],
        [
            prediction(10.0, 20.0, notehead_type="filled"),
            prediction(20.0, 20.0, notehead_type="hollow"),
        ],
    )

    for block in (report.detection, report.classification):
        assert block.tp == 2
        assert block.fp == 0
        assert block.fn == 0
        assert block.precision == pytest.approx(1.0)
        assert block.recall == pytest.approx(1.0)
        assert block.f1 == pytest.approx(1.0)

    for block in (report.filled, report.hollow):
        assert block.tp == 1
        assert block.fp == 0
        assert block.fn == 0
        assert block.precision == pytest.approx(1.0)
        assert block.recall == pytest.approx(1.0)
        assert block.f1 == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Empty inputs and metric edge cases
# ---------------------------------------------------------------------------

def test_empty_ground_truth() -> None:
    report = evaluate_noteheads(
        [],
        [prediction(10.0, 20.0)],
    )

    assert report.detection.tp == 0
    assert report.detection.fp == 1
    assert report.detection.fn == 0
    assert report.detection.precision == 0.0
    assert report.detection.recall == 0.0
    assert report.detection.f1 == 0.0
    assert len(report.false_positives) == 1
    assert report.missed == []


def test_empty_predictions() -> None:
    report = evaluate_noteheads(
        [note(10.0, 20.0)],
        [],
    )

    assert report.detection.tp == 0
    assert report.detection.fp == 0
    assert report.detection.fn == 1
    assert report.detection.precision == 0.0
    assert report.detection.recall == 0.0
    assert report.detection.f1 == 0.0
    assert len(report.missed) == 1
    assert report.false_positives == []


def test_empty_ground_truth_and_predictions() -> None:
    report = evaluate_noteheads([], [])

    assert report.detection.tp == report.detection.fp == report.detection.fn == 0
    assert report.detection.precision == 0.0
    assert report.detection.recall == 0.0
    assert report.detection.f1 == 0.0
    assert report.matches == []
    assert report.false_positives == []
    assert report.missed == []
    assert report.mean_match_distance is None
    assert report.max_match_distance is None


def test_metrics_with_only_a_false_positive() -> None:
    report = evaluate_noteheads(
        [note(10.0, 20.0)],
        [prediction(40.0, 40.0)],
    )

    assert report.detection.tp == 0
    assert report.detection.fp == 1
    assert report.detection.fn == 1
    assert report.detection.precision == 0.0
    assert report.detection.recall == 0.0
    assert report.detection.f1 == 0.0


def test_report_serializes_errors_and_missed_locations() -> None:
    report = evaluate_noteheads(
        [
            note(10.0, 20.0, notehead_type="filled"),
            note(30.0, 40.0, notehead_type="hollow"),
        ],
        [
            prediction(10.0, 20.0, notehead_type="hollow"),
            prediction(80.0, 80.0, notehead_type="filled"),
        ],
    )

    payload = report.to_dict()
    assert payload["type_errors"][0]["ground_truth_type"] == "filled"
    assert payload["false_positives"][0]["center_x"] == pytest.approx(80.0)
    assert payload["missed_ground_truth"][0]["center_x"] == pytest.approx(30.0)
    assert payload["match_statistics"]["matched"] == 1
    assert payload["detection"]["tp"] == 1

    text = format_evaluation_report(report)
    assert "Type errors:" in text
    assert "False positives:" in text
    assert "Missed ground truth:" in text


# ---------------------------------------------------------------------------
# Validation of evaluator inputs
# ---------------------------------------------------------------------------

def test_public_notehead_model_satisfies_the_prediction_contract() -> None:
    from src.models import Notehead

    predicted = Notehead(
        notehead_id=1,
        staff_id=1,
        system_id=1,
        measure_index=1,
        center_x=10.0,
        center_y=20.0,
        bbox=(6, 17, 13, 22),
        notehead_type="filled",
        confidence=0.9,
        source="fused",
    )

    report = evaluate_noteheads(
        [note(10.0, 20.0)],
        [predicted],
    )
    assert report.detection.tp == 1
    assert report.classification.tp == 1
    assert report.type_errors == []


@pytest.mark.parametrize("tolerance", [0.0, -1.0, float("nan"), float("inf")])
def test_tolerance_must_be_positive_and_finite(tolerance: float) -> None:
    with pytest.raises(ValueError):
        evaluate_noteheads([], [], tolerance=tolerance)


def test_prediction_missing_contract_attribute_raises() -> None:
    class Broken:
        center_x = 1.0
        center_y = 2.0
        staff_id = 1
        # notehead_type missing

    with pytest.raises(ValueError, match="must expose"):
        evaluate_noteheads([note(1.0, 2.0)], [Broken()])


def test_prediction_with_unknown_type_raises() -> None:
    with pytest.raises(ValueError, match="notehead_type"):
        evaluate_noteheads(
            [note(1.0, 2.0)],
            [prediction(1.0, 2.0, notehead_type="double")],
        )


# ---------------------------------------------------------------------------
# Annotation file format
# ---------------------------------------------------------------------------

def test_annotation_round_trip_through_json(tmp_path: Path) -> None:
    dataset = GroundTruthSet(
        image="samples/score.png",
        image_width=717,
        image_height=861,
        notes=[
            note(12.5, 130.0, staff_id=1, system_id=1,
                 notehead_type="filled"),
            note(218.0, 204.5, staff_id=2, system_id=1,
                 notehead_type="hollow"),
        ],
        scope_systems=(1,),
        status="complete",
        annotator="tester",
        annotated_at="2026-11-11T12:00:00+00:00",
    )
    destination = tmp_path / "ground_truth.json"
    dataset.save(destination)

    loaded = load_ground_truth(destination)

    assert loaded.is_ready_for_evaluation is True
    assert loaded.scope_systems == (1,)
    assert len(loaded.notes) == 2
    assert loaded.notes[0].center_x == pytest.approx(12.5)
    assert loaded.notes[1].notehead_type == "hollow"
    assert loaded.counts_by_type == {"filled": 1, "hollow": 1}
    assert loaded.annotator == "tester"


def test_pending_and_draft_files_are_not_ready_for_evaluation() -> None:
    pending = GroundTruthSet(notes=[], status="pending_manual_annotation")
    draft = GroundTruthSet(notes=[note(1.0, 2.0)], status="draft")
    complete = GroundTruthSet(notes=[note(1.0, 2.0)], status="complete")

    assert pending.is_ready_for_evaluation is False
    assert draft.is_ready_for_evaluation is False
    assert complete.is_ready_for_evaluation is True


@pytest.mark.parametrize(
    "mutation, message",
    [
        (
            lambda payload: payload["notes"][0].pop("center_y"),
            "missing required key",
        ),
        (
            lambda payload: payload["notes"][0].update(
                notehead_type="double"
            ),
            "notehead_type",
        ),
        (
            lambda payload: payload.update(scope_systems=[2]),
            "outside scope_systems",
        ),
        (
            lambda payload: payload["notes"].append(
                dict(payload["notes"][0])
            ),
            "duplicates the location",
        ),
        (
            lambda payload: payload["notes"][0].update(center_x=900),
            "outside 0..716",
        ),
    ],
)
def test_invalid_annotation_payloads_are_rejected(
    mutation, message: str
) -> None:
    payload = {
        "schema_version": 1,
        "status": "complete",
        "image": "samples/score.png",
        "image_width": 717,
        "image_height": 861,
        "scope_systems": [1],
        "notes": [
            {
                "system_id": 1,
                "staff_id": 1,
                "center_x": 10.0,
                "center_y": 20.0,
                "notehead_type": "filled",
            }
        ],
    }
    mutation(payload)
    with pytest.raises(ValueError, match=message):
        GroundTruthSet.from_dict(payload)


def test_same_staff_in_two_systems_is_rejected() -> None:
    payload = {
        "schema_version": 1,
        "status": "draft",
        "image": "samples/score.png",
        "scope_systems": [1, 2],
        "notes": [
            {
                "system_id": 1,
                "staff_id": 1,
                "center_x": 10.0,
                "center_y": 20.0,
                "notehead_type": "filled",
            },
            {
                "system_id": 2,
                "staff_id": 1,
                "center_x": 30.0,
                "center_y": 40.0,
                "notehead_type": "filled",
            },
        ],
    }
    with pytest.raises(ValueError, match="assigned to both"):
        GroundTruthSet.from_dict(payload)


def test_invalid_status_and_schema_version_are_rejected() -> None:
    payload = {
        "schema_version": 1,
        "status": "verified",
        "scope_systems": [1],
        "notes": [],
    }
    with pytest.raises(ValueError, match="status must be one of"):
        GroundTruthSet.from_dict(payload)

    payload["status"] = "pending_manual_annotation"
    payload["schema_version"] = 99
    with pytest.raises(ValueError, match="unsupported schema_version"):
        GroundTruthSet.from_dict(payload)


def test_missing_status_or_schema_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="schema_version is required"):
        GroundTruthSet.from_dict({"status": "complete", "notes": []})
    with pytest.raises(ValueError, match="status is required"):
        GroundTruthSet.from_dict({"schema_version": 1, "notes": []})


def test_annotation_json_example_is_serializable(tmp_path: Path) -> None:
    dataset = GroundTruthSet(
        image="samples/score.png",
        image_width=717,
        image_height=861,
        notes=[],
        scope_systems=(1, 2),
        status="pending_manual_annotation",
    )
    destination = dataset.save(tmp_path / "example.json")
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["status"] == "pending_manual_annotation"
    assert payload["notes"] == []
    assert payload["note_count"] == 0
    assert payload["scope_systems"] == [1, 2]
