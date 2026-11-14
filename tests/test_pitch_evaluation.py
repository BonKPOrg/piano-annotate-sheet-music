"""Tests for the manual pitch-validation workflow (Phase 05, additive).

No test here asserts a real-score pitch or accuracy.  Every expected pitch is
supplied by the test author for a synthetic candidate, so the tests exercise
the file format, selection and metric code without fabricating ground truth.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.models import PitchResult, StaffGeometry
from src.pitch_evaluation import (
    PitchValidationEntry,
    PitchValidationSet,
    build_validation_set,
    categorize_error,
    evaluate_pitch_validation,
    format_pitch_evaluation,
    load_pitch_validation,
    midi_for_pitch,
    normalize_pitch,
    parse_pitch,
    verify_stored_predictions,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_staff(
    staff_id: int = 1,
    system_id: int = 1,
    clef: str = "treble",
    staff_space: float = 6.0,
    bottom: float = 136.5,
) -> StaffGeometry:
    top = bottom - 4.0 * staff_space
    return StaffGeometry(
        staff_id=staff_id,
        system_id=system_id,
        position="upper" if clef == "treble" else "lower",
        staff_space=staff_space,
        line_y=[top + index * staff_space for index in range(5)],
        bbox=(40, int(round(top)), 400, int(round(bottom))),
        clef=clef,
        clef_confidence=0.9,
        clef_source="template",
    )


def make_result(
    notehead_id: int,
    *,
    staff_id: int = 1,
    system_id: int = 1,
    x: float = 100.0,
    y: float = 124.5,
    pitch: str | None = "G4",
    status: str = "identified",
    step_index: int | None = 6,
    ledger_lines: int = 0,
    clef: str = "treble",
) -> PitchResult:
    if status == "identified" and pitch is None:
        pitch = "G4"
    if status != "identified":
        pitch = None
        step_index = None
        midi = None
    else:
        midi = midi_for_pitch(pitch[0], int(pitch[1:]))
    return PitchResult(
        notehead_id=notehead_id,
        staff_id=staff_id,
        system_id=system_id,
        status=status,
        step_index=step_index,
        step=pitch[0] if pitch else None,
        octave=int(pitch[1:]) if pitch else None,
        pitch=pitch,
        midi=midi if status == "identified" else None,
        clef=clef,
        center_x=x,
        center_y=y,
        normalized_error=0.05 if status == "identified" else 0.25,
        ledger_lines=ledger_lines,
    )


def make_entry(**overrides) -> PitchValidationEntry:
    payload = dict(
        notehead_id=1,
        staff_id=1,
        system_id=1,
        center_x=100.0,
        center_y=124.5,
        predicted_pitch="G4",
        predicted_status="identified",
        predicted_midi=67,
        clef="treble",
        staff_line_y=[112.5, 118.5, 124.5, 130.5, 136.5],
        staff_space=6.0,
        ledger_lines=0,
        selection_reason="first_note",
    )
    payload.update(overrides)
    return PitchValidationEntry(**payload)


def auth_entries(pairs, *, staff_id: int = 1, clef: str = "treble"):
    """Build reviewed entries from (predicted, expected) pairs."""
    entries = []
    for index, (predicted, expected) in enumerate(pairs, start=1):
        status = "identified" if predicted is not None else "unresolved"
        midi = (
            midi_for_pitch(predicted[0], int(predicted[1:]))
            if predicted
            else None
        )
        entries.append(
            make_entry(
                notehead_id=index,
                staff_id=staff_id,
                clef=clef,
                predicted_pitch=predicted,
                predicted_status=status,
                predicted_midi=midi,
                expected_pitch=expected,
                is_correct=predicted == expected,
            )
        )
    return entries


# ---------------------------------------------------------------------------
# Pitch parsing
# ---------------------------------------------------------------------------

def test_parse_pitch_accepts_naturals_and_normalizes_case() -> None:
    assert parse_pitch("c4") == ("C", 4)
    assert normalize_pitch(" g2 ") == "G2"


@pytest.mark.parametrize("value", ["C#4", "H4", "4C", "", "C", "B9", "C-2"])
def test_parse_pitch_rejects_accidentals_malformed_and_out_of_range(
    value: str,
) -> None:
    with pytest.raises(ValueError):
        parse_pitch(value)


def test_midi_matches_phase05_reference_values() -> None:
    assert midi_for_pitch("C", 4) == 60
    assert midi_for_pitch("G", 2) == 43
    assert midi_for_pitch("A", 0) == 21


# ---------------------------------------------------------------------------
# Entry schema
# ---------------------------------------------------------------------------

def test_entry_round_trip_preserves_coordinates_and_blanks() -> None:
    entry = make_entry()
    payload = entry.to_dict()
    assert payload["expected_pitch"] is None
    assert payload["is_correct"] is None
    parsed = PitchValidationEntry.from_dict(payload, 0)
    assert parsed == entry
    assert parsed.center_x == pytest.approx(100.0)
    assert parsed.staff_line_y == pytest.approx(entry.staff_line_y)


def test_entry_requires_all_spec_fields() -> None:
    payload = make_entry().to_dict()
    del payload["predicted_pitch"]
    with pytest.raises(ValueError, match="predicted_pitch"):
        PitchValidationEntry.from_dict(payload, 0)


def test_entry_rejects_unknown_predicted_status() -> None:
    payload = make_entry().to_dict()
    payload["predicted_status"] = "probably"
    with pytest.raises(ValueError, match="predicted_status"):
        PitchValidationEntry.from_dict(payload, 0)


def test_identified_entry_requires_a_predicted_pitch() -> None:
    payload = make_entry().to_dict()
    payload["predicted_pitch"] = None
    with pytest.raises(ValueError, match="no predicted_pitch"):
        PitchValidationEntry.from_dict(payload, 0)


def test_unresolved_entry_must_not_carry_a_pitch() -> None:
    payload = make_entry().to_dict()
    payload["predicted_status"] = "unresolved"
    with pytest.raises(ValueError, match="must stay blank"):
        PitchValidationEntry.from_dict(payload, 0)


def test_is_correct_requires_a_reviewed_expected_pitch() -> None:
    payload = make_entry().to_dict()
    payload["is_correct"] = True
    with pytest.raises(ValueError, match="expected_pitch is blank"):
        PitchValidationEntry.from_dict(payload, 0)


def test_is_correct_must_agree_with_the_pitch_comparison() -> None:
    payload = make_entry(expected_pitch="A4", is_correct=True).to_dict()
    with pytest.raises(ValueError, match="gives False"):
        PitchValidationEntry.from_dict(payload, 0)


def test_entry_rejects_non_increasing_staff_lines() -> None:
    payload = make_entry().to_dict()
    payload["staff_line_y"] = [120.0, 120.0, 126.0, 132.0, 138.0]
    with pytest.raises(ValueError, match="strictly increasing"):
        PitchValidationEntry.from_dict(payload, 0)


def test_entry_rejects_midi_that_disagrees_with_the_pitch() -> None:
    payload = make_entry().to_dict()
    payload["predicted_midi"] = 60
    with pytest.raises(ValueError, match="predicted_midi"):
        PitchValidationEntry.from_dict(payload, 0)


def test_entry_rejects_invalid_expected_pitch() -> None:
    payload = make_entry().to_dict()
    payload["expected_pitch"] = "G#4"
    with pytest.raises(ValueError, match="natural letter"):
        PitchValidationEntry.from_dict(payload, 0)


# ---------------------------------------------------------------------------
# Validation-set file
# ---------------------------------------------------------------------------

def test_validation_set_round_trip(tmp_path: Path) -> None:
    validation = PitchValidationSet(
        image="samples/score.png",
        image_width=717,
        image_height=861,
        entries=[make_entry()],
        scope_staves=(1,),
        status="draft",
        annotator="Reviewer",
    )
    path = validation.save(tmp_path / "nested" / "pitch.json")
    assert path.exists()
    loaded = load_pitch_validation(path)
    assert loaded.status == "draft"
    assert loaded.image == validation.image
    assert loaded.scope_staves == (1,)
    assert loaded.annotator == "Reviewer"
    assert loaded.entries == validation.entries
    assert loaded.reviewed_count == 0


def test_validation_set_detects_duplicate_notehead_ids() -> None:
    payload = PitchValidationSet(
        entries=[make_entry(), make_entry()], scope_staves=(1,)
    ).to_dict()
    with pytest.raises(ValueError, match="duplicates notehead_id"):
        PitchValidationSet.from_dict(payload)


def test_validation_set_detects_entry_count_mismatch() -> None:
    payload = PitchValidationSet(entries=[make_entry()]).to_dict()
    payload["entry_count"] = 2
    with pytest.raises(ValueError, match="entry_count"):
        PitchValidationSet.from_dict(payload)


def test_validation_set_detects_reviewed_count_mismatch() -> None:
    payload = PitchValidationSet(
        entries=[make_entry()], scope_staves=(1,)
    ).to_dict()
    payload["reviewed_count"] = 1
    with pytest.raises(ValueError, match="reviewed_count"):
        PitchValidationSet.from_dict(payload)


def test_validation_set_rejects_unknown_status() -> None:
    payload = PitchValidationSet(entries=[make_entry()]).to_dict()
    payload["status"] = "almost"
    with pytest.raises(ValueError, match="status must be one of"):
        PitchValidationSet.from_dict(payload)


def test_validation_set_rejects_centre_outside_image() -> None:
    payload = PitchValidationSet(
        image_width=717, image_height=861, entries=[make_entry()]
    ).to_dict()
    payload["entries"][0]["center_x"] = 900.0
    with pytest.raises(ValueError, match="outside 0..716"):
        PitchValidationSet.from_dict(payload)


def test_readiness_requires_complete_status_and_every_expected_pitch() -> None:
    reviewed = [make_entry(expected_pitch="G4", is_correct=True)]
    assert PitchValidationSet(
        entries=reviewed, status="draft"
    ).is_ready_for_evaluation is False
    assert PitchValidationSet(
        entries=reviewed, status="complete"
    ).is_ready_for_evaluation is True
    assert PitchValidationSet(
        entries=[make_entry()], status="complete"
    ).is_ready_for_evaluation is False
    assert PitchValidationSet(
        entries=[], status="complete"
    ).is_ready_for_evaluation is False


# ---------------------------------------------------------------------------
# Deterministic selection
# ---------------------------------------------------------------------------

def _selection_fixture():
    staff = make_staff(clef="treble")
    bass = make_staff(staff_id=2, system_id=1, clef="bass", bottom=199.0)
    results = [
        make_result(1, x=10.0, pitch="C5", step_index=5),
        make_result(2, x=20.0, pitch="D5", step_index=6),
        make_result(3, x=30.0, pitch="E6", step_index=14, ledger_lines=3),
        make_result(4, x=35.0, pitch="F4", step_index=1),
        make_result(5, x=40.0, pitch="G4", step_index=6),
        make_result(6, x=45.0, pitch="A4", step_index=7),
        make_result(
            7, x=70.0, status="unresolved", y=130.0
        ),
        make_result(
            8, staff_id=2, x=15.0, pitch="G2", step_index=0, clef="bass"
        ),
        make_result(
            9, staff_id=2, x=25.0, pitch="C3", step_index=3, clef="bass"
        ),
    ]
    return results, [staff, bass]


def test_selection_is_deterministic_and_unique() -> None:
    results, staves = _selection_fixture()
    first = build_validation_set(results, staves, image="x.png")
    second = build_validation_set(reversed(results), reversed(staves), image="x.png")
    assert [e.notehead_id for e in first.entries] == [
        e.notehead_id for e in second.entries
    ]
    assert len({e.notehead_id for e in first.entries}) == len(first.entries)


def test_selection_leaves_manual_fields_blank_and_copies_predictions() -> None:
    results, staves = _selection_fixture()
    validation = build_validation_set(results, staves)
    assert all(entry.expected_pitch is None for entry in validation.entries)
    assert all(entry.is_correct is None for entry in validation.entries)
    by_id = {result.notehead_id: result for result in results}
    for entry in validation.entries:
        assert entry.predicted_pitch == by_id[entry.notehead_id].pitch
        assert entry.predicted_status == by_id[entry.notehead_id].status
        assert entry.center_x == pytest.approx(
            by_id[entry.notehead_id].center_x
        )


def test_selection_covers_first_last_ledger_and_dense_cases() -> None:
    results, staves = _selection_fixture()
    validation = build_validation_set(results, staves)
    reasons = {entry.selection_reason for entry in validation.entries}
    assert "first_note" in reasons
    assert "last_note" in reasons
    assert "ledger_note" in reasons
    assert "dense_passage" in reasons
    ledger = [
        entry for entry in validation.entries if entry.selection_reason == "ledger_note"
    ]
    assert ledger and ledger[0].ledger_lines == 3


def test_selection_includes_both_clefs_and_every_unresolved_candidate() -> None:
    results, staves = _selection_fixture()
    validation = build_validation_set(results, staves)
    assert {entry.clef for entry in validation.entries} == {"treble", "bass"}
    assert [entry.notehead_id for entry in validation.entries if entry.unresolved] == [7]


def test_selection_records_staff_geometry_for_review() -> None:
    results, staves = _selection_fixture()
    validation = build_validation_set(results, staves)
    entry = next(e for e in validation.entries if e.staff_id == 2)
    assert entry.staff_line_y == pytest.approx(staves[1].line_y)
    assert entry.staff_space == pytest.approx(6.0)


def test_selection_rejects_unknown_staff() -> None:
    results, staves = _selection_fixture()
    with pytest.raises(ValueError, match="unknown staff"):
        build_validation_set(results[:1], [staves[1]])


# ---------------------------------------------------------------------------
# Error categories and metrics
# ---------------------------------------------------------------------------

def test_categorize_perfect_pitch() -> None:
    assert categorize_error("C4", "C4") == "correct"


def test_categorize_pitch_class_error() -> None:
    assert categorize_error("D4", "E4") == "pitch_class_error"


def test_categorize_octave_error() -> None:
    assert categorize_error("C5", "C4") == "octave_error"


def test_categorize_letter_and_octave_error() -> None:
    assert categorize_error("D5", "C4") == "pitch_class_and_octave_error"


def test_categorize_unresolved_prediction() -> None:
    assert categorize_error(None, "C4") == "unresolved_prediction"


def test_evaluation_perfect_accuracy() -> None:
    evaluation = evaluate_pitch_validation(
        auth_entries([("C4", "C4"), ("G4", "G4")])
    )
    assert evaluation.total == 2
    assert evaluation.correct == 2
    assert evaluation.incorrect == 0
    assert evaluation.unresolved == 0
    assert evaluation.accuracy == 1.0
    assert evaluation.categories["correct"] == 2


def test_evaluation_counts_wrong_pitches_separately_from_unresolved() -> None:
    evaluation = evaluate_pitch_validation(
        auth_entries(
            [
                ("C4", "C4"),
                ("D4", "E4"),
                ("C5", "C4"),
                (None, "C4"),
            ]
        )
    )
    assert evaluation.total == 4
    assert evaluation.correct == 1
    assert evaluation.incorrect == 2
    assert evaluation.unresolved == 1
    assert evaluation.accuracy == pytest.approx(0.25)
    assert evaluation.categories == {
        "correct": 1,
        "unresolved_prediction": 1,
        "pitch_class_error": 1,
        "octave_error": 1,
        "pitch_class_and_octave_error": 0,
    }


def test_evaluation_groups_by_clef_and_staff() -> None:
    treble = auth_entries([("C4", "C4"), ("D4", "E4")], staff_id=1, clef="treble")
    bass = auth_entries([("G2", "G2")], staff_id=2, clef="bass")
    for index, entry in enumerate(bass, start=10):
        entry.notehead_id = index
    evaluation = evaluate_pitch_validation(treble + bass)
    assert evaluation.by_clef["treble"] == {
        "reviewed": 2,
        "correct": 1,
        "incorrect": 1,
        "unresolved": 0,
    }
    assert evaluation.by_clef["bass"]["correct"] == 1
    assert evaluation.by_staff["1"]["reviewed"] == 2
    assert evaluation.by_staff["2"]["correct"] == 1


def test_evaluation_refuses_unreviewed_entries() -> None:
    with pytest.raises(ValueError, match="expected_pitch"):
        evaluate_pitch_validation([make_entry()])


def test_evaluation_refuses_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        evaluate_pitch_validation([])


def test_formatted_report_states_accuracy_and_categories() -> None:
    evaluation = evaluate_pitch_validation(
        auth_entries([("C4", "C4"), ("D4", "E4"), (None, "G4")])
    )
    text = format_pitch_evaluation(evaluation)
    assert "reviewed candidates: 3" in text
    assert "exact pitch accuracy: 0.333" in text
    assert "By clef:" in text
    assert "By staff:" in text
    assert "pitch_class_error: 1" in text
    assert "unresolved_prediction: 1" in text
    assert "id=2" in text


# ---------------------------------------------------------------------------
# Stale-file guard
# ---------------------------------------------------------------------------

def test_verify_predictions_accepts_an_unchanged_file() -> None:
    results, staves = _selection_fixture()
    validation = build_validation_set(results, staves)
    verify_stored_predictions(validation.entries, results)


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda r: replace(r, pitch="B4"), "prediction changed"),
        (lambda r: replace(r, status="unresolved"), "status changed"),
        (lambda r: replace(r, staff_id=9), "moved from staff"),
        (lambda r: replace(r, center_x=r.center_x + 5), "centre moved"),
    ],
)
def test_verify_predictions_detects_stale_or_changed_results(mutation, message) -> None:
    results, staves = _selection_fixture()
    validation = build_validation_set(results, staves)
    changed = [mutation(r) if r.notehead_id == 1 else r for r in results]
    with pytest.raises(ValueError, match=message):
        verify_stored_predictions(validation.entries, changed)


def test_verify_predictions_detects_a_missing_detection() -> None:
    results, staves = _selection_fixture()
    validation = build_validation_set(results, staves)
    with pytest.raises(ValueError, match="no longer detected"):
        verify_stored_predictions(validation.entries, results[1:])


# ---------------------------------------------------------------------------
# CLI workflow (record/finish) without real-score expectations
# ---------------------------------------------------------------------------

def test_record_and_finish_cli(tmp_path: Path) -> None:
    from tools import validate_pitches

    validation = PitchValidationSet(
        image="samples/score.png",
        entries=[
            make_entry(notehead_id=1),
            make_entry(notehead_id=2, predicted_pitch="A4", predicted_midi=69),
        ],
        scope_staves=(1,),
    )
    path = validation.save(tmp_path / "pitch.json")

    args = [
        "record",
        "--validation", str(path),
        "--staff", "1",
        "--notehead", "1",
        "--expected", "G4",
    ]
    assert validate_pitches.main(args) == 0
    assert validate_pitches.main(
        [
            "record",
            "--validation", str(path),
            "--staff", "1",
            "--notehead", "2",
            "--expected", "B4",
        ]
    ) == 0

    reloaded = load_pitch_validation(path)
    assert reloaded.status == "draft"
    assert reloaded.reviewed_count == 2
    assert reloaded.entries[0].is_correct is True
    assert reloaded.entries[1].is_correct is False

    assert validate_pitches.main(
        ["finish", "--validation", str(path), "--annotator", "Tester"]
    ) == 0
    completed = load_pitch_validation(path)
    assert completed.status == "complete"
    assert completed.annotator == "Tester"
    assert completed.annotated_at is not None
    assert completed.is_ready_for_evaluation is True


def test_finish_refuses_a_partially_reviewed_file(tmp_path: Path, capsys) -> None:
    from tools import validate_pitches

    validation = PitchValidationSet(
        entries=[make_entry()], scope_staves=(1,)
    )
    path = validation.save(tmp_path / "pitch.json")
    assert validate_pitches.main(["finish", "--validation", str(path)]) == 3
    assert "blank expected_pitch" in capsys.readouterr().err
    assert load_pitch_validation(path).status == "pending_manual_validation"


def test_pending_evaluation_exits_without_metrics(tmp_path: Path, capsys) -> None:
    from tools import evaluate_pitches

    validation = PitchValidationSet(
        entries=[make_entry()], scope_staves=(1,)
    )
    path = validation.save(tmp_path / "pitch.json")
    assert evaluate_pitches.main(["--validation", str(path)]) == 2
    output = capsys.readouterr().out
    assert "PENDING" in output
    assert "No accuracy is reported" in output
    assert not (tmp_path / "pitch_validation_metrics.json").exists()


def test_build_cli_writes_a_blank_review_file(tmp_path: Path) -> None:
    from tools import validate_pitches

    validation_path = tmp_path / "pitch.json"
    crop_dir = tmp_path / "crops"
    assert validate_pitches.main(
        [
            "build",
            "--validation", str(validation_path),
            "--crop-dir", str(crop_dir),
        ]
    ) == 0
    loaded = load_pitch_validation(validation_path)
    assert loaded.status == "pending_manual_validation"
    assert loaded.entries
    assert all(entry.expected_pitch is None for entry in loaded.entries)
    assert all(entry.is_correct is None for entry in loaded.entries)
    assert {entry.clef for entry in loaded.entries} == {"treble", "bass"}
    assert (crop_dir / "manifest.txt").exists()
    assert len(list(crop_dir.glob("*.png"))) == len(loaded.entries)
    # Rebuilding without --force must not destroy a manual review file.
    assert validate_pitches.main(
        [
            "build",
            "--validation", str(validation_path),
            "--crop-dir", str(crop_dir),
        ]
    ) == 3
