"""Tests for the status-aware Phase 05 pitch API.

Geometry is synthetic and exact wherever a pitch is asserted, so no expected
value depends on unverified real-image annotations. One integration test runs
the real pipeline on ``samples/score.png`` but checks only contracts (statuses,
identifiers, MIDI consistency, immutability), never pitch accuracy.
"""

from __future__ import annotations

import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.clef_detector import detect_clefs
from src.config import DEFAULT_CONFIG
from src.image_processor import preprocess_image
from src.models import (
    PITCH_STATUSES,
    Notehead,
    PageGeometry,
    StaffGeometry,
    SystemGeometry,
)
from src.notehead_detector import detect_noteheads
from src.pitch_detector import (
    STATUS_IDENTIFIED,
    STATUS_INVALID_GEOMETRY,
    STATUS_UNRESOLVED,
    STATUS_UNSUPPORTED_CLEF,
    _pitch_label_boxes,
    draw_pitch_labels,
    identify_pitch,
    identify_pitches,
    midi_number,
    pitch_result_summary,
    pitch_result_table,
    save_pitch_report,
    save_pitch_visualization,
)
from src.staff_detector import detect_staff_geometry

SAMPLE_IMAGE = "samples/score.png"


# ---------------------------------------------------------------------------
# Synthetic geometry
# ---------------------------------------------------------------------------

def make_staff(
    clef: str | None = "treble",
    staff_space: float = 16.0,
    bottom: float = 164.0,
    *,
    staff_id: int = 1,
    system_id: int = 1,
    position: str = "upper",
) -> StaffGeometry:
    """Build a five-line staff whose bottom line is at ``bottom``."""
    top = bottom - 4.0 * staff_space
    line_y = [top + index * staff_space for index in range(5)]
    return StaffGeometry(
        staff_id=staff_id,
        system_id=system_id,
        position=position,
        staff_space=staff_space,
        line_y=line_y,
        bbox=(40, int(round(top)), 400, int(round(bottom))),
        clef=clef,
    )


def y_at(staff: StaffGeometry, steps: float) -> float:
    """Return the y coordinate ``steps`` half-spaces above the bottom line."""
    return staff.bottom - steps * (staff.staff_space / 2.0)


def make_notehead(
    staff: StaffGeometry,
    steps: float = 0.0,
    *,
    notehead_id: int = 1,
    center_x: float = 100.0,
    notehead_type: str = "filled",
) -> Notehead:
    center_y = y_at(staff, steps)
    return Notehead(
        notehead_id=notehead_id,
        staff_id=staff.staff_id,
        system_id=staff.system_id,
        measure_index=1,
        center_x=center_x,
        center_y=center_y,
        bbox=(
            int(round(center_x)) - 3,
            int(round(center_y)) - 3,
            int(round(center_x)) + 3,
            int(round(center_y)) + 3,
        ),
        notehead_type=notehead_type,
        confidence=0.9,
        source="fused",
    )


# ---------------------------------------------------------------------------
# Treble and bass mapping (spec 10.1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "steps, expected",
    [
        (0, "E4"),   # bottom line
        (1, "F4"),   # bottom space
        (2, "G4"),   # second line from bottom
        (3, "A4"),
        (4, "B4"),   # middle line
        (5, "C5"),
        (6, "D5"),
        (7, "E5"),
        (8, "F5"),   # top line
    ],
)
def test_treble_lines_and_spaces(steps: int, expected: str) -> None:
    staff = make_staff("treble")
    result = identify_pitch(make_notehead(staff, steps), staff)
    assert result.status == STATUS_IDENTIFIED
    assert result.pitch == expected
    assert result.step_index == steps
    assert result.clef == "treble"


@pytest.mark.parametrize(
    "steps, expected",
    [(0, "G2"), (1, "A2"), (2, "B2"), (3, "C3"), (4, "D3"),
     (5, "E3"), (6, "F3"), (7, "G3"), (8, "A3")],
)
def test_bass_lines_and_spaces(steps: int, expected: str) -> None:
    staff = make_staff("bass")
    result = identify_pitch(make_notehead(staff, steps), staff)
    assert result.status == STATUS_IDENTIFIED
    assert result.pitch == expected
    assert result.clef == "bass"


@pytest.mark.parametrize("steps, expected", [(-1, "D4"), (-2, "C4")])
def test_treble_below_staff(steps: int, expected: str) -> None:
    staff = make_staff("treble")
    result = identify_pitch(make_notehead(staff, steps), staff)
    assert result.pitch == expected
    assert result.step_index == steps


@pytest.mark.parametrize("steps, expected", [(-1, "F2"), (-2, "E2")])
def test_bass_below_staff(steps: int, expected: str) -> None:
    staff = make_staff("bass")
    result = identify_pitch(make_notehead(staff, steps), staff)
    assert result.pitch == expected


@pytest.mark.parametrize(
    "clef, steps, expected",
    [("bass", 10, "C4"), ("bass", 12, "E4"), ("treble", -4, "A3")],
)
def test_ledger_region_letters(
    clef: str, steps: int, expected: str
) -> None:
    staff = make_staff(clef)
    result = identify_pitch(make_notehead(staff, steps), staff)
    assert result.pitch == expected


# ---------------------------------------------------------------------------
# Octave calculation and MIDI (spec 3.4, 3.5)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "clef, steps, expected",
    [("treble", 4, "B4"), ("treble", 5, "C5"),
     ("bass", 2, "B2"), ("bass", 3, "C3"),
     ("bass", 9, "B3"), ("bass", 10, "C4")],
)
def test_octave_transitions(clef: str, steps: int, expected: str) -> None:
    staff = make_staff(clef)
    result = identify_pitch(make_notehead(staff, steps), staff)
    assert result.pitch == expected
    assert result.step + str(result.octave) == expected


def test_octave_and_midi_increment_across_b_to_c() -> None:
    staff = make_staff("treble")
    b4 = identify_pitch(make_notehead(staff, 4), staff)
    c5 = identify_pitch(make_notehead(staff, 5), staff)
    assert (b4.octave, c5.octave) == (4, 5)
    assert c5.octave == b4.octave + 1
    assert c5.midi == b4.midi + 1


@pytest.mark.parametrize(
    "step, octave, expected",
    [
        ("C", 4, 60), ("D", 4, 62), ("E", 4, 64), ("F", 4, 65),
        ("G", 4, 67), ("A", 4, 69), ("B", 4, 71), ("C", 5, 72),
        ("G", 2, 43), ("C", 0, 12), ("A", 0, 21), ("B", -1, 11),
    ],
)
def test_midi_reference_values(step: str, octave: int, expected: int) -> None:
    assert midi_number(step, octave) == expected


@pytest.mark.parametrize("step, octave", [("H", 4), ("C", 10), ("C", -2)])
def test_midi_rejects_unknown_or_out_of_range(
    step: str, octave: int
) -> None:
    with pytest.raises(ValueError):
        midi_number(step, octave)


def test_identified_result_carries_midi_for_its_pitch() -> None:
    bass = make_staff("bass")
    result = identify_pitch(make_notehead(bass, 0), bass)
    assert result.pitch == "G2"
    assert result.midi == 43 == midi_number("G", 2)


# ---------------------------------------------------------------------------
# Ledger support (spec 10.2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "steps, expected, ledger",
    [
        (10, "A5", 1),
        (12, "C6", 2),
        (14, "E6", 3),
        (-2, "C4", 1),
        (-4, "A3", 2),
        (-6, "F3", 3),
    ],
)
def test_treble_ledgers_above_and_below(
    steps: int, expected: str, ledger: int
) -> None:
    staff = make_staff("treble")
    result = identify_pitch(make_notehead(staff, steps), staff)
    assert result.pitch == expected
    assert result.ledger_lines == ledger


@pytest.mark.parametrize(
    "steps, expected, ledger",
    [(10, "C4", 1), (12, "E4", 2), (-2, "E2", 1), (-4, "C2", 2)],
)
def test_bass_ledgers_above_and_below(
    steps: int, expected: str, ledger: int
) -> None:
    staff = make_staff("bass")
    result = identify_pitch(make_notehead(staff, steps), staff)
    assert result.pitch == expected
    assert result.ledger_lines == ledger


def test_pitch_does_not_require_detected_ledger_segments() -> None:
    staff = make_staff("treble")
    assert staff.ledger_lines == []
    result = identify_pitch(make_notehead(staff, 12), staff)
    assert result.status == STATUS_IDENTIFIED
    assert result.pitch == "C6"
    assert result.ledger_lines == 2


# ---------------------------------------------------------------------------
# Geometry variation and tolerance (spec 10.3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("staff_space", [6.0, 12.0, 16.0, 24.0])
def test_mapping_holds_at_different_staff_spacings(
    staff_space: float,
) -> None:
    staff = make_staff("treble", staff_space=staff_space, bottom=200.0)
    low = identify_pitch(make_notehead(staff, 0), staff)
    high = identify_pitch(make_notehead(staff, 8), staff)
    assert (low.pitch, high.pitch) == ("E4", "F5")
    assert low.step_index == 0 and high.step_index == 8


def test_slightly_uneven_staff_lines_still_map_from_the_bottom() -> None:
    staff = make_staff("treble")
    staff.line_y[1] += 0.35
    staff.line_y[2] -= 0.25
    result = identify_pitch(make_notehead(staff, 0), staff)
    assert result.status == STATUS_IDENTIFIED
    assert result.pitch == "E4"


def test_sub_pixel_localisation_error_is_identified() -> None:
    staff = make_staff("treble", staff_space=16.0)
    head = make_notehead(staff, 4)
    head.center_y += 0.5
    result = identify_pitch(head, staff)
    assert result.status == STATUS_IDENTIFIED
    assert result.pitch == "B4"
    assert result.normalized_error == pytest.approx(0.03125)
    assert result.vertical_error == pytest.approx(0.5)


def test_centre_beyond_tolerance_is_unresolved_without_a_pitch() -> None:
    staff = make_staff("treble", staff_space=16.0)
    head = make_notehead(staff, 4)
    head.center_y += 4.0  # exactly halfway to the next position (0.25u)
    result = identify_pitch(head, staff)
    assert result.status == STATUS_UNRESOLVED
    assert result.pitch is None
    assert result.step is None
    assert result.octave is None
    assert result.midi is None
    assert result.step_index is None
    assert result.confidence is None
    assert result.vertical_error == pytest.approx(4.0)
    assert result.normalized_error == pytest.approx(0.25)
    assert "tolerance" in (result.status_detail or "")
    # The measured position is preserved for review.
    assert result.center_y == pytest.approx(head.center_y)


def test_tolerance_is_configurable() -> None:
    staff = make_staff("treble", staff_space=16.0)
    head = make_notehead(staff, 4)
    head.center_y += 3.5  # 0.219u: outside the default, inside 0.25u
    assert identify_pitch(head, staff).status == STATUS_UNRESOLVED

    relaxed = replace(DEFAULT_CONFIG, pitch_lattice_tolerance_u=0.25)
    result = identify_pitch(head, staff, config=relaxed)
    assert result.status == STATUS_IDENTIFIED
    assert result.pitch == "B4"


@pytest.mark.parametrize("tolerance", [0.30, -0.1, float("nan")])
def test_invalid_lattice_tolerance_is_rejected(tolerance: float) -> None:
    staff = make_staff("treble")
    invalid = replace(DEFAULT_CONFIG, pitch_lattice_tolerance_u=tolerance)
    with pytest.raises(ValueError, match="pitch_lattice_tolerance_u"):
        identify_pitch(make_notehead(staff, 0), staff, config=invalid)


def test_zero_tolerance_only_accepts_exact_lattice_positions() -> None:
    staff = make_staff("treble")
    exact = replace(DEFAULT_CONFIG, pitch_lattice_tolerance_u=0.0)
    head = make_notehead(staff, 4)
    assert identify_pitch(head, staff, config=exact).status == (
        STATUS_IDENTIFIED
    )
    head.center_y += 1.0
    assert identify_pitch(head, staff, config=exact).status == (
        STATUS_UNRESOLVED
    )


# ---------------------------------------------------------------------------
# Clef statuses (spec 5.3)
# ---------------------------------------------------------------------------

def test_missing_clef_is_reported_not_guessed() -> None:
    staff = make_staff(None)
    result = identify_pitch(make_notehead(staff, 0), staff)
    assert result.status == STATUS_UNSUPPORTED_CLEF
    assert result.pitch is None and result.midi is None
    assert "clef" in (result.status_detail or "")
    # The staff position is not used as a treble/bass prior.
    assert result.clef is None


@pytest.mark.parametrize("clef", ["alto", "tenor", "percussion", "", 5])
def test_unsupported_clef_is_reported(clef: object) -> None:
    staff = make_staff(clef)  # type: ignore[arg-type]
    result = identify_pitch(make_notehead(staff, 0), staff)
    assert result.status == STATUS_UNSUPPORTED_CLEF
    assert result.pitch is None


def test_clef_name_is_normalised() -> None:
    staff = make_staff(" Treble ")
    result = identify_pitch(make_notehead(staff, 0), staff)
    assert result.status == STATUS_IDENTIFIED
    assert result.pitch == "E4"
    assert result.clef == "treble"


# ---------------------------------------------------------------------------
# Invalid geometry and association (spec 10.3)
# ---------------------------------------------------------------------------

def test_staff_with_too_few_lines_is_invalid_geometry() -> None:
    staff = make_staff("treble")
    staff.line_y = [100.0]
    result = identify_pitch(make_notehead(staff, 0), staff)
    assert result.status == STATUS_INVALID_GEOMETRY
    assert result.pitch is None


def test_non_increasing_lines_are_invalid_geometry() -> None:
    staff = make_staff("treble")
    staff.line_y[2] = staff.line_y[1]
    result = identify_pitch(make_notehead(staff, 0), staff)
    assert result.status == STATUS_INVALID_GEOMETRY


@pytest.mark.parametrize("staff_space", [0.0, -1.0, float("nan")])
def test_invalid_staff_space_is_invalid_geometry(staff_space: float) -> None:
    staff = make_staff("treble")
    head = make_notehead(staff, 0)
    staff.staff_space = staff_space
    result = identify_pitch(head, staff)
    assert result.status == STATUS_INVALID_GEOMETRY


def test_non_finite_staff_line_is_invalid_geometry() -> None:
    staff = make_staff("treble")
    staff.line_y[0] = float("inf")
    result = identify_pitch(make_notehead(staff, 0), staff)
    assert result.status == STATUS_INVALID_GEOMETRY


def test_notehead_from_another_staff_is_invalid_geometry() -> None:
    staff = make_staff("treble", staff_id=1)
    other = make_staff("treble", bottom=300.0, staff_id=2)
    result = identify_pitch(make_notehead(other, 0), staff)
    assert result.status == STATUS_INVALID_GEOMETRY
    assert "belongs to staff 2" in (result.status_detail or "")


def test_notehead_from_another_system_is_invalid_geometry() -> None:
    staff = make_staff("treble", system_id=1)
    head = make_notehead(staff, 0)
    head.system_id = 2
    result = identify_pitch(head, staff)
    assert result.status == STATUS_INVALID_GEOMETRY


def test_notehead_without_identity_raises() -> None:
    staff = make_staff("treble")
    with pytest.raises(ValueError, match="notehead must expose"):
        identify_pitch(object(), staff)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_notehead_centre_raises(value: float) -> None:
    staff = make_staff("treble")
    head = make_notehead(staff, 0)
    head.center_y = value
    with pytest.raises(ValueError, match="non-finite"):
        identify_pitch(head, staff)


def test_staff_without_geometry_attributes_raises() -> None:
    with pytest.raises(ValueError, match="staff must expose"):
        identify_pitch(make_notehead(make_staff(), 0), object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Chords: independent results, never merged (spec 7)
# ---------------------------------------------------------------------------

def test_two_note_chord_yields_independent_pitches() -> None:
    staff = make_staff("treble")
    chord = [
        make_notehead(staff, 3, notehead_id=11, center_x=120.0),
        make_notehead(staff, 5, notehead_id=12, center_x=120.0),
    ]
    results = identify_pitches(chord, [staff])
    assert [row.pitch for row in results] == ["A4", "C5"]
    assert [row.notehead_id for row in results] == [11, 12]
    assert [row.step_index for row in results] == [3, 5]


def test_three_note_chord_keeps_every_notehead() -> None:
    staff = make_staff("bass")
    chord = [
        make_notehead(staff, steps, notehead_id=index + 1, center_x=90.0)
        for index, steps in enumerate((0, 2, 4))
    ]
    results = identify_pitches(chord, [staff])
    assert [row.pitch for row in results] == ["G2", "B2", "D3"]
    assert len({row.notehead_id for row in results}) == 3


def test_chord_seconds_half_a_space_apart_stay_separate() -> None:
    staff = make_staff("treble")
    lower = make_notehead(staff, 4, notehead_id=1, center_x=100.0)
    upper = make_notehead(staff, 5, notehead_id=2, center_x=100.0)
    assert abs(upper.center_y - lower.center_y) == pytest.approx(
        staff.staff_space / 2.0
    )
    results = identify_pitches([lower, upper], [staff])
    assert [row.pitch for row in results] == ["B4", "C5"]
    assert results[0].step_index != results[1].step_index


def test_same_x_never_groups_noteheads_across_both_clefs() -> None:
    treble = make_staff("treble", staff_id=1, system_id=1)
    bass = make_staff("bass", bottom=330.0, staff_id=2, system_id=1)
    heads = [
        make_notehead(treble, 0, notehead_id=1, center_x=100.0),
        make_notehead(bass, 0, notehead_id=2, center_x=100.0),
    ]
    results = identify_pitches(heads, [treble, bass])
    assert [row.pitch for row in results] == ["E4", "G2"]


def test_pitch_ignores_notehead_type() -> None:
    staff = make_staff("treble")
    filled = identify_pitch(
        make_notehead(staff, 5, notehead_type="filled"), staff
    )
    hollow = identify_pitch(
        make_notehead(staff, 5, notehead_type="hollow"), staff
    )
    assert filled.pitch == hollow.pitch == "C5"
    assert filled.midi == hollow.midi


def test_pitch_does_not_depend_on_x_coordinate() -> None:
    staff = make_staff("treble")
    left = identify_pitch(
        make_notehead(staff, 3, notehead_id=1, center_x=20.0), staff
    )
    right = identify_pitch(
        make_notehead(staff, 3, notehead_id=2, center_x=380.0), staff
    )
    assert left.pitch == right.pitch == "A4"


# ---------------------------------------------------------------------------
# Batch API (spec 5.2)
# ---------------------------------------------------------------------------

def test_batch_preserves_input_order_and_matches_staff_by_id() -> None:
    treble = make_staff("treble", staff_id=1, bottom=120.0)
    bass = make_staff("bass", staff_id=2, bottom=300.0)
    heads = [
        make_notehead(bass, 0, notehead_id=7, center_x=30.0),
        make_notehead(treble, 2, notehead_id=3, center_x=60.0),
        make_notehead(bass, 2, notehead_id=9, center_x=90.0),
    ]
    results = identify_pitches(heads, [treble, bass])
    assert [row.notehead_id for row in results] == [7, 3, 9]
    assert [row.pitch for row in results] == ["G2", "G4", "B2"]
    assert [row.staff_id for row in results] == [2, 1, 2]


def test_batch_unknown_staff_is_reported_without_aborting() -> None:
    staff = make_staff("treble", staff_id=1)
    orphan = make_notehead(staff, 0, notehead_id=5)
    orphan.staff_id = 9
    results = identify_pitches(
        [make_notehead(staff, 0, notehead_id=1), orphan], [staff]
    )
    assert results[0].status == STATUS_IDENTIFIED
    assert results[1].status == STATUS_INVALID_GEOMETRY
    assert "not present" in (results[1].status_detail or "")


def test_batch_rejects_duplicate_staff_ids() -> None:
    first = make_staff("treble", staff_id=1)
    second = make_staff("treble", staff_id=1, bottom=300.0)
    with pytest.raises(ValueError, match="appears twice"):
        identify_pitches([], [first, second])


def test_batch_empty_input() -> None:
    assert identify_pitches([], []) == []


def test_batch_accepts_a_page_iterator() -> None:
    treble = make_staff("treble", staff_id=1)
    treble.noteheads.append(make_notehead(treble, 0, notehead_id=1))
    page = PageGeometry(
        width=500,
        height=400,
        staff_space=16.0,
        systems=[SystemGeometry(system_id=1, staves=[treble])],
    )
    results = identify_pitches(treble.noteheads, page.iter_staves())
    assert [row.pitch for row in results] == ["E4"]


# ---------------------------------------------------------------------------
# Records, serialization and summary
# ---------------------------------------------------------------------------

def test_result_record_contains_all_semantic_fields() -> None:
    staff = make_staff("bass", staff_id=3, system_id=2, position="lower")
    head = make_notehead(staff, 3, notehead_id=7, center_x=123.5)
    result = identify_pitch(head, staff)
    payload = result.to_dict()
    for field in (
        "notehead_id", "staff_id", "system_id", "step_index", "step",
        "octave", "pitch", "midi", "accidental", "confidence", "status",
        "vertical_error", "clef",
    ):
        assert field in payload
    assert payload["pitch"] == "C3"
    assert payload["step"] == "C"
    assert payload["step_index"] == 3
    assert payload["accidental"] is None
    assert payload["status"] == STATUS_IDENTIFIED
    assert payload["clef"] == "bass"


def test_result_table_is_json_serializable() -> None:
    staff = make_staff("treble")
    no_clef = make_staff(None, staff_space=16.0, bottom=320.0)
    results = [
        identify_pitch(make_notehead(staff, 5), staff),
        identify_pitch(make_notehead(no_clef, 0), no_clef),
    ]
    rows = pitch_result_table(results)
    restored = json.loads(json.dumps(rows))
    assert restored[0]["pitch"] == "C5"
    assert restored[1]["status"] == STATUS_UNSUPPORTED_CLEF
    assert restored[1]["pitch"] is None


def test_summary_counts_statuses_and_distributions() -> None:
    treble = make_staff("treble", staff_id=1, bottom=120.0)
    bass = make_staff("bass", staff_id=2, bottom=300.0)
    no_clef = make_staff(None, staff_id=3, bottom=480.0)

    identified = identify_pitch(make_notehead(treble, 5, notehead_id=1), treble)
    ledger = identify_pitch(make_notehead(bass, 10, notehead_id=2), bass)
    unresolved_head = make_notehead(treble, 0, notehead_id=3)
    unresolved_head.center_y += 4.0
    unresolved = identify_pitch(unresolved_head, treble)
    unsupported = identify_pitch(
        make_notehead(no_clef, 0, notehead_id=4), no_clef
    )

    summary = pitch_result_summary(
        [identified, ledger, unresolved, unsupported]
    )
    assert summary["count"] == 4
    assert summary["identified"] == 2
    assert summary["unresolved"] == 1
    assert summary["unsupported_clef"] == 1
    assert summary["invalid_geometry"] == 0
    assert summary["by_status"] == {
        "identified": 2,
        "invalid_geometry": 0,
        "unresolved": 1,
        "unsupported_clef": 1,
    }
    assert summary["by_clef"] == {"bass": 1, "treble": 1}
    assert summary["ledger_notes"] == 1
    assert summary["accidentals"] == 0
    assert summary["midi_min"] == 60
    assert summary["midi_max"] == 72


def test_summary_of_empty_input() -> None:
    summary = pitch_result_summary([])
    assert summary["count"] == 0
    assert summary["identified"] == 0
    assert summary["octave_min"] is None
    assert summary["midi_min"] is None
    assert summary["mean_confidence"] == 0.0


# ---------------------------------------------------------------------------
# Visualization (spec 9)
# ---------------------------------------------------------------------------

def make_canvas() -> np.ndarray:
    # Tall enough to hold the u = 16 synthetic staff used by the draw tests.
    return np.full((300, 240, 3), 255, np.uint8)


def test_draw_pitch_labels_does_not_mutate_the_source() -> None:
    staff = make_staff("treble")
    head = make_notehead(staff, 5, center_x=60.0)
    head.bbox = (57, 12, 63, 18)
    image = make_canvas()
    before = image.copy()

    drawn = draw_pitch_labels(image, [head], identify_pitches([head], [staff]))

    assert drawn.shape == image.shape
    assert np.array_equal(image, before)
    assert not np.array_equal(drawn, before)


def test_draw_pitch_labels_marks_identified_and_unresolved() -> None:
    staff = make_staff("treble")
    good = make_notehead(staff, 5, notehead_id=1, center_x=50.0)
    bad = make_notehead(staff, 0, notehead_id=2, center_x=110.0)
    bad.center_y += 4.0  # 0.25u: unresolved
    for head, top in ((good, 20), (bad, 40)):
        head.bbox = (int(head.center_x) - 3, top,
                     int(head.center_x) + 3, top + 6)

    drawn = draw_pitch_labels(
        make_canvas(), [good, bad], identify_pitches([good, bad], [staff])
    )

    identified_colour = np.array([0, 150, 0], dtype=np.uint8)
    unresolved_colour = np.array([0, 140, 255], dtype=np.uint8)
    assert (drawn == identified_colour).all(axis=2).any()
    assert (drawn == unresolved_colour).all(axis=2).any()


def test_draw_pitch_labels_accepts_grayscale_and_returns_bgr() -> None:
    staff = make_staff("treble")
    head = make_notehead(staff, 0, center_x=40.0)
    head.bbox = (37, 30, 43, 36)
    gray = np.full((300, 240), 255, np.uint8)

    drawn = draw_pitch_labels(gray, [head], identify_pitches([head], [staff]))

    assert drawn.ndim == 3 and drawn.shape == (300, 240, 3)


def test_draw_pitch_labels_handles_results_without_noteheads() -> None:
    staff = make_staff("treble")
    head = make_notehead(staff, 2, center_x=80.0)
    result = identify_pitch(head, staff)
    # No notehead list: the result's own centre still locates the label.
    drawn = draw_pitch_labels(make_canvas(), [], [result])
    assert drawn.shape == make_canvas().shape
    assert (drawn != 255).any()


def test_chord_labels_are_ranked_apart_but_keep_their_heads() -> None:
    staff = make_staff("treble")
    heads = [
        make_notehead(staff, 3, notehead_id=1, center_x=100.0),
        make_notehead(staff, 5, notehead_id=2, center_x=100.0),
    ]
    results = identify_pitches(heads, [staff])
    boxes = _pitch_label_boxes(results, staff.staff_space)

    # Ranks run top-to-bottom, so the upper note (C5) is rank 0.
    assert boxes[2][4] == 0 and boxes[1][4] == 1
    # Each head keeps its own vertical box: nothing was merged.
    assert boxes[1][3] != boxes[2][3]


def test_separate_notes_share_label_rank_zero() -> None:
    staff = make_staff("treble")
    heads = [
        make_notehead(staff, 3, notehead_id=1, center_x=40.0),
        make_notehead(staff, 3, notehead_id=2, center_x=160.0),
    ]
    results = identify_pitches(heads, [staff])
    boxes = _pitch_label_boxes(results, staff.staff_space)
    assert boxes[1][4] == 0 and boxes[2][4] == 0


def test_save_pitch_visualization_creates_parent_directories(
    tmp_path,
) -> None:
    staff = make_staff("treble")
    head = make_notehead(staff, 0)
    image = draw_pitch_labels(
        make_canvas(), [head], identify_pitches([head], [staff])
    )
    target = tmp_path / "nested" / "pitches.png"
    written = save_pitch_visualization(image, target)
    assert written.exists()
    assert cv2.imread(str(written)) is not None


def test_save_pitch_report_writes_json_and_text(tmp_path) -> None:
    staff = make_staff("treble")
    heads = [
        make_notehead(staff, 0, notehead_id=1, center_x=80.0),
        # Half a step above the middle line: 0.25u from any lattice position.
        make_notehead(staff, 4.5, notehead_id=2, center_x=120.0),
    ]
    results = identify_pitches(heads, [staff])
    paths = save_pitch_report(
        results,
        tmp_path / "nested" / "pitches.json",
        tmp_path / "nested" / "pitches_report.txt",
    )

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["phase"] == "05-pitch-identification"
    assert payload["summary"]["count"] == 2
    assert payload["summary"]["identified"] == 1
    assert payload["summary"]["unresolved"] == 1
    assert len(payload["pitches"]) == 2
    assert payload["pitches"][0]["pitch"] == "E4"
    assert payload["pitches"][1]["pitch"] is None
    assert payload["pitches"][1]["status"] == STATUS_UNRESOLVED
    for row in payload["pitches"]:
        assert row["accidental"] is None

    text = paths["text"].read_text(encoding="utf-8")
    assert "Natural letters and octaves only" in text
    assert "candidates: 2" in text
    assert "Non-identified candidates:" in text
    assert "id=2" in text and "status=unresolved" in text


def test_save_pitch_report_handles_an_empty_page(tmp_path) -> None:
    paths = save_pitch_report(
        [], tmp_path / "pitches.json", tmp_path / "pitches_report.txt"
    )
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["pitches"] == []
    assert payload["summary"]["count"] == 0
    text = paths["text"].read_text(encoding="utf-8")
    assert "candidates: 0" in text
    assert "Non-identified candidates:" not in text


# ---------------------------------------------------------------------------
# Integration: the real pipeline (spec 10.5)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sample_pipeline():
    preprocessed = preprocess_image(SAMPLE_IMAGE)
    page = detect_staff_geometry(preprocessed["binary"])
    detect_clefs(preprocessed["binary"], page)
    noteheads = detect_noteheads(preprocessed["binary"], page)
    staves = list(page.iter_staves())
    before = [head.to_dict() for head in noteheads]
    results = identify_pitches(noteheads, staves)
    return preprocessed["original"], staves, noteheads, results, before


def test_sample_every_notehead_gets_one_result(sample_pipeline) -> None:
    _original, _staves, noteheads, results, _before = sample_pipeline
    assert len(results) == len(noteheads) > 0
    assert [row.notehead_id for row in results] == [
        head.notehead_id for head in noteheads
    ]


def test_sample_results_use_the_owning_staff_and_clef(sample_pipeline) -> None:
    _original, staves, noteheads, results, _before = sample_pipeline
    by_id = {staff.staff_id: staff for staff in staves}
    for head, row in zip(noteheads, results):
        assert row.staff_id == head.staff_id
        assert row.system_id == head.system_id
        if row.status == STATUS_IDENTIFIED:
            assert row.clef == by_id[head.staff_id].clef
            assert row.clef in {"treble", "bass"}


def test_sample_identified_results_are_self_consistent(
    sample_pipeline,
) -> None:
    _original, _staves, _noteheads, results, _before = sample_pipeline
    for row in results:
        assert row.status in PITCH_STATUSES
        assert row.accidental is None
        if row.status != STATUS_IDENTIFIED:
            assert row.pitch is None and row.midi is None
            continue
        assert row.pitch == f"{row.step}{row.octave}"
        assert row.midi == midi_number(row.step, row.octave)
        assert "#" not in row.pitch and "b" not in row.pitch
        assert 0.0 <= row.confidence <= 1.0


def test_sample_phase05_does_not_change_detections(sample_pipeline) -> None:
    _original, _staves, noteheads, _results, before = sample_pipeline
    assert [head.to_dict() for head in noteheads] == before


def test_sample_pitch_overlay_matches_page_and_leaves_it_untouched(
    sample_pipeline,
) -> None:
    original, _staves, noteheads, results, _before = sample_pipeline
    before = original.copy()
    overlay = draw_pitch_labels(original, noteheads, results)
    assert overlay.shape == original.shape
    assert np.array_equal(original, before)
