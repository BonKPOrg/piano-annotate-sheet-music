"""Tests for Phase 05: pitch identification.

All geometry here is synthetic and exact, so the expected pitch of every
line/space is known without relying on unverified real-image annotations.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.config import DEFAULT_CONFIG
from src.models import Notehead, PageGeometry, StaffGeometry, SystemGeometry
from src.pitch_mapper import (
    CLEF_BOTTOM_LINE_INDEX,
    LETTERS,
    NotePitch,
    classify_pitch,
    map_noteheads,
    map_page_pitches,
    pitch_for_notehead,
    pitch_summary,
    pitch_table,
)


# ---------------------------------------------------------------------------
# Exact synthetic geometry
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
    measure_index: int | None = 1,
) -> Notehead:
    center_y = y_at(staff, steps)
    return Notehead(
        notehead_id=notehead_id,
        staff_id=staff.staff_id,
        system_id=staff.system_id,
        measure_index=measure_index,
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
# Diatonic model
# ---------------------------------------------------------------------------

def test_reference_indices_match_bottom_lines() -> None:
    assert CLEF_BOTTOM_LINE_INDEX == {"treble": 30, "bass": 18}
    assert LETTERS[30 % 7] + str(30 // 7) == "E4"
    assert LETTERS[18 % 7] + str(18 // 7) == "G2"


# ---------------------------------------------------------------------------
# Treble staff: every line and space
# ---------------------------------------------------------------------------

TREBLE_LINES = [
    (0, "E4"),
    (2, "G4"),
    (4, "B4"),
    (6, "D5"),
    (8, "F5"),
]

TREBLE_SPACES = [
    (1, "F4"),
    (3, "A4"),
    (5, "C5"),
    (7, "E5"),
]


@pytest.mark.parametrize("steps, expected", TREBLE_LINES)
def test_treble_staff_lines(steps: int, expected: str) -> None:
    staff = make_staff("treble")
    position = classify_pitch(y_at(staff, steps), staff)
    assert position.pitch == expected
    assert position.clef == "treble"
    assert position.staff_steps == steps
    assert position.ambiguous is False
    assert position.confidence == pytest.approx(1.0)


@pytest.mark.parametrize("steps, expected", TREBLE_SPACES)
def test_treble_staff_spaces(steps: int, expected: str) -> None:
    staff = make_staff("treble")
    position = classify_pitch(y_at(staff, steps), staff)
    assert position.pitch == expected
    assert position.staff_steps == steps
    assert position.ambiguous is False


# ---------------------------------------------------------------------------
# Bass staff: every line and space
# ---------------------------------------------------------------------------

BASS_LINES = [
    (0, "G2"),
    (2, "B2"),
    (4, "D3"),
    (6, "F3"),
    (8, "A3"),
]

BASS_SPACES = [
    (1, "A2"),
    (3, "C3"),
    (5, "E3"),
    (7, "G3"),
]


@pytest.mark.parametrize("steps, expected", BASS_LINES)
def test_bass_staff_lines(steps: int, expected: str) -> None:
    staff = make_staff("bass")
    position = classify_pitch(y_at(staff, steps), staff)
    assert position.pitch == expected
    assert position.clef == "bass"
    assert position.staff_steps == steps
    assert position.ambiguous is False


@pytest.mark.parametrize("steps, expected", BASS_SPACES)
def test_bass_staff_spaces(steps: int, expected: str) -> None:
    staff = make_staff("bass")
    position = classify_pitch(y_at(staff, steps), staff)
    assert position.pitch == expected
    assert position.staff_steps == steps
    assert position.ambiguous is False


# ---------------------------------------------------------------------------
# Above/below the staff and ledger lines
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "steps, expected, ledger",
    [
        (9, "G5", 0),    # space just above the top line
        (10, "A5", 1),   # first ledger line above
        (11, "B5", 1),   # space above the first ledger
        (12, "C6", 2),   # second ledger line above
        (-1, "D4", 0),   # space just below the bottom line
        (-2, "C4", 1),   # first ledger line below
        (-3, "B3", 1),   # space below the first ledger
        (-4, "A3", 2),   # second ledger line below
    ],
)
def test_treble_notes_above_and_below(
    steps: int, expected: str, ledger: int
) -> None:
    staff = make_staff("treble")
    position = classify_pitch(y_at(staff, steps), staff)
    assert position.pitch == expected
    assert position.staff_steps == steps
    assert position.ledger_lines == ledger
    assert position.ambiguous is False


@pytest.mark.parametrize(
    "steps, expected, ledger",
    [
        (9, "B3", 0),
        (10, "C4", 1),
        (11, "D4", 1),
        (12, "E4", 2),
        (-1, "F2", 0),
        (-2, "E2", 1),
        (-3, "D2", 1),
        (-4, "C2", 2),
    ],
)
def test_bass_notes_above_and_below(
    steps: int, expected: str, ledger: int
) -> None:
    staff = make_staff("bass")
    position = classify_pitch(y_at(staff, steps), staff)
    assert position.pitch == expected
    assert position.staff_steps == steps
    assert position.ledger_lines == ledger


# ---------------------------------------------------------------------------
# Octave boundaries and accidental-free pitch strings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "clef, steps, expected, expected_index",
    [
        ("treble", 4, "B4", 34),
        ("treble", 5, "C5", 35),
        ("bass", 2, "B2", 20),
        ("bass", 3, "C3", 21),
    ],
)
def test_octave_boundary_b_to_c(
    clef: str, steps: int, expected: str, expected_index: int
) -> None:
    staff = make_staff(clef)
    position = classify_pitch(y_at(staff, steps), staff)
    assert position.pitch == expected
    assert position.diatonic_index == expected_index
    assert position.letter + str(position.octave) == expected


def test_negative_diatonic_indices_are_well_defined() -> None:
    # Two octaves below the bass bottom line reaches C0 and below.
    staff = make_staff("bass")
    position = classify_pitch(y_at(staff, -18), staff)
    assert position.diatonic_index == 0
    assert position.pitch == "C0"

    below = classify_pitch(y_at(staff, -19), staff)
    assert below.diatonic_index == -1
    assert below.pitch == "B-1"


# ---------------------------------------------------------------------------
# Rounding, tolerance and ambiguity
# ---------------------------------------------------------------------------

def test_centre_near_a_line_rounds_to_that_line() -> None:
    staff = make_staff("treble", staff_space=16.0)
    position = classify_pitch(y_at(staff, 4.2), staff)
    assert position.pitch == "B4"
    assert position.residual_steps == pytest.approx(0.2)
    assert position.confidence == pytest.approx(0.6)
    assert position.ambiguous is False


def test_centre_far_from_a_line_is_flagged() -> None:
    staff = make_staff("treble", staff_space=16.0)
    position = classify_pitch(y_at(staff, 4.31), staff)
    assert position.pitch == "B4"
    assert position.residual_steps == pytest.approx(0.31)
    assert position.ambiguous is True
    assert position.confidence == pytest.approx(0.38)


def test_ambiguity_threshold_is_configurable() -> None:
    staff = make_staff("treble", staff_space=16.0)
    relaxed = replace(
        DEFAULT_CONFIG, pitch_ambiguity_threshold_steps=0.4
    )
    position = classify_pitch(y_at(staff, 4.35), staff, config=relaxed)
    assert position.ambiguous is False


@pytest.mark.parametrize("threshold", [-0.1, float("nan"), float("inf")])
def test_invalid_ambiguity_threshold_is_rejected(threshold: float) -> None:
    staff = make_staff("treble")
    invalid = replace(
        DEFAULT_CONFIG, pitch_ambiguity_threshold_steps=threshold
    )
    with pytest.raises(ValueError, match="non-negative finite"):
        classify_pitch(y_at(staff, 0), staff, config=invalid)


def test_exact_half_step_tie_rounds_up_and_is_flagged() -> None:
    staff = make_staff("treble", staff_space=16.0)
    position = classify_pitch(y_at(staff, 4.5), staff)
    assert position.staff_steps == 5
    assert position.pitch == "C5"
    assert position.residual_steps == pytest.approx(0.5)
    assert position.confidence == pytest.approx(0.0)
    assert position.ambiguous is True


@pytest.mark.parametrize("offset_px", [-1.0, 1.0])
def test_small_pixel_errors_preserve_the_pitch(offset_px: float) -> None:
    staff = make_staff("treble", staff_space=16.0)
    position = classify_pitch(y_at(staff, 4) + offset_px, staff)
    assert position.pitch == "B4"
    assert position.ambiguous is False


@pytest.mark.parametrize("offset_px", [-1.0, 1.0])
def test_low_resolution_pixel_errors_still_round_correctly(
    offset_px: float,
) -> None:
    # At u = 6 px, one pixel is 1/3 step, so the pitch is still correct but
    # the position is honestly flagged as ambiguous rather than silently
    # accepted.
    staff = make_staff("treble", staff_space=6.0)
    position = classify_pitch(y_at(staff, 4) + offset_px, staff)
    assert position.pitch == "B4"
    assert position.ambiguous is True


# ---------------------------------------------------------------------------
# Clef resolution: use the detected clef, not the staff position
# ---------------------------------------------------------------------------

def test_upper_bass_and_lower_treble_follow_their_actual_clefs() -> None:
    upper = make_staff(
        "bass", bottom=164.0, staff_id=1, system_id=1, position="upper"
    )
    lower = make_staff(
        "treble", bottom=320.0, staff_id=2, system_id=1, position="lower"
    )
    upper.noteheads.append(make_notehead(upper, 0, notehead_id=1))
    lower.noteheads.append(make_notehead(lower, 0, notehead_id=2))

    page = PageGeometry(
        width=500,
        height=400,
        staff_space=16.0,
        systems=[
            SystemGeometry(
                system_id=1,
                staves=[upper, lower],
            )
        ],
    )
    pitches = map_page_pitches(page)

    assert [pitch.pitch for pitch in pitches] == ["G2", "E4"]
    assert [pitch.staff_id for pitch in pitches] == [1, 2]
    assert [pitch.clef for pitch in pitches] == ["bass", "treble"]


def test_explicit_clef_overrides_missing_staff_clef() -> None:
    staff = make_staff(None)
    position = classify_pitch(y_at(staff, 0), staff, clef="bass")
    assert position.pitch == "G2"
    assert position.clef == "bass"


def test_explicit_clef_can_override_the_staff_record() -> None:
    staff = make_staff("treble")
    position = classify_pitch(y_at(staff, 0), staff, clef="bass")
    assert position.pitch == "G2"


def test_missing_clef_is_rejected_not_assumed() -> None:
    staff = make_staff(None)
    with pytest.raises(ValueError, match="no detected clef"):
        classify_pitch(y_at(staff, 0), staff)


@pytest.mark.parametrize("clef", ["alto", "tenor", "percussion", ""])
def test_unsupported_clef_is_rejected(clef: str) -> None:
    staff = make_staff(clef)
    with pytest.raises(ValueError, match="unsupported clef"):
        classify_pitch(y_at(staff, 0), staff)


# ---------------------------------------------------------------------------
# Invalid geometry and association
# ---------------------------------------------------------------------------

def test_staff_with_too_few_lines_is_rejected() -> None:
    staff = make_staff("treble")
    staff.line_y = [100.0]
    with pytest.raises(ValueError, match="fewer than two"):
        classify_pitch(100.0, staff)


def test_non_increasing_staff_lines_are_rejected() -> None:
    staff = make_staff("treble")
    staff.line_y[2] = staff.line_y[1]
    with pytest.raises(ValueError, match="strictly increasing"):
        classify_pitch(y_at(staff, 0), staff)


@pytest.mark.parametrize("staff_space", [0.0, -1.0, float("nan")])
def test_invalid_staff_space_is_rejected(staff_space: float) -> None:
    staff = make_staff("treble")
    staff.staff_space = staff_space
    with pytest.raises(ValueError, match="positive finite staff_space"):
        classify_pitch(100.0, staff)


def test_non_finite_centre_is_rejected() -> None:
    staff = make_staff("treble")
    with pytest.raises(ValueError, match="finite number"):
        classify_pitch(float("nan"), staff)


def test_non_finite_staff_line_is_rejected() -> None:
    staff = make_staff("treble")
    staff.line_y[0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        classify_pitch(y_at(staff, 0), staff)


def test_notehead_from_another_staff_is_rejected() -> None:
    staff = make_staff("treble", staff_id=1)
    other = make_staff("treble", bottom=300.0, staff_id=2)
    notehead = make_notehead(other, 0)
    with pytest.raises(ValueError, match="belongs to staff 2"):
        pitch_for_notehead(notehead, staff)


def test_notehead_from_another_system_is_rejected() -> None:
    staff = make_staff("treble", system_id=1)
    notehead = make_notehead(staff, 0)
    notehead.system_id = 2
    with pytest.raises(ValueError, match="belongs to system 2"):
        pitch_for_notehead(notehead, staff)


def test_notehead_missing_contract_attributes_is_rejected() -> None:
    staff = make_staff("treble")
    with pytest.raises(ValueError, match="notehead must expose"):
        pitch_for_notehead(object(), staff)  # type: ignore[arg-type]


def test_map_noteheads_rejects_a_staff_not_on_the_page() -> None:
    staff = make_staff("treble", staff_id=1)
    page = PageGeometry(
        width=500,
        height=400,
        staff_space=16.0,
        systems=[SystemGeometry(system_id=1, staves=[staff])],
    )
    orphan = make_notehead(staff, 0)
    orphan.staff_id = 9
    with pytest.raises(ValueError, match="not present in the page geometry"):
        map_noteheads([orphan], page)


# ---------------------------------------------------------------------------
# Output records
# ---------------------------------------------------------------------------

def test_pitch_for_notehead_reports_context_and_coordinates() -> None:
    staff = make_staff(
        "treble", bottom=164.0, staff_id=3, system_id=2, position="lower"
    )
    notehead = make_notehead(
        staff,
        5,
        notehead_id=7,
        center_x=123.5,
        notehead_type="hollow",
        measure_index=4,
    )

    pitched = pitch_for_notehead(notehead, staff)

    assert isinstance(pitched, NotePitch)
    assert pitched.notehead_id == 7
    assert pitched.staff_id == 3
    assert pitched.system_id == 2
    assert pitched.staff_position == "lower"
    assert pitched.measure_index == 4
    assert pitched.notehead_type == "hollow"
    assert pitched.center_x == pytest.approx(123.5)
    assert pitched.center_y == pytest.approx(notehead.center_y)
    assert pitched.pitch == "C5"
    assert pitched.clef == "treble"
    assert pitched.letter == "C"
    assert pitched.octave == 5
    assert pitched.confidence == pytest.approx(1.0)
    assert pitched.ambiguous is False


def test_map_noteheads_maps_an_explicit_sequence() -> None:
    staff = make_staff("bass")
    page = PageGeometry(
        width=500,
        height=400,
        staff_space=16.0,
        systems=[SystemGeometry(system_id=1, staves=[staff])],
    )
    noteheads = [
        make_notehead(staff, 0, notehead_id=1, center_x=50.0),
        make_notehead(staff, 2, notehead_id=2, center_x=80.0),
    ]

    pitches = map_noteheads(noteheads, page)

    assert [pitch.pitch for pitch in pitches] == ["G2", "B2"]
    assert [pitch.notehead_id for pitch in pitches] == [1, 2]


def test_pitch_table_is_json_serializable() -> None:
    staff = make_staff("treble")
    pitched = pitch_for_notehead(make_notehead(staff, 5), staff)
    rows = pitch_table([pitched])

    payload = json.dumps(rows)
    restored = json.loads(payload)[0]
    assert restored["pitch"] == "C5"
    assert restored["clef"] == "treble"
    assert restored["staff_id"] == 1
    assert restored["system_id"] == 1
    assert restored["center_x"] == pytest.approx(100.0)
    assert restored["center_y"] == pytest.approx(y_at(staff, 5))
    assert restored["notehead_type"] == "filled"


def test_pitch_summary_counts_clefs_ambiguity_and_ledgers() -> None:
    treble = make_staff("treble", staff_id=1)
    bass = make_staff("bass", bottom=320.0, staff_id=2)
    pitches = [
        pitch_for_notehead(make_notehead(treble, 0), treble),
        pitch_for_notehead(make_notehead(treble, 10, notehead_id=2), treble),
        pitch_for_notehead(make_notehead(bass, 4, notehead_id=3), bass),
    ]
    # Force one ambiguous record to exercise the counter.
    pitches[2] = replace(pitches[2], ambiguous=True, confidence=0.2)

    summary = pitch_summary(pitches)

    assert summary["count"] == 3
    assert summary["ambiguous"] == 1
    assert summary["ledger_notes"] == 1
    assert summary["by_clef"] == {"bass": 1, "treble": 2}
    assert summary["by_letter"] == {"A": 1, "D": 1, "E": 1}
    assert summary["octave_min"] == 3
    assert summary["octave_max"] == 5


def test_pitch_summary_of_empty_input() -> None:
    summary = pitch_summary([])
    assert summary["count"] == 0
    assert summary["ambiguous"] == 0
    assert summary["ledger_notes"] == 0
    assert summary["by_clef"] == {}
    assert summary["by_letter"] == {}
    assert summary["octave_min"] is None
    assert summary["octave_max"] is None
    assert summary["mean_confidence"] == 0.0
