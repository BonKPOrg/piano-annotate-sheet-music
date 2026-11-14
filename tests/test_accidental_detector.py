"""Tests for Phase 06 accidental detection and measure-scoped state.

Geometry and expected accidentals are authored explicitly in this file or in
``tests/fixtures.make_accidental_score``. No expected value is produced by
calling the implementation under test.

The suite is split into four groups:

* candidate extraction and sharp/flat/natural classification,
* accidental-to-notehead association (including ambiguity),
* measure-scoped state and its reset rules,
* fixture, regression and real-sample smoke checks.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.accidental_detector import (
    ACCIDENTAL_KINDS,
    ACCIDENTAL_SYMBOLS,
    ASSOCIATION_STATUSES,
    SEMITONE_OFFSETS,
    AccidentalAssociation,
    AccidentalDetectionResult,
    AccidentalGlyph,
    accidental_search_region,
    accidental_summary,
    accidental_table,
    apply_accidental_state,
    classify_accidental_glyph,
    clean_accidental_region,
    detect_accidentals,
    extract_accidental_glyphs,
    load_accidental_templates,
    normalize_accidental_glyph,
    sounding_pitch,
)
from src.clef_detector import detect_clefs
from src.config import DEFAULT_CONFIG
from src.image_processor import binarize_image, preprocess_image
from src.models import Notehead, PitchResult, StaffGeometry
from src.notehead_detector import detect_noteheads
from src.pitch_detector import identify_pitches
from src.staff_detector import detect_staff_geometry
from tests.fixtures import (
    draw_accidental,
    draw_augmentation_dot,
    draw_notehead,
    draw_rest,
    make_accidental_score,
    make_blank_image,
    make_notehead_score,
)

SAMPLE_IMAGE = "samples/score.png"
LETTER_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


# ---------------------------------------------------------------------------
# Synthetic helpers (independent of the detector)
# ---------------------------------------------------------------------------

def make_staff(
    *,
    clef: str = "treble",
    staff_space: float = 16.0,
    bottom: float = 296.0,
    staff_id: int = 1,
    system_id: int = 1,
    position: str = "upper",
) -> StaffGeometry:
    top = bottom - 4.0 * staff_space
    return StaffGeometry(
        staff_id=staff_id,
        system_id=system_id,
        position=position,
        staff_space=staff_space,
        line_y=[top + index * staff_space for index in range(5)],
        bbox=(40, int(round(top)), 440, int(round(bottom))),
        clef=clef,
    )


def draw_cross(
    image: np.ndarray, x: float, y: float, staff_space: float
) -> None:
    """Draw an unrelated mark that passes the accidental shape gates."""
    u = float(staff_space)
    thickness = max(1, int(round(0.18 * u)))
    cv2.line(
        image,
        (int(round(x)), int(round(y - 0.7 * u))),
        (int(round(x)), int(round(y + 0.7 * u))),
        0,
        thickness,
    )
    cv2.line(
        image,
        (int(round(x - 0.35 * u)), int(round(y - 0.1 * u))),
        (int(round(x + 0.35 * u)), int(round(y - 0.1 * u))),
        0,
        thickness,
    )


def make_scene(
    staff: StaffGeometry,
    notes: list[dict],
    marks: list[dict] | tuple = (),
    *,
    width: int = 480,
    height: int = 340,
) -> tuple[np.ndarray, list[Notehead]]:
    """Draw heads and marks and return ``(binary, noteheads)``.

    ``notes`` entries use absolute page ``x``/``y``. ``marks`` entries use
    ``kind`` = ``sharp``/``flat``/``natural``/``dot``/``half``/``quarter``/
    ``whole``/``cross``. Everything is drawn with the independent fixture
    primitives, never with the runtime templates.
    """
    image = make_blank_image(width=width, height=height)
    heads: list[Notehead] = []
    for index, note in enumerate(notes):
        note_type = note.get("type", "filled")
        bbox = draw_notehead(
            image,
            note["x"],
            note["y"],
            kind=note_type,
            staff_space=staff.staff_space,
        )
        heads.append(
            Notehead(
                notehead_id=note.get("id", index + 1),
                staff_id=note.get("staff_id", staff.staff_id),
                system_id=note.get("system_id", staff.system_id),
                measure_index=note.get("measure", 1),
                center_x=float(note["x"]),
                center_y=float(note["y"]),
                bbox=tuple(int(value) for value in bbox),
                notehead_type=note_type,
                confidence=0.9,
                source="fused",
            )
        )

    for mark in marks:
        kind = mark["kind"]
        if kind == "dot":
            draw_augmentation_dot(
                image, mark["x"], mark["y"], staff.staff_space
            )
        elif kind in ("half", "quarter", "whole"):
            draw_rest(
                image, mark["x"], mark["y"], staff.staff_space, kind=kind
            )
        elif kind == "cross":
            draw_cross(image, mark["x"], mark["y"], staff.staff_space)
        else:
            draw_accidental(
                image, mark["x"], mark["y"], staff.staff_space, kind=kind
            )

    binary = np.where(image < 128, 255, 0).astype(np.uint8)
    return binary, heads


def detect_scene(
    kind: str,
    *,
    staff_space: float = 16.0,
    offset_u: float = 1.1,
    clef: str = "treble",
    position: str = "upper",
) -> tuple[object, StaffGeometry, list[Notehead]]:
    """Place one head and one accidental to its left, then detect."""
    staff = make_staff(
        clef=clef,
        staff_space=staff_space,
        position=position,
    )
    x = 200.0
    y = staff.bottom - 2.0 * staff_space
    binary, heads = make_scene(
        staff,
        [{"x": x, "y": y}],
        [{"x": x - offset_u * staff_space, "y": y, "kind": kind}],
    )
    return detect_accidentals(binary, heads, [staff]), staff, heads


def make_pitch_result(
    *,
    notehead_id: int = 1,
    staff_id: int = 1,
    system_id: int = 1,
    measure_index: int | None = 1,
    letter: str = "F",
    octave: int = 4,
    center_x: float = 100.0,
    center_y: float = 100.0,
    midi: int | None = None,
    status: str = "identified",
) -> PitchResult:
    identified = status == "identified"
    if midi is None and identified:
        midi = 12 * (octave + 1) + LETTER_SEMITONES[letter]
    return PitchResult(
        notehead_id=notehead_id,
        staff_id=staff_id,
        system_id=system_id,
        measure_index=measure_index,
        status=status,
        step=letter if identified else None,
        step_index=None,
        octave=octave if identified else None,
        pitch=f"{letter}{octave}" if identified else None,
        midi=midi if identified else None,
        clef="treble",
        confidence=0.9,
        center_x=center_x,
        center_y=center_y,
        notehead_type="filled",
    )


def make_association(
    notehead_id: int,
    *,
    staff_id: int = 1,
    status: str = "associated",
    explicit: str | None = None,
    confidence: float | None = 0.9,
) -> AccidentalAssociation:
    return AccidentalAssociation(
        notehead_id=notehead_id,
        staff_id=staff_id,
        status=status,
        explicit_accidental=explicit,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# A. Candidate extraction and classification
# ---------------------------------------------------------------------------

def test_load_templates_returns_font_and_geometric_banks() -> None:
    templates = load_accidental_templates()
    assert set(templates) == set(ACCIDENTAL_KINDS)
    for bank in templates.values():
        assert len(bank) == 2
        assert all(glyph.shape == (64, 64) for glyph in bank)
        assert all(np.count_nonzero(glyph) > 0 for glyph in bank)


def test_search_region_is_relative_to_staff_space() -> None:
    for staff_space in (6.0, 12.0, 16.0, 24.0):
        staff = make_staff(staff_space=staff_space)
        head = Notehead(
            notehead_id=1,
            staff_id=staff.staff_id,
            system_id=staff.system_id,
            measure_index=1,
            center_x=200.0,
            center_y=264.0,
            bbox=(189, 257, 211, 271),
            notehead_type="filled",
            confidence=0.9,
            source="fused",
        )
        left, top, right, bottom = accidental_search_region(head, staff)
        assert left == int(np.floor(200.0 - DEFAULT_CONFIG.accidental_search_left_u * staff_space))
        assert right <= head.bbox[0] - 2
        assert top == int(np.floor(264.0 - DEFAULT_CONFIG.accidental_search_vertical_u * staff_space))
        assert bottom == int(np.ceil(264.0 + DEFAULT_CONFIG.accidental_search_vertical_u * staff_space))


def test_search_region_clips_to_the_image() -> None:
    staff = make_staff()
    head = Notehead(
        notehead_id=1,
        staff_id=1,
        system_id=1,
        measure_index=1,
        center_x=5.0,
        center_y=4.0,
        bbox=(0, 0, 10, 8),
        notehead_type="filled",
        confidence=0.9,
        source="fused",
    )
    left, top, right, bottom = accidental_search_region(
        head, staff, image_shape=(340, 480)
    )
    assert left == 0
    assert top == 0
    assert 0 <= right < 480
    assert 0 <= bottom < 340


def test_search_region_rejects_non_positive_staff_space() -> None:
    staff = make_staff()
    head = Notehead(
        notehead_id=1,
        staff_id=1,
        system_id=1,
        measure_index=1,
        center_x=100.0,
        center_y=100.0,
        bbox=(90, 94, 110, 106),
        notehead_type="filled",
        confidence=0.9,
        source="fused",
    )
    staff.staff_space = 0.0
    with pytest.raises(ValueError):
        accidental_search_region(head, staff)


def test_clean_region_removes_a_full_width_line_and_keeps_the_glyph() -> None:
    image = make_blank_image(width=30, height=40)
    draw_accidental(image, 15, 22, 16.0, kind="sharp")
    region = np.where(image < 128, 255, 0).astype(np.uint8)
    region[3, :] = 255
    cleaned = clean_accidental_region(region, 16.0)
    assert np.count_nonzero(cleaned[3, :]) == 0
    assert np.count_nonzero(cleaned) > 0


def test_normalize_glyph_preserves_aspect_on_a_square_canvas() -> None:
    glyph = np.zeros((40, 14), dtype=np.uint8)
    glyph[4:36, 4:10] = 255
    normalized = normalize_accidental_glyph(glyph)
    assert normalized.shape == (64, 64)
    ys, xs = np.where(normalized > 0)
    assert (ys.max() - ys.min() + 1) > (xs.max() - xs.min() + 1)


@pytest.mark.parametrize("kind", ["sharp", "flat", "natural"])
def test_classify_each_symbol_from_an_independent_primitive(kind: str) -> None:
    templates = load_accidental_templates()
    image = make_blank_image(width=80, height=80)
    draw_accidental(image, 40, 40, 16.0, kind=kind)
    glyph = np.where(image < 128, 255, 0).astype(np.uint8)
    ys, xs = np.where(glyph > 0)
    component = glyph[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    classified, score, margin, scores, detail = classify_accidental_glyph(
        component, templates
    )
    assert classified == kind
    assert score >= DEFAULT_CONFIG.accidental_min_score
    assert margin >= DEFAULT_CONFIG.accidental_min_margin
    assert detail is None
    assert set(scores) == set(ACCIDENTAL_KINDS)


def test_low_confidence_mark_is_not_classified() -> None:
    templates = load_accidental_templates()
    mark = np.zeros((30, 8), dtype=np.uint8)
    mark[:, 3:5] = 255
    kind, score, _margin, _scores, detail = classify_accidental_glyph(
        mark, templates
    )
    assert kind is None
    assert score < DEFAULT_CONFIG.accidental_min_score
    assert detail is not None and "below" in detail


def test_near_tie_between_templates_is_not_classified() -> None:
    templates = load_accidental_templates()
    # A glyph that is a plausible flat *and* natural: the expected outcome
    # (no symbol) is authored here, not read back from the classifier.
    flat = normalize_accidental_glyph(templates["flat"][0])
    natural = normalize_accidental_glyph(templates["natural"][0])
    mark = np.maximum(flat, natural)
    kind, score, margin, _scores, detail = classify_accidental_glyph(
        mark, templates
    )
    assert kind is None
    assert score >= DEFAULT_CONFIG.accidental_min_score
    assert margin < DEFAULT_CONFIG.accidental_min_margin
    assert detail is not None and "leads by only" in detail


def test_blank_glyph_is_rejected() -> None:
    templates = load_accidental_templates()
    with pytest.raises(ValueError):
        classify_accidental_glyph(np.zeros((20, 20), dtype=np.uint8), templates)


@pytest.mark.parametrize("kind", ["sharp", "flat", "natural"])
def test_detects_each_symbol_at_normal_spacing(kind: str) -> None:
    detection, _staff, heads = detect_scene(kind, offset_u=1.6)
    assert len(detection.glyphs) == 1
    glyph = detection.glyphs[0]
    assert glyph.kind == kind
    assert glyph.status == "classified"
    assert glyph.confidence >= DEFAULT_CONFIG.accidental_min_score
    assert detection.associations[0].status == "associated"
    assert detection.associations[0].explicit_accidental == kind
    assert detection.associations[0].notehead_id == heads[0].notehead_id


@pytest.mark.parametrize("kind", ["sharp", "flat", "natural"])
def test_detects_each_symbol_at_tight_spacing(kind: str) -> None:
    detection, _staff, _heads = detect_scene(kind, offset_u=1.1)
    assert len(detection.glyphs) == 1
    assert detection.glyphs[0].kind == kind
    assert detection.associations[0].explicit_accidental == kind


@pytest.mark.parametrize("staff_space", [12.0, 16.0, 24.0])
def test_detects_sharp_across_staff_space_scales(staff_space: float) -> None:
    detection, _staff, _heads = detect_scene(
        "sharp", staff_space=staff_space, offset_u=1.1
    )
    assert len(detection.glyphs) == 1
    assert detection.glyphs[0].kind == "sharp"
    assert detection.associations[0].status == "associated"


@pytest.mark.parametrize(
    "clef, position",
    [("treble", "upper"), ("bass", "lower")],
)
def test_detects_on_treble_and_bass_staves(clef: str, position: str) -> None:
    detection, staff, _heads = detect_scene(
        "flat", clef=clef, position=position
    )
    assert staff.clef == clef
    assert detection.associations[0].explicit_accidental == "flat"


def test_no_accidental_yields_no_glyph() -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    binary, heads = make_scene(staff, [{"x": 200.0, "y": y}])
    detection = detect_accidentals(binary, heads, [staff])
    assert detection.glyphs == []
    assert detection.associations[0].status == "none"


def test_augmentation_dot_is_not_an_accidental() -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    binary, heads = make_scene(
        staff,
        [{"x": 200.0, "y": y}],
        [{"x": 200.0 - 1.1 * staff.staff_space, "y": y, "kind": "dot"}],
    )
    detection = detect_accidentals(binary, heads, [staff])
    assert detection.glyphs == []
    assert detection.associations[0].status == "none"


@pytest.mark.parametrize("rest_kind", ["quarter", "half", "whole"])
def test_rests_are_not_accidentals(rest_kind: str) -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    binary, heads = make_scene(
        staff,
        [{"x": 200.0, "y": y}],
        [{"x": 200.0 - 1.1 * staff.staff_space, "y": y, "kind": rest_kind}],
    )
    detection = detect_accidentals(binary, heads, [staff])
    assert detection.glyphs == []
    assert detection.associations[0].status == "none"


def test_ambiguous_glyph_is_reported_but_not_classified() -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    binary, heads = make_scene(
        staff,
        [{"x": 200.0, "y": y}],
        [{"x": 200.0 - 1.1 * staff.staff_space, "y": y, "kind": "cross"}],
    )
    detection = detect_accidentals(binary, heads, [staff])
    assert len(detection.glyphs) == 1
    glyph = detection.glyphs[0]
    assert glyph.kind is None
    assert glyph.status == "ambiguous"
    assert glyph.detail is not None
    association = detection.associations[0]
    assert association.status == "ambiguous"
    assert association.explicit_accidental is None


def test_shape_gates_reject_a_tiny_mark() -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    image = make_blank_image(width=480, height=340)
    draw_notehead(image, 200.0, y, staff_space=staff.staff_space)
    cv2.circle(
        image,
        (int(200.0 - 1.1 * staff.staff_space), int(y)),
        2,
        0,
        -1,
    )
    binary = np.where(image < 128, 255, 0).astype(np.uint8)
    head = Notehead(
        notehead_id=1,
        staff_id=1,
        system_id=1,
        measure_index=1,
        center_x=200.0,
        center_y=y,
        bbox=(189, int(y) - 7, 211, int(y) + 7),
        notehead_type="filled",
        confidence=0.9,
        source="fused",
    )
    detection = detect_accidentals(binary, [head], [staff])
    assert detection.glyphs == []


def test_glyph_boxes_are_in_page_coordinates() -> None:
    detection, _staff, _heads = detect_scene("sharp", offset_u=1.6)
    glyph = detection.glyphs[0]
    expected_center = 200.0 - 1.6 * 16.0
    assert abs(glyph.center_x - expected_center) <= 0.5 * 16.0
    assert glyph.bbox[0] < glyph.bbox[2]
    assert glyph.bbox[1] < glyph.bbox[3]
    assert detection.associations[0].bbox == glyph.bbox


# ---------------------------------------------------------------------------
# B. Association
# ---------------------------------------------------------------------------

def test_accidental_is_associated_with_the_head_immediately_right() -> None:
    detection, staff, heads = detect_scene("sharp", offset_u=1.3)
    association = detection.associations[0]
    assert association.notehead_id == heads[0].notehead_id
    assert association.staff_id == staff.staff_id
    assert association.status == "associated"
    assert association.explicit_accidental == "sharp"
    assert association.candidate_count == 1
    assert association.confidence is not None
    assert association.margin is not None


def test_multiple_notes_close_together_keep_their_own_accidentals() -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    binary, heads = make_scene(
        staff,
        [{"x": 180.0, "y": y}, {"x": 212.0, "y": y}],
        [
            {"x": 180.0 - 1.1 * staff.staff_space, "y": y, "kind": "sharp"},
            {"x": 212.0 - 1.1 * staff.staff_space, "y": y, "kind": "flat"},
        ],
    )
    detection = detect_accidentals(binary, heads, [staff])
    by_id = {row.notehead_id: row for row in detection.associations}
    assert by_id[heads[0].notehead_id].explicit_accidental == "sharp"
    assert by_id[heads[1].notehead_id].explicit_accidental == "flat"
    assert all(row.status == "associated" for row in detection.associations)


def test_multiple_accidentals_in_one_measure_are_all_associated() -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    positions = [160.0, 200.0, 240.0]
    kinds = ["sharp", "flat", "natural"]
    binary, heads = make_scene(
        staff,
        [{"x": x, "y": y} for x in positions],
        [
            {"x": x - 1.1 * staff.staff_space, "y": y, "kind": kind}
            for x, kind in zip(positions, kinds)
        ],
    )
    detection = detect_accidentals(binary, heads, [staff])
    by_id = {row.notehead_id: row for row in detection.associations}
    assert [by_id[head.notehead_id].explicit_accidental for head in heads] == kinds
    assert len(detection.glyphs) == 3


def test_chord_accidental_goes_to_the_aligned_note_only() -> None:
    staff = make_staff()
    upper_y = staff.bottom - 3.0 * staff.staff_space
    lower_y = staff.bottom - 2.0 * staff.staff_space
    binary, heads = make_scene(
        staff,
        [{"x": 200.0, "y": upper_y}, {"x": 200.0, "y": lower_y}],
        [{"x": 200.0 - 1.1 * staff.staff_space, "y": lower_y, "kind": "flat"}],
    )
    detection = detect_accidentals(binary, heads, [staff])
    by_id = {row.notehead_id: row for row in detection.associations}
    assert by_id[heads[0].notehead_id].status == "none"
    assert by_id[heads[1].notehead_id].status == "associated"
    assert by_id[heads[1].notehead_id].explicit_accidental == "flat"


def test_ambiguous_chord_association_is_explicit() -> None:
    staff = make_staff()
    upper_y = staff.bottom - 3.0 * staff.staff_space
    lower_y = staff.bottom - 2.0 * staff.staff_space
    # The flat glyph's measured centre sits midway between the two heads.
    glyph_y = (upper_y + lower_y) / 2.0 + 1.5
    binary, heads = make_scene(
        staff,
        [{"x": 200.0, "y": upper_y}, {"x": 200.0, "y": lower_y}],
        [{"x": 200.0 - 1.1 * staff.staff_space, "y": glyph_y, "kind": "flat"}],
    )
    detection = detect_accidentals(binary, heads, [staff])
    assert len(detection.associations) == 2
    for association in detection.associations:
        assert association.status == "ambiguous"
        assert association.explicit_accidental is None
        assert association.detail is not None


def test_accidental_is_not_assigned_to_an_unrelated_note() -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    binary, heads = make_scene(
        staff,
        [{"x": 200.0, "y": y}, {"x": 320.0, "y": y}],
        [{"x": 200.0 - 1.1 * staff.staff_space, "y": y, "kind": "sharp"}],
    )
    detection = detect_accidentals(binary, heads, [staff])
    by_id = {row.notehead_id: row for row in detection.associations}
    assert by_id[heads[0].notehead_id].explicit_accidental == "sharp"
    assert by_id[heads[1].notehead_id].status == "none"


def test_accidental_is_not_assigned_to_a_head_on_another_staff() -> None:
    upper = make_staff(staff_id=1, system_id=1, position="upper")
    lower = make_staff(
        staff_id=2,
        system_id=1,
        position="lower",
        bottom=400.0,
    )
    y = upper.bottom - 2.0 * upper.staff_space
    binary, heads = make_scene(
        upper,
        [{"x": 200.0, "y": y}],
        [{"x": 200.0 - 1.1 * upper.staff_space, "y": y, "kind": "sharp"}],
        height=440,
    )
    lower_head = Notehead(
        notehead_id=2,
        staff_id=2,
        system_id=1,
        measure_index=1,
        center_x=200.0,
        center_y=lower.bottom - 2.0 * lower.staff_space,
        bbox=(189, int(lower.bottom - 2.0 * lower.staff_space) - 7, 211, int(lower.bottom - 2.0 * lower.staff_space) + 7),
        notehead_type="filled",
        confidence=0.9,
        source="fused",
    )
    detection = detect_accidentals(binary, heads + [lower_head], [upper, lower])
    by_id = {row.notehead_id: row for row in detection.associations}
    assert by_id[1].explicit_accidental == "sharp"
    assert by_id[2].status == "none"


def test_false_positive_notehead_does_not_steal_the_glyph() -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    binary, heads = make_scene(
        staff,
        [{"x": 200.0, "y": y}],
        [{"x": 200.0 - 1.1 * staff.staff_space, "y": y, "kind": "sharp"}],
    )
    # Simulate a Phase 04 false positive whose template window covers the
    # right-hand part of the accidental glyph and whose centre is nearer to it.
    false_head = Notehead(
        notehead_id=99,
        staff_id=staff.staff_id,
        system_id=staff.system_id,
        measure_index=1,
        center_x=200.0 - 1.1 * staff.staff_space + 8.0,
        center_y=y,
        bbox=(180, int(y) - 8, 196, int(y) + 8),
        notehead_type="filled",
        confidence=0.4,
        source="template",
    )
    detection = detect_accidentals(binary, heads + [false_head], [staff])
    by_id = {row.notehead_id: row for row in detection.associations}
    assert by_id[heads[0].notehead_id].status == "associated"
    assert by_id[heads[0].notehead_id].explicit_accidental == "sharp"
    assert by_id[99].status == "none"


def test_detection_preserves_notehead_page_positions() -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    binary, heads = make_scene(
        staff,
        [{"x": 200.0, "y": y}],
        [{"x": 200.0 - 1.1 * staff.staff_space, "y": y, "kind": "natural"}],
    )
    before = [(head.center_x, head.center_y, head.bbox) for head in heads]
    detect_accidentals(binary, heads, [staff])
    after = [(head.center_x, head.center_y, head.bbox) for head in heads]
    assert before == after


def test_association_statuses_use_the_documented_vocabulary() -> None:
    detection, _staff, _heads = detect_scene("sharp")
    for association in detection.associations:
        assert association.status in ASSOCIATION_STATUSES
        assert isinstance(association.to_dict(), dict)


def test_one_association_per_notehead_in_input_order() -> None:
    detection, _staff, heads = detect_scene("flat")
    assert [row.notehead_id for row in detection.associations] == [
        head.notehead_id for head in heads
    ]


def test_empty_notehead_list_returns_empty_result() -> None:
    detection = detect_accidentals(
        np.zeros((40, 40), dtype=np.uint8), [], [make_staff()]
    )
    assert detection.glyphs == []
    assert detection.associations == []


# ---------------------------------------------------------------------------
# C. Measure-scoped accidental state
# ---------------------------------------------------------------------------

def test_sharp_persists_for_later_notes_of_the_same_letter() -> None:
    rows = [
        make_pitch_result(notehead_id=1, letter="F", center_x=100.0),
        make_pitch_result(notehead_id=2, letter="F", center_x=120.0),
        make_pitch_result(notehead_id=3, letter="G", center_x=140.0),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, explicit="sharp")]
    )
    assert [row.pitch for row in sounding] == ["F#4", "F#4", "G4"]
    assert [row.accidental_status for row in sounding] == [
        "explicit",
        "inherited",
        "none",
    ]


def test_flat_persists_for_later_notes_of_the_same_letter() -> None:
    rows = [
        make_pitch_result(notehead_id=1, letter="B", octave=3, center_x=100.0),
        make_pitch_result(notehead_id=2, letter="B", octave=3, center_x=120.0),
        make_pitch_result(notehead_id=3, letter="C", octave=4, center_x=140.0),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, explicit="flat")]
    )
    assert [row.pitch for row in sounding] == ["Bb3", "Bb3", "C4"]
    assert [row.effective_accidental for row in sounding] == [
        "flat",
        "flat",
        None,
    ]


def test_natural_cancels_a_previous_sharp() -> None:
    rows = [
        make_pitch_result(notehead_id=1, center_x=100.0),
        make_pitch_result(notehead_id=2, center_x=120.0),
        make_pitch_result(notehead_id=3, center_x=140.0),
    ]
    sounding = apply_accidental_state(
        rows,
        [
            make_association(1, explicit="sharp"),
            make_association(2, explicit="natural"),
        ],
    )
    assert [row.pitch for row in sounding] == ["F#4", "F4", "F4"]
    assert [row.effective_accidental for row in sounding] == [
        "sharp",
        "natural",
        "natural",
    ]


def test_natural_cancels_a_previous_flat() -> None:
    rows = [
        make_pitch_result(notehead_id=1, letter="B", octave=3, center_x=100.0),
        make_pitch_result(notehead_id=2, letter="B", octave=3, center_x=120.0),
        make_pitch_result(notehead_id=3, letter="B", octave=3, center_x=140.0),
    ]
    sounding = apply_accidental_state(
        rows,
        [
            make_association(1, explicit="flat"),
            make_association(2, explicit="natural"),
        ],
    )
    assert [row.pitch for row in sounding] == ["Bb3", "B3", "B3"]


def test_accidental_state_applies_across_octaves() -> None:
    rows = [
        make_pitch_result(notehead_id=1, letter="F", octave=3, center_x=100.0),
        make_pitch_result(notehead_id=2, letter="F", octave=4, center_x=120.0),
        make_pitch_result(notehead_id=3, letter="F", octave=5, center_x=140.0),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, explicit="sharp")]
    )
    assert [row.pitch for row in sounding] == ["F#3", "F#4", "F#5"]
    assert [row.accidental_status for row in sounding] == [
        "explicit",
        "inherited",
        "inherited",
    ]


def test_state_resets_at_a_barline() -> None:
    rows = [
        make_pitch_result(notehead_id=1, measure_index=1, center_x=100.0),
        make_pitch_result(notehead_id=2, measure_index=1, center_x=120.0),
        make_pitch_result(notehead_id=3, measure_index=2, center_x=100.0),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, explicit="sharp")]
    )
    assert [row.pitch for row in sounding] == ["F#4", "F#4", "F4"]
    assert sounding[2].accidental_status == "none"


def test_staves_have_independent_state() -> None:
    rows = [
        make_pitch_result(notehead_id=1, staff_id=1, center_x=100.0),
        make_pitch_result(notehead_id=2, staff_id=2, center_x=110.0),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, staff_id=1, explicit="sharp")]
    )
    assert sounding[0].pitch == "F#4"
    assert sounding[1].pitch == "F4"
    assert sounding[1].effective_accidental is None


def test_different_systems_do_not_leak_state() -> None:
    rows = [
        make_pitch_result(
            notehead_id=1, staff_id=1, system_id=1, center_x=100.0
        ),
        make_pitch_result(
            notehead_id=2, staff_id=3, system_id=2, center_x=110.0
        ),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, staff_id=1, explicit="sharp")]
    )
    assert sounding[0].pitch == "F#4"
    assert sounding[1].pitch == "F4"
    assert sounding[1].accidental_status == "none"


def test_notes_without_an_explicit_accidental_inherit_the_active_state() -> None:
    rows = [
        make_pitch_result(notehead_id=1, center_x=100.0),
        make_pitch_result(notehead_id=2, center_x=120.0),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, explicit="flat")]
    )
    inherited = sounding[1]
    assert inherited.explicit_accidental is None
    assert inherited.effective_accidental == "flat"
    assert inherited.accidental_status == "inherited"
    assert inherited.pitch == "Fb4"


def test_notes_without_any_active_accidental_keep_their_natural_pitch() -> None:
    rows = [make_pitch_result(notehead_id=1)]
    sounding = apply_accidental_state(rows, [])
    assert sounding[0].pitch == "F4"
    assert sounding[0].midi == 65
    assert sounding[0].effective_accidental is None
    assert sounding[0].accidental_status == "none"
    assert sounding[0].natural_pitch == "F4"
    assert sounding[0].natural_midi == 65


def test_explicit_and_effective_accidentals_remain_distinguishable() -> None:
    rows = [
        make_pitch_result(notehead_id=1, center_x=100.0),
        make_pitch_result(notehead_id=2, center_x=120.0),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, explicit="sharp")]
    )
    assert sounding[0].explicit_accidental == "sharp"
    assert sounding[0].effective_accidental == "sharp"
    assert sounding[1].explicit_accidental is None
    assert sounding[1].effective_accidental == "sharp"
    assert sounding[0].natural_pitch == "F4"
    assert sounding[1].natural_pitch == "F4"


def test_natural_keeps_midi_and_pitch_unchanged() -> None:
    rows = [make_pitch_result(notehead_id=1)]
    sounding = apply_accidental_state(
        rows, [make_association(1, explicit="natural")]
    )
    assert sounding[0].pitch == "F4"
    assert sounding[0].midi == 65
    assert sounding[0].effective_accidental == "natural"
    assert sounding[0].accidental_status == "explicit"


def test_sharp_and_flat_shift_midi_by_one_semitone() -> None:
    sharp = apply_accidental_state(
        [make_pitch_result(notehead_id=1)],
        [make_association(1, explicit="sharp")],
    )[0]
    flat = apply_accidental_state(
        [make_pitch_result(notehead_id=1)],
        [make_association(1, explicit="flat")],
    )[0]
    natural_result = apply_accidental_state([make_pitch_result(notehead_id=1)], [])[0]
    assert sharp.midi == natural_result.midi + 1
    assert flat.midi == natural_result.midi - 1
    assert (sharp.pitch, flat.pitch) == ("F#4", "Fb4")


def test_simultaneous_chord_octave_duplicate_inherits_the_same_accidental() -> None:
    rows = [
        make_pitch_result(
            notehead_id=1, letter="F", octave=5, center_x=100.0, center_y=80.0
        ),
        make_pitch_result(
            notehead_id=2, letter="F", octave=4, center_x=100.0, center_y=90.0
        ),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(2, explicit="sharp")]
    )
    assert [row.pitch for row in sounding] == ["F#5", "F#4"]
    assert sounding[0].accidental_status == "inherited"
    assert sounding[1].accidental_status == "explicit"


def test_a_later_accidental_does_not_change_an_earlier_note() -> None:
    rows = [
        make_pitch_result(notehead_id=1, center_x=100.0),
        make_pitch_result(notehead_id=2, center_x=140.0),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(2, explicit="sharp")]
    )
    assert sounding[0].pitch == "F4"
    assert sounding[0].accidental_status == "none"
    assert sounding[1].pitch == "F#4"


def test_unresolved_and_not_identified_rows_keep_their_status() -> None:
    rows = [
        make_pitch_result(
            notehead_id=1, center_x=100.0, status="unresolved"
        ),
        make_pitch_result(
            notehead_id=2, center_x=120.0, status="invalid_geometry"
        ),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, explicit="sharp")]
    )
    assert sounding[0].accidental_status == "unresolved_pitch"
    assert sounding[0].explicit_accidental == "sharp"
    assert sounding[0].effective_accidental is None
    assert sounding[0].pitch is None
    assert sounding[1].accidental_status == "not_identified"
    assert sounding[1].pitch is None


def test_input_results_are_not_mutated() -> None:
    row = make_pitch_result(notehead_id=1)
    original_pitch = row.pitch
    original_midi = row.midi
    original_accidental = row.accidental
    apply_accidental_state([row], [make_association(1, explicit="sharp")])
    assert row.pitch == original_pitch
    assert row.midi == original_midi
    assert row.accidental == original_accidental


def test_output_preserves_input_order() -> None:
    rows = [
        make_pitch_result(notehead_id=3, staff_id=2, letter="G", center_x=120.0),
        make_pitch_result(notehead_id=1, staff_id=1, letter="F", center_x=100.0),
        make_pitch_result(notehead_id=2, staff_id=1, letter="F", center_x=110.0),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, explicit="sharp")]
    )
    assert [row.notehead_id for row in sounding] == [3, 1, 2]


def test_out_of_range_midi_raises() -> None:
    row = make_pitch_result(
        notehead_id=1, letter="C", octave=-1, midi=0
    )
    with pytest.raises(ValueError):
        apply_accidental_state([row], [make_association(1, explicit="flat")])


def test_sounding_pitch_formats_all_symbols() -> None:
    assert sounding_pitch("F", 4, "sharp") == "F#4"
    assert sounding_pitch("F", 4, "flat") == "Fb4"
    assert sounding_pitch("F", 4, "natural") == "F4"
    assert sounding_pitch("F", 4, None) == "F4"
    with pytest.raises(ValueError):
        sounding_pitch("F", 4, "double-sharp")


def test_symbol_and_semitone_tables_are_consistent() -> None:
    assert set(ACCIDENTAL_SYMBOLS) == set(ACCIDENTAL_KINDS)
    assert SEMITONE_OFFSETS == {"sharp": 1, "flat": -1, "natural": 0}


# ---------------------------------------------------------------------------
# D. Fixture, regression and real-sample smoke checks
# ---------------------------------------------------------------------------

def run_accidental_fixture(systems: int = 1) -> tuple[dict, object, list[PitchResult]]:
    image, metadata = make_accidental_score(staff_space=16, systems=systems)
    binary = binarize_image(image)
    page = detect_clefs(binary, detect_staff_geometry(binary))
    heads = detect_noteheads(binary, page)
    staves = list(page.iter_staves())
    pitches = identify_pitches(heads, staves)
    detection = detect_accidentals(binary, heads, staves)
    sounding = apply_accidental_state(pitches, detection.associations)
    return metadata, detection, sounding


def match_expected_note(
    metadata_note: dict, sounding: list[PitchResult], staff_space: float
) -> PitchResult:
    tolerance = 0.5 * staff_space
    candidates = [
        row
        for row in sounding
        if abs(row.center_x - metadata_note["x"]) <= tolerance
        and abs(row.center_y - metadata_note["y"]) <= tolerance
    ]
    assert candidates, f"no detected result near {metadata_note}"
    return min(
        candidates,
        key=lambda row: (row.center_x - metadata_note["x"]) ** 2
        + (row.center_y - metadata_note["y"]) ** 2,
    )


def test_hand_authored_fixture_matches_every_expected_note() -> None:
    metadata, _detection, sounding = run_accidental_fixture(systems=1)
    for note in metadata["notes"]:
        result = match_expected_note(note, sounding, metadata["staff_space"])
        assert result.natural_pitch == note["natural_pitch"], note
        assert result.explicit_accidental == note["explicit_accidental"], note
        assert result.effective_accidental == note["effective_accidental"], note
        assert result.pitch == note["sounding_pitch"], note
        assert result.measure_index == note["measure_index"], note


def test_two_system_fixture_matches_and_does_not_leak_state() -> None:
    metadata, detection, sounding = run_accidental_fixture(systems=2)
    assert metadata["systems"] == 2
    for note in metadata["notes"]:
        result = match_expected_note(note, sounding, metadata["staff_space"])
        assert result.pitch == note["sounding_pitch"], note
        assert result.effective_accidental == note["effective_accidental"], note
    # Each system repeats the same six explicit symbols independently.
    assert len(detection.glyphs) == 12
    assert sum(1 for glyph in detection.glyphs if glyph.kind == "sharp") == 6
    assert sum(1 for glyph in detection.glyphs if glyph.kind == "flat") == 4
    assert sum(1 for glyph in detection.glyphs if glyph.kind == "natural") == 2


def test_fixture_decorations_are_not_classified_as_accidentals() -> None:
    metadata, detection, _sounding = run_accidental_fixture(systems=1)
    assert metadata["decorations"]
    for glyph in detection.glyphs:
        assert glyph.kind in ACCIDENTAL_KINDS
    # The dot/rest sit far to the right of the last note, outside every
    # search window, so no glyph box may reach them.
    for decoration in metadata["decorations"]:
        for glyph in detection.glyphs:
            assert not (
                glyph.bbox[0] <= decoration["x"] <= glyph.bbox[2]
                and glyph.bbox[1] <= decoration["y"] <= glyph.bbox[3]
            )


def test_no_accidental_fixture_leaves_natural_pitches_unchanged() -> None:
    image, _truth = make_notehead_score(staff_space=16, systems=1)
    binary = binarize_image(image)
    page = detect_clefs(binary, detect_staff_geometry(binary))
    heads = detect_noteheads(binary, page)
    staves = list(page.iter_staves())
    pitches = identify_pitches(heads, staves)
    detection = detect_accidentals(binary, heads, staves)
    sounding = apply_accidental_state(pitches, detection.associations)

    before = {row.notehead_id: (row.pitch, row.midi) for row in pitches}
    after = {row.notehead_id: (row.pitch, row.midi) for row in sounding}
    assert before == after
    assert all(row.effective_accidental is None for row in sounding)
    assert all(
        row.status != "associated" for row in detection.associations
    )


def test_empty_association_list_preserves_phase_05_results() -> None:
    rows = [
        make_pitch_result(notehead_id=1, letter="C", octave=4),
        make_pitch_result(notehead_id=2, letter="G", octave=2),
    ]
    sounding = apply_accidental_state(rows, [])
    assert [(row.pitch, row.midi) for row in sounding] == [
        ("C4", 60),
        ("G2", 43),
    ]
    assert all(row.accidental is None for row in sounding)
    assert all(row.natural_pitch == row.pitch for row in sounding)


def test_summary_counts_glyphs_associations_and_inheritance() -> None:
    detection = AccidentalDetectionResult(
        glyphs=[
            AccidentalGlyph(
                bbox=(10, 10, 18, 30),
                staff_id=1,
                kind="sharp",
                status="classified",
                confidence=0.9,
                margin=0.3,
                scores={"sharp": 0.9},
            ),
            AccidentalGlyph(
                bbox=(40, 10, 48, 30),
                staff_id=1,
                kind=None,
                status="ambiguous",
                confidence=0.3,
                margin=0.02,
            ),
        ],
        associations=[
            make_association(1, explicit="sharp"),
            make_association(2, status="ambiguous"),
            make_association(3, status="none"),
        ],
    )
    rows = [
        make_pitch_result(notehead_id=1, center_x=100.0),
        make_pitch_result(notehead_id=2, center_x=120.0),
    ]
    sounding = apply_accidental_state(
        rows, [make_association(1, explicit="sharp")]
    )
    summary = accidental_summary(detection, sounding)
    assert summary["glyph_candidates"] == 2
    assert summary["classified"] == 1
    assert summary["uncertain"] == 1
    assert summary["by_kind"] == {"sharp": 1, "flat": 0, "natural": 0}
    assert summary["associations"] == 3
    assert summary["by_association_status"]["associated"] == 1
    assert summary["by_association_status"]["ambiguous"] == 1
    assert summary["by_association_status"]["none"] == 1
    assert summary["sounding_changed"] == 2
    assert summary["inherited_notes"] == 1


def test_json_serialization_keeps_all_public_fields() -> None:
    glyph = AccidentalGlyph(
        bbox=(10, 10, 18, 30),
        staff_id=1,
        kind="flat",
        status="classified",
        confidence=0.87654,
        margin=0.12345,
        scores={"flat": 0.87654},
        detail=None,
    )
    association = AccidentalAssociation(
        notehead_id=7,
        staff_id=1,
        status="associated",
        explicit_accidental="flat",
        confidence=0.87654,
        margin=0.12345,
        bbox=(10, 10, 18, 30),
        candidate_count=1,
    )
    detection = AccidentalDetectionResult(
        glyphs=[glyph], associations=[association]
    )
    payload = detection.to_dict()
    assert payload["glyphs"][0]["bbox"] == [10, 10, 18, 30]
    assert payload["glyphs"][0]["confidence"] == 0.877
    assert payload["associations"][0]["explicit_accidental"] == "flat"
    assert payload["associations"][0]["candidate_count"] == 1
    assert accidental_table([association]) == [association.to_dict()]


def test_extract_glyphs_without_notehead_context_still_works() -> None:
    staff = make_staff()
    y = staff.bottom - 2.0 * staff.staff_space
    binary, heads = make_scene(
        staff,
        [{"x": 200.0, "y": y}],
        [{"x": 200.0 - 1.1 * staff.staff_space, "y": y, "kind": "sharp"}],
    )
    glyphs = extract_accidental_glyphs(binary, heads[0], staff)
    assert len(glyphs) == 1
    assert glyphs[0].kind == "sharp"


def test_detect_accidentals_rejects_a_staff_mismatch_for_extraction() -> None:
    staff = make_staff(staff_id=2)
    head = Notehead(
        notehead_id=1,
        staff_id=1,
        system_id=1,
        measure_index=1,
        center_x=100.0,
        center_y=100.0,
        bbox=(90, 94, 110, 106),
        notehead_type="filled",
        confidence=0.9,
        source="fused",
    )
    with pytest.raises(ValueError):
        extract_accidental_glyphs(
            np.zeros((340, 480), dtype=np.uint8), head, staff
        )


def test_real_sample_smoke() -> None:
    preprocessed = preprocess_image(SAMPLE_IMAGE)
    binary = preprocessed["binary"]
    page = detect_clefs(binary, detect_staff_geometry(binary))
    heads = detect_noteheads(binary, page)
    staves = list(page.iter_staves())
    pitches = identify_pitches(heads, staves)
    detection = detect_accidentals(binary, heads, staves)
    sounding = apply_accidental_state(pitches, detection.associations)
    summary = accidental_summary(detection, sounding)

    height, width = binary.shape
    assert len(detection.associations) == len(heads)
    assert len(sounding) == len(pitches)
    assert all(row.status in ASSOCIATION_STATUSES for row in detection.associations)
    for glyph in detection.glyphs:
        assert 0 <= glyph.bbox[0] <= glyph.bbox[2] < width
        assert 0 <= glyph.bbox[1] <= glyph.bbox[3] < height
    for row in sounding:
        if row.status == "identified":
            assert row.natural_pitch == row.pitch or row.effective_accidental in (
                "sharp",
                "flat",
            )
    # The sample contains at least one inline sharp and other accidental-like
    # marks; at least one candidate must be classified and associated.
    assert summary["glyph_candidates"] >= 1
    assert summary["classified"] >= 1
    assert summary["by_association_status"]["associated"] >= 1
