"""Tests for Phase 07 note-name annotation.

Expected labels and positions are authored directly from the model fields and
the synthetic fixture geometry. They are never produced by the annotator
itself. Dense-passage checks assert non-overlap and determinism, not a
particular stagger, so the placement algorithm can be improved without
rewriting the expected musical output.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import src.annotator as annotator_module
from src.accidental_detector import (
    AccidentalAssociation,
    AccidentalDetectionResult,
    apply_accidental_state,
)
from src.annotator import (
    ACCIDENTAL_LABELS,
    PLACEMENT_STATUSES,
    AnnotationPlacement,
    annotate_notes,
    annotation_summary,
    annotation_table,
    format_pitch_label,
    plan_annotations,
    save_annotated_image,
    save_annotation_debug,
)
from src.config import DEFAULT_CONFIG, DetectionConfig
from src.models import Notehead, PitchResult, StaffGeometry
from tests.fixtures import make_blank_image, notehead_bbox

U = 16.0
WIDTH = 420
HEIGHT = 260


# ---------------------------------------------------------------------------
# Independent synthetic helpers
# ---------------------------------------------------------------------------

def make_staff(
    *,
    staff_id: int = 1,
    system_id: int = 1,
    position: str = "upper",
    clef: str = "treble",
    staff_space: float = U,
    top: float = 60.0,
    left: int = 20,
    right: int = 400,
) -> StaffGeometry:
    y_values = [float(top + index * staff_space) for index in range(5)]
    return StaffGeometry(
        staff_id=staff_id,
        system_id=system_id,
        position=position,
        staff_space=float(staff_space),
        line_y=y_values,
        bbox=(left, int(round(y_values[0])), right, int(round(y_values[-1]))),
        clef=clef,
    )


def make_result(
    notehead_id: int = 1,
    *,
    x: float = 200.0,
    y: float = 92.0,
    step: str | None = "C",
    octave: int | None = 4,
    status: str = "identified",
    pitch: str | None = None,
    midi: int | None = None,
    accidental: str | None = None,
    explicit_accidental: str | None = None,
    effective_accidental: str | None = None,
    natural_pitch: str | None = None,
    staff_id: int = 1,
    system_id: int = 1,
    measure_index: int | None = 1,
    clef: str | None = "treble",
    notehead_type: str = "filled",
) -> PitchResult:
    if status == "identified":
        if pitch is None and step is not None and octave is not None:
            pitch = f"{step}{octave}"
        if midi is None and step in {"C", "D", "E", "F", "G", "A", "B"}:
            semitones = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
            midi = 12 * (int(octave) + 1) + semitones[step]
    return PitchResult(
        notehead_id=notehead_id,
        staff_id=staff_id,
        system_id=system_id,
        status=status,
        step=step,
        octave=octave,
        pitch=pitch,
        midi=midi,
        accidental=accidental,
        explicit_accidental=explicit_accidental,
        effective_accidental=effective_accidental,
        natural_pitch=natural_pitch,
        center_x=float(x),
        center_y=float(y),
        measure_index=measure_index,
        clef=clef,
        notehead_type=notehead_type,
    )


def make_notehead(
    notehead_id: int = 1,
    *,
    x: float = 200.0,
    y: float = 92.0,
    staff_id: int = 1,
    system_id: int = 1,
    staff_space: float = U,
) -> Notehead:
    return Notehead(
        notehead_id=notehead_id,
        staff_id=staff_id,
        system_id=system_id,
        measure_index=1,
        center_x=float(x),
        center_y=float(y),
        bbox=notehead_bbox(x, y, staff_space=staff_space),
        notehead_type="filled",
        confidence=0.9,
        source="fused",
    )


def intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return width > 0 and height > 0


def assert_inside(placement: AnnotationPlacement, width: int, height: int) -> None:
    left, top, right, bottom = placement.bbox
    assert 0 <= left < right <= width
    assert 0 <= top < bottom <= height


def changed_pixels(image: np.ndarray, placement: AnnotationPlacement) -> int:
    left, top, right, bottom = placement.bbox
    patch = image[top:bottom, left:right]
    if image.ndim == 3:
        dark = np.all(patch < 200, axis=2)
    else:
        dark = patch < 200
    return int(np.count_nonzero(dark))


# ---------------------------------------------------------------------------
# Basic rendering
# ---------------------------------------------------------------------------

def test_single_c4_label_dimensions_and_input_preservation() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    before = image.copy()
    result = make_result()
    placements = plan_annotations(image, [result], staff_space=U)
    annotated = annotate_notes(image, [result], staff_space=U)

    assert len(placements) == 1
    assert placements[0].label == "C4"
    assert placements[0].status in PLACEMENT_STATUSES
    assert annotated.shape == image.shape
    assert annotated.dtype == np.uint8
    assert np.array_equal(image, before)
    assert changed_pixels(annotated, placements[0]) > 0


def test_multiple_notes_treble_and_bass() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    treble = make_result(1, x=160, y=92, step="C", octave=4, clef="treble")
    bass = make_result(
        2, x=300, y=200, step="G", octave=2, clef="bass", staff_id=2
    )
    staffs = [
        make_staff(staff_id=1, clef="treble", top=60),
        make_staff(
            staff_id=2,
            clef="bass",
            top=168,
            position="lower",
        ),
    ]
    annotated = annotate_notes(
        image, [treble, bass], staff_geometries=staffs
    )
    placements = plan_annotations(
        image, [treble, bass], staff_geometries=staffs
    )
    assert [row.label for row in placements] == ["C4", "G2"]
    assert annotated.shape == image.shape
    for row in placements:
        assert_inside(row, WIDTH, HEIGHT)


def test_bgr_and_grayscale_channels_are_preserved() -> None:
    gray = make_blank_image(WIDTH, HEIGHT)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    result = make_result(x=200, y=92)

    gray_out = annotate_notes(gray, [result], staff_space=U)
    bgr_out = annotate_notes(bgr, [result], staff_space=U)

    assert gray_out.ndim == 2
    assert bgr_out.ndim == 3 and bgr_out.shape[2] == 3
    assert gray_out.shape == gray.shape
    assert bgr_out.shape == bgr.shape
    assert np.array_equal(gray, make_blank_image(WIDTH, HEIGHT))
    assert np.array_equal(bgr, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))


def test_bgra_channels_are_preserved() -> None:
    gray = make_blank_image(WIDTH, HEIGHT)
    bgra = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
    bgra[:, :, 3] = 255
    before = bgra.copy()
    result = make_result(x=200, y=92)

    output = annotate_notes(bgra, [result], staff_space=U)

    assert output.ndim == 3 and output.shape[2] == 4
    assert output.shape == bgra.shape
    assert np.array_equal(bgra, before)
    assert np.all(output[:, :, 3] == 255)


def test_empty_result_returns_an_unchanged_copy_without_geometry() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    output = annotate_notes(image, [])
    assert np.array_equal(output, image)
    assert output is not image
    assert plan_annotations(image, []) == []


# ---------------------------------------------------------------------------
# Label text and accidentals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (make_result(1, step="C", octave=4, pitch="C4"), "C4"),
        (
            make_result(
                1,
                step="F",
                octave=4,
                pitch="F#4",
                effective_accidental="sharp",
            ),
            "F\u266f4",
        ),
        (
            make_result(
                1, step="B", octave=3, pitch="Bb3", effective_accidental="flat"
            ),
            "B\u266d3",
        ),
        (
            make_result(
                1,
                step="C",
                octave=5,
                pitch="C5",
                effective_accidental="natural",
            ),
            "C5",
        ),
        (
            make_result(1, step="F", octave=4, pitch="F4", accidental="sharp"),
            "F\u266f4",
        ),
        (make_result(1, step="B", octave=3, pitch="Bb3"), "B\u266d3"),
        (make_result(1, step="C", octave=4, pitch="C#4"), "C\u266f4"),
    ],
)
def test_label_formatting(result: PitchResult, expected: str) -> None:
    assert format_pitch_label(result) == expected


def test_effective_accidental_wins_over_stale_legacy_symbol() -> None:
    result = make_result(
        1,
        step="F",
        octave=4,
        pitch="F#4",
        accidental="sharp",
        effective_accidental="natural",
        natural_pitch="F4",
    )
    assert format_pitch_label(result) == "F4"


def test_phase_06_association_is_used_when_state_was_not_applied() -> None:
    result = make_result(1, step="F", octave=4, pitch="F4")
    association = AccidentalAssociation(
        notehead_id=1,
        staff_id=1,
        status="associated",
        explicit_accidental="sharp",
    )
    detection = AccidentalDetectionResult(associations=[association])
    assert format_pitch_label(result, "sharp") == "F\u266f4"
    placements = plan_annotations(
        make_blank_image(WIDTH, HEIGHT),
        [result],
        detection,
        staff_space=U,
    )
    assert [row.label for row in placements] == ["F\u266f4"]


def test_ambiguous_association_does_not_change_the_label() -> None:
    result = make_result(1, step="F", octave=4, pitch="F4")
    association = AccidentalAssociation(
        notehead_id=1,
        staff_id=1,
        status="ambiguous",
        explicit_accidental="sharp",
    )
    detection = AccidentalDetectionResult(associations=[association])
    assert format_pitch_label(result, None) == "F4"
    placements = plan_annotations(
        make_blank_image(WIDTH, HEIGHT), [result], detection, staff_space=U
    )
    assert placements[0].label == "F4"


def test_accidental_state_is_not_applied_twice() -> None:
    natural = make_result(
        1,
        step="F",
        octave=4,
        pitch="F4",
        natural_pitch="F4",
        measure_index=1,
    )
    association = AccidentalAssociation(
        notehead_id=1,
        staff_id=1,
        status="associated",
        explicit_accidental="sharp",
    )
    sounding = apply_accidental_state([natural], [association])
    assert sounding[0].pitch == "F#4"
    assert sounding[0].effective_accidental == "sharp"
    assert sounding[0].midi == 66
    before = sounding[0].to_dict()

    placements = plan_annotations(
        make_blank_image(WIDTH, HEIGHT),
        sounding,
        [association],
        staff_space=U,
    )
    assert placements[0].label == "F\u266f4"
    assert sounding[0].to_dict() == before
    assert sounding[0].midi == 66
    assert natural.pitch == "F4" and natural.midi == 65


def test_unknown_accidental_raises_a_meaningful_error() -> None:
    result = make_result(
        1, step="C", octave=4, pitch="C4", effective_accidental="double-sharp"
    )
    with pytest.raises(ValueError, match="unknown accidental"):
        format_pitch_label(result)


def test_natural_symbol_is_omitted_but_sharp_and_flat_are_unicode() -> None:
    assert ACCIDENTAL_LABELS["sharp"] == "\u266f"
    assert ACCIDENTAL_LABELS["flat"] == "\u266d"
    assert ACCIDENTAL_LABELS["natural"] == ""


# ---------------------------------------------------------------------------
# Positioning and image edges
# ---------------------------------------------------------------------------

def test_top_edge_label_moves_below_the_notehead() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    result = make_result(1, x=200.0, y=2.0)
    placement = plan_annotations(image, [result], staff_space=U)[0]

    assert_inside(placement, WIDTH, HEIGHT)
    assert placement.bbox[1] >= placement.center_y


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (2.0, 92.0),
        (WIDTH - 2.0, 92.0),
        (200.0, HEIGHT - 2.0),
        (2.0, 2.0),
        (WIDTH - 2.0, HEIGHT - 2.0),
    ],
)
def test_labels_at_all_image_edges_stay_inside(x: float, y: float) -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    result = make_result(1, x=x, y=y)
    placement = plan_annotations(image, [result], staff_space=U)[0]
    assert_inside(placement, WIDTH, HEIGHT)


def test_label_keeps_clear_of_supplied_notehead_boxes() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    head = make_notehead(1, x=200, y=92)
    result = make_result(1, x=200, y=92)
    placement = plan_annotations(
        image, [result], staff_space=U, noteheads=[head]
    )[0]

    note_box = (
        head.bbox[0],
        head.bbox[1],
        head.bbox[2] + 1,
        head.bbox[3] + 1,
    )
    assert_inside(placement, WIDTH, HEIGHT)
    assert not intersects(placement.bbox, note_box)


# ---------------------------------------------------------------------------
# Collision avoidance
# ---------------------------------------------------------------------------

def test_two_adjacent_notes_do_not_share_pixels() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    results = [
        make_result(1, x=180.0, y=92.0),
        make_result(2, x=196.0, y=92.0),
    ]
    placements = plan_annotations(image, results, staff_space=U)

    assert len(placements) == 2
    assert placements[0].label == "C4" and placements[1].label == "C4"
    assert not intersects(placements[0].bbox, placements[1].bbox)
    for row in placements:
        assert_inside(row, WIDTH, HEIGHT)


def test_chord_seconds_share_x_but_keep_separate_labels() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    results = [
        make_result(1, x=220.0, y=92.0),
        make_result(2, x=220.0, y=100.0),
    ]
    placements = plan_annotations(image, results, staff_space=U)

    assert {row.notehead_id for row in placements} == {1, 2}
    assert not intersects(placements[0].bbox, placements[1].bbox)
    # Chord members are never merged: two notehead ids, two placements.
    assert len({row.bbox for row in placements}) == 2


def test_dense_beamed_passage_stays_readable_and_deterministic() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    results = [
        make_result(i, x=90.0 + (i - 1) * 14.0, y=92.0 + (i % 2) * 8.0)
        for i in range(1, 9)
    ]
    first = plan_annotations(image, results, staff_space=U)
    second = plan_annotations(image, results, staff_space=U)
    first_image = annotate_notes(image, results, staff_space=U)
    second_image = annotate_notes(image, results, staff_space=U)

    assert first == second
    assert np.array_equal(first_image, second_image)
    assert len(first) == len(results)
    for index, row in enumerate(first):
        assert_inside(row, WIDTH, HEIGHT)
        assert row.status != "least_obstructive"
        for other in first[index + 1:]:
            assert not intersects(row.bbox, other.bbox)


def test_many_overlapping_initial_positions_are_resolved() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    results = [
        make_result(1, x=200.0, y=92.0),
        make_result(2, x=205.0, y=92.0),
        make_result(3, x=210.0, y=92.0),
        make_result(4, x=215.0, y=92.0),
    ]
    placements = plan_annotations(image, results, staff_space=U)

    assert len(placements) == 4
    for index, row in enumerate(placements):
        assert_inside(row, WIDTH, HEIGHT)
        for other in placements[index + 1:]:
            assert not intersects(row.bbox, other.bbox)


# ---------------------------------------------------------------------------
# Unresolved and invalid inputs
# ---------------------------------------------------------------------------

def test_unresolved_pitch_receives_no_invented_label() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    result = PitchResult(
        notehead_id=1,
        staff_id=1,
        system_id=1,
        status="unresolved",
        center_x=200.0,
        center_y=92.0,
        vertical_error=2.0,
    )
    assert format_pitch_label(result) is None
    assert plan_annotations(image, [result], staff_space=U) == []
    assert np.array_equal(annotate_notes(image, [result], staff_space=U), image)


def test_empty_and_unresolved_results_need_no_font_or_geometry() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    rows = [
        PitchResult(notehead_id=1, staff_id=1, system_id=1, status="unresolved"),
        PitchResult(
            notehead_id=2, staff_id=1, system_id=1, status="unsupported_clef"
        ),
    ]
    assert plan_annotations(image, rows, font_path="missing-font.ttf") == []
    assert np.array_equal(annotate_notes(image, rows), image)


@pytest.mark.parametrize(
    "image",
    [
        None,
        "not an image",
        np.zeros((10, 10), dtype=np.uint8)[None, ...],
        np.zeros((0, 10), dtype=np.uint8),
        np.zeros((10, 0), dtype=np.uint8),
        np.zeros((10, 10, 2), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
    ],
)
def test_invalid_image_inputs_raise(image: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        annotate_notes(image, [])


def test_missing_staff_geometry_is_reported() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    result = make_result()
    with pytest.raises(ValueError, match="staff space"):
        annotate_notes(image, [result])


@pytest.mark.parametrize("space", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_staff_space_raises(space: float) -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    with pytest.raises(ValueError, match="staff_space"):
        annotate_notes(image, [make_result()], staff_space=space)


def test_invalid_staff_geometry_space_raises() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    staff = make_staff(staff_space=U)
    staff.staff_space = 0.0
    with pytest.raises(ValueError, match="staff_space"):
        annotate_notes(image, [make_result()], staff_geometries=[staff])


def test_duplicate_notehead_ids_are_rejected() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    rows = [make_result(1), make_result(1, x=250.0)]
    with pytest.raises(ValueError, match="appears twice"):
        annotate_notes(image, rows, staff_space=U)


def test_duplicate_staff_ids_are_rejected() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    staffs = [make_staff(staff_id=1), make_staff(staff_id=1)]
    with pytest.raises(ValueError, match="appears twice"):
        annotate_notes(image, [make_result()], staff_geometries=staffs)


def test_identified_result_without_step_or_octave_raises() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    result = PitchResult(
        notehead_id=1,
        staff_id=1,
        system_id=1,
        status="identified",
        center_x=200.0,
        center_y=92.0,
    )
    with pytest.raises(ValueError, match="step/octave"):
        annotate_notes(image, [result], staff_space=U)


def test_identified_result_without_centre_raises() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    result = make_result()
    result.center_x = None
    with pytest.raises(ValueError, match="no centre"):
        annotate_notes(image, [result], staff_space=U)


def test_invalid_accidental_results_type_raises() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    with pytest.raises(TypeError, match="accidental_results"):
        annotate_notes(
            image, [make_result()], 42, staff_space=U
        )


def test_missing_font_file_raises() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    with pytest.raises(FileNotFoundError, match="font file"):
        annotate_notes(
            image, [make_result()], staff_space=U, font_path="missing.ttf"
        )


def test_unavailable_font_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    annotator_module._load_font.cache_clear()
    monkeypatch.setattr(annotator_module, "_candidate_font_paths", lambda: [])

    def no_font(*_args: object, **_kwargs: object) -> None:
        raise OSError("no font")

    monkeypatch.setattr(annotator_module.ImageFont, "truetype", no_font)
    monkeypatch.setattr(annotator_module.ImageFont, "load_default", no_font)
    with pytest.raises(RuntimeError, match="no usable font"):
        annotate_notes(image, [make_result()], staff_space=U)


# ---------------------------------------------------------------------------
# File output and debug information
# ---------------------------------------------------------------------------

def test_save_annotated_image_creates_directories_and_preserves_size(
    tmp_path: Path,
) -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    output = annotate_notes(image, [make_result()], staff_space=U)
    destination = tmp_path / "nested" / "annotated_score.png"
    path = save_annotated_image(output, destination)

    assert path == destination
    assert path.exists()
    assert destination.parent.is_dir()
    with Image.open(path) as saved:
        assert saved.size == (WIDTH, HEIGHT)
        assert saved.mode == "L"
        assert np.asarray(saved).shape == (HEIGHT, WIDTH)


def test_save_bgr_annotation_writes_rgb_png(tmp_path: Path) -> None:
    gray = make_blank_image(WIDTH, HEIGHT)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    output = annotate_notes(bgr, [make_result()], staff_space=U)
    destination = tmp_path / "annotated_score.png"
    save_annotated_image(output, destination)

    with Image.open(destination) as saved:
        assert saved.size == (WIDTH, HEIGHT)
        assert saved.mode == "RGB"


def test_annotation_table_and_debug_json_include_unicode_and_placement_details(
    tmp_path: Path,
) -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    result = make_result(
        1,
        step="F",
        octave=4,
        pitch="F#4",
        effective_accidental="sharp",
    )
    placements = plan_annotations(image, [result], staff_space=U)
    rows = annotation_table(placements)

    assert rows[0]["notehead_id"] == 1
    assert rows[0]["label"] == "F\u266f4"
    assert rows[0]["center_x"] == 200.0
    assert rows[0]["center_y"] == 92.0
    assert len(rows[0]["bbox"]) == 4
    assert rows[0]["status"] in PLACEMENT_STATUSES
    assert "displaced" in rows[0]

    destination = tmp_path / "debug" / "annotations.json"
    path = save_annotation_debug(placements, destination)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["phase"] == "07-note-annotation"
    assert payload["summary"]["labels"] == 1
    assert payload["summary"]["with_accidental"] == 1
    assert payload["labels"][0]["label"] == "F\u266f4"
    assert path.read_bytes().endswith(b"\n")


def test_annotation_summary_counts_statuses_and_accidentals() -> None:
    image = make_blank_image(WIDTH, HEIGHT)
    rows = [
        make_result(1, x=160.0, y=92.0),
        make_result(
            2,
            x=260.0,
            y=92.0,
            step="F",
            octave=4,
            pitch="F#4",
            effective_accidental="sharp",
        ),
    ]
    placements = plan_annotations(image, rows, staff_space=U)
    summary = annotation_summary(placements)

    assert summary["labels"] == 2
    assert summary["with_accidental"] == 1
    assert sum(summary["by_status"].values()) == 2
    assert set(summary["by_status"]) == set(PLACEMENT_STATUSES)


# ---------------------------------------------------------------------------
# Real-sample contract smoke check
# ---------------------------------------------------------------------------

def test_real_sample_annotation_smoke() -> None:
    from src.accidental_detector import detect_accidentals
    from src.clef_detector import detect_clefs
    from src.image_processor import preprocess_image
    from src.notehead_detector import detect_noteheads
    from src.pitch_detector import identify_pitches
    from src.staff_detector import detect_staff_geometry

    preprocessed = preprocess_image("samples/score.png")
    original = preprocessed["original"]
    binary = preprocessed["binary"]
    page = detect_clefs(binary, detect_staff_geometry(binary))
    heads = detect_noteheads(binary, page)
    staves = list(page.iter_staves())
    pitches = identify_pitches(heads, staves)
    detection = detect_accidentals(binary, heads, staves)
    sounding = apply_accidental_state(pitches, detection.associations)
    before = original.copy()

    placements = plan_annotations(
        original,
        sounding,
        detection,
        staff_geometries=page,
        noteheads=heads,
    )
    annotated = annotate_notes(
        original,
        sounding,
        detection,
        staff_geometries=page,
        noteheads=heads,
    )

    assert annotated.shape == original.shape
    assert np.array_equal(original, before)
    assert len(placements) == sum(row.status == "identified" for row in sounding)
    height, width = original.shape[:2]
    for row in placements:
        assert_inside(row, width, height)
        assert row.label
        assert row.status in PLACEMENT_STATUSES
    for index, row in enumerate(placements):
        for other in placements[index + 1:]:
            assert not intersects(row.bbox, other.bbox)
