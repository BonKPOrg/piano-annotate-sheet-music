"""Tests for Phase 08 JSON export.

All expected values are authored in this file from the synthetic model
instances. They are never derived from the exporter's output. A round-trip
through ``json.loads`` is used only to prove that the written file is valid
JSON, not to define the expected schema values.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.accidental_detector import (
    AccidentalAssociation,
    AccidentalDetectionResult,
    AccidentalGlyph,
    apply_accidental_state,
)
from src.annotator import AnnotationPlacement
from src.exporter import (
    JSON_SCHEMA_VERSION,
    AnnotationExport,
    build_annotation_document,
    export_annotation_json,
    export_annotation_result,
)
from src.models import (
    HorizontalLine,
    Measure,
    Notehead,
    PageGeometry,
    PitchResult,
    StaffGeometry,
    SystemGeometry,
)

WIDTH = 800
HEIGHT = 560
U = 16.0
SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


# ---------------------------------------------------------------------------
# Independent synthetic model builders
# ---------------------------------------------------------------------------

def make_staff(
    staff_id: int = 1,
    *,
    system_id: int = 1,
    position: str = "upper",
    clef: str = "treble",
    staff_space: float = U,
    top: float = 60.0,
    left: int = 20,
    right: int = 780,
    measure_count: int = 3,
) -> StaffGeometry:
    line_y = [float(top + index * staff_space) for index in range(5)]
    measure_width = (right - left) / max(1, measure_count)
    measures = [
        Measure(
            index=index + 1,
            x_start=left + index * measure_width,
            x_end=left + (index + 1) * measure_width,
        )
        for index in range(measure_count)
    ]
    ledger = [
        HorizontalLine(
            y=line_y[0] - staff_space,
            x_start=left + 40,
            x_end=left + 80,
            thickness=1,
            is_ledger=True,
        )
    ]
    return StaffGeometry(
        staff_id=staff_id,
        system_id=system_id,
        position=position,
        staff_space=float(staff_space),
        line_y=line_y,
        bbox=(left, int(round(line_y[0])), right, int(round(line_y[-1]))),
        measures=measures,
        ledger_lines=ledger,
        clef=clef,
        clef_confidence=0.875,
        clef_source="template",
        clef_conflict=False,
    )


def make_page(
    system_specs: list[list[dict]] | None = None,
    *,
    width: int = WIDTH,
    height: int = HEIGHT,
    staff_space: float = U,
) -> PageGeometry:
    """Build a page from compact per-system staff descriptions."""
    if system_specs is None:
        system_specs = [
            [
                {"position": "upper", "clef": "treble"},
                {"position": "lower", "clef": "bass"},
            ]
        ]
    systems: list[SystemGeometry] = []
    next_staff_id = 1
    for system_index, specs in enumerate(system_specs, start=1):
        staves: list[StaffGeometry] = []
        for staff_index, spec in enumerate(specs):
            staves.append(
                make_staff(
                    staff_id=next_staff_id,
                    system_id=system_index,
                    position=spec.get(
                        "position",
                        "upper" if staff_index == 0 else "lower",
                    ),
                    clef=spec.get(
                        "clef",
                        "treble" if staff_index == 0 else "bass",
                    ),
                    staff_space=staff_space,
                    top=40.0 + (system_index - 1) * 150.0 + staff_index * 55.0,
                    measure_count=spec.get("measure_count", 3),
                )
            )
            next_staff_id += 1
        systems.append(
            SystemGeometry(
                system_id=system_index,
                staves=staves,
                barline_x=[20.0, 273.33, 526.67, 780.0],
            )
        )
    return PageGeometry(
        width=int(width),
        height=int(height),
        staff_space=float(staff_space),
        systems=systems,
    )


def notehead_bbox(x: float, y: float) -> tuple[int, int, int, int]:
    """Inclusive 9 x 7 notehead box around a centre."""
    return (
        int(round(x)) - 4,
        int(round(y)) - 3,
        int(round(x)) + 4,
        int(round(y)) + 3,
    )


def make_notehead(
    notehead_id: int = 1,
    *,
    x: float = 100.0,
    y: float = 60.0,
    staff_id: int = 1,
    system_id: int = 1,
    measure_index: int | None = 1,
    notehead_type: str = "filled",
    confidence: float = 0.875,
    source: str = "fused",
    evidence: dict[str, float] | None = None,
) -> Notehead:
    return Notehead(
        notehead_id=notehead_id,
        staff_id=staff_id,
        system_id=system_id,
        measure_index=measure_index,
        center_x=float(x),
        center_y=float(y),
        bbox=notehead_bbox(x, y),
        notehead_type=notehead_type,
        confidence=float(confidence),
        source=source,
        evidence={"component": 0.5, "template": 0.25}
        if evidence is None
        else dict(evidence),
    )


def make_pitch(
    notehead_id: int = 1,
    *,
    x: float = 100.0,
    y: float = 60.0,
    staff_id: int = 1,
    system_id: int = 1,
    measure_index: int | None = 1,
    status: str = "identified",
    step: str | None = "C",
    octave: int | None = 4,
    pitch: str | None = None,
    midi: int | None = None,
    accidental: str | None = None,
    explicit_accidental: str | None = None,
    effective_accidental: str | None = None,
    accidental_status: str | None = None,
    accidental_confidence: float | None = None,
    natural_pitch: str | None = None,
    natural_midi: int | None = None,
    confidence: float | None = 0.765,
    step_index: int | None = 1,
    vertical_error: float | None = 0.0,
    normalized_error: float | None = 0.0,
    clef: str | None = "treble",
    notehead_type: str | None = "filled",
    ledger_lines: int = 0,
    status_detail: str | None = None,
) -> PitchResult:
    if status == "identified":
        if pitch is None and step is not None and octave is not None:
            pitch = f"{step}{octave}"
        if midi is None and step in SEMITONES and octave is not None:
            midi = 12 * (int(octave) + 1) + SEMITONES[step]
    else:
        step = None if status == "unresolved" else step
        octave = None if status == "unresolved" else octave
        pitch = None
        midi = None
        step_index = None
        clef = None
    return PitchResult(
        notehead_id=notehead_id,
        staff_id=staff_id,
        system_id=system_id,
        status=status,
        step_index=step_index,
        step=step,
        octave=octave,
        pitch=pitch,
        midi=midi,
        accidental=accidental,
        explicit_accidental=explicit_accidental,
        effective_accidental=effective_accidental,
        accidental_status=accidental_status,
        accidental_confidence=accidental_confidence,
        natural_pitch=natural_pitch,
        natural_midi=natural_midi,
        confidence=confidence,
        vertical_error=vertical_error,
        normalized_error=normalized_error,
        clef=clef,
        center_x=float(x),
        center_y=float(y),
        measure_index=measure_index,
        notehead_type=notehead_type,
        ledger_lines=ledger_lines,
        status_detail=status_detail,
    )


def make_placement(
    notehead_id: int = 1,
    *,
    label: str = "C4",
    status: str = "placed",
    x: float = 100.0,
    y: float = 60.0,
    displaced: bool = False,
    position: tuple[int, int] = (88, 32),
    bbox: tuple[int, int, int, int] = (88, 32, 112, 46),
    staff_id: int = 1,
) -> AnnotationPlacement:
    initial_position = (88, 32)
    initial_bbox = (88, 32, 112, 46)
    return AnnotationPlacement(
        notehead_id=notehead_id,
        staff_id=staff_id,
        label=label,
        center_x=float(x),
        center_y=float(y),
        position=position,
        initial_position=initial_position,
        bbox=bbox,
        initial_bbox=initial_bbox,
        status=status,
        displaced=displaced,
        offset_x=float(position[0] - initial_position[0]),
        offset_y=float(position[1] - initial_position[1]),
        notehead_bbox=notehead_bbox(x, y),
    )


def make_glyph(
    staff_id: int = 1,
    *,
    kind: str = "sharp",
    bbox: tuple[int, int, int, int] = (70, 52, 76, 68),
) -> AccidentalGlyph:
    return AccidentalGlyph(
        bbox=bbox,
        staff_id=staff_id,
        kind=kind,
        status="classified",
        confidence=0.9,
        margin=0.35,
        scores={"sharp": 0.9, "flat": 0.55, "natural": 0.1},
        detail="synthetic",
    )


def make_association(
    notehead_id: int = 1,
    *,
    staff_id: int = 1,
    kind: str = "sharp",
) -> AccidentalAssociation:
    return AccidentalAssociation(
        notehead_id=notehead_id,
        staff_id=staff_id,
        status="associated",
        explicit_accidental=kind,
        confidence=0.9,
        margin=0.35,
        bbox=(70, 52, 76, 68),
        candidate_count=1,
        detail="synthetic",
    )


def write_and_load(
    page: PageGeometry,
    noteheads: list[Notehead] | None,
    pitches: list[PitchResult] | None,
    path: Path,
    **kwargs: object,
) -> dict:
    export_annotation_result(
        page,
        noteheads,
        pitches,
        output_path=path,
        **kwargs,
    )
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1-6. Basic populated documents
# ---------------------------------------------------------------------------

def test_minimal_valid_result_exports_strict_utf8_json(tmp_path: Path) -> None:
    page = make_page()
    head = make_notehead(1, x=100.0, y=60.0)
    pitch = make_pitch(1, x=100.0, y=60.0)
    path = tmp_path / "minimal.json"

    result = export_annotation_result(
        page,
        [head],
        [pitch],
        output_path=path,
        source="samples/score.png",
    )

    assert result == path
    assert path.is_file()
    assert path.read_bytes().endswith(b"\n")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["metadata"]["schema_version"] == JSON_SCHEMA_VERSION
    assert payload["metadata"]["source"] == "samples/score.png"
    assert payload["metadata"]["image"] == {"width": WIDTH, "height": HEIGHT}
    assert payload["metadata"]["staff_space"] == U
    assert "exported_at" not in payload["metadata"]
    assert payload["summary"] == {
        "systems": 1,
        "staves": 2,
        "measures": 3,
        "noteheads": 1,
        "notehead_types": {"filled": 1, "hollow": 0},
        "identified_pitches": 1,
        "unresolved_pitches": 0,
        "pitch_status_counts": {
            "identified": 1,
            "invalid_geometry": 0,
            "unresolved": 0,
            "unsupported_clef": 0,
        },
        "accidental_detection": None,
        "annotations": None,
    }
    assert len(payload["systems"]) == 1
    assert len(payload["staves"]) == 2
    assert len(payload["notes"]) == 1
    note = payload["notes"][0]
    assert note["notehead_id"] == 1
    assert note["staff_id"] == 1
    assert note["system_id"] == 1
    assert note["measure_index"] == 1
    assert note["center_x"] == 100.0
    assert note["center_y"] == 60.0
    assert note["bbox"] == [96, 57, 104, 63]
    assert note["width"] == 9 and note["height"] == 7
    assert note["notehead_type"] == "filled"
    assert note["confidence"] == 0.875
    assert note["pitch_status"] == "identified"
    assert note["letter"] == "C"
    assert note["octave"] == 4
    assert note["pitch"] == "C4"
    assert note["midi"] == 60
    assert note["sounding_pitch"] == "C4"
    assert note["annotation"] is None
    assert payload["accidentals"] is None


def test_multiple_systems_and_staves_are_exported_with_relationships(
    tmp_path: Path,
) -> None:
    page = make_page(
        [
            [
                {"position": "upper", "clef": "treble"},
                {"position": "lower", "clef": "bass"},
            ],
            [
                {"position": "upper", "clef": "treble"},
                {"position": "lower", "clef": "bass"},
            ],
        ]
    )
    heads = [
        make_notehead(1, staff_id=1, system_id=1),
        make_notehead(2, staff_id=2, system_id=1, y=115.0),
        make_notehead(3, staff_id=3, system_id=2, y=190.0),
        make_notehead(4, staff_id=4, system_id=2, y=245.0),
    ]
    pitches = [
        make_pitch(1, staff_id=1, system_id=1),
        make_pitch(2, staff_id=2, system_id=1, y=115.0, clef="bass"),
        make_pitch(3, staff_id=3, system_id=2, y=190.0),
        make_pitch(4, staff_id=4, system_id=2, y=245.0, clef="bass"),
    ]
    payload = write_and_load(
        page, heads, pitches, tmp_path / "systems.json"
    )

    assert payload["summary"]["systems"] == 2
    assert payload["summary"]["staves"] == 4
    assert [row["system_id"] for row in payload["systems"]] == [1, 2]
    assert payload["systems"][0]["staff_ids"] == [1, 2]
    assert payload["systems"][1]["staff_ids"] == [3, 4]
    assert [row["system_id"] for row in payload["staves"]] == [1, 1, 2, 2]
    assert [row["staff_id"] for row in payload["staves"]] == [1, 2, 3, 4]
    assert [row["staff_id"] for row in payload["notes"]] == [1, 2, 3, 4]
    assert [row["system_id"] for row in payload["notes"]] == [1, 1, 2, 2]


def test_multiple_measures_are_counted_and_preserved(tmp_path: Path) -> None:
    page = make_page(
        [
            [
                {"measure_count": 3},
                {"measure_count": 3},
            ],
            [
                {"measure_count": 2},
                {"measure_count": 2},
            ],
        ]
    )
    heads = [
        make_notehead(1, staff_id=1, system_id=1, measure_index=1, x=80.0),
        make_notehead(2, staff_id=1, system_id=1, measure_index=3, x=650.0),
        make_notehead(3, staff_id=3, system_id=2, measure_index=2, y=190.0),
    ]
    payload = write_and_load(
        page, heads, None, tmp_path / "measures.json"
    )

    # A grand staff repeats the same measure boundaries; the page total is the
    # number of notated measures, not the number of staff-measure rows.
    assert payload["summary"]["measures"] == 5
    assert [len(row["measures"]) for row in payload["staves"]] == [3, 3, 2, 2]
    first_staff = payload["staves"][0]
    assert first_staff["measures"][0] == {
        "index": 1,
        "x_start": 20.0,
        "x_end": 273.33,
    }
    assert [note["measure_index"] for note in payload["notes"]] == [1, 3, 2]
    assert [system["measure_count"] for system in payload["systems"]] == [3, 2]


def test_filled_and_hollow_noteheads_are_preserved(tmp_path: Path) -> None:
    page = make_page()
    heads = [
        make_notehead(1, x=100.0, notehead_type="filled"),
        make_notehead(2, x=200.0, notehead_type="hollow", confidence=0.625),
    ]
    payload = write_and_load(
        page, heads, None, tmp_path / "types.json"
    )

    assert payload["summary"]["notehead_types"] == {"filled": 1, "hollow": 1}
    assert [note["notehead_type"] for note in payload["notes"]] == [
        "filled",
        "hollow",
    ]
    assert payload["notes"][1]["confidence"] == 0.625


def test_identified_pitch_fields_and_sounding_pitch(tmp_path: Path) -> None:
    page = make_page()
    head = make_notehead(1, x=100.0, y=60.0)
    natural = make_pitch(1, x=100.0, y=60.0)
    sounded = make_pitch(
        2,
        x=200.0,
        y=60.0,
        status="identified",
        step="F",
        octave=4,
        pitch="F#4",
        midi=66,
        natural_pitch="F4",
        natural_midi=65,
        explicit_accidental="sharp",
        effective_accidental="sharp",
        accidental="sharp",
        accidental_status="explicit",
        accidental_confidence=0.9,
    )
    second_head = make_notehead(2, x=200.0, y=60.0)
    payload = write_and_load(
        page,
        [head, second_head],
        [natural, sounded],
        tmp_path / "pitches.json",
    )

    first, second = payload["notes"]
    assert first["pitch_status"] == "identified"
    assert first["letter"] == "C"
    assert first["octave"] == 4
    assert first["pitch"] == "C4"
    assert first["midi"] == 60
    assert first["natural_pitch"] is None
    assert first["sounding_pitch"] == "C4"
    assert first["pitch_confidence"] == 0.765

    assert second["pitch_status"] == "identified"
    assert second["letter"] == "F"
    assert second["octave"] == 4
    assert second["pitch"] == "F#4"
    assert second["midi"] == 66
    assert second["natural_pitch"] == "F4"
    assert second["natural_midi"] == 65
    assert second["explicit_accidental"] == "sharp"
    assert second["effective_accidental"] == "sharp"
    assert second["sounding_pitch"] == "F#4"
    assert second["accidental_status"] == "explicit"


def test_unresolved_pitches_keep_nulls_and_are_not_omitted(
    tmp_path: Path,
) -> None:
    page = make_page()
    head = make_notehead(1, x=100.0, y=60.0)
    unresolved = make_pitch(
        1,
        x=100.0,
        y=60.0,
        status="unresolved",
        vertical_error=1.234,
        normalized_error=0.077,
        status_detail="centre is off the pitch lattice",
    )
    payload = write_and_load(
        page, [head], [unresolved], tmp_path / "unresolved.json"
    )

    assert len(payload["notes"]) == 1
    note = payload["notes"][0]
    assert note["notehead_id"] == 1
    assert note["pitch_status"] == "unresolved"
    assert note["letter"] is None
    assert note["octave"] is None
    assert note["pitch"] is None
    assert note["midi"] is None
    assert note["natural_pitch"] is None
    assert note["sounding_pitch"] is None
    assert note["vertical_error"] == 1.23
    assert note["normalized_error"] == 0.077
    assert note["status_detail"] == "centre is off the pitch lattice"
    assert payload["summary"]["identified_pitches"] == 0
    assert payload["summary"]["unresolved_pitches"] == 1
    assert payload["summary"]["pitch_status_counts"]["unresolved"] == 1


# ---------------------------------------------------------------------------
# 7-9. Accidental and annotation fields
# ---------------------------------------------------------------------------

def test_sharp_flat_and_natural_accidentals_are_serialized(
    tmp_path: Path,
) -> None:
    page = make_page()
    heads = [
        make_notehead(1, x=100.0),
        make_notehead(2, x=200.0),
        make_notehead(3, x=300.0),
    ]
    pitches = [
        make_pitch(
            1,
            x=100.0,
            step="F",
            pitch="F#4",
            midi=66,
            natural_pitch="F4",
            natural_midi=65,
            explicit_accidental="sharp",
            effective_accidental="sharp",
            accidental="sharp",
            accidental_status="explicit",
        ),
        make_pitch(
            2,
            x=200.0,
            step="B",
            octave=3,
            pitch="Bb3",
            midi=58,
            natural_pitch="B3",
            natural_midi=59,
            explicit_accidental="flat",
            effective_accidental="flat",
            accidental="flat",
            accidental_status="inherited",
        ),
        make_pitch(
            3,
            x=300.0,
            step="C",
            pitch="C4",
            midi=60,
            natural_pitch="C4",
            natural_midi=60,
            explicit_accidental="natural",
            effective_accidental="natural",
            accidental="natural",
            accidental_status="explicit",
        ),
    ]
    detection = AccidentalDetectionResult(
        glyphs=[
            make_glyph(1, kind="sharp", bbox=(70, 52, 76, 68)),
            make_glyph(1, kind="flat", bbox=(170, 52, 176, 68)),
            make_glyph(1, kind="natural", bbox=(270, 52, 276, 68)),
        ],
        associations=[
            make_association(1, kind="sharp"),
            make_association(2, kind="flat"),
            make_association(3, kind="natural"),
        ],
    )
    payload = write_and_load(
        page,
        heads,
        pitches,
        tmp_path / "accidentals.json",
        accidental_results=detection,
    )

    notes = payload["notes"]
    assert [note["explicit_accidental"] for note in notes] == [
        "sharp",
        "flat",
        "natural",
    ]
    assert [note["effective_accidental"] for note in notes] == [
        "sharp",
        "flat",
        "natural",
    ]
    assert [note["pitch"] for note in notes] == ["F#4", "Bb3", "C4"]
    assert notes[2]["sounding_pitch"] == "C4"
    assert payload["accidentals"] is not None
    assert len(payload["accidentals"]["glyphs"]) == 3
    assert len(payload["accidentals"]["associations"]) == 3
    detection_summary = payload["summary"]["accidental_detection"]
    assert detection_summary["glyph_candidates"] == 3
    assert detection_summary["classified"] == 3
    assert detection_summary["by_kind"] == {
        "sharp": 1,
        "flat": 1,
        "natural": 1,
    }
    assert detection_summary["associations"] == 3
    assert detection_summary["explicit_notes"] == 3
    assert detection_summary["sounding_changed"] == 2
    assert detection_summary["inherited_notes"] == 1


def test_explicit_and_effective_accidentals_stay_separate_without_state(
    tmp_path: Path,
) -> None:
    page = make_page()
    head = make_notehead(1, x=100.0)
    phase05 = make_pitch(1, x=100.0, step="F", pitch="F4", midi=65)
    association = make_association(1, kind="sharp")

    before = write_and_load(
        page,
        [head],
        [phase05],
        tmp_path / "before.json",
        accidental_results=[association],
    )
    note = before["notes"][0]
    assert note["pitch"] == "F4"
    assert note["natural_pitch"] is None
    assert note["explicit_accidental"] == "sharp"
    assert note["effective_accidental"] is None
    assert note["accidental_status"] is None
    # The explicit sharp was not applied, so a sounding spelling would be a
    # guess. The exporter reports null rather than applying Phase 06 twice.
    assert note["sounding_pitch"] is None

    sounding = apply_accidental_state([phase05], [association])
    after = write_and_load(
        page,
        [head],
        sounding,
        tmp_path / "after.json",
        accidental_results=[association],
    )
    note = after["notes"][0]
    assert note["pitch"] == "F#4"
    assert note["natural_pitch"] == "F4"
    assert note["natural_midi"] == 65
    assert note["midi"] == 66
    assert note["explicit_accidental"] == "sharp"
    assert note["effective_accidental"] == "sharp"
    assert note["sounding_pitch"] == "F#4"
    # The input result was not mutated by the exporter.
    assert phase05.pitch == "F4" and phase05.midi == 65


def test_annotation_placement_statuses_and_labels(tmp_path: Path) -> None:
    page = make_page()
    heads = [
        make_notehead(1, x=100.0),
        make_notehead(2, x=200.0),
        make_notehead(3, x=300.0),
    ]
    pitches = [
        make_pitch(1, x=100.0),
        make_pitch(2, x=200.0, step="F", pitch="F#4", midi=66),
        make_pitch(3, x=300.0, step="B", octave=3, pitch="Bb3", midi=58),
    ]
    placements = [
        make_placement(1, label="C4", status="placed"),
        make_placement(
            2,
            label="F\u266f4",
            status="displaced",
            displaced=True,
            position=(190, 90),
            bbox=(190, 90, 220, 104),
        ),
        make_placement(
            3,
            label="B\u266d3",
            status="least_obstructive",
            displaced=True,
            position=(285, 110),
            bbox=(285, 110, 315, 124),
        ),
    ]
    payload = write_and_load(
        page,
        heads,
        pitches,
        tmp_path / "annotations.json",
        annotation_placements=placements,
    )

    assert [note["annotation"]["label"] for note in payload["notes"]] == [
        "C4",
        "F\u266f4",
        "B\u266d3",
    ]
    assert [note["annotation"]["status"] for note in payload["notes"]] == [
        "placed",
        "displaced",
        "least_obstructive",
    ]
    assert [note["annotation"]["displaced"] for note in payload["notes"]] == [
        False,
        True,
        True,
    ]
    assert payload["summary"]["annotations"] == {
        "labels": 3,
        "with_accidental": 2,
        "displaced": 2,
        "by_status": {
            "placed": 1,
            "displaced": 1,
            "least_obstructive": 1,
        },
    }


# ---------------------------------------------------------------------------
# 10-13. Coordinates, empties, Unicode and strict JSON
# ---------------------------------------------------------------------------

def test_original_page_coordinates_are_preserved(tmp_path: Path) -> None:
    page = make_page()
    head = make_notehead(1, x=123.45, y=67.89)
    pitch = make_pitch(1, x=123.45, y=67.89)
    placement = make_placement(
        1,
        label="C4",
        x=123.45,
        y=67.89,
        position=(111, 39),
        bbox=(111, 39, 135, 53),
    )
    payload = write_and_load(
        page,
        [head],
        [pitch],
        tmp_path / "coordinates.json",
        annotation_placements=[placement],
    )

    note = payload["notes"][0]
    assert note["center_x"] == 123.45
    assert note["center_y"] == 67.89
    assert note["bbox"] == [119, 65, 127, 71]
    assert note["annotation"]["position"] == [111, 39]
    assert note["annotation"]["bbox"] == [111, 39, 135, 53]
    assert payload["staves"][0]["measures"][0]["x_start"] == 20.0
    assert payload["staves"][0]["measures"][0]["x_end"] == 273.33


def test_empty_collections_produce_a_valid_document(tmp_path: Path) -> None:
    page = make_page([[{"measure_count": 0}, {"measure_count": 0}]])
    payload = write_and_load(
        page,
        [],
        [],
        tmp_path / "empty.json",
        accidental_results=AccidentalDetectionResult(),
        annotation_placements=[],
    )

    assert payload["summary"]["systems"] == 1
    assert payload["summary"]["staves"] == 2
    assert payload["summary"]["measures"] == 0
    assert payload["summary"]["noteheads"] == 0
    assert payload["summary"]["notehead_types"] == {"filled": 0, "hollow": 0}
    assert payload["summary"]["identified_pitches"] == 0
    assert payload["summary"]["unresolved_pitches"] == 0
    assert payload["summary"]["annotations"]["labels"] == 0
    assert payload["summary"]["accidental_detection"]["glyph_candidates"] == 0
    assert payload["notes"] == []
    assert payload["accidentals"] == {"glyphs": [], "associations": []}
    assert payload["systems"][0]["staff_ids"] == [1, 2]
    assert [staff["measures"] for staff in payload["staves"]] == [[], []]


def test_unicode_musical_symbols_are_written_unescaped(tmp_path: Path) -> None:
    page = make_page()
    head = make_notehead(1)
    pitch = make_pitch(
        1,
        step="B",
        octave=3,
        pitch="Bb3",
        midi=58,
        explicit_accidental="flat",
        effective_accidental="flat",
    )
    placement = make_placement(1, label="B\u266d3")
    path = tmp_path / "unicode.json"
    export_annotation_result(
        page,
        [head],
        [pitch],
        annotation_placements=[placement],
        output_path=path,
    )

    raw = path.read_text(encoding="utf-8")
    assert "B\u266d3" in raw
    assert "\\u266d" not in raw
    loaded = json.loads(raw)
    assert loaded["notes"][0]["annotation"]["label"] == "B\u266d3"


def test_output_can_be_loaded_and_strictly_reencoded(tmp_path: Path) -> None:
    page = make_page()
    path = tmp_path / "strict.json"
    export_annotation_result(
        page,
        [make_notehead(1)],
        [make_pitch(1)],
        output_path=path,
    )
    text = path.read_text(encoding="utf-8")
    payload = json.loads(text)
    assert isinstance(payload, dict)
    assert json.dumps(payload, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text
    assert text.endswith("\n")


# ---------------------------------------------------------------------------
# 14-20. Determinism, files, invalid input, NumPy and completeness
# ---------------------------------------------------------------------------

def test_output_is_deterministic_for_the_same_and_reordered_inputs(
    tmp_path: Path,
) -> None:
    page = make_page()
    heads = [
        make_notehead(1, x=100.0),
        make_notehead(2, x=200.0),
        make_notehead(3, x=300.0),
    ]
    pitches = [
        make_pitch(1, x=100.0),
        make_pitch(2, x=200.0, step="D"),
        make_pitch(3, x=300.0, step="E"),
    ]
    placements = [
        make_placement(1, label="C4"),
        make_placement(2, label="D4"),
        make_placement(3, label="E4"),
    ]
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    reversed_path = tmp_path / "reversed.json"

    export_annotation_result(
        page, heads, pitches, annotation_placements=placements,
        output_path=first,
    )
    export_annotation_result(
        page, heads, pitches, annotation_placements=placements,
        output_path=second,
    )
    export_annotation_result(
        page,
        list(reversed(heads)),
        list(reversed(pitches)),
        annotation_placements=list(reversed(placements)),
        output_path=reversed_path,
    )

    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() == reversed_path.read_bytes()
    first_payload = json.loads(first.read_text(encoding="utf-8"))
    assert [note["notehead_id"] for note in first_payload["notes"]] == [1, 2, 3]


def test_missing_parent_directories_are_created(tmp_path: Path) -> None:
    page = make_page()
    destination = tmp_path / "a" / "b" / "c" / "notes.json"
    result = export_annotation_result(
        page, [make_notehead(1)], [make_pitch(1)], output_path=destination
    )
    assert result == destination
    assert destination.is_file()
    assert destination.parent.is_dir()


def test_existing_file_is_not_overwritten_without_explicit_permission(
    tmp_path: Path,
) -> None:
    page = make_page()
    destination = tmp_path / "notes.json"
    export_annotation_result(
        page, [make_notehead(1)], [make_pitch(1)], output_path=destination
    )
    before = destination.read_bytes()

    with pytest.raises(FileExistsError, match="overwrite=True"):
        export_annotation_result(
            page, [make_notehead(1)], [make_pitch(1)], output_path=destination
        )
    assert destination.read_bytes() == before

    export_annotation_result(
        page,
        [make_notehead(1)],
        [make_pitch(1)],
        output_path=destination,
        overwrite=True,
    )
    assert destination.read_bytes() == before


def test_invalid_document_and_model_inputs_raise(tmp_path: Path) -> None:
    destination = tmp_path / "invalid.json"
    with pytest.raises(TypeError, match="AnnotationExport"):
        export_annotation_json(object(), destination)
    with pytest.raises(TypeError, match="PageGeometry"):
        build_annotation_document(object())

    doc = build_annotation_document(make_page())
    bad_schema = json.loads(json.dumps(doc))
    bad_schema["metadata"]["schema_version"] = 99
    with pytest.raises(ValueError, match="schema_version"):
        export_annotation_json(bad_schema, destination)

    missing = {"metadata": {"schema_version": 1}, "summary": {}}
    with pytest.raises(ValueError, match="missing"):
        export_annotation_json(missing, destination)


def test_duplicate_model_ids_and_broken_geometry_are_rejected(
    tmp_path: Path,
) -> None:
    page = make_page()
    with pytest.raises(ValueError, match="duplicate notehead_id"):
        export_annotation_result(
            page,
            [make_notehead(1), make_notehead(1, x=300.0)],
            None,
            output_path=tmp_path / "dup-heads.json",
        )
    with pytest.raises(ValueError, match="duplicate notehead_id"):
        export_annotation_result(
            page,
            None,
            [make_pitch(1), make_pitch(1, x=300.0)],
            output_path=tmp_path / "dup-pitches.json",
        )

    duplicate_staff = make_page([[{}, {}]])
    duplicate_staff.systems[0].staves[1].staff_id = 1
    with pytest.raises(ValueError, match="staff_id 1 appears twice"):
        build_annotation_document(duplicate_staff)

    duplicate_system = make_page([[], []])
    duplicate_system.systems[1].system_id = 1
    with pytest.raises(ValueError, match="system_id 1 appears twice"):
        build_annotation_document(duplicate_system)

    unknown_system = make_page()
    unknown_system.systems[0].staves[0].system_id = 99
    with pytest.raises(ValueError, match="unknown system 99"):
        build_annotation_document(unknown_system)


def test_write_failure_raises_a_clear_oserror(tmp_path: Path) -> None:
    page = make_page()
    directory = tmp_path / "not-a-file"
    directory.mkdir()
    with pytest.raises(OSError, match="directory"):
        export_annotation_result(
            page,
            [make_notehead(1)],
            [make_pitch(1)],
            output_path=directory,
            overwrite=True,
        )


def test_numpy_scalars_are_converted_and_arrays_are_rejected(
    tmp_path: Path,
) -> None:
    page = make_page()
    document = build_annotation_document(
        AnnotationExport(
            page=page,
            noteheads=[make_notehead(1)],
            pitch_results=[make_pitch(1)],
            source=Path("samples") / "score.png",
        )
    )
    document["summary"]["systems"] = np.int64(1)
    document["summary"]["custom_flag"] = np.bool_(True)
    document["notes"][0]["confidence"] = np.float32(0.75)
    document["notes"][0]["evidence"]["component"] = np.float64(0.5)

    path = tmp_path / "numpy.json"
    export_annotation_json(document, path)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(loaded["summary"]["systems"], int)
    assert loaded["summary"]["systems"] == 1
    assert loaded["summary"]["custom_flag"] is True
    assert isinstance(loaded["notes"][0]["confidence"], float)
    assert loaded["notes"][0]["confidence"] == pytest.approx(0.75)
    assert loaded["notes"][0]["evidence"]["component"] == 0.5
    assert loaded["metadata"]["source"] == str(
        Path("samples") / "score.png"
    )

    document["notes"][0]["evidence"]["mask"] = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(TypeError, match="NumPy array"):
        export_annotation_json(document, tmp_path / "array.json")

    document["notes"][0]["evidence"].pop("mask")
    document["notes"][0]["confidence"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        export_annotation_json(document, tmp_path / "nan.json")


def test_every_notehead_appears_exactly_once(tmp_path: Path) -> None:
    page = make_page()
    heads = [
        make_notehead(notehead_id, x=50.0 + 100.0 * index)
        for index, notehead_id in enumerate((3, 1, 5, 2, 4))
    ]
    pitches = [
        make_pitch(1, x=150.0),
        make_pitch(3, x=50.0),
        make_pitch(5, x=250.0),
    ]
    placements = [
        make_placement(2, label="D4", x=250.0),
        make_placement(4, label="E4", x=450.0),
    ]
    payload = write_and_load(
        page,
        heads,
        pitches,
        tmp_path / "complete.json",
        annotation_placements=placements,
    )

    assert payload["summary"]["noteheads"] == 5
    assert len(payload["notes"]) == 5
    ids = [note["notehead_id"] for note in payload["notes"]]
    assert ids == [3, 1, 5, 2, 4]
    assert len(set(ids)) == 5 == len(heads)
    by_id = {note["notehead_id"]: note for note in payload["notes"]}
    assert by_id[3]["pitch_status"] == "identified"
    assert by_id[1]["pitch_status"] == "identified"
    assert by_id[5]["pitch_status"] == "identified"
    assert by_id[2]["pitch_status"] is None
    assert by_id[2]["annotation"]["label"] == "D4"
    assert by_id[4]["pitch_status"] is None
    assert by_id[4]["annotation"]["status"] == "placed"


def test_existing_model_to_dict_output_remains_compatible(
    tmp_path: Path,
) -> None:
    page = make_page()
    head = make_notehead(1, x=100.0, y=60.0)
    pitch = make_pitch(
        1,
        x=100.0,
        y=60.0,
        step="F",
        pitch="F#4",
        midi=66,
        natural_pitch="F4",
        natural_midi=65,
        explicit_accidental="sharp",
        effective_accidental="sharp",
        accidental="sharp",
        accidental_status="explicit",
        accidental_confidence=0.9,
    )
    placement = make_placement(1, label="F\u266f4")
    detection = AccidentalDetectionResult(
        glyphs=[make_glyph(1)],
        associations=[make_association(1)],
    )
    payload = write_and_load(
        page,
        [head],
        [pitch],
        tmp_path / "compatibility.json",
        accidental_results=detection,
        annotation_placements=[placement],
    )

    note = payload["notes"][0]
    for key, value in head.to_dict().items():
        assert note[key] == value, key
    assert note["pitch_status"] == pitch.status
    assert note["step_index"] == pitch.step_index
    assert note["letter"] == pitch.step
    assert note["octave"] == pitch.octave
    assert note["pitch"] == pitch.pitch
    assert note["midi"] == pitch.midi
    assert note["pitch_confidence"] == pitch.confidence
    assert note["natural_pitch"] == pitch.natural_pitch
    assert note["explicit_accidental"] == pitch.explicit_accidental
    assert note["effective_accidental"] == pitch.effective_accidental
    assert note["annotation"] == placement.to_dict()

    staff = payload["staves"][0]
    assert staff["staff_id"] == 1
    assert staff["system_id"] == 1
    assert staff["position"] == "upper"
    assert staff["clef"] == "treble"
    assert staff["staff_space"] == 16.0
    assert staff["measures"] == [
        measure.to_dict() for measure in page.systems[0].staves[0].measures
    ]
    assert staff["ledger_lines"] == [
        line.to_dict() for line in page.systems[0].staves[0].ledger_lines
    ]
    assert "noteheads" not in staff

    system = payload["systems"][0]
    assert system["system_id"] == 1
    assert system["bbox"] == list(page.systems[0].bbox)
    assert system["barline_x"] == [20.0, 273.33, 526.67, 780.0]

    assert payload["accidentals"]["glyphs"] == [
        glyph.to_dict() for glyph in detection.glyphs
    ]
    assert payload["accidentals"]["associations"] == [
        association.to_dict() for association in detection.associations
    ]


def test_page_geometry_alone_uses_noteheads_already_on_staves(
    tmp_path: Path,
) -> None:
    page = make_page()
    head = make_notehead(1, x=100.0, y=60.0)
    page.systems[0].staves[0].noteheads.append(head)
    path = tmp_path / "page-only.json"
    export_annotation_json(page, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["summary"]["noteheads"] == 1
    assert payload["summary"]["identified_pitches"] is None
    assert payload["summary"]["annotations"] is None
    note = payload["notes"][0]
    assert note["notehead_id"] == 1
    assert note["pitch_status"] is None
    assert note["pitch"] is None
    assert note["bbox"] == [96, 57, 104, 63]


def test_structured_document_is_accepted_and_round_trips(
    tmp_path: Path,
) -> None:
    page = make_page()
    document = build_annotation_document(
        AnnotationExport(
            page=page,
            noteheads=[make_notehead(1)],
            pitch_results=[make_pitch(1)],
            annotation_placements=[make_placement(1)],
            source="score.png",
        )
    )
    path = tmp_path / "structured.json"
    export_annotation_json(document, path)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == document


# ---------------------------------------------------------------------------
# Real-sample contract smoke check
# ---------------------------------------------------------------------------

def test_real_sample_export_contract(tmp_path: Path) -> None:
    from src.accidental_detector import apply_accidental_state, detect_accidentals
    from src.annotator import plan_annotations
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
    placements = plan_annotations(
        original,
        sounding,
        detection,
        staff_geometries=page,
        noteheads=heads,
    )
    path = tmp_path / "real.json"
    export_annotation_result(
        page,
        heads,
        sounding,
        detection,
        placements,
        path,
        source="samples/score.png",
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["metadata"]["image"] == {
        "width": original.shape[1],
        "height": original.shape[0],
    }
    assert payload["summary"]["systems"] == 5
    assert payload["summary"]["staves"] == 10
    assert payload["summary"]["noteheads"] == len(heads) == 316
    assert payload["summary"]["identified_pitches"] == 309
    assert payload["summary"]["unresolved_pitches"] == 7
    assert len(payload["notes"]) == 316
    assert len({note["notehead_id"] for note in payload["notes"]}) == 316
    assert sum(
        note["annotation"] is not None for note in payload["notes"]
    ) == 309
    assert payload["summary"]["annotations"]["labels"] == 309
    assert payload["accidentals"] is not None
