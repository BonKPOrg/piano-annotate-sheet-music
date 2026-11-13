"""Tests for Phase 04 hybrid notehead detection."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.clef_detector import detect_clefs
from src.config import DEFAULT_CONFIG
from src.image_processor import binarize_image, preprocess_image
from src.models import (
    HorizontalLine,
    Measure,
    Notehead,
    PageGeometry,
    StaffGeometry,
    SystemGeometry,
)
from src.notehead_detector import (
    NoteheadCandidate,
    NoteheadProposal,
    associate_candidates,
    component_proposals,
    contour_proposals,
    detect_noteheads,
    detect_noteheads_debug,
    draw_noteheads,
    filter_candidates,
    fuse_proposals,
    hole_proposals,
    load_notehead_templates,
    notehead_table,
    render_noteheads,
    save_notehead_clean_set,
    save_notehead_debug,
    save_notehead_visualization,
    suppress_duplicates,
    template_proposals,
)
from src.notehead_preprocessor import StaffBand, prepare_staff_band
from src.staff_detector import detect_staff_geometry
from tests.fixtures import (
    draw_augmentation_dot,
    draw_clef,
    draw_notehead,
    draw_rest,
    draw_tempo_marking,
    draw_time_signature,
    make_notehead_score,
    make_score_image,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_VOCABULARY = {"component", "contour", "template", "fused"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_fixture(staff_space: int = 16, systems: int = 1, notes=None):
    image, truth = make_notehead_score(
        staff_space=staff_space, systems=systems, notes=notes
    )
    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    return image, binary, page, truth


def detect_fixture(staff_space: int = 16, systems: int = 1, notes=None):
    image, binary, page, truth = build_fixture(staff_space, systems, notes)
    result = detect_noteheads_debug(binary, page)
    return image, binary, page, truth, result


def nearby(items, x: float, y: float, tolerance: float = 3.5):
    return [
        item
        for item in items
        if abs(item.center_x - x) <= tolerance and abs(item.center_y - y) <= tolerance
    ]


def outgoing_reason(rejected):
    return rejected[0].reason if rejected else None


def make_band(ink: np.ndarray, origin=(0, 0)) -> StaffBand:
    zeros = np.zeros_like(ink)
    return StaffBand(
        band=ink.copy(),
        origin=origin,
        line_mask=zeros.copy(),
        stem_mask=zeros.copy(),
        beam_mask=zeros.copy(),
        suppressed=ink.copy(),
        restored=ink.copy(),
    )


def ellipse_band(center=(60, 40), axes=(9, 6), angle=-20.0) -> StaffBand:
    ink = np.zeros((80, 120), dtype=np.uint8)
    cv2.ellipse(ink, center, axes, angle, 0, 360, 255, -1)
    return make_band(ink)


def make_candidate(
    x: float,
    y: float,
    width: int = 10,
    height: int = 7,
    channels=("template",),
    kind: str = "filled",
    confidence: float = 0.8,
) -> NoteheadCandidate:
    left = int(round(x - width / 2))
    top = int(round(y - height / 2))
    return NoteheadCandidate(
        center_x=float(x),
        center_y=float(y),
        bbox=(left, top, left + width - 1, top + height - 1),
        kind=kind,
        channels=tuple(channels),
        scores={f"{name}_score": 0.7 for name in channels},
        diagnostics={},
        confidence=confidence,
    )


def manual_page(two_staves: bool = False) -> PageGeometry:
    upper = StaffGeometry(
        staff_id=1,
        system_id=1,
        position="upper" if two_staves else "single",
        staff_space=16.0,
        line_y=[50.0, 66.0, 82.0, 98.0, 114.0],
        bbox=(40, 50, 600, 114),
        measures=[Measure(index=1, x_start=40.0, x_end=600.0)],
    )
    staves = [upper]
    if two_staves:
        lower = StaffGeometry(
            staff_id=2,
            system_id=1,
            position="lower",
            staff_space=16.0,
            line_y=[218.0, 234.0, 250.0, 266.0, 282.0],
            bbox=(40, 218, 600, 282),
            measures=[Measure(index=1, x_start=40.0, x_end=600.0)],
        )
        staves.append(lower)
    return PageGeometry(
        width=640,
        height=320,
        staff_space=16.0,
        systems=[SystemGeometry(system_id=1, staves=staves, barline_x=[])],
    )


# ---------------------------------------------------------------------------
# Templates and individual channels
# ---------------------------------------------------------------------------

def test_loads_both_notehead_templates():
    templates = load_notehead_templates()

    assert set(templates) == {"filled", "hollow"}
    for mask in templates.values():
        assert mask.dtype == np.uint8
        assert np.count_nonzero(mask) > 100


def test_component_channel_finds_filled_head():
    _image, _binary, page, truth = build_fixture()
    staff = next(page.iter_staves())
    band = prepare_staff_band(_binary, staff)
    proposals = component_proposals(band.restored, band.origin, staff.staff_space)

    filled = next(note for note in truth if note["type"] == "filled")
    assert nearby(proposals, filled["x"], filled["y"])


def test_component_channel_rejects_oversized_blob():
    ink = np.zeros((80, 200), dtype=np.uint8)
    cv2.rectangle(ink, (20, 30), (90, 50), 255, -1)

    proposals = component_proposals(ink, (0, 0), 16.0)

    assert proposals == []


def test_contour_channel_finds_hollow_ring():
    _image, binary, page, truth = build_fixture()
    staff = next(page.iter_staves())
    band = prepare_staff_band(binary, staff)
    proposals = contour_proposals(
        band.restored, band.band, band.origin, staff.line_y, staff.staff_space
    )

    hollow = next(note for note in truth if note["type"] == "hollow")
    matches = nearby(proposals, hollow["x"], hollow["y"])
    assert matches
    assert all(item.kind == "hollow" for item in matches)


def test_contour_channel_ignores_filled_head():
    _image, binary, page, truth = build_fixture()
    staff = next(page.iter_staves())
    band = prepare_staff_band(binary, staff)
    proposals = contour_proposals(
        band.restored, band.band, band.origin, staff.line_y, staff.staff_space
    )

    filled = next(note for note in truth if note["type"] == "filled")
    assert not nearby(proposals, filled["x"], filled["y"], tolerance=2.0)


def test_contour_ring_fill_is_measured_on_padded_bbox():
    from src.config import DEFAULT_CONFIG
    from src.notehead_detector import _line_aware_fill

    u = 16.0
    ink = np.zeros((40, 40), dtype=np.uint8)
    cv2.ellipse(ink, (20, 20), (10, 7), 0, 0, 360, 255, 3)
    contours, hierarchy = cv2.findContours(
        ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    assert hierarchy is not None
    outer = next(
        contour
        for index, contour in enumerate(contours)
        if hierarchy[0][index][3] == -1 and hierarchy[0][index][2] != -1
    )
    x, y, w, h = cv2.boundingRect(outer)
    raw_fill, _ = _line_aware_fill(
        ink, (x, y, x + w - 1, y + h - 1), (0, 0), [], u
    )
    # The raw contour box is almost all stroke; only the padded box exposes
    # enough background to separate this ring from a filled blob.
    assert raw_fill > DEFAULT_CONFIG.notehead_hollow_ring_max_fill

    proposals = contour_proposals(ink, ink, (0, 0), [], u)

    assert len(proposals) == 1
    assert proposals[0].diagnostics["ring_fill"] <= (
        DEFAULT_CONFIG.notehead_hollow_ring_max_fill
    )


def test_template_channel_reports_both_classes():
    _image, binary, page, truth = build_fixture()
    staff = next(page.iter_staves())
    band = prepare_staff_band(binary, staff)
    templates = load_notehead_templates()
    proposals = template_proposals(
        band.restored, band.origin, staff.staff_space, templates
    )

    filled = next(note for note in truth if note["type"] == "filled")
    hollow = next(note for note in truth if note["type"] == "hollow")
    filled_hits = nearby(proposals, filled["x"], filled["y"])
    hollow_hits = nearby(proposals, hollow["x"], hollow["y"])
    assert any("template_filled_score" in hit.diagnostics for hit in filled_hits)
    assert any("template_hollow_score" in hit.diagnostics for hit in hollow_hits)


# ---------------------------------------------------------------------------
# Fusion and evidence preservation
# ---------------------------------------------------------------------------

def test_fusion_merges_coincident_channels():
    proposals = [
        NoteheadProposal(60, 40, (51, 34, 69, 46), "filled", "component", 0.8),
        NoteheadProposal(60.5, 40, (51, 34, 69, 46), "filled", "template", 0.7),
    ]
    fused = fuse_proposals(proposals, 16.0)

    assert len(fused) == 1
    assert fused[0].source == "fused"
    assert set(fused[0].channels) == {"component", "template"}
    assert set(fused[0].scores) == {"component_score", "template_score"}


def test_fusion_keeps_chord_seconds_apart():
    proposals = [
        NoteheadProposal(60, 40, (51, 34, 69, 46), "filled", "template", 0.8),
        NoteheadProposal(60, 48, (51, 42, 69, 54), "filled", "template", 0.7),
    ]
    fused = fuse_proposals(proposals, 16.0)

    assert len(fused) == 2


def test_fusion_does_not_zero_fill_missing_scores():
    proposals = [
        NoteheadProposal(60, 40, (51, 34, 69, 46), "filled", "component", 0.8),
    ]
    fused = fuse_proposals(proposals, 16.0)

    assert fused[0].source == "component"
    assert set(fused[0].scores) == {"component_score"}
    assert "template_score" not in fused[0].scores


def test_fusion_uses_template_class_margin_not_component_presence():
    bbox = (51, 34, 69, 46)
    proposals = [
        NoteheadProposal(
            60,
            40,
            bbox,
            "filled",
            "component",
            0.80,
            {
                "template_filled_score": 0.52,
                "template_hollow_score": 0.61,
            },
        ),
        NoteheadProposal(
            60,
            40,
            bbox,
            "hollow",
            "template",
            0.70,
            {"template_hollow_score": 0.61},
        ),
    ]

    fused = fuse_proposals(proposals, 16.0)

    assert len(fused) == 1
    # The component channel sees a blob, but the hollow template is the
    # stronger independent class evidence (a ring whose hole was filled by
    # staff-line removal looks identical to a filled component).
    assert fused[0].kind == "hollow"


# ---------------------------------------------------------------------------
# Filtering and NMS
# ---------------------------------------------------------------------------

def test_filter_accepts_filled_head():
    band = ellipse_band()
    candidate = make_candidate(
        60, 40, width=19, height=13, channels=("component",)
    )
    candidate.diagnostics["staff_space"] = 16.0

    accepted, rejected = filter_candidates([candidate], {1: band})

    assert accepted and not rejected


def test_filter_rejects_line_stroke():
    band = make_band(np.zeros((80, 120), dtype=np.uint8))
    candidate = make_candidate(60, 40, width=22, height=2)
    candidate.diagnostics["staff_space"] = 16.0

    accepted, rejected = filter_candidates([candidate], {1: band})

    assert not accepted
    assert rejected[0].reason == "ledger_stroke"


def test_filter_rejects_rest_like_glyph():
    band = make_band(np.zeros((80, 120), dtype=np.uint8))
    candidate = make_candidate(60, 40, width=9, height=30)
    candidate.diagnostics["staff_space"] = 16.0

    accepted, rejected = filter_candidates([candidate], {1: band})

    assert not accepted
    assert rejected[0].reason == "rest_like"


def test_filter_rejects_template_fragment_on_narrow_stem():
    ink = np.zeros((80, 120), dtype=np.uint8)
    cv2.rectangle(ink, (50, 10), (51, 69), 255, -1)  # thin, tall stem
    band = make_band(ink)
    candidate = make_candidate(
        50, 40, width=12, height=10, channels=("template",)
    )
    candidate.diagnostics["staff_space"] = 16.0

    accepted, rejected = filter_candidates([candidate], {1: band})

    assert not accepted
    assert rejected[0].reason == "fragment"


def test_nms_suppresses_near_duplicate():
    first = make_candidate(60, 40)
    second = make_candidate(63, 41)

    kept, rejected = suppress_duplicates([first, second], 16.0)

    assert len(kept) == 1
    assert {item.reason for item in rejected} == {"duplicate"}


def test_nms_keeps_chord_seconds():
    lower = make_candidate(60, 40)
    upper = make_candidate(60, 48)  # 0.5u above

    kept, rejected = suppress_duplicates([lower, upper], 16.0)

    assert len(kept) == 2
    assert not rejected


def test_nms_keeps_horizontally_separated_notes():
    left = make_candidate(60, 40)
    right = make_candidate(84, 40)  # 1.5u apart

    kept, rejected = suppress_duplicates([left, right], 16.0)

    assert len(kept) == 2


def test_nms_uses_containment_to_suppress_drifted_duplicate():
    first = NoteheadCandidate(
        center_x=60,
        center_y=40,
        bbox=(50, 34, 70, 48),
        kind="filled",
        channels=("template",),
        scores={"template_score": 0.7},
        confidence=0.7,
    )
    second = NoteheadCandidate(
        center_x=63,
        center_y=42,
        bbox=(54, 37, 74, 51),
        kind="filled",
        channels=("template",),
        scores={"template_score": 0.6},
        confidence=0.6,
    )

    # dx=3 px crosses the pass-1 limit at u=6, but the boxes still overlap
    # by ~65%, so they are one head matched twice.
    kept, rejected = suppress_duplicates([first, second], 6.0)

    assert len(kept) == 1
    assert rejected[0].reason == "duplicate"


# ---------------------------------------------------------------------------
# Staff association
# ---------------------------------------------------------------------------

def test_association_assigns_staff_and_measure():
    candidate = make_candidate(120, 82)  # on the middle staff line
    accepted, rejected = associate_candidates([candidate], manual_page())

    assert accepted and not rejected
    assert candidate.staff_id == 1
    assert candidate.measure_index == 1


def test_association_records_lattice_error():
    candidate = make_candidate(120, 82)  # exactly on the middle staff line
    accepted, _rejected = associate_candidates([candidate], manual_page())

    assert accepted
    assert candidate.diagnostics["lattice_error"] == pytest.approx(0.0)


def test_association_lattice_gate_rejects_offlattice_with_strict_tolerance():
    from dataclasses import replace

    from src.config import DEFAULT_CONFIG

    # 0.25u off the nearest lattice node; the default 0.3u tolerance cannot
    # reject this (a 0.5u lattice has a 0.25u maximum error), so the gate is
    # exercised with a stricter tolerance to prove it is applied.
    candidate = make_candidate(120, 78)
    strict = replace(DEFAULT_CONFIG, notehead_lattice_tolerance_u=0.10)
    accepted, rejected = associate_candidates([candidate], manual_page(), strict)

    assert not accepted
    assert rejected[0].reason == "lattice"


def test_association_rejects_candidate_outside_band():
    candidate = make_candidate(120, 190)  # far below the only staff
    accepted, rejected = associate_candidates([candidate], manual_page())

    assert not accepted
    assert rejected[0].reason == "band"


def test_association_ownership_is_deterministic_and_unique():
    candidate = make_candidate(120, 190)
    page = manual_page(two_staves=True)

    first_accepted, _ = associate_candidates([candidate], page)
    candidate.staff_id = None
    second_accepted, _ = associate_candidates([candidate], page)

    assert first_accepted and second_accepted
    assert candidate.staff_id == 2
    assert candidate.staff_id == 2


# ---------------------------------------------------------------------------
# Fix 6: ledger-aware ownership between two equally close staves
# ---------------------------------------------------------------------------

def boundary_page(
    upper_ledgers: list[HorizontalLine] | None = None,
    lower_ledgers: list[HorizontalLine] | None = None,
) -> PageGeometry:
    """The real staff 5/6 gap (u=6) with optional staff-specific ledgers."""
    upper = StaffGeometry(
        staff_id=5,
        system_id=3,
        position="upper",
        staff_space=6.0,
        line_y=[418.5, 424.5, 430.5, 436.5, 442.5],
        bbox=(33, 418, 683, 442),
        measures=[Measure(index=1, x_start=33.0, x_end=683.0)],
        ledger_lines=list(upper_ledgers or []),
    )
    lower = StaffGeometry(
        staff_id=6,
        system_id=3,
        position="lower",
        staff_space=6.0,
        line_y=[481.5, 487.5, 493.5, 499.5, 505.0],
        bbox=(33, 481, 683, 505),
        measures=[Measure(index=1, x_start=33.0, x_end=683.0)],
        ledger_lines=list(lower_ledgers or []),
    )
    return PageGeometry(
        width=717,
        height=861,
        staff_space=6.0,
        systems=[SystemGeometry(system_id=3, staves=[upper, lower], barline_x=[])],
    )


def test_ownership_prefers_the_staff_whose_ledger_spans_the_head():
    # The confirmed failure: an empty gap makes both 4u bands eligible, the
    # lattice errors tie at 1 px, and the old rule chose the lower staff id.
    page = boundary_page(
        lower_ledgers=[HorizontalLine(y=463.5, x_start=258, x_end=271,
                                      is_ledger=True)],
    )
    candidate = make_candidate(263.5, 462.5, kind="hollow")

    accepted, rejected = associate_candidates([candidate], page)

    assert len(accepted) == 1 and not rejected
    assert candidate.staff_id == 6
    assert candidate.diagnostics["owner_ledger_support"] == 1.0


def test_ownership_uses_a_ledger_of_the_upper_staff_symmetrically():
    page = boundary_page(
        upper_ledgers=[HorizontalLine(y=463.5, x_start=250, x_end=265,
                                      is_ledger=True)],
    )
    candidate = make_candidate(257.0, 462.5)

    accepted, _rejected = associate_candidates([candidate], page)

    assert len(accepted) == 1
    assert candidate.staff_id == 5


def test_ownership_without_ledger_evidence_keeps_lower_staff_id():
    # No ledger on either staff: the documented fallback (lattice, then staff
    # id) must still resolve the tie exactly as before.
    page = boundary_page()
    candidate = make_candidate(263.5, 462.5)

    accepted, _rejected = associate_candidates([candidate], page)

    assert len(accepted) == 1
    assert candidate.staff_id == 5
    assert candidate.diagnostics["owner_ledger_support"] == 0.0


def test_ownership_with_equal_ledger_evidence_keeps_lower_staff_id():
    page = boundary_page(
        upper_ledgers=[HorizontalLine(y=463.5, x_start=250, x_end=275,
                                      is_ledger=True)],
        lower_ledgers=[HorizontalLine(y=463.5, x_start=250, x_end=275,
                                      is_ledger=True)],
    )
    candidate = make_candidate(263.5, 462.5)

    accepted, _rejected = associate_candidates([candidate], page)

    assert len(accepted) == 1
    assert candidate.staff_id == 5


def test_ownership_keeps_a_chord_top_note_with_the_upper_staff():
    # Cross-staff chord: the top hollow head is vertically aligned with a head
    # deeper inside staff 6, so the staff-6 ledger belongs to the chord's lower
    # notes. Voice assignment must win, keeping the top head on staff 5.
    page = boundary_page(
        lower_ledgers=[HorizontalLine(y=463.5, x_start=258, x_end=271,
                                      is_ledger=True)],
    )
    top = make_candidate(263.5, 462.5, kind="hollow")
    chord_note = make_candidate(263.5, 470.0, kind="hollow")

    accepted, rejected = associate_candidates([top, chord_note], page)

    assert len(accepted) == 2 and not rejected
    assert top.staff_id == 5
    assert chord_note.staff_id == 6


def test_ledger_does_not_rescue_a_staff_that_fails_the_band_gate():
    # The staff-5 ledger is near the head, but staff 5 is 77 px away, far
    # outside its 4u band. Only staff 6 is eligible, so it must own the head.
    page = boundary_page(
        upper_ledgers=[HorizontalLine(y=520.0, x_start=250, x_end=275,
                                      is_ledger=True)],
    )
    candidate = make_candidate(263.5, 520.0)

    accepted, _rejected = associate_candidates([candidate], page)

    assert len(accepted) == 1
    assert candidate.staff_id == 6
    assert candidate.diagnostics["owner_ledger_support"] == 0.0


def test_ledger_does_not_rescue_a_staff_that_fails_the_lattice_gate():
    from dataclasses import replace

    page = boundary_page(
        lower_ledgers=[HorizontalLine(y=463.5, x_start=258, x_end=271,
                                      is_ledger=True)],
    )
    # 0.25u off the lattice; a 0.10u tolerance rejects it despite the ledger.
    strict = replace(DEFAULT_CONFIG, notehead_lattice_tolerance_u=0.10)
    candidate = make_candidate(263.5, 465.0)

    accepted, rejected = associate_candidates([candidate], page, strict)

    assert not accepted
    assert [item.reason for item in rejected] == ["lattice"]


def test_ownership_keeps_ordinary_heads_inside_a_staff_body():
    page = boundary_page(
        lower_ledgers=[HorizontalLine(y=463.5, x_start=258, x_end=271,
                                      is_ledger=True)],
    )
    upper_head = make_candidate(263.5, 436.0)  # inside staff 5
    lower_head = make_candidate(263.5, 490.0)  # inside staff 6

    accepted, rejected = associate_candidates([upper_head, lower_head], page)

    assert len(accepted) == 2 and not rejected
    assert upper_head.staff_id == 5
    assert lower_head.staff_id == 6
    assert len({id(head) for head in accepted}) == 2


# ---------------------------------------------------------------------------
# End-to-end detection
# ---------------------------------------------------------------------------

def test_detects_all_default_fixture_heads():
    _image, _binary, _page, truth, result = detect_fixture()

    for note in truth:
        matches = nearby(result.noteheads, note["x"], note["y"])
        assert len(matches) == 1, f"note {note} matched {matches}"
        assert matches[0].notehead_type == note["type"]


@pytest.mark.parametrize("staff_space", [12, 16, 24])
def test_detection_scales_with_staff_space(staff_space):
    _image, _binary, _page, truth, result = detect_fixture(staff_space=staff_space)

    assert len(result.noteheads) == len(truth)
    for note in truth:
        assert nearby(result.noteheads, note["x"], note["y"])


def test_detection_spans_multiple_systems():
    notes = [
        {"x_u": 7.0, "y_u": 2.0, "type": "filled", "staff": "upper", "system": 1},
        {"x_u": 7.0, "y_u": 2.0, "type": "filled", "staff": "upper", "system": 2},
    ]
    _image, _binary, _page, truth, result = detect_fixture(systems=2, notes=notes)

    assert {head.system_id for head in result.noteheads} == {1, 2}


def test_detects_stemmed_beamed_and_ledger_heads():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    notes = []
    specs = [
        (7.0, 2.0, "filled", True, False, False),
        (9.0, 1.0, "filled", True, True, False),
        (11.0, -1.0, "filled", True, False, True),
        (13.0, 6.0, "hollow", False, False, False),
    ]
    for x_u, y_u, kind, stem, beam, ledger in specs:
        x, y = 40 + x_u * u, 50 + y_u * u
        draw_notehead(image, x, y, kind, u, stem=stem, beam=beam, ledger=ledger)
        notes.append({"x": x, "y": y, "type": kind})

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    for note in notes:
        assert nearby(result.noteheads, note["x"], note["y"])


def test_detects_simple_chord_of_two_heads():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    first = (40 + 9.0 * u, 50 + 2.0 * u)
    second = (40 + 10.0 * u, 50 + 3.0 * u)  # 1u right, 1u lower
    draw_notehead(image, *first, "filled", u)
    draw_notehead(image, *second, "filled", u)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert nearby(result.noteheads, *first)
    assert nearby(result.noteheads, *second)


def test_rejects_rests_and_augmentation_dot():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    draw_rest(image, 40 + 7.0 * u, 50 + 2.0 * u, u, "half")
    draw_rest(image, 40 + 9.0 * u, 50 + 2.0 * u, u, "quarter")
    draw_augmentation_dot(image, 40 + 11.0 * u, 50 + 2.5 * u, u)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert result.noteheads == []


def test_detection_does_not_mutate_binary():
    _image, binary, page, _truth = build_fixture()
    before = binary.copy()

    detect_noteheads(binary, page)

    assert np.array_equal(binary, before)


def test_detection_attaches_heads_to_staff_model():
    _image, binary, page, _truth = build_fixture()
    heads = detect_noteheads(binary, page)

    stored = [head for staff in page.iter_staves() for head in staff.noteheads]
    assert len(stored) == len(heads)
    assert all(any(head is other for other in stored) for head in heads)


def test_detection_sources_and_types_are_valid():
    _image, _binary, _page, _truth, result = detect_fixture()

    for head in result.noteheads:
        assert head.source in SOURCE_VOCABULARY
        assert head.notehead_type in {"filled", "hollow"}
        assert 0.0 <= head.confidence <= 1.0


def test_detection_on_page_without_systems_returns_empty():
    empty = PageGeometry(width=20, height=20, staff_space=16.0)
    binary = np.zeros((20, 20), dtype=np.uint8)

    assert detect_noteheads(binary, empty) == []


def test_detection_rejects_invalid_binary():
    page = PageGeometry(width=20, height=20, staff_space=16.0)

    with pytest.raises(ValueError):
        detect_noteheads(np.zeros((0, 0), dtype=np.uint8), page)
    with pytest.raises(ValueError):
        detect_noteheads(np.zeros((20, 20, 3), dtype=np.uint8), page)
    with pytest.raises(TypeError):
        detect_noteheads("not an image", page)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Serialization, tables and visualization
# ---------------------------------------------------------------------------

def test_notehead_serialization_includes_evidence():
    _image, binary, page, _truth = build_fixture()
    detect_noteheads(binary, page)

    payload = page.to_dict()
    serialized = json.dumps(payload)
    assert "noteheads" in serialized

    for staff in payload["systems"][0]["staves"]:
        for head in staff["noteheads"]:
            assert set(head) >= {
                "notehead_id",
                "staff_id",
                "system_id",
                "measure_index",
                "bbox",
                "notehead_type",
                "confidence",
                "source",
                "evidence",
            }
            assert isinstance(head["evidence"], dict)


def test_template_only_evidence_has_no_zero_filled_channel_scores():
    _image, _binary, _page, _truth, result = detect_fixture()

    for head in result.noteheads:
        if head.source == "template":
            assert "template_score" in head.evidence
            assert "component_score" not in head.evidence
            assert "contour_score" not in head.evidence


def test_notehead_table_matches_model_dicts():
    _image, binary, page, _truth = build_fixture()
    heads = detect_noteheads(binary, page)

    assert notehead_table(heads) == [head.to_dict() for head in heads]


def test_draw_noteheads_returns_bgr_view():
    image, binary, page, _truth = build_fixture()
    result = detect_noteheads_debug(binary, page)

    canvas = draw_noteheads(image, page, rejected=result.rejected, show_rejected=True)

    assert canvas.shape[:2] == image.shape[:2]
    assert canvas.ndim == 3 and canvas.shape[2] == 3


def _heads_page():
    page = manual_page(two_staves=True)
    upper, lower = page.systems[0].staves
    upper.noteheads.append(
        Notehead(
            notehead_id=1,
            staff_id=1,
            system_id=1,
            measure_index=1,
            center_x=100.0,
            center_y=82.0,
            bbox=(95, 78, 105, 86),
            notehead_type="filled",
            confidence=0.9,
            source="fused",
        )
    )
    lower.noteheads.append(
        Notehead(
            notehead_id=2,
            staff_id=2,
            system_id=1,
            measure_index=1,
            center_x=200.0,
            center_y=250.0,
            bbox=(195, 246, 205, 254),
            notehead_type="hollow",
            confidence=0.8,
            source="template",
        )
    )
    return page


def _changed_mask(canvas: np.ndarray, image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return np.any(canvas != image, axis=2)


def _head_mask(
    page: PageGeometry,
    staff_id: int | None = None,
    system_id: int | None = None,
    pad: int = 2,
) -> np.ndarray:
    mask = np.zeros((page.height, page.width), dtype=bool)
    for staff in page.iter_staves():
        if staff_id is not None and staff.staff_id != staff_id:
            continue
        if system_id is not None and staff.system_id != system_id:
            continue
        for head in staff.noteheads:
            x1, y1, x2, y2 = head.bbox
            mask[
                max(0, y1 - pad):y2 + pad + 1,
                max(0, x1 - pad):x2 + pad + 1,
            ] = True
    return mask


def test_render_noteheads_draws_only_boxes_and_centres():
    page = _heads_page()
    image = np.full((page.height, page.width), 255, dtype=np.uint8)

    canvas = render_noteheads(image, page)
    changed = _changed_mask(canvas, image)
    allowed = _head_mask(page, pad=2)

    assert canvas.shape[:2] == image.shape[:2]
    assert canvas.shape[2] == 3
    # No bands, labels or legends: every changed pixel lies on/inside a box.
    assert not changed[~allowed].any()

    filled = page.systems[0].staves[0].noteheads[0]
    hollow = page.systems[0].staves[1].noteheads[0]
    x1, y1, x2, y2 = filled.bbox
    filled_border = np.concatenate([
        canvas[y1, x1:x2 + 1],
        canvas[y2, x1:x2 + 1],
        canvas[y1:y2 + 1, x1],
        canvas[y1:y2 + 1, x2],
    ])
    x1, y1, x2, y2 = hollow.bbox
    hollow_border = np.concatenate([
        canvas[y1, x1:x2 + 1],
        canvas[y2, x1:x2 + 1],
        canvas[y1:y2 + 1, x1],
        canvas[y1:y2 + 1, x2],
    ])

    assert np.all(np.any(filled_border != 255, axis=1))
    # The hollow box is dashed, so part of its perimeter stays background.
    assert np.any(hollow_border != 255, axis=1).sum() < hollow_border.shape[0]


def test_render_noteheads_selects_staff_and_system():
    page = _heads_page()
    image = np.full((page.height, page.width), 255, dtype=np.uint8)

    upper_only = _changed_mask(render_noteheads(image, page, staff_id=1), image)
    assert upper_only[_head_mask(page, staff_id=2)].sum() == 0
    assert upper_only[_head_mask(page, staff_id=1)].any()

    with pytest.raises(ValueError):
        render_noteheads(image, page, staff_id=99)
    with pytest.raises(ValueError):
        render_noteheads(image, page, system_id=99)

    notes = [
        {"x_u": 6.5, "y_u": 2.0, "type": "filled", "staff": "upper", "system": 1},
        {"x_u": 8.0, "y_u": 2.5, "type": "hollow", "staff": "lower", "system": 1},
        {"x_u": 6.5, "y_u": 2.0, "type": "filled", "staff": "upper", "system": 2},
        {"x_u": 8.0, "y_u": 2.5, "type": "hollow", "staff": "lower", "system": 2},
    ]
    two_systems_image, two_systems_binary, two_systems_page, _truth = build_fixture(
        systems=2, notes=notes
    )
    detect_noteheads(two_systems_binary, two_systems_page)
    first = _changed_mask(
        render_noteheads(two_systems_image, two_systems_page, system_id=1),
        two_systems_image,
    )
    second = _changed_mask(
        render_noteheads(two_systems_image, two_systems_page, system_id=2),
        two_systems_image,
    )
    assert first[_head_mask(two_systems_page, system_id=2)].sum() == 0
    assert second[_head_mask(two_systems_page, system_id=1)].sum() == 0
    assert first[_head_mask(two_systems_page, system_id=1)].any()
    assert second[_head_mask(two_systems_page, system_id=2)].any()


def test_save_notehead_clean_set_writes_page_staff_and_system(tmp_path):
    image, binary, page, _truth = build_fixture(systems=2)
    detect_noteheads(binary, page)

    written = save_notehead_clean_set(image, page, output_dir=tmp_path)

    expected = {"notehead_clean_page.png"}
    expected |= {
        f"notehead_clean_staff_{staff.staff_id:02d}.png"
        for staff in page.iter_staves()
    }
    expected |= {
        f"notehead_clean_system_{system.system_id:02d}.png"
        for system in page.systems
    }
    assert set(written) == expected
    for path in written.values():
        assert path.is_file()


def test_save_notehead_visualization_writes_file(tmp_path):
    image, _binary, _page, _truth = build_fixture()
    path = save_notehead_visualization(image, tmp_path / "heads.png")

    assert path.is_file()


def test_save_notehead_debug_writes_seven_images(tmp_path):
    image, binary, page, _truth = build_fixture()
    result = detect_noteheads_debug(binary, page)

    written = save_notehead_debug(result, image, page, output_dir=tmp_path)

    assert set(written) == {
        "notehead_band.png",
        "notehead_line_mask.png",
        "notehead_suppressed.png",
        "notehead_restored.png",
        "notehead_candidates.png",
        "notehead_detected.png",
        "notehead_rejected.png",
    }
    for path in written.values():
        assert path.is_file()


# ---------------------------------------------------------------------------
# Step 5: hollow heads, chords and duplicate suppression
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("y_u", [2.5, 3.0])  # staff space, staff line
def test_hollow_head_in_space_and_on_line_stays_hollow(y_u):
    notes = [{"x_u": 7.0, "y_u": y_u, "type": "hollow", "staff": "upper"}]
    _image, _binary, _page, truth, result = detect_fixture(notes=notes)

    assert len(result.noteheads) == 1
    head = result.noteheads[0]
    assert head.notehead_type == "hollow"
    assert abs(head.center_x - truth[0]["x"]) <= 3.5
    assert abs(head.center_y - truth[0]["y"]) <= 3.5


def test_hollow_head_with_stem_is_detected():
    notes = [
        {
            "x_u": 7.0,
            "y_u": 2.5,
            "type": "hollow",
            "staff": "upper",
            "stem": True,
        }
    ]
    _image, _binary, _page, truth, result = detect_fixture(notes=notes)

    matches = nearby(result.noteheads, truth[0]["x"], truth[0]["y"])
    assert len(matches) == 1
    assert matches[0].notehead_type == "hollow"


def test_hollow_head_with_broken_contour_falls_back_to_template():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x, y = 40 + 7.0 * u, 50 + 2.5 * u
    draw_notehead(image, x, y, "hollow", u)
    # Break the upper ring so the contour channel cannot see a closed hole;
    # the template channel must still recover the head.
    cv2.rectangle(
        image,
        (int(x) - 1, int(y) - 9),
        (int(x) + 1, int(y) - 5),
        255,
        -1,
    )

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    matches = nearby(result.noteheads, x, y)
    assert len(matches) == 1
    assert matches[0].notehead_type == "hollow"
    assert matches[0].source in {"template", "fused"}


def test_filter_accepts_hollow_ring_candidate():
    ink = np.zeros((80, 120), dtype=np.uint8)
    cv2.ellipse(ink, (60, 40), (11, 8), -20, 0, 360, 255, -1)
    cv2.ellipse(ink, (60, 40), (7, 4), -20, 0, 360, 0, -1)
    band = make_band(ink)
    candidate = NoteheadCandidate(
        center_x=60,
        center_y=40,
        bbox=(49, 32, 71, 48),
        kind="hollow",
        channels=("template",),
        scores={"template_score": 0.7},
    )
    candidate.diagnostics["staff_space"] = 16.0

    accepted, rejected = filter_candidates([candidate], {1: band})

    assert accepted and not rejected
    assert accepted[0].kind == "hollow"
    ring_fill = accepted[0].diagnostics["fill_ratio"]
    assert (
        DEFAULT_CONFIG.notehead_hollow_ring_min_fill
        < ring_fill
        < DEFAULT_CONFIG.notehead_hollow_ring_max_fill
    )


def _fused_candidate(x, y, bbox):
    return NoteheadCandidate(
        center_x=x,
        center_y=y,
        bbox=bbox,
        kind="filled",
        channels=("component", "template"),
        scores={"component_score": 0.7, "template_score": 0.7},
        confidence=0.8,
    )


def test_containment_pass_keeps_fused_chord_second():
    # Realistic head boxes overlap vertically at 0.5u even though the two
    # heads are distinct; independent evidence must win over containment.
    first = _fused_candidate(60, 40, (50, 32, 70, 48))
    second = _fused_candidate(60, 48, (50, 40, 70, 56))

    kept, rejected = suppress_duplicates([first, second], 16.0)

    assert len(kept) == 2
    assert not rejected


def test_containment_pass_suppresses_template_duplicate_at_chord_depth():
    # Mirrors a real-sample duplicate: a fused head plus a drifted
    # template-only window 0.42u below it.
    kept = _fused_candidate(458.5, 623.0, (456, 620, 461, 626))
    duplicate = NoteheadCandidate(
        center_x=460.0,
        center_y=620.0,
        bbox=(457, 618, 463, 622),
        kind="filled",
        channels=("template",),
        scores={"template_score": 0.5},
        confidence=0.5,
    )

    final, rejected = suppress_duplicates([kept, duplicate], 6.0)

    assert len(final) == 1
    assert [item.reason for item in rejected] == ["duplicate"]


def test_engraved_chord_second_with_horizontal_displacement_is_two_heads():
    # Engravers displace chord seconds horizontally so the two heads do not
    # overlap. The 0.5u vertical offset must survive both suppression passes.
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x = 40 + 13.0 * u
    lower = (x, 50 + 1.5 * u)
    upper = (x + 0.7 * u, 50 + 1.0 * u)
    draw_notehead(image, *lower, "filled", u)
    draw_notehead(image, *upper, "filled", u)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert len(result.noteheads) == 2
    assert nearby(result.noteheads, *lower, tolerance=2.5)
    assert nearby(result.noteheads, *upper, tolerance=2.5)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known limitation: two same-x heads 0.5u apart overlap into one "
        "component with no projection valley, so the merged glyph is "
        "reported once. Engraved chord seconds are horizontally displaced "
        "and are covered by the preceding test."
    ),
)
def test_touching_same_x_chord_second_is_reported_as_two_heads():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x = 40 + 13.0 * u
    upper, lower = 50 + 1.5 * u, 50 + 2.0 * u
    draw_notehead(image, x, upper, "filled", u)
    draw_notehead(image, x, lower, "filled", u)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert len(result.noteheads) == 2


def test_stacked_third_is_detected_as_two_heads():
    # Two heads a third apart share the same x. Staff lines join them into a
    # tall run, which the stem mask must not erase as a "stem".
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x = 40 + 13.0 * u  # inside a measure, away from a barline
    upper_y, lower_y = 50 + 1.5 * u, 50 + 2.5 * u
    draw_notehead(image, x, upper_y, "filled", u)
    draw_notehead(image, x, lower_y, "filled", u)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert len(result.noteheads) == 2
    assert {head.notehead_type for head in result.noteheads} == {"filled"}
    assert nearby(result.noteheads, x, upper_y, tolerance=2.5)
    assert nearby(result.noteheads, x, lower_y, tolerance=2.5)


# ---------------------------------------------------------------------------
# Step 5: false-positive rejection
# ---------------------------------------------------------------------------

def test_rejects_clef_glyphs_when_phase_03_has_labelled_them():
    u = 16
    image, _truth = make_notehead_score(
        staff_space=u,
        systems=1,
        notes=[],
        clefs=("treble", "bass"),
    )
    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    detect_clefs(binary, page)

    assert {staff.clef for staff in page.iter_staves()} == {"treble", "bass"}

    result = detect_noteheads_debug(binary, page)

    assert result.noteheads == []


def test_rejects_text_like_components():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    cv2.putText(
        image,
        "12",
        (int(40 + 7.0 * u), int(50 + 2.6 * u)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        0,
        2,
        cv2.LINE_AA,
    )

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert result.noteheads == []


def test_rejects_isolated_stem_and_beam_fragments():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    cv2.line(
        image,
        (int(40 + 7.0 * u), int(50 + 4.0 * u)),
        (int(40 + 7.0 * u), int(50 - 0.5 * u)),
        0,
        max(2, int(0.15 * u)),
    )
    cv2.line(
        image,
        (int(40 + 12.0 * u), int(50 + 0.4 * u)),
        (int(40 + 15.0 * u), int(50 + 1.2 * u)),
        0,
        max(2, int(0.3 * u)),
    )

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert result.noteheads == []


def test_staves_and_barlines_without_notes_yield_no_detections():
    image = make_score_image(systems=1, staff_space=16, measures=4)
    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)

    assert detect_noteheads(binary, page) == []


# ---------------------------------------------------------------------------
# Step 5: ownership, measure association, ordering and data integrity
# ---------------------------------------------------------------------------

def _two_measure_page() -> PageGeometry:
    upper = StaffGeometry(
        staff_id=1,
        system_id=1,
        position="single",
        staff_space=16.0,
        line_y=[50.0, 66.0, 82.0, 98.0, 114.0],
        bbox=(40, 50, 620, 114),
        measures=[Measure(index=1, x_start=40.0, x_end=300.0),
                  Measure(index=2, x_start=300.0, x_end=620.0)],
    )
    return PageGeometry(
        width=640,
        height=320,
        staff_space=16.0,
        systems=[SystemGeometry(system_id=1, staves=[upper], barline_x=[])],
    )


def test_measure_assignment_respects_boundaries_and_rejects_outside():
    page = _two_measure_page()

    first, rejected_first = associate_candidates(
        [make_candidate(120, 82)], page
    )
    boundary, rejected_boundary = associate_candidates(
        [make_candidate(300, 82)], page
    )
    second, rejected_second = associate_candidates(
        [make_candidate(350, 82)], page
    )
    outside, rejected_outside = associate_candidates(
        [make_candidate(640, 82)], page
    )

    assert first[0].measure_index == 1
    assert boundary[0].measure_index == 2
    assert second[0].measure_index == 2
    assert not rejected_first
    assert not rejected_boundary
    assert not rejected_second
    assert outgoing_reason(rejected_outside) == "measure"
    assert not outside


def test_overlapping_staff_bands_assign_exactly_one_owner():
    page = manual_page(two_staves=True)
    # y=166 lies inside both 4u bands (upper ends at 178, lower starts at
    # 154). The deterministic tie-break must choose exactly one staff.
    candidate = make_candidate(120, 166)

    accepted, rejected = associate_candidates([candidate], page)

    assert len(accepted) == 1 and not rejected
    assert candidate.staff_id == 1


def test_detection_assigns_each_head_to_exactly_one_staff():
    _image, binary, page, _truth = build_fixture()
    heads = detect_noteheads(binary, page)

    owners = {
        id(head): [staff.staff_id for staff in page.iter_staves()
                   if any(head is stored for stored in staff.noteheads)]
        for head in heads
    }

    assert all(len(staff_ids) == 1 for staff_ids in owners.values())
    assert sum(len(staff.noteheads) for staff in page.iter_staves()) == len(heads)


def test_detection_results_are_sorted_deterministically():
    _image, binary, page, _truth = build_fixture()
    heads = detect_noteheads(binary, page)

    key = lambda head: (
        head.staff_id,
        head.measure_index if head.measure_index is not None else 10**9,
        head.center_x,
        -head.center_y,
    )
    assert heads == sorted(heads, key=key)
    assert [head.notehead_id for head in heads] == list(range(1, len(heads) + 1))


def test_bbox_convention_is_inclusive_and_centred():
    _image, binary, page, _truth = build_fixture()
    heads = detect_noteheads(binary, page)

    assert heads
    for head in heads:
        left, top, right, bottom = head.bbox
        assert head.width == right - left + 1
        assert head.height == bottom - top + 1
        assert head.center_x == pytest.approx((left + right) / 2.0)
        assert head.center_y == pytest.approx((top + bottom) / 2.0)


def test_notehead_to_dict_rounds_and_omits_absent_evidence():
    head = Notehead(
        notehead_id=7,
        staff_id=2,
        system_id=1,
        measure_index=3,
        center_x=120.456,
        center_y=82.444,
        bbox=(115, 79, 125, 85),
        notehead_type="hollow",
        confidence=0.7234,
        source="template",
        evidence={"template_hollow_score": 0.6123},
    )

    payload = head.to_dict()

    assert payload["bbox"] == [115, 79, 125, 85]
    assert payload["width"] == 11
    assert payload["height"] == 7
    assert payload["center_x"] == 120.46
    assert payload["center_y"] == 82.44
    assert payload["confidence"] == 0.723
    assert payload["evidence"] == {"template_hollow_score": 0.612}
    assert "component_score" not in payload["evidence"]
    assert "contour_score" not in payload["evidence"]


# ---------------------------------------------------------------------------
# Step 5: fusion precedence and robustness
# ---------------------------------------------------------------------------

def test_fusion_prefers_filled_when_filled_score_is_higher():
    bbox = (51, 34, 69, 46)
    proposals = [
        NoteheadProposal(
            60, 40, bbox, "hollow", "template", 0.70,
            {"template_hollow_score": 0.52},
        ),
        NoteheadProposal(
            60, 40, bbox, "filled", "template", 0.80,
            {"template_filled_score": 0.66, "template_hollow_score": 0.52},
        ),
    ]

    fused = fuse_proposals(proposals, 16.0)

    assert len(fused) == 1
    assert fused[0].kind == "filled"


def test_detection_at_six_pixel_staff_space_detects_filled_heads():
    # u=6 is the real-sample scale. Filled heads must survive line removal;
    # hollow detection at this scale remains a documented limitation.
    u = 6
    image = make_score_image(systems=1, staff_space=u)
    positions = [
        (40 + 8.0 * u, 50 + 2.0 * u, False),
        (40 + 12.0 * u, 50 + 1.5 * u, True),
    ]
    for x, y, stem in positions:
        draw_notehead(image, x, y, "filled", u, stem=stem)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert len(result.noteheads) == len(positions)
    for x, y, _stem in positions:
        matches = nearby(result.noteheads, x, y, tolerance=2.0)
        assert len(matches) == 1
        assert matches[0].notehead_type == "filled"


def test_detection_handles_clipped_band_at_page_top():
    u = 16
    staff = StaffGeometry(
        staff_id=1,
        system_id=1,
        position="single",
        staff_space=u,
        line_y=[1.0, 17.0, 33.0, 49.0, 65.0],
        bbox=(10, 1, 300, 65),
        measures=[Measure(index=1, x_start=10.0, x_end=300.0)],
    )
    image = np.full((140, 320), 255, dtype=np.uint8)
    for y in (1, 17, 33, 49, 65):
        cv2.line(image, (10, y), (300, y), 0, 2)
    draw_notehead(image, 120, 33, "filled", u)

    binary = binarize_image(image, threshold=200)
    page = PageGeometry(
        width=320,
        height=140,
        staff_space=float(u),
        systems=[SystemGeometry(system_id=1, staves=[staff], barline_x=[])],
    )
    result = detect_noteheads_debug(binary, page)

    matches = nearby(result.noteheads, 120, 33, tolerance=3.0)
    assert len(matches) == 1
    assert matches[0].notehead_type == "filled"


# ---------------------------------------------------------------------------
# Fix 2: beam rejection must not cost genuine noteheads
# ---------------------------------------------------------------------------

def _add_stem_and_beam(
    image: np.ndarray,
    x: float,
    y: float,
    u: float,
    slant_u: float = 0.0,
    origin_x: float | None = None,
    span_u: float = 2.2,
) -> tuple[int, int]:
    """Draw an up-stem at the head's right edge and one beam through its top.

    ``slant_u`` tilts the far end of the beam down by that many staff spaces,
    which reproduces the slanted 16th-note beams on the real sample.
    """
    stem_x = int(round(x + 0.55 * u))
    stem_top = int(round(y - 3.2 * u))
    cv2.line(
        image,
        (stem_x, int(round(y))),
        (stem_x, stem_top),
        0,
        max(1, int(round(0.12 * u))),
    )
    start = origin_x if origin_x is not None else stem_x
    cv2.line(
        image,
        (int(round(start)), stem_top),
        (int(round(stem_x + span_u * u)), int(round(stem_top + slant_u * u))),
        0,
        max(2, int(round(0.28 * u))),
    )
    return stem_x, stem_top


def test_keeps_filled_head_attached_to_horizontal_beam():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x, y = 40 + 9.0 * u, 50 + 2.0 * u
    draw_notehead(image, x, y, "filled", u)
    _add_stem_and_beam(image, x, y, u, slant_u=0.0)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    matches = nearby(result.noteheads, x, y, tolerance=3.5)
    assert len(matches) == 1
    assert matches[0].notehead_type == "filled"


def test_keeps_filled_head_attached_to_slanted_beam():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x, y = 40 + 9.0 * u, 50 + 2.0 * u
    draw_notehead(image, x, y, "filled", u)
    _add_stem_and_beam(image, x, y, u, slant_u=0.8)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert len(nearby(result.noteheads, x, y, tolerance=3.5)) == 1


def test_keeps_head_touching_stem_and_beam_at_once():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x, y = 40 + 9.0 * u, 50 + 2.0 * u
    draw_notehead(image, x, y, "filled", u)
    # Stem drawn through the head centre, so head, stem and beam share ink.
    stem_top = int(round(y - 3.2 * u))
    cv2.line(image, (int(round(x)), int(round(y))), (int(round(x)), stem_top), 0,
             max(1, int(round(0.12 * u))))
    cv2.line(image, (int(round(x)), stem_top),
             (int(round(x + 2.4 * u)), int(round(stem_top + 0.4 * u))), 0,
             max(2, int(round(0.28 * u))))

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert len(nearby(result.noteheads, x, y, tolerance=3.5)) == 1


def test_rejects_beam_wedge_without_notehead():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x0, y0 = int(40 + 6.0 * u), int(50 + 4.3 * u)
    wedge = np.array(
        [
            [x0, y0],
            [x0 + int(round(2.9 * u)), y0 + int(round(0.5 * u))],
            [x0 + int(round(2.7 * u)), y0 + int(round(1.0 * u))],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(image, [wedge], 0)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    centre_x, centre_y = float(x0 + 1.4 * u), float(y0 + 0.5 * u)
    assert not nearby(result.noteheads, centre_x, centre_y, tolerance=4.0)


def test_rejects_stem_mask_fragment_of_a_beam_without_notehead():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x0, y0 = int(40 + 6.0 * u), int(50 + 1.4 * u)
    cv2.rectangle(
        image,
        (x0, y0),
        (x0 + int(round(3.0 * u)), y0 + int(round(0.7 * u))),
        0,
        -1,
    )

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    centre_x, centre_y = float(x0 + 1.5 * u), float(y0 + 0.35 * u)
    assert not nearby(result.noteheads, centre_x, centre_y, tolerance=4.0)


def test_filter_rejects_bar_fragment_but_keeps_the_head_beside_it():
    """Unit-level check of the beam-fragment gate on identical ink scale."""
    u = 16.0
    ink = np.zeros((80, 160), dtype=np.uint8)
    # 2.5u x 0.875u bar: the shape stem suppression leaves of a beam, short
    # enough to miss the older component-width beam gate.
    ink[33:47, 60:100] = 255
    band = make_band(ink)

    fragment = make_candidate(80, 40, width=20, height=14)
    fragment.diagnostics["staff_space"] = u
    accepted, rejected = filter_candidates([fragment], {1: band})

    assert accepted == []
    assert outgoing_reason(rejected) == "beam_fragment"

    # The same component geometry around a head-sized window is a head.
    head_ink = np.zeros((80, 160), dtype=np.uint8)
    cv2.ellipse(head_ink, (80, 40), (11, 7), -20, 0, 360, 255, -1)
    head_band = make_band(head_ink)
    head = make_candidate(80, 40, width=20, height=14)
    head.diagnostics["staff_space"] = u
    accepted_head, rejected_head = filter_candidates([head], {1: head_band})

    assert rejected_head == []
    assert len(accepted_head) == 1


def test_keeps_two_heads_connected_by_one_beam():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    y = 50 + 2.0 * u
    first_x, second_x = 40 + 8.0 * u, 40 + 11.0 * u
    draw_notehead(image, first_x, y, "filled", u)
    draw_notehead(image, second_x, y, "filled", u)
    stem_top = int(round(y - 3.2 * u))
    for x in (first_x, second_x):
        cv2.line(image, (int(round(x + 0.55 * u)), int(round(y))),
                 (int(round(x + 0.55 * u)), stem_top), 0, max(1, int(round(0.12 * u))))
    cv2.line(image, (int(round(first_x + 0.55 * u)), stem_top),
             (int(round(second_x + 0.55 * u)), stem_top), 0,
             max(2, int(round(0.28 * u))))

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert len(nearby(result.noteheads, first_x, y, tolerance=3.5)) == 1
    assert len(nearby(result.noteheads, second_x, y, tolerance=3.5)) == 1


def test_beam_fragment_gate_keeps_chord_seconds_separate():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x = 40 + 13.0 * u
    lower = (x, 50 + 1.5 * u)
    upper = (x + 0.7 * u, 50 + 1.0 * u)  # engraved second: 0.5u up, 0.7u right
    draw_notehead(image, *lower, "filled", u)
    draw_notehead(image, *upper, "filled", u)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    assert len(nearby(result.noteheads, *lower, tolerance=2.5)) == 1
    assert len(nearby(result.noteheads, *upper, tolerance=2.5)) == 1


def test_keeps_dense_beamed_row_at_real_scale():
    """Fix 1 + Fix 2 together: heads on a staff line inside a beamed run."""
    u = 6
    image = make_score_image(systems=1, staff_space=u)
    y = 50 + 2.0 * u  # on a staff line
    xs = [40 + 10.0 * u, 40 + 13.0 * u, 40 + 16.0 * u]
    for x in xs:
        draw_notehead(image, x, y, "filled", u)
    beam_top = int(round(y - 3.2 * u))
    for x in xs:
        cv2.line(image, (int(round(x + 0.55 * u)), int(round(y))),
                 (int(round(x + 0.55 * u)), beam_top), 0, 1)
    cv2.line(image, (int(round(xs[0] + 0.55 * u)), beam_top),
             (int(round(xs[-1] + 0.55 * u)), beam_top), 0, 2)

    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    result = detect_noteheads_debug(binary, page)

    for x in xs:
        assert len(nearby(result.noteheads, x, y, tolerance=3.0)) == 1


# ---------------------------------------------------------------------------
# Fix 3: ledger-aware hollow-hole detection
# ---------------------------------------------------------------------------

def _hollow_channel(image, staff_id: int = 1, extra_lines=()):
    """Run only the hole channel on one staff band of a synthetic page.

    ``extra_lines`` are synthetic staff/ledger rows that the caller drew but
    that the staff detector does not have to recognise; they are declared as
    line rows so the test exercises the ledger-aware path deterministically.
    """
    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    staff = next(item for item in page.iter_staves() if item.staff_id == staff_id)
    band = prepare_staff_band(binary, staff, DEFAULT_CONFIG)
    all_line_y = [float(value) for item in page.iter_staves() for value in item.line_y]
    all_line_y.extend(
        float(line.y) for item in page.iter_staves() for line in item.ledger_lines
    )
    all_line_y.extend(float(value) for value in extra_lines)
    ledger_y = [float(line.y) for line in staff.ledger_lines]
    ledger_y.extend(float(value) for value in extra_lines)

    untouched = band.band.copy()
    proposals = hole_proposals(
        band.band,
        band.origin,
        staff.line_y,
        staff.staff_space,
        ledger_y=ledger_y,
        all_line_y=sorted(set(all_line_y)),
        config=DEFAULT_CONFIG,
    )
    # The channel reads the band and never writes to it.
    assert np.array_equal(band.band, untouched)
    return proposals


def _hollow_page(staff_space: int = 16):
    return make_score_image(systems=1, staff_space=staff_space)


def test_hole_channel_finds_hollow_without_ledger_line():
    u = 16
    image = _hollow_page(u)
    x, y = 40 + 7 * u, 50 + 1.5 * u
    draw_notehead(image, x, y, "hollow", u)

    proposals = _hollow_channel(image)

    matches = nearby(proposals, x, y, tolerance=2.5)
    assert len(matches) == 1
    assert matches[0].kind == "hollow"


def test_hole_channel_finds_hollow_crossed_by_one_ledger_line():
    u = 16
    image = _hollow_page(u)
    x, y = 40 + 9 * u, 50 + 5.0 * u
    draw_notehead(image, x, y, "hollow", u)
    # A ledger drawn after the head, so it crosses the ring and its hole.
    cv2.line(image, (int(x - 1.6 * u), int(y)), (int(x + 1.6 * u), int(y)), 0, 2)

    proposals = _hollow_channel(image, extra_lines=(y,))

    matches = nearby(proposals, x, y, tolerance=2.5)
    assert len(matches) == 1
    assert matches[0].kind == "hollow"
    assert matches[0].diagnostics["hole_fragments"] >= 2.0


def test_hole_channel_finds_hollow_crossed_by_staff_line():
    u = 16
    image = _hollow_page(u)
    x, y = 40 + 11 * u, 50 + 2.0 * u  # on the middle staff line
    draw_notehead(image, x, y, "hollow", u)

    proposals = _hollow_channel(image)

    matches = nearby(proposals, x, y, tolerance=2.5)
    assert len(matches) == 1
    assert matches[0].kind == "hollow"


def test_hole_channel_finds_hollow_with_partially_interrupted_hole():
    u = 16
    image = _hollow_page(u)
    x, y = 40 + 13 * u, 50 + 1.5 * u
    draw_notehead(image, x, y, "hollow", u)
    # A thin stroke through the hole splits its interior without closing it.
    cv2.line(image, (int(x), int(y) - 3), (int(x), int(y) + 3), 0, 1)

    proposals = _hollow_channel(image)

    matches = nearby(proposals, x, y, tolerance=2.5)
    assert len(matches) == 1
    assert matches[0].kind == "hollow"


def test_hole_channel_finds_hollow_connected_to_stem():
    u = 16
    image = _hollow_page(u)
    x, y = 40 + 15 * u, 50 + 1.0 * u
    draw_notehead(image, x, y, "hollow", u, stem=True)

    proposals = _hollow_channel(image)

    matches = nearby(proposals, x, y, tolerance=2.5)
    assert len(matches) == 1
    assert matches[0].kind == "hollow"


def test_hole_channel_finds_each_head_of_a_hollow_chord():
    u = 16
    image = _hollow_page(u)
    centres = [(40 + 17 * u, 50 + 1.0 * u + index * u) for index in range(3)]
    for x, y in centres:
        draw_notehead(image, x, y, "hollow", u)

    # The chord's bottom heads overlap the last staff rows, which makes the
    # staff detector report duplicate rows near the heads and drop the lowest
    # ones. Declare the rows the fixture actually drew so the channel is
    # exercised with a correct line set (staff detection is a separate phase).
    proposals = _hollow_channel(image, extra_lines=(50.5 + 3.0 * u, 50.5 + 4.0 * u))

    for x, y in centres:
        matches = nearby(proposals, x, y, tolerance=2.5)
        assert len(matches) == 1, (x, y, [p.center_y for p in proposals])
        assert matches[0].kind == "hollow"


def test_hole_channel_ignores_filled_head_with_small_internal_gap():
    u = 16
    image = _hollow_page(u)
    x, y = 40 + 19 * u, 50 + 1.5 * u
    draw_notehead(image, x, y, "filled", u)
    cv2.rectangle(image, (int(x) - 1, int(y) - 1), (int(x), int(y)), 255, -1)

    proposals = _hollow_channel(image)

    assert not nearby(proposals, x, y, tolerance=3.0)


def test_hole_channel_ignores_extra_ledger_lines_near_a_hollow_head():
    u = 16
    image = _hollow_page(u)
    x, y = 40 + 21 * u, 50 + 6.0 * u
    draw_notehead(image, x, y, "hollow", u)
    cv2.line(image, (int(x - 1.6 * u), int(y)), (int(x + 1.6 * u), int(y)), 0, 2)
    extra = [y - u, y + u]
    for row in extra:
        cv2.line(image, (int(x - 1.6 * u), int(row)), (int(x + 1.6 * u), int(row)), 0, 2)

    proposals = _hollow_channel(image, extra_lines=extra)

    assert len(nearby(proposals, x, y, tolerance=2.5)) == 1
    for row in extra:
        assert not nearby(proposals, x, row, tolerance=2.0)


def test_split_hole_is_merged_into_one_head_at_the_head_centre():
    u = 16
    image = _hollow_page(u)
    x, y = 40 + 23 * u, 50 + 5.0 * u
    draw_notehead(image, x, y, "hollow", u)
    cv2.line(image, (int(x - 1.6 * u), int(y)), (int(x + 1.6 * u), int(y)), 0, 2)

    proposals = _hollow_channel(image, extra_lines=(y,))

    matches = nearby(proposals, x, y, tolerance=2.5)
    assert len(matches) == 1
    assert matches[0].diagnostics["hole_fragments"] >= 2.0
    # The merged hole keeps the head centred instead of drifting to one piece.
    assert abs(matches[0].center_y - y) <= 1.5


def test_narrow_symbol_loop_does_not_use_the_split_fill_cap():
    u = 16.0
    ink = np.zeros((60, 60), dtype=np.uint8)
    # A narrow loop (a clef or numeral interior) is ~0.25u wide, far narrower
    # than a head interior, so the split-hole fill cap must not apply to it.
    cv2.ellipse(ink, (30, 30), (4, 4), 0, 0, 360, 255, 2)
    cv2.ellipse(ink, (30, 30), (1, 1), 0, 0, 360, 0, -1)
    cv2.line(ink, (8, 30), (52, 30), 255, 1)

    proposals = hole_proposals(
        ink,
        (0, 0),
        [],
        u,
        ledger_y=[30.0],
        all_line_y=[30.0],
        config=DEFAULT_CONFIG,
    )

    assert proposals == []


SAMPLE_PATH = PROJECT_ROOT / "samples" / "score.png"
GROUND_TRUTH_PATH = PROJECT_ROOT / "tests" / "ground_truth" / "score_systems_1_2.json"
GROUND_TRUTH_3_5_PATH = (
    PROJECT_ROOT / "tests" / "ground_truth" / "score_systems_3_5.json"
)


@pytest.mark.skipif(not SAMPLE_PATH.exists(), reason="sample score is unavailable")
def test_sample_staff3_gt61_hollow_chord_top_belongs_to_staff_3():
    """GT[61] is the top head of a cross-staff chord and must stay on staff 3.

    Its hole is cut by the ledger shared with the two lower heads, so the
    legacy outer contour spreads down into the next head and pushes the box
    centre over the staff-3/staff-4 boundary. The hole-measured box plus the
    near-tie ownership rule keep the top head on staff 3 without moving the
    two lower heads off staff 4.
    """
    preprocessed = preprocess_image(str(SAMPLE_PATH), threshold=200)
    binary = preprocessed["binary"]
    page = detect_clefs(binary, detect_staff_geometry(binary))
    result = detect_noteheads_debug(binary, page)

    notes = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))["notes"]
    target = notes[61]
    assert target["staff_id"] == 3
    assert target["notehead_type"] == "hollow"

    staff_3 = [item for item in result.noteheads if item.staff_id == 3]
    matches = nearby(staff_3, target["center_x"], target["center_y"], tolerance=3.5)
    assert len(matches) == 1
    assert matches[0].notehead_type == "hollow"

    staff_4 = [item for item in result.noteheads if item.staff_id == 4]
    for index in (89, 90):
        lower = notes[index]
        assert lower["staff_id"] == 4
        assert lower["notehead_type"] == "hollow"
        lower_matches = nearby(
            staff_4, lower["center_x"], lower["center_y"], tolerance=3.5
        )
        assert len(lower_matches) == 1
        assert lower_matches[0].notehead_type == "hollow"


@pytest.mark.skipif(not SAMPLE_PATH.exists(), reason="sample score is unavailable")
def test_sample_staff6_ledger_head_belongs_to_staff_6():
    """The staff 5/6 boundary head sits on a staff-6 ledger line.

    Both 4u bands reach the empty gap and the lattice errors tie, so the old
    rule gave the head to the lower staff id (staff 5). The staff-6 ledger at
    y=463.5 spanning x=258-271 is staff-specific evidence that it belongs to
    staff 6.
    """
    preprocessed = preprocess_image(str(SAMPLE_PATH), threshold=200)
    binary = preprocessed["binary"]
    page = detect_clefs(binary, detect_staff_geometry(binary))
    result = detect_noteheads_debug(binary, page)

    notes = json.loads(GROUND_TRUTH_3_5_PATH.read_text(encoding="utf-8"))["notes"]
    target = next(
        note
        for note in notes
        if abs(note["center_x"] - 263.5) < 0.6
        and abs(note["center_y"] - 462.5) < 0.6
    )
    assert target["staff_id"] == 6

    staff_6 = [item for item in result.noteheads if item.staff_id == 6]
    staff_5 = [item for item in result.noteheads if item.staff_id == 5]
    matches = nearby(
        staff_6, target["center_x"], target["center_y"], tolerance=3.5
    )

    assert len(matches) == 1
    assert matches[0].notehead_type == target["notehead_type"]
    assert not nearby(
        staff_5, target["center_x"], target["center_y"], tolerance=3.5
    )


# ---------------------------------------------------------------------------
# Fix 4: tempo digits and time-signature numerals are not noteheads
# ---------------------------------------------------------------------------

def _clef_score(u: int = 16):
    """Synthetic grand staff with clefs, so measure 1's notation zone is real."""
    image = make_score_image(systems=1, staff_space=u, clefs=("treble", "bass"))
    lower_top = 50 + 4.0 * u + 6.5 * u
    draw_clef(image, "treble", 40 + 1.5 * u, 50, u)
    draw_clef(image, "bass", 40 + 1.5 * u, lower_top, u)
    return image


def _detect_page(image):
    binary = binarize_image(image, threshold=200)
    page = detect_clefs(binary, detect_staff_geometry(binary))
    return detect_noteheads_debug(binary, page)


def test_tempo_marking_digits_are_not_noteheads():
    u = 16
    image = _clef_score(u)
    boxes = draw_tempo_marking(image, 40 + 1.0 * u, 50 - 1.6 * u, u)

    result = _detect_page(image)

    for left, top, right, bottom in boxes:
        centre_x = (left + right) / 2.0
        centre_y = (top + bottom) / 2.0
        assert not nearby(result.noteheads, centre_x, centre_y, tolerance=2.0)


def test_time_signature_numerals_are_not_noteheads():
    u = 16
    image = _clef_score(u)
    x = 40 + 6.0 * u
    draw_time_signature(image, x, 50, u)

    result = _detect_page(image)

    assert not nearby(result.noteheads, x, 50 + 1.0 * u, tolerance=2.5)
    assert not nearby(result.noteheads, x, 50 + 3.0 * u, tolerance=2.5)


def test_genuine_head_after_time_signature_survives():
    u = 16
    image = _clef_score(u)
    draw_time_signature(image, 40 + 6.0 * u, 50, u)
    x, y = 40 + 11.0 * u, 50 + 2.0 * u
    draw_notehead(image, x, y, "filled", u)

    result = _detect_page(image)

    assert len(nearby(result.noteheads, x, y, tolerance=3.0)) == 1


def test_genuine_head_below_tempo_marking_survives():
    u = 16
    image = _clef_score(u)
    draw_tempo_marking(image, 40 + 1.0 * u, 50 - 1.6 * u, u)
    x, y = 40 + 9.0 * u, 50 + 1.5 * u
    draw_notehead(image, x, y, "filled", u)

    result = _detect_page(image)

    assert len(nearby(result.noteheads, x, y, tolerance=3.0)) == 1


def test_ledger_note_under_notation_text_survives():
    u = 16
    image = _clef_score(u)
    draw_tempo_marking(image, 40 + 1.0 * u, 50 - 1.6 * u, u)
    x, y = 40 + 9.0 * u, 50 - 1.0 * u
    draw_notehead(image, x, y, "filled", u, ledger=True)

    result = _detect_page(image)

    assert len(nearby(result.noteheads, x, y, tolerance=3.0)) == 1


def test_stacked_chord_at_measure_start_survives():
    u = 16
    image = _clef_score(u)
    x = 40 + 6.0 * u
    upper = (x, 50 + 2.0 * u)
    lower = (x, 50 + 3.0 * u)
    draw_notehead(image, *upper, "filled", u)
    draw_notehead(image, *lower, "filled", u)

    result = _detect_page(image)

    assert len(nearby(result.noteheads, *upper, tolerance=2.5)) == 1
    assert len(nearby(result.noteheads, *lower, tolerance=2.5)) == 1


def test_chord_second_at_measure_start_survives():
    u = 16
    image = _clef_score(u)
    lower = (40 + 6.0 * u, 50 + 2.0 * u)
    upper = (40 + 6.7 * u, 50 + 1.5 * u)  # engraved second: 0.5u up, 0.7u right
    draw_notehead(image, *lower, "filled", u)
    draw_notehead(image, *upper, "filled", u)

    result = _detect_page(image)

    assert len(nearby(result.noteheads, *lower, tolerance=2.5)) == 1
    assert len(nearby(result.noteheads, *upper, tolerance=2.5)) == 1


def test_hollow_head_at_measure_start_survives():
    u = 16
    image = _clef_score(u)
    x, y = 40 + 6.5 * u, 50 + 1.5 * u
    draw_notehead(image, x, y, "hollow", u)

    result = _detect_page(image)

    assert len(nearby(result.noteheads, x, y, tolerance=2.5)) == 1


# ---------------------------------------------------------------------------
# Fix 5: beam-bar rejection must not cost genuine noteheads
# ---------------------------------------------------------------------------

def _draw_beam_bar(
    image: np.ndarray,
    x: float,
    y: float,
    u: float,
    width_u: float = 2.4,
    height_u: float = 0.9,
    gap_u: float = 0.0,
    slant_u: float = 0.0,
) -> None:
    """Draw the short bar that stem suppression leaves of a slanted beam.

    No notehead is drawn: this is pure beam ink. ``gap_u`` punches a blank
    column through the middle, which is what suppression does to a bar that a
    stem crosses.
    """
    left = int(round(x - 0.5 * width_u * u))
    top = int(round(y - 0.5 * height_u * u))
    width = int(round(width_u * u))
    height = max(2, int(round(height_u * u)))
    right = left + width
    offset = int(round(slant_u * u))
    points = np.array(
        [
            [left, top],
            [right, top + offset],
            [right, top + offset + height],
            [left, top + height],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(image, [points], 0)
    if gap_u > 0:
        gap_left = int(round(x - 0.5 * gap_u * u))
        gap_right = gap_left + max(1, int(round(gap_u * u)))
        image[
            max(0, top - offset - 2):top + height + abs(offset) + 2,
            gap_left:gap_right,
        ] = 255


def _beamed_row(
    image: np.ndarray, positions, u: float, slant_u: float = 0.0
) -> None:
    """Draw heads, up-stems and one beam through the stems' tops."""
    stem_top = None
    stem_xs = []
    for x, y in positions:
        draw_notehead(image, x, y, "filled", u)
        stem_x = int(round(x + 0.55 * u))
        stem_xs.append(stem_x)
        stem_top = int(round(y - 3.2 * u))
        cv2.line(image, (stem_x, int(round(y))), (stem_x, stem_top), 0,
                 max(1, int(round(0.12 * u))))
    cv2.line(
        image,
        (stem_xs[0], stem_top),
        (stem_xs[-1], stem_top + int(round(slant_u * u))),
        0,
        max(2, int(round(0.28 * u))),
    )


def test_rejects_slanted_beam_bar_without_notehead():
    """A 3u-wide slanted bar is rejected, even around a head-sized window."""
    u = 16.0
    ink = np.zeros((90, 180), dtype=np.uint8)
    # 2.6u x 0.9u bar, tilted like the slanted 16th-note beams.
    points = np.array([[40, 45], [82, 40], [82, 52], [40, 57]], dtype=np.int32)
    cv2.fillPoly(ink, [points], 255)
    candidate = make_candidate(61, 48, width=18, height=12)
    candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([candidate], {1: make_band(ink)})

    assert accepted == []
    assert outgoing_reason(rejected) == "beam_fragment"


def test_rejects_beam_bar_split_by_stem_suppression():
    """A bar broken by suppression keeps one sparse component and is rejected."""
    u = 16.0
    ink = np.zeros((90, 180), dtype=np.uint8)
    cv2.rectangle(ink, (40, 34), (68, 45), 255, -1)
    # A wide blank column crossing every row but the last keeps the two halves
    # joined while making the component sparse, as stem suppression does.
    ink[34:45, 51:66] = 0
    # Fused evidence: a template-only candidate of this shape is already
    # caught by the earlier orientation gate, so this exercises the bar gate.
    candidate = make_candidate(
        54, 39, width=18, height=12, channels=("template", "component")
    )
    candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([candidate], {1: make_band(ink)})

    assert accepted == []
    assert outgoing_reason(rejected) == "beam_fragment"


def test_keeps_heads_at_different_positions_along_one_beam():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    positions = [
        (40 + 6.0 * u, 50 + 2.0 * u),
        (40 + 9.0 * u, 50 + 1.5 * u),
        (40 + 12.0 * u, 50 + 1.0 * u),
        (40 + 15.0 * u, 50 + 0.5 * u),
    ]
    _beamed_row(image, positions, u, slant_u=1.0)

    result = _detect_page(image)

    for x, y in positions:
        assert len(nearby(result.noteheads, x, y, tolerance=3.5)) == 1, (x, y)


def test_keeps_hollow_head_under_a_beam():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x, y = 40 + 10.0 * u, 50 + 2.0 * u
    draw_notehead(image, x, y, "hollow", u)
    stem_x = int(round(x + 0.55 * u))
    stem_top = int(round(y - 3.2 * u))
    cv2.line(image, (stem_x, int(round(y))), (stem_x, stem_top), 0,
             max(1, int(round(0.12 * u))))
    cv2.line(image, (stem_x, stem_top),
             (stem_x + int(round(2.4 * u)), stem_top + int(round(0.5 * u))), 0,
             max(2, int(round(0.28 * u))))

    result = _detect_page(image)

    matches = nearby(result.noteheads, x, y, tolerance=3.0)
    assert len(matches) == 1
    assert matches[0].notehead_type == "hollow"


def test_keeps_chord_attached_to_one_beam():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x, y = 40 + 9.0 * u, 50 + 2.0 * u
    draw_notehead(image, x, y, "filled", u)
    draw_notehead(image, x, y - u, "filled", u)
    stem_x = int(round(x + 0.55 * u))
    stem_top = int(round(y - 4.2 * u))
    cv2.line(image, (stem_x, int(round(y))), (stem_x, stem_top), 0,
             max(1, int(round(0.12 * u))))
    cv2.line(image, (stem_x, stem_top),
             (stem_x + int(round(2.2 * u)), stem_top), 0,
             max(2, int(round(0.28 * u))))

    result = _detect_page(image)

    assert len(nearby(result.noteheads, x, y, tolerance=2.5)) == 1
    assert len(nearby(result.noteheads, x, y - u, tolerance=2.5)) == 1


def test_rejects_beam_bar_on_a_ledger_line():
    u = 16
    image = make_score_image(systems=1, staff_space=u)
    x, y = 40 + 13.0 * u, 50 + 6.0 * u
    cv2.line(image, (int(x - 1.8 * u), int(y)), (int(x + 1.8 * u), int(y)), 0,
             max(1, int(round(0.10 * u))))
    _draw_beam_bar(image, x, y - 0.6 * u, u, width_u=2.4, height_u=0.8)

    result = _detect_page(image)

    assert not nearby(result.noteheads, x, y - 0.6 * u, tolerance=1.2 * u)


def test_beam_bar_gate_keeps_a_wide_head_merged_with_beam_ink():
    """Unit-level: a head merged with beam ink stays dense and head-wide."""
    u = 16.0
    ink = np.zeros((90, 180), dtype=np.uint8)
    # Head at (80, 40) with a beam stroke joined to its upper-right edge; the
    # component is wide but the middle rows still measure a head-wide run.
    cv2.ellipse(ink, (80, 40), (11, 8), -20, 0, 360, 255, -1)
    cv2.line(ink, (80, 34), (128, 22), 255, 5)
    band = make_band(ink)
    candidate = make_candidate(80, 40, width=18, height=12)
    candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([candidate], {1: band})

    assert len(accepted) == 1, outgoing_reason(rejected)


def test_beam_bar_gate_rejects_wide_shallow_bar_but_keeps_head():
    u = 16.0
    bar = np.zeros((90, 180), dtype=np.uint8)
    bar[35:44, 60:100] = 255  # 2.5u x 0.56u stroke
    band = make_band(bar)
    candidate = make_candidate(80, 40, width=18, height=12)
    candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([candidate], {1: band})

    assert accepted == []
    assert outgoing_reason(rejected) == "beam_fragment"

    head_ink = np.zeros((90, 180), dtype=np.uint8)
    cv2.ellipse(head_ink, (80, 40), (11, 8), -20, 0, 360, 255, -1)
    head = make_candidate(80, 40, width=18, height=12)
    head.diagnostics["staff_space"] = u
    accepted_head, rejected_head = filter_candidates(
        [head], {1: make_band(head_ink)}
    )

    assert rejected_head == []
    assert len(accepted_head) == 1


def test_rejects_narrow_stem_column_without_notehead():
    """A 0.5u-wide column is a stem/elbow, never a head (min width 0.83u)."""
    u = 16.0
    ink = np.zeros((90, 180), dtype=np.uint8)
    cv2.rectangle(ink, (79, 20), (86, 62), 255, -1)  # 8 x 43 px column
    candidate = make_candidate(
        82, 41, width=18, height=13, channels=("template", "component")
    )
    candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([candidate], {1: make_band(ink)})

    assert accepted == []
    assert outgoing_reason(rejected) == "fragment"
# --- Fix 7: template-hollow dot/notch artifacts -------------------------


def _notch_band(offset=(10, 10)) -> StaffBand:
    """An FP window: a stem stroke beside the edge of a neighbouring head.

    The two strokes are separate and trail diagonally, exactly like the
    template-only hollow guesses at (464, 403) and (218, 727) in the sample.
    """
    ink = np.zeros((40, 60), dtype=np.uint8)
    ox, oy = offset
    for x, y in (
        (ox + 6, oy + 1),
        (ox + 0, oy + 2), (ox + 1, oy + 2), (ox + 5, oy + 2), (ox + 6, oy + 2),
        (ox + 0, oy + 3), (ox + 1, oy + 3), (ox + 2, oy + 3),
        (ox + 5, oy + 3), (ox + 6, oy + 3),
        (ox + 2, oy + 4), (ox + 3, oy + 4),
    ):
        ink[y, x] = 255
    return make_band(ink)


def _split_ring_band(offset=(10, 10)) -> StaffBand:
    """A genuine hollow head whose ring a staff line cut into two arcs.

    This is the GT[127] shape at (349.5, 733.5): two arcs that still outline an
    oval, so the elongation stays low and the head must survive.
    """
    ink = np.zeros((40, 40), dtype=np.uint8)
    ox, oy = offset
    for x, y in (
        (ox + 0, oy + 0), (ox + 1, oy + 0), (ox + 2, oy + 0), (ox + 3, oy + 0),
        (ox + 4, oy + 0), (ox + 6, oy + 0),
        (ox + 0, oy + 1), (ox + 1, oy + 1), (ox + 2, oy + 1), (ox + 6, oy + 1),
        (ox + 0, oy + 2), (ox + 1, oy + 2), (ox + 5, oy + 2), (ox + 6, oy + 2),
        (ox + 3, oy + 3), (ox + 4, oy + 3), (ox + 5, oy + 3), (ox + 6, oy + 3),
        (ox + 1, oy + 4), (ox + 2, oy + 4), (ox + 3, oy + 4), (ox + 4, oy + 4),
        (ox + 5, oy + 4),
    ):
        ink[y, x] = 255
    return make_band(ink)


def test_rejects_template_hollow_notch_between_stem_and_head_edge():
    candidate = make_candidate(13, 12, width=7, height=5, kind="hollow")
    candidate.diagnostics["staff_space"] = 6.0
    # The real head whose edge the window clipped, one column to the left.
    neighbour = make_candidate(9, 14, width=7, height=5, kind="hollow")

    accepted, rejected = filter_candidates(
        [candidate, neighbour], {1: _notch_band()}
    )

    assert not any(item is candidate for item in accepted)
    assert outgoing_reason([item for item in rejected
                            if item.center_x == 13.0]) == "artifact"


def test_rejects_template_hollow_notch_beside_a_filled_head():
    candidate = make_candidate(43, 12, width=7, height=5, kind="hollow")
    candidate.diagnostics["staff_space"] = 6.0
    neighbour = make_candidate(39, 14, width=7, height=5, kind="filled")

    accepted, rejected = filter_candidates(
        [candidate, neighbour], {1: _notch_band(offset=(40, 10))}
    )

    assert not any(item is candidate for item in accepted)
    assert outgoing_reason([item for item in rejected
                            if item.center_x == 43.0]) == "artifact"


def test_keeps_a_split_hollow_ring_cut_by_a_staff_line():
    """Two arcs that outline an oval are a damaged head, not a dot."""
    candidate = make_candidate(13, 12, width=7, height=5, kind="hollow")
    candidate.diagnostics["staff_space"] = 6.0

    accepted, rejected = filter_candidates([candidate], {1: _split_ring_band()})

    assert len(accepted) == 1, outgoing_reason(rejected)


def test_keeps_a_genuine_small_hollow_head():
    u = 16.0
    ink = np.zeros((90, 180), dtype=np.uint8)
    cv2.ellipse(ink, (60, 40), (8, 6), -20, 0, 360, 255, 3)
    candidate = make_candidate(60, 40, width=17, height=13, kind="hollow")
    candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([candidate], {1: make_band(ink)})

    assert len(accepted) == 1, outgoing_reason(rejected)


def test_keeps_a_genuine_small_filled_head():
    u = 16.0
    ink = np.zeros((90, 180), dtype=np.uint8)
    cv2.ellipse(ink, (60, 40), (8, 6), -20, 0, 360, 255, -1)
    candidate = make_candidate(60, 40, width=17, height=13, kind="filled")
    candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([candidate], {1: make_band(ink)})

    assert len(accepted) == 1, outgoing_reason(rejected)


def test_keeps_adjacent_noteheads_of_different_pitches():
    u = 16.0
    ink = np.zeros((90, 180), dtype=np.uint8)
    cv2.ellipse(ink, (55, 40), (9, 6), -20, 0, 360, 255, -1)
    cv2.ellipse(ink, (73, 40), (9, 6), -20, 0, 360, 255, -1)
    band = make_band(ink)
    left = make_candidate(55, 40, width=17, height=12)
    right = make_candidate(73, 40, width=17, height=12)
    for candidate in (left, right):
        candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([left, right], {1: band})

    assert len(accepted) == 2, [item.reason for item in rejected]


def test_keeps_hollow_chord_second_at_half_a_space():
    u = 16.0
    ink = np.zeros((90, 180), dtype=np.uint8)
    cv2.ellipse(ink, (60, 40), (9, 6), -20, 0, 360, 255, 3)
    cv2.ellipse(ink, (60, 48), (9, 6), -20, 0, 360, 255, 3)
    band = make_band(ink)
    upper = make_candidate(60, 40, width=18, height=13, kind="hollow")
    lower = make_candidate(60, 48, width=18, height=13, kind="hollow")
    for candidate in (upper, lower):
        candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([upper, lower], {1: band})

    assert len(accepted) == 2, [item.reason for item in rejected]


def test_keeps_a_head_with_an_augmentation_dot():
    u = 16.0
    ink = np.zeros((90, 180), dtype=np.uint8)
    cv2.ellipse(ink, (60, 40), (9, 6), -20, 0, 360, 255, -1)
    cv2.circle(ink, (78, 36), 2, 255, -1)
    candidate = make_candidate(60, 40, width=18, height=13, kind="filled")
    candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([candidate], {1: make_band(ink)})

    assert len(accepted) == 1, outgoing_reason(rejected)
    assert (accepted[0].center_x, accepted[0].center_y) == (60.0, 40.0)


def test_keeps_a_head_with_a_staccato_dot_above_it():
    u = 16.0
    ink = np.zeros((90, 180), dtype=np.uint8)
    cv2.ellipse(ink, (60, 45), (9, 6), -20, 0, 360, 255, -1)
    cv2.circle(ink, (60, 31), 2, 255, -1)
    candidate = make_candidate(60, 45, width=18, height=13, kind="filled")
    candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([candidate], {1: make_band(ink)})

    assert len(accepted) == 1, outgoing_reason(rejected)


def test_keeps_a_template_only_genuine_hollow_head():
    """A small printed hollow head can be seen by the template alone."""
    u = 6.0
    ink = np.zeros((30, 30), dtype=np.uint8)
    cv2.ellipse(ink, (15, 15), (4, 3), -20, 0, 360, 255, 1)
    candidate = make_candidate(15, 15, width=8, height=7, kind="hollow")
    candidate.diagnostics["staff_space"] = u

    accepted, rejected = filter_candidates([candidate], {1: make_band(ink)})

    assert len(accepted) == 1, outgoing_reason(rejected)


@pytest.mark.skipif(not SAMPLE_PATH.exists(), reason="sample score is unavailable")
def test_sample_dot_artifacts_are_not_noteheads():
    preprocessed = preprocess_image(str(SAMPLE_PATH), threshold=200)
    binary = preprocessed["binary"]
    page = detect_clefs(binary, detect_staff_geometry(binary))
    result = detect_noteheads_debug(binary, page)

    for x, y in ((464.0, 403.0), (218.0, 727.0)):
        assert not nearby(result.noteheads, x, y, tolerance=3.5)
        reasons = [
            item.reason for item in result.rejected
            if abs(item.center_x - x) <= 3.5 and abs(item.center_y - y) <= 3.5
        ]
        assert "artifact" in reasons

    # The gate is narrow. It also fires on (85, 735), a duplicate fused window
    # on the same wedge ink as two already-duplicated proposals, so it was never
    # a prediction; the beam-stub false positives (e.g. the systems 1-2 stubs)
    # and every real head are untouched.
    fired = [(item.center_x, item.center_y) for item in result.rejected
             if item.reason == "artifact"]
    assert sorted(fired) == [(85.0, 735.0), (218.0, 727.0), (464.0, 403.0)]


@pytest.mark.skipif(not SAMPLE_PATH.exists(), reason="sample score is unavailable")
def test_sample_dot_fix_keeps_the_staff6_ledger_head():
    preprocessed = preprocess_image(str(SAMPLE_PATH), threshold=200)
    binary = preprocessed["binary"]
    page = detect_clefs(binary, detect_staff_geometry(binary))
    result = detect_noteheads_debug(binary, page)

    matches = nearby(result.noteheads, 263.5, 462.5, tolerance=3.5)
    assert len(matches) == 1
    assert matches[0].staff_id == 6
    assert matches[0].notehead_type == "hollow"
