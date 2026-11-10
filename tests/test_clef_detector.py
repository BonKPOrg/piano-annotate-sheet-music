"""Tests for Phase 03: clef identification."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.clef_detector import (
    ClefCandidate,
    attach_clef_dots,
    classify_clef,
    clef_search_region,
    clef_table,
    detect_clefs,
    draw_clefs,
    extract_clef_region,
    find_clef_candidates,
    load_clef_templates,
    match_clef_template,
    normalize_glyph,
    remove_staff_lines,
    save_clef_visualization,
    select_clef_candidate,
)
from src.config import DEFAULT_CONFIG
from src.image_processor import binarize_image, preprocess_image
from src.models import PageGeometry, StaffGeometry
from src.staff_detector import detect_staff_geometry
from tests.fixtures import make_score_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = PROJECT_ROOT / "samples" / "score.png"


def to_binary(image: np.ndarray) -> np.ndarray:
    return binarize_image(image, threshold=200)


def detect_page(
    clefs: tuple[str | None, str | None] = ("treble", "bass"),
    systems: int = 1,
    staff_space: int = 16,
):
    """Build a synthetic page and run Phase 02 + Phase 03 on it."""
    image = make_score_image(
        systems=systems,
        staff_space=staff_space,
        clefs=clefs,
    )
    binary = to_binary(image)
    page = detect_staff_geometry(binary)
    detect_clefs(binary, page)
    return image, binary, page


def make_staff(
    position: str = "upper",
    staff_space: float = 16.0,
    left: int = 0,
    top: float = 50.0,
) -> StaffGeometry:
    lines = [top + index * staff_space for index in range(5)]
    return StaffGeometry(
        staff_id=1,
        system_id=1,
        position=position,
        staff_space=staff_space,
        line_y=lines,
        bbox=(left, int(top), left + 200, int(lines[-1])),
    )


def make_candidate(glyph: np.ndarray) -> ClefCandidate:
    return ClefCandidate(
        x=0,
        y=0,
        width=glyph.shape[1],
        height=glyph.shape[0],
        area=int((glyph > 0).sum()),
        glyph=glyph,
    )


# ---------------------------------------------------------------------------
# 03.1 Search region and staff-line removal
# ---------------------------------------------------------------------------

def test_search_region_wraps_the_staff_start():
    _image, _binary, page = detect_page()
    staff = page.systems[0].staves[0]

    x1, y1, x2, y2 = clef_search_region(staff)

    assert x1 == staff.left
    assert x2 == pytest.approx(
        staff.left + DEFAULT_CONFIG.clef_search_width_u * staff.staff_space,
        abs=1,
    )
    assert y1 < staff.top
    assert y2 > staff.bottom


def test_search_region_is_clipped_to_image_bounds():
    staff = make_staff(top=10.0, left=0)
    binary = np.zeros((100, 300), dtype=np.uint8)

    region, origin = extract_clef_region(binary, staff)

    assert origin == (0, 0)
    assert region.shape == (100, int(5.0 * staff.staff_space))


def test_remove_staff_lines_reconnects_a_cut_glyph():
    region = np.zeros((60, 60), dtype=np.uint8)
    for y in (10, 20, 30, 40, 50):
        region[y, :] = 255
    region[3:58, 20:24] = 255  # vertical glyph crossing every line

    cleaned = remove_staff_lines(
        region,
        line_y=[10, 20, 30, 40, 50],
        region_top=0,
        staff_space=10.0,
    )

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        cleaned, connectivity=8
    )
    glyphs = [stats[i] for i in range(1, count) if stats[i][4] > 20]

    assert len(glyphs) == 1
    assert glyphs[0][3] >= 50  # height spans the original glyph


# ---------------------------------------------------------------------------
# 03.2 Candidate extraction
# ---------------------------------------------------------------------------

def test_candidates_reject_brace_and_far_right_glyphs():
    region = np.zeros((120, 100), dtype=np.uint8)
    region[20:100, 0:2] = 255     # brace: thin and tall
    region[10:70, 20:40] = 255    # clef-sized glyph
    region[30:60, 70:82] = 255    # time-signature-sized glyph, far right

    candidates = find_clef_candidates(region, staff_space=10.0)
    xs = [candidate.x for candidate in candidates]

    assert 0 not in xs
    assert 20 in xs
    assert 70 in xs

    chosen = select_clef_candidate(candidates, staff_space=10.0)
    assert chosen is not None
    assert chosen.x == 20


def test_attach_clef_dots_joins_nearby_blobs():
    region = np.zeros((60, 60), dtype=np.uint8)
    region[10:50, 5:25] = 255   # main glyph
    region[20:24, 30:34] = 255  # first dot
    region[32:36, 30:34] = 255  # second dot

    candidates = find_clef_candidates(region, staff_space=10.0)
    chosen = select_clef_candidate(candidates, staff_space=10.0)
    assert chosen is not None
    assert chosen.width == 20  # dots are filtered out on their own

    merged = attach_clef_dots(region, chosen, staff_space=10.0)

    assert merged.width >= 29
    assert merged.x == chosen.x
    assert merged.area > chosen.area


def test_select_returns_none_without_candidates():
    assert select_clef_candidate([], staff_space=10.0) is None


# ---------------------------------------------------------------------------
# 03.3 Normalization and template matching
# ---------------------------------------------------------------------------

def test_normalize_glyph_preserves_aspect_and_centers():
    glyph = np.full((30, 10), 255, dtype=np.uint8)

    normalized = normalize_glyph(glyph, size=64)

    assert normalized.shape == (64, 64)
    ys, xs = np.nonzero(normalized)
    assert ys.max() - ys.min() + 1 == 56
    assert 18 <= xs.max() - xs.min() + 1 <= 19
    assert abs((ys.min() + ys.max()) / 2.0 - 31.5) <= 1.0
    assert abs((xs.min() + xs.max()) / 2.0 - 31.5) <= 1.0


def test_normalize_glyph_rejects_empty_input():
    with pytest.raises(ValueError):
        normalize_glyph(np.zeros((20, 20), dtype=np.uint8), size=64)


def test_templates_load_as_normalized_pair():
    templates = load_clef_templates()

    assert set(templates) == {"treble", "bass"}
    assert all(template.shape == (64, 64) for template in templates.values())


def test_template_matching_prefers_the_correct_clef():
    templates = load_clef_templates()

    treble_self = match_clef_template(templates["treble"], templates["treble"])
    treble_vs_bass = match_clef_template(
        templates["treble"], templates["bass"]
    )
    bass_self = match_clef_template(templates["bass"], templates["bass"])
    bass_vs_treble = match_clef_template(templates["bass"], templates["treble"])

    assert treble_self == pytest.approx(1.0, abs=1e-3)
    assert bass_self == pytest.approx(1.0, abs=1e-3)
    assert treble_self > treble_vs_bass + 0.2
    assert bass_self > bass_vs_treble + 0.2


# ---------------------------------------------------------------------------
# 03.4 Classification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "clefs, expected",
    [
        (("treble", "bass"), ["treble", "bass"]),
        (("bass", "treble"), ["bass", "treble"]),
    ],
)
def test_synthetic_clefs_are_classified_from_the_glyph(clefs, expected):
    swapped = expected == ["bass", "treble"]
    if swapped:
        with pytest.warns(RuntimeWarning) as records:
            _image, _binary, page = detect_page(clefs=clefs)
    else:
        records = []
        _image, _binary, page = detect_page(clefs=clefs)

    staves = page.systems[0].staves
    assert [staff.clef for staff in staves] == expected
    assert all(staff.clef_source == "template" for staff in staves)
    assert all(staff.clef_confidence >= DEFAULT_CONFIG.clef_min_score for staff in staves)

    assert all(staff.clef_conflict is swapped for staff in staves)
    if swapped:
        assert len(records) == 2


def test_missing_clef_falls_back_to_the_piano_prior():
    with pytest.warns(RuntimeWarning):
        _image, _binary, page = detect_page(clefs=(None, None))

    upper, lower = page.systems[0].staves

    assert upper.clef == "treble"
    assert lower.clef == "bass"
    assert upper.clef_source == "prior"
    assert lower.clef_source == "prior"
    assert upper.clef_confidence == pytest.approx(
        DEFAULT_CONFIG.clef_prior_confidence
    )
    assert upper.clef_conflict is False
    assert lower.clef_conflict is False


def test_ambiguous_margin_falls_back_to_the_prior():
    image = make_score_image(clefs=("treble", "bass"))
    binary = to_binary(image)
    page = detect_staff_geometry(binary)
    staff = page.systems[0].staves[0]

    region, origin = extract_clef_region(binary, staff)
    cleaned = remove_staff_lines(
        region, staff.line_y, origin[1], staff.staff_space
    )
    candidate = select_clef_candidate(
        find_clef_candidates(cleaned, staff.staff_space), staff.staff_space
    )
    assert candidate is not None

    # An impossible margin forces the ambiguity path even for a perfect glyph.
    config = replace(DEFAULT_CONFIG, clef_min_margin=1.1)
    with pytest.warns(RuntimeWarning):
        decision = classify_clef(
            candidate, staff, load_clef_templates(), config
        )

    assert decision.clef == "treble"
    assert decision.source == "prior"
    assert decision.conflict is False


def test_unknown_glyph_falls_back_to_the_prior():
    staff = make_staff(position="upper", staff_space=16.0)
    glyph = np.zeros((40, 16), dtype=np.uint8)
    glyph[2:38, 6:10] = 255  # 2.5u tall bar: not a plausible G clef

    with pytest.warns(RuntimeWarning):
        decision = classify_clef(
            make_candidate(glyph), staff, load_clef_templates()
        )

    assert decision.clef == "treble"
    assert decision.source == "prior"


def test_unknown_glyph_on_single_staff_is_unresolved():
    staff = make_staff(position="single", staff_space=16.0)
    glyph = np.zeros((40, 16), dtype=np.uint8)
    glyph[2:38, 6:10] = 255

    with pytest.warns(RuntimeWarning):
        decision = classify_clef(
            make_candidate(glyph), staff, load_clef_templates()
        )

    assert decision.clef is None
    assert decision.source == "unresolved"
    assert decision.confidence == 0.0


# ---------------------------------------------------------------------------
# 03.5 Page integration
# ---------------------------------------------------------------------------

def test_detect_clefs_returns_the_same_page():
    image = make_score_image(clefs=("treble", "bass"))
    binary = to_binary(image)
    page = detect_staff_geometry(binary)

    assert detect_clefs(binary, page) is page


def test_detect_clefs_ignores_a_page_without_systems():
    page = PageGeometry(width=10, height=10, staff_space=8.0)
    binary = np.zeros((10, 10), dtype=np.uint8)

    assert detect_clefs(binary, page) is page


def test_clef_table_and_json_include_clef_metadata():
    _image, _binary, page = detect_page()
    table = clef_table(page)

    assert len(table) == len(list(page.iter_staves())) == 2
    assert set(table[0]) == {
        "staff_id",
        "system_id",
        "position",
        "clef",
        "confidence",
        "source",
        "conflict",
    }
    assert [row["clef"] for row in table] == ["treble", "bass"]

    payload = json.loads(json.dumps(page.to_dict()))
    staff_payload = payload["systems"][0]["staves"][0]
    assert staff_payload["clef"] == "treble"
    assert staff_payload["clef_source"] == "template"
    assert staff_payload["clef_conflict"] is False
    assert 0.0 <= staff_payload["clef_confidence"] <= 1.0


def test_draw_and_save_clef_visualization(tmp_path):
    image, binary, page = detect_page()

    drawing = draw_clefs(image, page, binary=binary)
    assert drawing.shape == (image.shape[0], image.shape[1], 3)

    saved = save_clef_visualization(
        drawing, tmp_path / "nested" / "clefs.png"
    )
    assert saved.exists()
    assert saved.stat().st_size > 0


# ---------------------------------------------------------------------------
# 03.6 Real sample
# ---------------------------------------------------------------------------

def test_real_sample_assigns_five_treble_and_five_bass_staves():
    result = preprocess_image(str(SAMPLE_PATH))
    page = detect_staff_geometry(result["binary"])
    detect_clefs(result["binary"], page)

    upper = [
        staff for staff in page.iter_staves() if staff.position == "upper"
    ]
    lower = [
        staff for staff in page.iter_staves() if staff.position == "lower"
    ]

    assert len(upper) == len(lower) == 5
    assert all(staff.clef == "treble" for staff in upper)
    assert all(staff.clef == "bass" for staff in lower)
    assert all(staff.clef_source == "template" for staff in page.iter_staves())
    assert all(
        staff.clef_confidence >= DEFAULT_CONFIG.clef_min_score
        for staff in page.iter_staves()
    )
    assert all(not staff.clef_conflict for staff in page.iter_staves())
