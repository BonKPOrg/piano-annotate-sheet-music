"""Tests for Phase 02: staff, system and measure geometry."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.image_processor import binarize_image, preprocess_image
from src.staff_detector import (
    detect_barlines,
    detect_horizontal_lines,
    detect_ledger_lines,
    detect_staff_geometry,
    draw_staff_geometry,
    estimate_staff_space,
    save_staff_geometry,
)
from tests.fixtures import make_blank_image, make_score_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = PROJECT_ROOT / "samples" / "score.png"


def to_binary(image: np.ndarray) -> np.ndarray:
    return binarize_image(image, threshold=200)


# ---------------------------------------------------------------------------
# 02.1 Horizontal line detection
# ---------------------------------------------------------------------------

def test_detects_ten_staff_lines_for_one_system():
    image = make_score_image(systems=1, staff_space=16)
    lines = detect_horizontal_lines(to_binary(image))

    assert len(lines) == 10
    assert all(line.width > 500 for line in lines)


def test_estimates_staff_space():
    image = make_score_image(systems=1, staff_space=16)
    lines = detect_horizontal_lines(to_binary(image))

    assert estimate_staff_space(lines) == pytest.approx(16.0, rel=0.05)


def test_staff_space_tolerates_different_resolutions():
    for u in (12, 16, 24):
        image = make_score_image(systems=1, staff_space=u, measures=2)
        lines = detect_horizontal_lines(to_binary(image))

        assert estimate_staff_space(lines) == pytest.approx(u, rel=0.05)


# ---------------------------------------------------------------------------
# 02.2 Staff and system grouping
# ---------------------------------------------------------------------------

def test_single_system_has_two_staves():
    page = detect_staff_geometry(
        to_binary(make_score_image(systems=1, staff_space=16))
    )

    assert len(page.systems) == 1
    system = page.systems[0]

    assert len(system.staves) == 2
    assert [staff.position for staff in system.staves] == ["upper", "lower"]
    assert system.upper is not None
    assert system.lower is not None
    assert all(len(staff.line_y) == 5 for staff in system.staves)


def test_multiple_systems_are_separated():
    page = detect_staff_geometry(
        to_binary(make_score_image(systems=3, staff_space=16))
    )

    assert len(page.systems) == 3
    assert page.staff_count == 6
    assert page.line_count == 30
    assert [system.system_id for system in page.systems] == [1, 2, 3]
    assert all(len(system.staves) == 2 for system in page.systems)


def test_missing_staff_line_is_repaired():
    image = make_score_image(systems=1, staff_space=16, measures=2)
    u = 16
    missing_y = 50 + 2 * u

    cv2.line(
        image,
        (20, missing_y),
        (image.shape[1] - 20, missing_y),
        255,
        5,
    )

    page = detect_staff_geometry(to_binary(image))
    upper = page.systems[0].staves[0]

    assert len(upper.line_y) == 5
    assert np.allclose(np.diff(upper.line_y), u, atol=1.5)


def test_ledger_line_is_not_a_staff_line():
    image = make_score_image(
        systems=1, staff_space=16, measures=2, add_ledger=True
    )
    binary = to_binary(image)

    page = detect_staff_geometry(binary)
    upper = page.systems[0].staves[0]

    staff_ys = [y for staff in page.iter_staves() for y in staff.line_y]
    ledgers = detect_ledger_lines(binary, page.staff_space, staff_ys)

    assert len(upper.line_y) == 5
    assert len(ledgers) >= 1
    assert len(upper.ledger_lines) >= 1


def test_raises_on_blank_image():
    with pytest.raises(ValueError):
        detect_staff_geometry(to_binary(make_blank_image()))


# ---------------------------------------------------------------------------
# 02.3 Barlines and measures
# ---------------------------------------------------------------------------

def test_measures_are_segmented_left_to_right():
    page = detect_staff_geometry(
        to_binary(make_score_image(systems=1, staff_space=16, measures=4))
    )
    measures = page.systems[0].staves[0].measures

    assert len(measures) == 4
    assert [measure.index for measure in measures] == [1, 2, 3, 4]
    assert all(
        left.x_end <= right.x_start + 0.5
        for left, right in zip(measures, measures[1:])
    )
    assert len(page.systems[0].barline_x) >= 4


def test_barlines_span_and_are_detected_on_both_staves():
    binary = to_binary(make_score_image(systems=1, staff_space=16, measures=3))
    page = detect_staff_geometry(binary)
    system = page.systems[0]

    barlines = detect_barlines(binary, system)

    assert len(barlines) >= 4
    for x in barlines:
        assert system.bbox[0] - 24 <= x <= system.bbox[2] + 24


def test_vertical_stem_is_not_a_barline():
    u = 16
    image = make_score_image(
        systems=1, staff_space=u, measures=3, add_stem=True
    )
    page = detect_staff_geometry(to_binary(image))
    system = page.systems[0]

    stem_x = 40 + (9 * u) / 2.0

    assert len(system.staves[0].measures) == 3
    assert all(abs(x - stem_x) > u for x in system.barline_x)


# ---------------------------------------------------------------------------
# 02.4 / 02.5 Models, drawing and export
# ---------------------------------------------------------------------------

def test_geometry_is_json_serializable():
    page = detect_staff_geometry(
        to_binary(make_score_image(systems=2, staff_space=16))
    )

    payload = page.to_dict()
    serialized = json.dumps(payload)

    assert payload["system_count"] == 2
    assert payload["staff_count"] == 4
    assert payload["staff_space"] == pytest.approx(16.0, rel=0.05)
    assert "systems" in json.loads(serialized)


def test_draw_and_save_visualization(tmp_path):
    image = make_score_image(systems=1, staff_space=16, measures=2)
    page = detect_staff_geometry(to_binary(image))

    drawing = draw_staff_geometry(image, page)
    assert drawing.shape[:2] == image.shape[:2]
    assert drawing.ndim == 3

    output = tmp_path / "nested" / "staff_geometry.png"
    saved = save_staff_geometry(drawing, output)

    assert saved.exists()
    assert saved.stat().st_size > 0


# ---------------------------------------------------------------------------
# 02.6 Real sample
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not SAMPLE_PATH.exists(), reason="sample image missing")
def test_real_sample_page_structure():
    result = preprocess_image(str(SAMPLE_PATH))
    page = detect_staff_geometry(result["binary"])

    assert page.line_count == 50
    assert page.staff_count == 10
    assert len(page.systems) == 5
    assert page.staff_space == pytest.approx(6.0, abs=0.75)

    for system in page.systems:
        assert len(system.staves) == 2
        assert system.upper is not None
        assert system.lower is not None
        assert len(system.staves[0].measures) >= 1
        assert len(system.barline_x) >= 2


@pytest.mark.skipif(not SAMPLE_PATH.exists(), reason="sample image missing")
def test_real_sample_staff_spacing_is_consistent():
    result = preprocess_image(str(SAMPLE_PATH))
    page = detect_staff_geometry(result["binary"])

    for staff in page.iter_staves():
        gaps = np.diff(staff.line_y)
        assert np.allclose(gaps, page.staff_space, atol=0.75)


@pytest.mark.skipif(not SAMPLE_PATH.exists(), reason="sample image missing")
def test_real_sample_measure_counts_match_printed_numbers():
    """The score is numbered 1, 4, 10, 15, 20 at system starts."""
    result = preprocess_image(str(SAMPLE_PATH))
    page = detect_staff_geometry(result["binary"])

    counts = [len(system.staves[0].measures) for system in page.systems]

    assert counts == [3, 6, 5, 5, 5]
    assert sum(counts) == 24
