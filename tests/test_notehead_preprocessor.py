"""Tests for Phase 04 staff-band preprocessing."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.config import DEFAULT_CONFIG
from src.image_processor import binarize_image
from src.notehead_preprocessor import (
    StaffBand,
    band_bounds,
    build_beam_mask,
    build_line_mask,
    build_stem_mask,
    extract_staff_band,
    prepare_staff_band,
    remove_lines_from_band,
    restore_notehead_ink,
    save_preprocessing_debug,
)
from src.staff_detector import detect_staff_geometry
from tests.fixtures import make_score_image


def make_page(staff_space: int = 16):
    image = make_score_image(systems=1, staff_space=staff_space)
    binary = binarize_image(image, threshold=200)
    page = detect_staff_geometry(binary)
    return binary, page


def first_staff():
    binary, page = make_page()
    return binary, next(page.iter_staves())


# ---------------------------------------------------------------------------
# Band extraction
# ---------------------------------------------------------------------------

def test_extract_staff_band_shape_and_offset():
    binary, staff = first_staff()
    band, (x_offset, y_offset) = extract_staff_band(binary, staff)

    x1, y1, x2, y2 = band_bounds(binary, staff)
    assert band.shape == (y2 - y1, x2 - x1)
    assert (x_offset, y_offset) == (x1, y1)


def test_extract_staff_band_covers_four_staff_spaces():
    binary, staff = first_staff()
    band, (_x, y_offset) = extract_staff_band(binary, staff)
    u = staff.staff_space

    # The margin is clipped at the page edge, so compare against the
    # clipped expectation rather than the raw top - 4u value.
    expected_top = max(0, int(round(staff.top - 4.0 * u)))
    assert y_offset == expected_top
    expected_bottom = min(binary.shape[0] - 1, int(round(staff.bottom + 4.0 * u)))
    assert y_offset + band.shape[0] - 1 >= expected_bottom


def test_extract_staff_band_does_not_mutate_binary():
    binary, staff = first_staff()
    before = binary.copy()
    extract_staff_band(binary, staff)

    assert np.array_equal(binary, before)


def test_band_bounds_clip_to_image_edges():
    binary, staff = first_staff()
    clipped = replace(staff, line_y=[1.0, 17.0, 33.0, 49.0, 65.0])
    x1, y1, x2, y2 = band_bounds(binary, clipped)

    assert y1 == 0
    assert 0 <= x1 < x2 <= binary.shape[1]
    assert y2 <= binary.shape[0]


# ---------------------------------------------------------------------------
# Line mask
# ---------------------------------------------------------------------------

def test_build_line_mask_covers_staff_row_ink():
    band = np.zeros((80, 200), dtype=np.uint8)
    band[30:32, :] = 255
    mask = build_line_mask(band, [30.0], origin_y=0, staff_space=16)

    assert mask[30:32, 100].min() == 255


def test_build_line_mask_ignores_blank_rows():
    band = np.zeros((80, 200), dtype=np.uint8)
    mask = build_line_mask(band, [30.0], origin_y=0, staff_space=16)

    assert not np.any(mask)


def test_build_line_mask_adds_explicit_ledger_span():
    from src.models import HorizontalLine

    band = np.zeros((80, 200), dtype=np.uint8)
    ledger = HorizontalLine(y=20.0, x_start=60, x_end=110, thickness=1, is_ledger=True)
    mask = build_line_mask(
        band,
        [30.0],
        origin_y=0,
        staff_space=16,
        ledger_lines=[ledger],
        origin_x=0,
    )

    assert np.count_nonzero(mask[:, 60:111]) > 0
    assert not np.any(mask[:, :40])


# ---------------------------------------------------------------------------
# Dense-row regression: notehead ink must survive staff-line suppression
# ---------------------------------------------------------------------------

#
# A staff line is one long horizontal run; a notehead is a compact blob whose
# widest row is only a few pixels. The fixtures below make the *row* look like
# a line (>= 30 % ink coverage) while the heads in it stay compact, which is
# the interaction that used to erase whole rows of noteheads.

def dense_filled_heads_band(head_y: int = 28, width: int = 200) -> np.ndarray:
    """Seven filled heads in one row, plus a full-width staff line on it."""
    band = np.zeros((60, width), dtype=np.uint8)
    for x in (20, 45, 70, 95, 120, 145, 170):
        cv2.ellipse(band, (x, head_y), (7, 6), 0, 0, 360, 255, -1)
    band[head_y, :] = 255  # the staff line crossing every head
    return band


def test_dense_row_line_mask_keeps_filled_notehead_ink():
    band = dense_filled_heads_band()
    original = band.copy()
    mask = build_line_mask(band, [28.0], origin_y=0, staff_space=16)
    working = remove_lines_from_band(band, mask)

    # Row 27 carries 45 % ink, so the old row rule wiped it across the band.
    assert (band[27] > 0).mean() >= 0.30
    assert working[27, 95] == 255  # head ink just above the line survives
    assert working[29, 95] == 255  # and just below it
    assert working[26, 70] == 255
    # The line itself, away from any head, is still removed.
    assert mask[28, 5] == 255
    assert working[28, 5] == 0
    assert np.array_equal(band, original)


def test_dense_row_line_mask_keeps_beamed_notehead_ink():
    band = np.zeros((70, 200), dtype=np.uint8)
    band[10:13, 20:181] = 255  # beam
    for x in (20, 45, 70, 95, 120, 145, 170):
        cv2.line(band, (x, 11), (x, 34), 255, 2)  # stems
        cv2.ellipse(band, (x, 30), (7, 5), 0, 0, 360, 255, -1)  # heads

    mask = build_line_mask(band, [22.0, 38.0], origin_y=0, staff_space=16)
    working = remove_lines_from_band(band, mask)

    # Rows 27-29 are inside the heads and above the 30 % coverage gate.
    assert (band[28] > 0).mean() >= 0.30
    assert np.count_nonzero(working[25:35, 88:103]) > 20
    assert working[28, 95] == 255
    # The beam is a long run and is still suppressed.
    assert mask[11, 100] == 255
    assert working[11, 100] == 0


def test_dense_row_line_mask_keeps_hollow_ring_evidence():
    band = np.zeros((60, 200), dtype=np.uint8)
    band[14:17, 20:181] = 255  # beam above the chord
    for x in (25, 45, 65, 85, 105, 125, 145, 165, 185):
        cv2.ellipse(band, (x, 28), (7, 6), 0, 0, 360, 255, 2)  # hollow rings
        cv2.line(band, (x + 7, 15), (x + 7, 40), 255, 2)  # stem on the right
    band[28, :] = 255  # staff line through the ring walls

    mask = build_line_mask(band, [28.0], origin_y=0, staff_space=16)
    working = remove_lines_from_band(band, mask)

    assert (band[24] > 0).mean() >= 0.30  # ring walls + stems: old rule fired
    ring = working[21:36, 77:94]
    assert np.count_nonzero(ring) >= 10  # arcs above/below the line survive
    assert working[24, 79] == 255  # upper-left arc (row would be wiped before)
    assert working[33, 85] == 255  # lower arc under the line
    assert working[25, 85] == 0  # interior stays open: still a hollow ring
    assert working[31, 85] == 0


def test_line_mask_still_clears_plain_staff_rows():
    band = np.zeros((60, 200), dtype=np.uint8)
    band[28, :] = 255
    cv2.ellipse(band, (95, 28), (7, 6), 0, 0, 360, 255, -1)

    mask = build_line_mask(band, [28.0], origin_y=0, staff_space=16)

    assert mask[28, 5] == 255
    assert mask[28, 195] == 255


# ---------------------------------------------------------------------------
# Pixel-level line mask: a component bbox must not erase notehead rows
# ---------------------------------------------------------------------------

def large_horizontal_component_band(
    staff_space: int = 16, hollow: bool = False
):
    """A four-row horizontal component containing a head in its empty rows.

    Rows y-2, y-1 and y+1 carry long runs that connect vertically to the
    full-width staff line at y, so all four rows become one opened component.
    The head sits in the gap between the long runs, so its own horizontal
    runs are short and never belong to the opened component. Filling the
    component bbox would erase those head rows; filling only the opened
    pixels must keep them.
    """
    u = int(staff_space)
    width = 20 * u
    height = 6 * u
    y = height // 2
    cx = width // 2
    gap = 2 * u
    band = np.zeros((height, width), dtype=np.uint8)
    band[y, :] = 255
    for row in (y - 2, y - 1, y + 1):
        band[row, 0:cx - gap] = 255
        band[row, cx + gap:width] = 255
    rx = max(3, int(round(0.45 * u)))
    ry = max(2, int(round(0.35 * u)))
    thickness = 2 if hollow else -1
    cv2.ellipse(band, (cx, y), (rx, ry), 0, 0, 360, 255, thickness)
    return band, y, cx, rx, ry


def test_line_mask_does_not_fill_large_component_bbox():
    band, y, cx, _rx, _ry = large_horizontal_component_band()
    mask = build_line_mask(band, [float(y)], origin_y=0, staff_space=16)

    # Long stroke pixels are still selected.
    assert mask[y - 2, 0] == 255
    assert mask[y - 1, band.shape[1] - 1] == 255
    # The head columns are inside the component bbox but are not opened
    # stroke pixels, so they must not be painted.
    assert mask[y - 2, cx] == 0
    assert mask[y - 1, cx] == 0
    assert mask[y + 1, cx] == 0
    # The staff line itself is still removed.
    assert mask[y, cx] == 255


def test_line_mask_keeps_filled_head_intersecting_staff_line():
    band, y, cx, _rx, _ry = large_horizontal_component_band()
    mask = build_line_mask(band, [float(y)], origin_y=0, staff_space=16)
    working = remove_lines_from_band(band, mask)

    assert working[y, cx] == 0  # line ink is removed
    assert working[y - 2, cx] == 255  # head ink above the line survives
    assert working[y - 1, cx] == 255
    assert working[y + 1, cx] == 255  # head ink below the line survives
    assert np.count_nonzero(working[y - 4:y + 5, cx - 8:cx + 9]) > 30


def test_line_mask_keeps_hollow_ring_intersecting_staff_line():
    band, y, cx, rx, _ry = large_horizontal_component_band(hollow=True)
    mask = build_line_mask(band, [float(y)], origin_y=0, staff_space=16)
    working = remove_lines_from_band(band, mask)
    window = working[y - 4:y + 5, cx - rx - 2:cx + rx + 3]

    assert working[y, cx] == 0  # interior stays open
    assert working[y - 1, cx - rx + 1] == 255  # left wall above line
    assert working[y - 1, cx + rx - 1] == 255  # right wall above line
    assert working[y + 1, cx - rx + 1] == 255  # left wall below line
    assert np.count_nonzero(window) >= 50


def test_line_mask_keeps_short_marks_and_compact_ink():
    band = np.zeros((80, 300), dtype=np.uint8)
    band[40, :] = 255  # staff line
    band[20, 50:60] = 255  # short horizontal mark
    band[50:70, 200:220] = 255  # unrelated compact block

    mask = build_line_mask(band, [40.0], origin_y=0, staff_space=16)

    assert not np.any(mask[20, 50:60])
    assert not np.any(mask[50:70, 200:220])
    assert np.count_nonzero(mask) == band.shape[1]  # only the line row


@pytest.mark.parametrize("staff_space", [6, 10, 16, 20])
def test_line_mask_works_for_multiple_staff_spacings(staff_space):
    band, y, cx, _rx, _ry = large_horizontal_component_band(staff_space)
    mask = build_line_mask(
        band, [float(y)], origin_y=0, staff_space=staff_space
    )

    assert mask[y, cx] == 255  # line pixel
    assert mask[y - 1, cx] == 0  # head pixel inside the component bbox
    assert mask[y - 1, 0] == 255  # long stroke pixel
    assert mask[y - 2, band.shape[1] - 1] == 255


def test_build_line_mask_does_not_mutate_band():
    band, y, _cx, _rx, _ry = large_horizontal_component_band()
    before = band.copy()

    build_line_mask(band, [float(y)], origin_y=0, staff_space=16)

    assert np.array_equal(band, before)


# ---------------------------------------------------------------------------
# Stem and beam masks
# ---------------------------------------------------------------------------

def test_build_stem_mask_finds_vertical_stroke():
    band = np.zeros((100, 120), dtype=np.uint8)
    cv2.line(band, (40, 10), (40, 90), 255, 2)
    mask = build_stem_mask(band, 16.0)

    assert np.count_nonzero(mask[:, 38:43]) > 0


def test_build_stem_mask_keeps_compact_head():
    band = np.zeros((100, 120), dtype=np.uint8)
    cv2.ellipse(band, (40, 50), (11, 8), -20, 0, 360, 255, -1)
    mask = build_stem_mask(band, 16.0)

    assert not np.any(mask)


def test_build_beam_mask_finds_slanted_stroke():
    # A perfectly horizontal beam is already removed by the line mask; this
    # mask targets slanted/thick beams whose bbox is sparsely filled.
    band = np.zeros((100, 200), dtype=np.uint8)
    cv2.line(band, (20, 62), (90, 50), 255, 4)
    mask = build_beam_mask(band, 16.0)

    assert np.count_nonzero(mask[45:65, 20:91]) > 0


def test_build_beam_mask_keeps_notehead():
    band = np.zeros((100, 200), dtype=np.uint8)
    cv2.ellipse(band, (60, 50), (11, 8), -20, 0, 360, 255, -1)
    mask = build_beam_mask(band, 16.0)

    assert not np.any(mask)


# ---------------------------------------------------------------------------
# Suppression and restoration
# ---------------------------------------------------------------------------

def test_remove_lines_returns_copy_and_clears_masked_pixels():
    band = np.zeros((40, 60), dtype=np.uint8)
    band[:, :] = 255
    line_mask = np.zeros_like(band)
    line_mask[10:12, :] = 255
    before = band.copy()

    working = remove_lines_from_band(band, line_mask)

    assert np.array_equal(band, before)
    assert not np.any(working[10:12, :])
    assert np.all(working[0:10, :] == 255)


def test_remove_lines_combines_stem_and_beam_masks():
    band = np.full((40, 60), 255, dtype=np.uint8)
    stem = np.zeros_like(band)
    stem[:, 10:12] = 255
    beam = np.zeros_like(band)
    beam[20:22, :] = 255

    working = remove_lines_from_band(band, np.zeros_like(band), stem, beam_mask=beam)

    assert not np.any(working[:, 10:12])
    assert not np.any(working[20:22, :])


def test_restore_bridges_only_masked_rows():
    suppressed = np.zeros((40, 40), dtype=np.uint8)
    original = suppressed.copy()
    suppressed[10:14, 10:20] = 255
    suppressed[18:22, 10:20] = 255
    line_mask = np.zeros_like(suppressed)
    line_mask[14:18, :] = 255

    restored = restore_notehead_ink(suppressed, original, line_mask, 16.0)

    assert np.count_nonzero(restored[14:18, 10:20]) > 0
    assert np.array_equal(restored[0:10, :], suppressed[0:10, :])


def test_restore_returns_copy_when_mask_empty():
    suppressed = np.zeros((20, 20), dtype=np.uint8)
    restored = restore_notehead_ink(suppressed, suppressed, np.zeros_like(suppressed), 16.0)

    assert restored is not suppressed
    assert np.array_equal(restored, suppressed)


# ---------------------------------------------------------------------------
# Full preparation and debug output
# ---------------------------------------------------------------------------

def test_prepare_staff_band_populates_all_arrays():
    binary, staff = first_staff()
    state = prepare_staff_band(binary, staff)

    assert isinstance(state, StaffBand)
    assert state.band.shape == state.restored.shape == state.suppressed.shape
    assert state.line_mask.shape == state.stem_mask.shape == state.beam_mask.shape
    assert state.origin[0] == staff.left


def test_prepare_staff_band_preserves_page_binary():
    binary, staff = first_staff()
    before = binary.copy()
    state = prepare_staff_band(binary, staff)

    assert np.array_equal(binary, before)
    # Every derived array is a copy, not a view into the page binary.
    state.restored[:] = 255
    state.suppressed[:] = 0
    state.line_mask[:] = 255
    assert np.array_equal(binary, before)


def test_prepare_staff_band_on_synthetic_fixture_still_clears_lines():
    binary, staff = first_staff()
    before = binary.copy()
    band, (_x, _y) = extract_staff_band(binary, staff)
    state = prepare_staff_band(binary, staff)

    # The fixture is staff lines and barlines only, so nothing may survive;
    # if this fixture ever gains noteheads, the check is "almost nothing".
    assert np.count_nonzero(state.restored) <= 0.01 * np.count_nonzero(band)
    for line in staff.line_y:
        row = int(round(line - state.origin[1]))
        if 0 <= row < state.restored.shape[0]:
            assert (state.restored[row] > 0).mean() < 0.1
    assert np.array_equal(binary, before)


def test_save_preprocessing_debug_writes_four_files(tmp_path):
    binary, staff = first_staff()
    state = prepare_staff_band(binary, staff)

    written = save_preprocessing_debug(
        state.band,
        state.line_mask,
        state.suppressed,
        state.restored,
        output_dir=tmp_path,
        stem_mask=state.stem_mask,
        beam_mask=state.beam_mask,
    )

    assert set(written) == {
        "notehead_band.png",
        "notehead_line_mask.png",
        "notehead_suppressed.png",
        "notehead_restored.png",
    }
    for path in written.values():
        assert path.is_file()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_invalid_binary_inputs_raise():
    with pytest.raises(TypeError):
        extract_staff_band("not an image", None)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        extract_staff_band(np.zeros((0, 10), dtype=np.uint8), None)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        extract_staff_band(np.zeros((10, 10, 3), dtype=np.uint8), None)  # type: ignore[arg-type]


def test_mask_shape_mismatch_raises():
    band = np.zeros((20, 20), dtype=np.uint8)
    with pytest.raises(ValueError):
        remove_lines_from_band(band, np.zeros((10, 10), dtype=np.uint8))


def test_non_positive_staff_space_raises():
    band = np.zeros((20, 20), dtype=np.uint8)
    with pytest.raises(ValueError):
        build_stem_mask(band, 0.0)
    with pytest.raises(ValueError):
        build_beam_mask(band, -1.0)
