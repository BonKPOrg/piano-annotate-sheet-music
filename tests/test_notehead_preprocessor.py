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
    prepare_staff_band(binary, staff)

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
