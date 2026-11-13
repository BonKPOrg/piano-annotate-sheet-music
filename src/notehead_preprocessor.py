"""Staff-band preprocessing for notehead detection (Phase 04).

The detector never mutates the page binary. Each staff is copied into a
band that covers ``top - 4u`` to ``bottom + 4u``; staff lines, ledger lines,
beams and stems are then removed from the copy and the erased rows are
bridged on the copy only.

The small ellipse opening used by the candidate channels is *cleanup only*.
It is deliberately not part of :func:`remove_lines_from_band`, because it
does not reliably remove stems, beams or line fragments and can erase a thin
hollow ring.

Typical use::

    state = prepare_staff_band(binary, staff)
    working = state.restored  # ink = 255, page origin in state.origin
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:  # package import (tests, pipeline)
    from .config import DEFAULT_CONFIG, DetectionConfig
    from .models import HorizontalLine, StaffGeometry
except ImportError:  # pragma: no cover - direct script use
    from config import DEFAULT_CONFIG, DetectionConfig  # type: ignore
    from models import HorizontalLine, StaffGeometry  # type: ignore

__all__ = [
    "StaffBand",
    "band_bounds",
    "extract_staff_band",
    "build_line_mask",
    "build_stem_mask",
    "build_beam_mask",
    "remove_lines_from_band",
    "restore_notehead_ink",
    "prepare_staff_band",
    "save_preprocessing_debug",
]


@dataclass
class StaffBand:
    """All copies and masks derived from one staff band.

    ``origin`` is the page coordinate of ``band[0, 0]``. Every other array
    has the same shape as ``band``.
    """

    band: np.ndarray
    origin: tuple[int, int]
    line_mask: np.ndarray
    stem_mask: np.ndarray
    beam_mask: np.ndarray
    suppressed: np.ndarray
    restored: np.ndarray

    @property
    def x_offset(self) -> int:
        return int(self.origin[0])

    @property
    def y_offset(self) -> int:
        return int(self.origin[1])


# ---------------------------------------------------------------------------
# Validation / small helpers
# ---------------------------------------------------------------------------

def _validate_binary(binary: np.ndarray) -> None:
    if not isinstance(binary, np.ndarray):
        raise TypeError("binary image must be a numpy array")
    if binary.size == 0:
        raise ValueError("binary image is empty")
    if binary.ndim != 2:
        raise ValueError(
            f"binary image must be single-channel, got shape {binary.shape}"
        )


def _odd(value: float) -> int:
    number = max(3, int(round(float(value))))
    return number if number % 2 == 1 else number + 1


def _as_uint8_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask.shape != shape:
        raise ValueError(
            f"mask shape {mask.shape} does not match band shape {shape}"
        )
    return (mask > 0).astype(np.uint8) * 255


def horizontal_run_lengths(ink: np.ndarray) -> np.ndarray:
    """Return, per pixel, the length of its horizontal ink run.

    ``ink`` is a boolean array. Pixels that are not inked get ``0``. A staff
    line yields runs hundreds of pixels long, a beam tens, and a notehead
    only a handful (its widest row is roughly ``1.2u``). This separates
    line/beam ink from notehead ink inside the same row. The detector reuses
    it for the same reason: a hollow head is walled by short ring strokes,
    while a beam passes through the hole level as one long stroke.
    """
    height, width = ink.shape
    lengths = np.zeros((height, width), dtype=np.int32)

    padded = np.zeros((height, width + 2), dtype=np.int8)
    padded[:, 1:-1] = (ink > 0)
    transitions = np.diff(padded, axis=1)
    starts = np.argwhere(transitions == 1)
    ends = np.argwhere(transitions == -1)

    for (row, start), (_row, end) in zip(starts, ends):
        lengths[row, start:end] = end - start

    return lengths


# ---------------------------------------------------------------------------
# Band extraction
# ---------------------------------------------------------------------------

def band_bounds(
    binary: np.ndarray,
    staff: StaffGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> tuple[int, int, int, int]:
    """Return the clipped page box ``(x1, y1, x2, y2)`` of a staff band.

    ``x2`` and ``y2`` are exclusive, matching NumPy slicing.
    """
    _validate_binary(binary)
    height, width = binary.shape
    u = float(staff.staff_space)
    margin = config.notehead_band_margin_u * u

    x1 = max(0, min(width, int(staff.left)))
    x2 = max(0, min(width, int(staff.right) + 1))
    y1 = max(0, min(height, int(round(staff.top - margin))))
    y2 = max(0, min(height, int(round(staff.bottom + margin)) + 1))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"staff {staff.staff_id} band is empty")
    return x1, y1, x2, y2


def extract_staff_band(
    binary: np.ndarray,
    staff: StaffGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop one staff band from a copy of ``binary``.

    Returns:
        ``(band, (x_offset, y_offset))``. Coordinates inside ``band`` map to
        page coordinates by adding the offset.
    """
    x1, y1, x2, y2 = band_bounds(binary, staff, config)
    return binary[y1:y2, x1:x2].copy(), (x1, y1)


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def build_line_mask(
    band: np.ndarray,
    line_y: list[float],
    origin_y: int,
    staff_space: float,
    ledger_lines: list[HorizontalLine] | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
    origin_x: int = 0,
) -> np.ndarray:
    """Build the staff/ledger/beam suppression mask for one band.

    Horizontal morphology finds thin long strokes (staff lines and beams).
    Rows near known ``line_y`` are also repaired when their ink coverage is
    high enough, but only on pixels that belong to a long horizontal run — so
    a faint line gap is bridged without erasing the noteheads that share the
    row. Ledger lines are optional heuristic support: they sharpen the mask
    but are never a mandatory filter.

    The component bounding box is used only to decide whether an opened
    stroke is long and thin enough to suppress. The mask itself receives the
    component's actual pixels, never the full bbox: a four-row component may
    contain short notehead runs that merely sit between its real stroke rows.
    """
    if band.size == 0:
        raise ValueError("band is empty")
    if staff_space <= 0:
        raise ValueError("staff_space must be positive")

    height, width = band.shape
    u = float(staff_space)

    kernel_width = max(3, int(round(config.notehead_line_kernel_u * u)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    opened = cv2.morphologyEx(band, cv2.MORPH_OPEN, kernel)

    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        opened, connectivity=8
    )
    min_width = max(3, int(round(config.notehead_line_min_width_u * u)))
    max_thickness = max(1, int(round(config.notehead_line_max_thickness_u * u)))

    mask = np.zeros_like(band, dtype=np.uint8)
    for index in range(1, count):
        x, y, w, h, _area = stats[index]
        if w < min_width or h > max_thickness:
            continue
        # Select by the component's bbox, but paint only the pixels that
        # survived the horizontal opening. Painting the bbox also erases
        # short notehead runs in the component's empty rows (the staff-9
        # 651x4 regression).
        mask[labels == index] = 255

    # Known staff rows: include only rows that are genuinely covered in ink,
    # so a blank row is never erased just because a line was expected there.
    coverage = (band > 0).mean(axis=1)
    band_rows = np.arange(height, dtype=float)
    page_rows = band_rows + float(origin_y)
    band_tol = max(0, int(round(0.15 * u)))
    coverage_threshold = 0.30

    # Row coverage alone cannot decide erasure: in a dense beamed passage the
    # notehead rows themselves carry 35-45 % ink and would be wiped full width,
    # deleting heads before any detection channel sees them. Only ink that
    # belongs to a long horizontal stroke is line/beam ink, so the repair fill
    # is gated per pixel by the length of its horizontal run. Compact notehead
    # ink (runs of a few pixels) survives, and the same length scale that
    # detects a line (``notehead_line_kernel_u``) defines "long here".
    min_run = max(3, int(round(config.notehead_line_kernel_u * u)))
    run_lengths: np.ndarray | None = None

    if line_y:
        reference = np.asarray(line_y, dtype=float)
        for row in range(height):
            distance = float(np.min(np.abs(reference - page_rows[row])))
            if distance > 0.35 * u:
                continue
            lo = max(0, row - band_tol)
            hi = min(height, row + band_tol + 1)
            for neighbour in range(lo, hi):
                if coverage[neighbour] < coverage_threshold:
                    continue
                if run_lengths is None:
                    run_lengths = horizontal_run_lengths(band > 0)
                mask[neighbour, run_lengths[neighbour] >= min_run] = 255

    # Ledger lines are already in the horizontal opening when strong. When
    # the heuristic supplies explicit x bounds, add only that span.
    if ledger_lines:
        for ledger in ledger_lines:
            row = int(round(float(ledger.y) - origin_y))
            if row < 0 or row >= height:
                continue
            x_start = max(0, int(ledger.x_start) - int(origin_x))
            x_end = min(width, int(ledger.x_end) - int(origin_x) + 1)
            if x_end <= x_start:
                continue
            half = max(0, int(round(0.15 * u)))
            mask[
                max(0, row - half):min(height, row + half + 1),
                x_start:x_end,
            ] = 255

    return mask


def build_stem_mask(
    band: np.ndarray,
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Build a vertical stem / barline suppression mask.

    A vertical opening with a ``1 x 2u`` kernel isolates long vertical
    strokes. Components shorter than ``1.6u`` cannot be stems and are kept,
    so the notehead itself is not erased.
    """
    if band.size == 0:
        raise ValueError("band is empty")
    if staff_space <= 0:
        raise ValueError("staff_space must be positive")

    height, _width = band.shape
    u = float(staff_space)
    kernel_height = max(3, int(round(config.notehead_stem_kernel_u * u)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_height))
    opened = cv2.morphologyEx(band, cv2.MORPH_OPEN, kernel)

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        opened, connectivity=8
    )
    min_height = max(3, int(round(config.notehead_stem_min_height_u * u)))
    max_width = max(1, int(round(config.notehead_stem_max_width_u * u)))

    mask = np.zeros_like(band, dtype=np.uint8)
    for index in range(1, count):
        x, y, w, h, _area = stats[index]
        if h < min_height or w > max_width:
            continue
        mask[y:y + h, x:x + w] = 255

    return mask


def build_beam_mask(
    band: np.ndarray,
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Remove long, thin beam/slur residue left after stem suppression.

    A slanted or very thick beam cannot always be captured by a horizontal
    opening. Once stems are removed, such beams become isolated elongated
    components. They are safe to remove because a notehead is compact
    (``width / height`` well below the beam threshold).
    """
    if band.size == 0:
        raise ValueError("band is empty")
    if staff_space <= 0:
        raise ValueError("staff_space must be positive")

    u = float(staff_space)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        band, connectivity=8
    )
    mask = np.zeros_like(band, dtype=np.uint8)

    min_width = max(3, int(round(config.notehead_beam_min_width_u * u)))
    max_height = max(2, int(round(config.notehead_beam_max_height_u * u)))
    min_aspect = config.notehead_beam_min_aspect

    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if w < min_width or h > max_height:
            continue
        aspect = float(w) / float(h) if h else float("inf")
        if aspect < min_aspect:
            continue
        fill = float(area) / float(w * h) if w * h else 0.0
        if fill > config.notehead_beam_max_fill:
            continue
        mask[y:y + h, x:x + w] = 255

    return mask


# ---------------------------------------------------------------------------
# Suppression and restoration
# ---------------------------------------------------------------------------

def remove_lines_from_band(
    band: np.ndarray,
    line_mask: np.ndarray,
    stem_mask: np.ndarray | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
    beam_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Subtract line/beam and stem masks from a copy of ``band``.

    This is structural suppression only. Any ellipse opening is applied by
    the filled-head channel as cleanup, never here.
    """
    if band.size == 0:
        raise ValueError("band is empty")
    shape = band.shape
    working = band.copy()
    combined = _as_uint8_mask(line_mask, shape)
    if stem_mask is not None:
        combined = cv2.bitwise_or(combined, _as_uint8_mask(stem_mask, shape))
    if beam_mask is not None:
        combined = cv2.bitwise_or(combined, _as_uint8_mask(beam_mask, shape))
    working[combined > 0] = 0
    return working


def restore_notehead_ink(
    suppressed: np.ndarray,
    original_band: np.ndarray,
    line_mask: np.ndarray,
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Bridge the rows erased from heads that intersected a staff line.

    A vertical closing is computed on the suppressed copy, but **only the
    line-mask rows** are copied back. This reconnects a bisected head without
    blanket-closing the page (which would fill hollow rings).
    """
    if suppressed.size == 0:
        raise ValueError("suppressed image is empty")
    if suppressed.shape != original_band.shape:
        raise ValueError("suppressed and original band shapes differ")
    if staff_space <= 0:
        raise ValueError("staff_space must be positive")

    mask = _as_uint8_mask(line_mask, suppressed.shape)
    if not np.any(mask):
        return suppressed.copy()

    kernel_height = _odd(config.notehead_close_kernel_u * staff_space)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, kernel_height)
    )
    closed = cv2.morphologyEx(suppressed, cv2.MORPH_CLOSE, kernel)

    restored = suppressed.copy()
    restored[mask > 0] = closed[mask > 0]
    return restored


def prepare_staff_band(
    binary: np.ndarray,
    staff: StaffGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> StaffBand:
    """Run the complete copy-only preprocessing for one staff."""
    band, (origin_x, origin_y) = extract_staff_band(binary, staff, config)
    line_mask = build_line_mask(
        band,
        staff.line_y,
        origin_y=origin_y,
        staff_space=staff.staff_space,
        ledger_lines=staff.ledger_lines,
        config=config,
        origin_x=origin_x,
    )
    stem_mask = build_stem_mask(band, staff.staff_space, config)
    suppressed_structural = remove_lines_from_band(
        band, line_mask, stem_mask, config
    )
    beam_mask = build_beam_mask(
        suppressed_structural, staff.staff_space, config
    )
    suppressed = remove_lines_from_band(
        band, line_mask, stem_mask, config, beam_mask=beam_mask
    )
    restored = restore_notehead_ink(
        suppressed, band, line_mask, staff.staff_space, config
    )
    return StaffBand(
        band=band,
        origin=(origin_x, origin_y),
        line_mask=line_mask,
        stem_mask=stem_mask,
        beam_mask=beam_mask,
        suppressed=suppressed,
        restored=restored,
    )


# ---------------------------------------------------------------------------
# Debug output
# ---------------------------------------------------------------------------

def _view(binary: np.ndarray) -> np.ndarray:
    """Return a BGR viewing image: white paper, black ink."""
    gray = 255 - (binary > 0).astype(np.uint8) * 255
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _overlay_mask(base: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    canvas = _view(base)
    canvas[mask > 0] = colour
    return canvas


def _overlay_mask_on(
    canvas: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int]
) -> np.ndarray:
    result = canvas.copy()
    result[mask > 0] = colour
    return result


def _label(canvas: np.ndarray, text: str) -> np.ndarray:
    if canvas.shape[0] < 14:
        return canvas
    cv2.putText(
        canvas,
        text,
        (4, 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (0, 128, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def save_preprocessing_debug(
    band: np.ndarray,
    line_mask: np.ndarray,
    suppressed: np.ndarray,
    restored: np.ndarray,
    output_dir: str | Path = "output/debug",
    staff_id: int | None = None,
    stem_mask: np.ndarray | None = None,
    beam_mask: np.ndarray | None = None,
) -> dict[str, Path]:
    """Save the four preprocessing debug images.

    The caller may pass a single staff band or a vertically stacked montage.
    The filenames are the fixed names required by Phase 04. When
    ``stem_mask`` / ``beam_mask`` are supplied they are overlaid in blue /
    green, while line/beam-row suppression is red.
    """
    if band.size == 0:
        raise ValueError("band is empty")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    suffix = f"staff {staff_id}" if staff_id is not None else "staff band"

    mask_view = _overlay_mask(band, line_mask, (0, 0, 255))
    if stem_mask is not None:
        mask_view = _overlay_mask_on(mask_view, stem_mask, (255, 0, 0))
    if beam_mask is not None:
        mask_view = _overlay_mask_on(mask_view, beam_mask, (0, 255, 0))
    mask_view = _label(
        mask_view,
        f"suppression mask: {suffix} (red line, blue stem, green beam)",
    )

    images = {
        "notehead_band.png": _label(_view(band), f"band: {suffix}"),
        "notehead_line_mask.png": mask_view,
        "notehead_suppressed.png": _label(
            _view(suppressed), f"suppressed: {suffix}"
        ),
        "notehead_restored.png": _label(
            _view(restored), f"restored: {suffix}"
        ),
    }

    written: dict[str, Path] = {}
    for name, image in images.items():
        path = out / name
        if not cv2.imwrite(str(path), image):
            raise IOError(f"cannot save image: {path}")
        written[name] = path
    return written
