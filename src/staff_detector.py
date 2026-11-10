"""Staff, system and measure geometry detection (Phase 02).

Stage: binary image -> ``PageGeometry``

The detector works in units of the staff space ``u`` (distance between two
adjacent staff lines). Every geometric threshold is relative to ``u`` so the
same code works across image resolutions.

Typical spacing on ``samples/score.png`` (measured):

    u = 6 px
    gap between the two staves of a system = 6.5u
    gap between systems                   = 11u

Run the demo with::

    python -m src.staff_detector samples/score.png output/debug/staff_geometry.png
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:  # package import (tests, pipeline)
    from .config import DEFAULT_CONFIG, DetectionConfig
    from .models import (
        HorizontalLine,
        Measure,
        PageGeometry,
        StaffGeometry,
        SystemGeometry,
    )
except ImportError:  # pragma: no cover - direct script execution
    from config import DEFAULT_CONFIG, DetectionConfig  # type: ignore
    from models import (  # type: ignore
        HorizontalLine,
        Measure,
        PageGeometry,
        StaffGeometry,
        SystemGeometry,
    )

__all__ = [
    "detect_horizontal_lines",
    "estimate_staff_space",
    "detect_ledger_lines",
    "detect_barlines",
    "segment_measures",
    "detect_staff_geometry",
    "draw_staff_geometry",
    "save_staff_geometry",
]

_PALETTE = [
    (0, 0, 255),
    (0, 160, 0),
    (255, 0, 0),
    (0, 140, 255),
    (255, 0, 255),
    (180, 180, 0),
    (0, 200, 200),
    (128, 0, 255),
]


# ---------------------------------------------------------------------------
# Validation helpers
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


# ---------------------------------------------------------------------------
# 02.1 Horizontal line detection
# ---------------------------------------------------------------------------

def _merge_collinear(
    segments: list[HorizontalLine],
    max_gap_px: float,
    max_y_diff: float,
) -> list[HorizontalLine]:
    """Merge segments that lie on the same line and touch/overlap."""
    merged: list[HorizontalLine] = []

    for segment in sorted(segments, key=lambda s: (round(s.y), s.x_start)):
        for existing in merged:
            same_row = abs(existing.y - segment.y) <= max_y_diff
            overlaps = (
                segment.x_start <= existing.x_end + max_gap_px
                and segment.x_end >= existing.x_start - max_gap_px
            )
            if same_row and overlaps:
                total = max(existing.width + segment.width, 1)
                existing.y = (
                    existing.y * existing.width + segment.y * segment.width
                ) / total
                existing.x_start = min(existing.x_start, segment.x_start)
                existing.x_end = max(existing.x_end, segment.x_end)
                existing.thickness = max(existing.thickness, segment.thickness)
                existing.is_ledger = existing.is_ledger or segment.is_ledger
                break
        else:
            merged.append(
                HorizontalLine(
                    y=segment.y,
                    x_start=segment.x_start,
                    x_end=segment.x_end,
                    thickness=segment.thickness,
                    is_ledger=segment.is_ledger,
                )
            )

    return merged


def detect_horizontal_lines(
    binary: np.ndarray,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[HorizontalLine]:
    """Detect long horizontal ink runs (staff lines) in a binary image.

    Uses morphological opening with a kernel a quarter of the page wide,
    then keeps connected components that span most of the page. Ledger
    lines are deliberately excluded here; see :func:`detect_ledger_lines`.
    """
    _validate_binary(binary)
    height, width = binary.shape

    kernel_width = max(5, int(round(config.line_kernel_fraction * width)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    count, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)

    min_width = max(1, int(round(config.line_min_width_fraction * width)))
    raw: list[HorizontalLine] = []

    for index in range(1, count):
        x, y, w, h, _area = stats[index]
        if w < min_width:
            continue
        if h > max(6, int(round(0.05 * height))):
            continue
        raw.append(
            HorizontalLine(
                y=float(y) + h / 2.0,
                x_start=int(x),
                x_end=int(x + w - 1),
                thickness=int(h),
            )
        )

    return _merge_collinear(
        raw,
        max_gap_px=max(2.0, config.line_merge_gap_fraction * width),
        max_y_diff=config.line_merge_y_px,
    )


def estimate_staff_space(lines: list[HorizontalLine]) -> float:
    """Estimate the staff space ``u`` from the smallest recurring line gap.

    Gaps between systems are integer multiples of ``u``, so the mode of the
    lower gaps is used first, then refined with the median of nearby gaps.
    """
    if len(lines) < 2:
        raise ValueError("at least two horizontal lines are required")

    ys = sorted(line.y for line in lines)
    gaps = np.diff(ys)
    gaps = gaps[gaps > 0.5]
    if gaps.size == 0:
        raise ValueError("cannot estimate staff space from overlapping lines")

    rounded = np.round(gaps).astype(int)
    values, counts = np.unique(rounded, return_counts=True)
    recurring = values[counts >= 2]
    base = float(recurring.min() if recurring.size else values.min())

    inliers = gaps[(gaps >= 0.6 * base) & (gaps <= 1.4 * base)]
    if inliers.size == 0:
        return base
    return float(np.median(inliers))


# ---------------------------------------------------------------------------
# 02.2 Staff and system grouping
# ---------------------------------------------------------------------------

@dataclass
class _StaffCandidate:
    line_y: list[float]
    x_start: int
    x_end: int
    thickness: int


def _fill_missing_lines(line_y: list[float], staff_space: float) -> list[float]:
    """Insert lines where a gap is a multiple of ``u`` (missing ink)."""
    ys = sorted(float(y) for y in line_y)
    if not ys:
        return []

    filled = [ys[0]]
    for y in ys[1:]:
        gap = y - filled[-1]
        steps = max(1, int(round(gap / staff_space)))
        if steps >= 2:
            step = gap / steps
            for k in range(1, steps):
                filled.append(filled[-1] + step)
        filled.append(y)

    return filled


def _select_best_window(
    line_y: list[float],
    expected: int,
    staff_space: float,
) -> list[float]:
    """Pick the most evenly spaced ``expected``-line window."""
    if len(line_y) <= expected:
        return list(line_y)

    best_score = float("inf")
    best_window = line_y[:expected]

    for start in range(len(line_y) - expected + 1):
        window = line_y[start:start + expected]
        gaps = np.diff(window)
        score = float(np.std(gaps)) / max(staff_space, 1e-6)
        if score < best_score:
            best_score = score
            best_window = window

    return list(best_window)


def _cluster_into_staves(
    lines: list[HorizontalLine],
    staff_space: float,
    config: DetectionConfig,
) -> list[_StaffCandidate]:
    """Split sorted lines into staves, then repair and trim to five lines."""
    ordered = sorted(lines, key=lambda line: line.y)
    if not ordered:
        return []

    groups: list[list[HorizontalLine]] = [[ordered[0]]]
    for previous, current in zip(ordered, ordered[1:]):
        if current.y - previous.y <= config.same_staff_max_gap_u * staff_space:
            groups[-1].append(current)
        else:
            groups.append([current])

    candidates: list[_StaffCandidate] = []
    for group in groups:
        ys = _fill_missing_lines([line.y for line in group], staff_space)
        ys = _select_best_window(ys, config.expected_staff_lines, staff_space)

        while len(ys) < config.expected_staff_lines:
            step = ys[-1] - ys[-2] if len(ys) >= 2 else staff_space
            ys.append(ys[-1] + max(step, staff_space * 0.5))

        candidates.append(
            _StaffCandidate(
                line_y=[float(y) for y in ys],
                x_start=int(round(np.median([line.x_start for line in group]))),
                x_end=int(round(np.median([line.x_end for line in group]))),
                thickness=int(max(line.thickness for line in group)),
            )
        )

    return candidates


def _pair_into_systems(
    candidates: list[_StaffCandidate],
    staff_space: float,
    config: DetectionConfig,
) -> list[tuple[_StaffCandidate, _StaffCandidate | None]]:
    """Pair consecutive staves; a wide gap starts a new system."""
    systems: list[tuple[_StaffCandidate, _StaffCandidate | None]] = []
    index = 0

    while index < len(candidates):
        upper = candidates[index]
        lower: _StaffCandidate | None = None

        if index + 1 < len(candidates):
            gap = candidates[index + 1].line_y[0] - upper.line_y[-1]
            if gap < config.system_break_gap_u * staff_space:
                lower = candidates[index + 1]
                index += 2
            else:
                index += 1
        else:
            index += 1

        systems.append((upper, lower))

    return systems


# ---------------------------------------------------------------------------
# 02.3 Barlines and measures
# ---------------------------------------------------------------------------

def _cluster_columns(xs: np.ndarray) -> list[tuple[int, int]]:
    """Group adjacent column indices into inclusive ranges."""
    if xs.size == 0:
        return []

    clusters: list[tuple[int, int]] = []
    start = previous = int(xs[0])

    for x in xs[1:]:
        x = int(x)
        if x - previous <= 1:
            previous = x
        else:
            clusters.append((start, previous))
            start = previous = x

    clusters.append((start, previous))
    return clusters


def _positions_from_coverage(
    binary: np.ndarray,
    y_top: float,
    y_bottom: float,
    staff_space: float,
    config: DetectionConfig,
) -> list[float]:
    """Find columns whose ink covers most of the vertical band."""
    height = binary.shape[0]
    y0 = max(0, min(height - 1, int(round(y_top))))
    y1 = max(0, min(height - 1, int(round(y_bottom))))
    if y1 <= y0:
        return []

    band = binary[y0:y1 + 1]
    coverage = (band > 0).mean(axis=0)
    xs = np.flatnonzero(coverage >= config.barline_coverage)

    max_width = max(2, int(round(config.barline_max_width_u * staff_space)))
    return [
        (start + end) / 2.0
        for start, end in _cluster_columns(xs)
        if end - start + 1 <= max_width
    ]


def _merge_positions(positions: list[float], max_gap: float) -> list[float]:
    if not positions:
        return []

    ordered = sorted(positions)
    merged = [ordered[0]]
    for position in ordered[1:]:
        if position - merged[-1] <= max_gap:
            merged[-1] = (merged[-1] + position) / 2.0
        else:
            merged.append(position)
    return merged


def detect_barlines(
    binary: np.ndarray,
    system: SystemGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[float]:
    """Detect vertical barlines across one system.

    Primary evidence is a column covering the whole system (grand-staff
    barlines). Editions that draw a separate barline on each staff fall back
    to requiring a candidate on both staves at the same x. The fallback is
    only used when the system-wide pass finds fewer than two barlines,
    because stems of the two hands often align vertically.
    """
    _validate_binary(binary)
    if not system.staves:
        return []

    staff_space = system.staves[0].staff_space
    top = min(staff.top for staff in system.staves)
    bottom = max(staff.bottom for staff in system.staves)
    left = min(staff.left for staff in system.staves)
    right = max(staff.right for staff in system.staves)

    system_positions = _positions_from_coverage(
        binary, top, bottom, staff_space, config
    )

    if len(system_positions) >= 2:
        candidates = system_positions
    else:
        staff_positions = [
            _positions_from_coverage(
                binary, staff.top, staff.bottom, staff_space, config
            )
            for staff in system.staves
        ]

        cross_staff: list[float] = []
        if len(staff_positions) >= 2:
            tolerance = 1.5 * staff_space
            cross_staff = [
                x
                for x in staff_positions[0]
                if any(abs(x - y) <= tolerance for y in staff_positions[1])
            ]
        elif staff_positions:
            cross_staff = staff_positions[0]

        candidates = system_positions + cross_staff

    margin = config.brace_margin_u * staff_space
    candidates = [
        x
        for x in candidates
        if left - margin <= x <= right + 1.5 * staff_space
    ]

    return _merge_positions(candidates, config.barline_merge_u * staff_space)


def segment_measures(
    barlines: list[float],
    left: float,
    right: float,
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[Measure]:
    """Turn barline positions into left-to-right numbered measures."""
    min_width = config.measure_min_width_u * staff_space
    edge_tolerance = config.measure_edge_tolerance_u * staff_space

    ordered = sorted(float(x) for x in barlines)

    # A courtesy time signature printed after the final barline makes the
    # staff lines extend past the music. Treat the last nearby barline as
    # the true right boundary in that case.
    if ordered and 0 < right - ordered[-1] <= edge_tolerance:
        right = ordered[-1]
        ordered = ordered[:-1]

    boundaries = [float(left)]
    for x in ordered:
        if x <= left + min_width or x >= right - min_width:
            continue
        if x - boundaries[-1] >= min_width:
            boundaries.append(x)
    boundaries.append(float(right))

    measures: list[Measure] = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end - start < min_width:
            continue
        measures.append(
            Measure(index=len(measures) + 1, x_start=start, x_end=end)
        )

    return measures


# ---------------------------------------------------------------------------
# Ledger lines
# ---------------------------------------------------------------------------

def detect_ledger_lines(
    binary: np.ndarray,
    staff_space: float,
    staff_line_ys: list[float],
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[HorizontalLine]:
    """Detect short horizontal segments that are not staff lines.

    Ledger lines are kept separately: they are not part of the staff model,
    but Phase 05 uses them to describe notes outside the staff.
    """
    _validate_binary(binary)
    if staff_space <= 0:
        raise ValueError("staff_space must be positive")

    kernel_width = max(3, int(round(2.0 * staff_space)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    count, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)

    min_width = config.ledger_min_width_u * staff_space
    max_width = config.ledger_max_width_u * staff_space
    max_thickness = max(1.0, config.ledger_max_thickness_u * staff_space)
    min_distance = config.ledger_min_distance_u * staff_space

    reference = np.asarray(staff_line_ys, dtype=float)
    ledgers: list[HorizontalLine] = []

    for index in range(1, count):
        x, y, w, h, _area = stats[index]
        if not (min_width <= w <= max_width):
            continue
        if h > max_thickness:
            continue

        centre_y = float(y) + h / 2.0
        if reference.size and np.min(np.abs(reference - centre_y)) < min_distance:
            continue

        ledgers.append(
            HorizontalLine(
                y=centre_y,
                x_start=int(x),
                x_end=int(x + w - 1),
                thickness=int(h),
                is_ledger=True,
            )
        )

    return _merge_collinear(ledgers, max_gap_px=1.0, max_y_diff=0.6)


def _attach_ledger_lines(
    ledgers: list[HorizontalLine],
    page: PageGeometry,
    config: DetectionConfig,
) -> None:
    staves = list(page.iter_staves())
    limit = config.ledger_max_attach_u * page.staff_space

    for ledger in ledgers:
        best_staff: StaffGeometry | None = None
        best_distance = float("inf")

        for staff in staves:
            if staff.top - limit <= ledger.y <= staff.top:
                distance = staff.top - ledger.y
            elif staff.bottom <= ledger.y <= staff.bottom + limit:
                distance = ledger.y - staff.bottom
            else:
                continue

            if distance < best_distance:
                best_distance = distance
                best_staff = staff

        if best_staff is not None:
            best_staff.ledger_lines.append(ledger)


# ---------------------------------------------------------------------------
# Public pipeline entry point
# ---------------------------------------------------------------------------

def detect_staff_geometry(
    binary: np.ndarray,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> PageGeometry:
    """Detect staff lines, staves, systems, barlines and measures.

    Args:
        binary: Single-channel binary image, foreground = 255.
        config: Detection thresholds.

    Returns:
        A :class:`PageGeometry` describing the whole page.

    Raises:
        ValueError: If the image is empty or contains no staff lines.
    """
    _validate_binary(binary)
    height, width = binary.shape

    lines = detect_horizontal_lines(binary, config)
    if not lines:
        raise ValueError("No staff lines detected")

    staff_space = estimate_staff_space(lines)
    candidates = _cluster_into_staves(lines, staff_space, config)
    system_pairs = _pair_into_systems(candidates, staff_space, config)

    page = PageGeometry(
        width=width,
        height=height,
        staff_space=staff_space,
        systems=[],
    )

    staff_id = 0
    for system_id, (upper, lower) in enumerate(system_pairs, start=1):
        staves: list[StaffGeometry] = []

        if lower is None:
            warnings.warn(
                "System "
                f"{system_id} has a single staff near y={upper.line_y[0]:.0f}; "
                "expected two paired staves",
                RuntimeWarning,
                stacklevel=2,
            )

        for position, candidate in (("upper", upper), ("lower", lower)):
            if candidate is None:
                continue

            staff_id += 1
            staves.append(
                StaffGeometry(
                    staff_id=staff_id,
                    system_id=system_id,
                    position=position if lower is not None else "single",
                    staff_space=staff_space,
                    line_y=list(candidate.line_y),
                    bbox=(
                        candidate.x_start,
                        int(round(candidate.line_y[0])),
                        candidate.x_end,
                        int(round(candidate.line_y[-1])),
                    ),
                )
            )

        page.systems.append(
            SystemGeometry(system_id=system_id, staves=staves)
        )

    all_staff_ys = [
        y for staff in page.iter_staves() for y in staff.line_y
    ]
    ledgers = detect_ledger_lines(binary, staff_space, all_staff_ys, config)
    _attach_ledger_lines(ledgers, page, config)

    for system in page.systems:
        system.barline_x = detect_barlines(binary, system, config)
        left, _top, right, _bottom = system.bbox
        measures = segment_measures(
            system.barline_x, left, right, staff_space, config
        )
        for staff in system.staves:
            staff.measures = list(measures)

    return page


# ---------------------------------------------------------------------------
# 02.5 Visualization
# ---------------------------------------------------------------------------

def draw_staff_geometry(
    image: np.ndarray,
    page: PageGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Draw detected staff lines, barlines, ledger lines and measure numbers."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3:
        canvas = image.copy()
    else:
        raise ValueError("image must be grayscale or BGR")

    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(page.staff_space / 6.0)))

    for system in page.systems:
        colour = _PALETTE[(system.system_id - 1) % len(_PALETTE)]
        left, top, right, bottom = system.bbox

        for staff in system.staves:
            for y in staff.line_y:
                cv2.line(
                    canvas,
                    (staff.left, int(round(y))),
                    (staff.right, int(round(y))),
                    colour,
                    1,
                    cv2.LINE_AA,
                )
            for ledger in staff.ledger_lines:
                cv2.line(
                    canvas,
                    (ledger.x_start, int(round(ledger.y))),
                    (ledger.x_end, int(round(ledger.y))),
                    (255, 0, 255),
                    1,
                    cv2.LINE_AA,
                )

        for x in system.barline_x:
            cv2.line(
                canvas,
                (int(round(x)), top),
                (int(round(x)), bottom),
                (0, 165, 255),
                thickness,
                cv2.LINE_AA,
            )

        label_scale = max(0.4, page.staff_space / 14.0)
        cv2.putText(
            canvas,
            f"S{system.system_id}",
            (max(0, left - int(3.5 * page.staff_space)), max(12, top - 4)),
            font,
            label_scale,
            colour,
            thickness,
            cv2.LINE_AA,
        )

        if system.staves:
            for measure in system.staves[0].measures:
                centre = int(round((measure.x_start + measure.x_end) / 2.0))
                cv2.putText(
                    canvas,
                    str(measure.index),
                    (centre - 4, max(10, top - 4)),
                    font,
                    label_scale * 0.8,
                    (0, 0, 0),
                    max(1, thickness - 1),
                    cv2.LINE_AA,
                )

    return canvas


def save_staff_geometry(
    image: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save a visualization, creating parent directories as needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Cannot save image: {path}")

    return path


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _main(argv: list[str]) -> int:
    try:
        from .image_processor import preprocess_image
    except ImportError:  # pragma: no cover
        from image_processor import preprocess_image  # type: ignore

    image_path = argv[1] if len(argv) > 1 else "samples/score.png"
    output_path = (
        argv[2] if len(argv) > 2 else "output/debug/staff_geometry.png"
    )

    result = preprocess_image(image_path)
    page = detect_staff_geometry(result["binary"])

    print(page.summary())

    drawing = draw_staff_geometry(result["original"], page)
    saved = save_staff_geometry(drawing, output_path)
    print(f"\nSaved: {saved}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main(sys.argv))
