"""Hybrid notehead detection (Phase 04).

Three complementary channels propose noteheads in each staff band:

* connected components after staff-line/stem suppression (filled heads),
* contour hierarchy with a child-hole test (hollow heads), and
* multi-scale normalized cross-correlation with filled/hollow templates.

Proposals are fused, filtered, de-duplicated with anisotropic NMS, and
assigned to exactly one staff. The page binary is never modified: all work
happens on copies produced by :mod:`src.notehead_preprocessor`.

Run the demo with::

    python -m src.notehead_detector samples/score.png output/debug
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

try:  # package import (tests, pipeline)
    from .config import DEFAULT_CONFIG, DetectionConfig
    from .models import Measure, Notehead, PageGeometry, StaffGeometry
    from .notehead_preprocessor import (
        StaffBand,
        horizontal_run_lengths,
        prepare_staff_band,
        save_preprocessing_debug,
    )
except ImportError:  # pragma: no cover - direct script use
    from config import DEFAULT_CONFIG, DetectionConfig  # type: ignore
    from models import Measure, Notehead, PageGeometry, StaffGeometry  # type: ignore
    from notehead_preprocessor import (  # type: ignore
        StaffBand,
        horizontal_run_lengths,
        prepare_staff_band,
        save_preprocessing_debug,
    )

__all__ = [
    "NoteheadProposal",
    "NoteheadCandidate",
    "RejectedCandidate",
    "NoteheadDetectionResult",
    "load_notehead_templates",
    "component_proposals",
    "contour_proposals",
    "template_proposals",
    "fuse_proposals",
    "filter_candidates",
    "suppress_duplicates",
    "associate_candidates",
    "detect_noteheads",
    "detect_noteheads_debug",
    "notehead_table",
    "draw_noteheads",
    "render_noteheads",
    "draw_notehead_candidates",
    "save_notehead_visualization",
    "save_notehead_debug",
    "save_notehead_clean_set",
]

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_TEMPLATE_FILES = {
    "filled": "notehead_filled.png",
    "hollow": "notehead_hollow.png",
}

_CHANNEL_COLOURS = {
    "component": (0, 160, 0),
    "contour": (255, 0, 0),
    "template": (0, 140, 255),
    "fused": (0, 0, 255),
}

_TYPE_COLOURS = {
    "filled": (0, 160, 0),
    "hollow": (255, 0, 0),
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class NoteheadProposal:
    """One proposal from a single detection channel (page coordinates)."""

    center_x: float
    center_y: float
    bbox: tuple[int, int, int, int]
    kind: str
    channel: str  # "component" | "contour" | "template"
    score: float
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def width(self) -> int:
        return int(self.bbox[2] - self.bbox[0] + 1)

    @property
    def height(self) -> int:
        return int(self.bbox[3] - self.bbox[1] + 1)


@dataclass
class NoteheadCandidate:
    """A fused physical notehead candidate before staff ownership."""

    center_x: float
    center_y: float
    bbox: tuple[int, int, int, int]
    kind: str
    channels: tuple[str, ...]
    scores: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    staff_id: int | None = None
    measure_index: int | None = None

    @property
    def source(self) -> str:
        if len(self.channels) >= 2:
            return "fused"
        return self.channels[0] if self.channels else "template"

    @property
    def width(self) -> int:
        return int(self.bbox[2] - self.bbox[0] + 1)

    @property
    def height(self) -> int:
        return int(self.bbox[3] - self.bbox[1] + 1)


@dataclass
class RejectedCandidate:
    """A proposal/candidate rejected by a filter, with an inspectable reason."""

    center_x: float
    center_y: float
    bbox: tuple[int, int, int, int]
    reason: str
    source: str
    score: float = 0.0
    kind: str = "unknown"


@dataclass
class NoteheadDetectionResult:
    """Everything the demo needs, including debug material."""

    noteheads: list[Notehead]
    rejected: list[RejectedCandidate]
    proposals: list[NoteheadProposal]
    fused: list[NoteheadCandidate]
    bands: list[tuple[StaffGeometry, StaffBand]]


# ---------------------------------------------------------------------------
# Validation and small helpers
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


def _odd(value: float, minimum: int = 3) -> int:
    number = max(minimum, int(round(float(value))))
    return number if number % 2 == 1 else number + 1


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(min(high, max(low, value)))


def _page_bbox(
    x: int, y: int, width: int, height: int, origin: tuple[int, int]
) -> tuple[int, int, int, int]:
    ox, oy = origin
    return (int(x + ox), int(y + oy), int(x + ox + width - 1), int(y + oy + height - 1))


def _bbox_center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    left, top, right, bottom = bbox
    return ((left + right) / 2.0, (top + bottom) / 2.0)


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    left, top, right, bottom = bbox
    return max(0, right - left + 1) * max(0, bottom - top + 1)


def _clip_bbox(
    bbox: tuple[int, int, int, int], shape: tuple[int, int], origin: tuple[int, int]
) -> tuple[int, int, int, int] | None:
    ox, oy = origin
    height, width = shape
    left = max(0, bbox[0] - ox)
    top = max(0, bbox[1] - oy)
    right = min(width - 1, bbox[2] - ox)
    bottom = min(height - 1, bbox[3] - oy)
    if right < left or bottom < top:
        return None
    return left, top, right, bottom


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    if right < left or bottom < top:
        return 0.0
    inter = (right - left + 1) * (bottom - top + 1)
    union = _bbox_area(a) + _bbox_area(b) - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _bbox_containment(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> float:
    """Return intersection divided by the smaller box area."""
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    if right < left or bottom < top:
        return 0.0
    inter = (right - left + 1) * (bottom - top + 1)
    smaller = min(_bbox_area(a), _bbox_area(b))
    return float(inter) / float(smaller) if smaller > 0 else 0.0


def _lattice_error(y: float, staff: StaffGeometry, staff_space: float) -> float:
    step = float(staff_space) / 2.0
    if step <= 0:
        return float("inf")
    index = round((y - float(staff.top)) / step)
    return abs(float(y) - (float(staff.top) + index * step))


def _body_distance(y: float, staff: StaffGeometry) -> float:
    if float(staff.top) <= y <= float(staff.bottom):
        return 0.0
    return min(abs(y - float(staff.top)), abs(y - float(staff.bottom)))


# Chord geometry for the ownership guard. A head vertically aligned with
# another head that sits deeper inside the same staff is one member of a chord
# (a cross-staff chord when the staves are different). Chord members are
# annotated by voice, so ledger attachment is not used to move them.
_OWNER_CHORD_DX_U = 0.35
_OWNER_CHORD_DY_MIN_U = 0.75
_OWNER_CHORD_DY_MAX_U = 3.5


def _chord_member_on_staff(
    candidate: NoteheadCandidate,
    candidates: list[NoteheadCandidate],
    staff: StaffGeometry,
) -> bool:
    """Whether this head shares an x column with a deeper head of ``staff``."""
    staff_u = float(staff.staff_space)
    if staff_u <= 0:
        return False
    max_dx = _OWNER_CHORD_DX_U * staff_u
    min_dy = _OWNER_CHORD_DY_MIN_U * staff_u
    max_dy = _OWNER_CHORD_DY_MAX_U * staff_u
    own_distance = _body_distance(candidate.center_y, staff)
    for other in candidates:
        if other is candidate:
            continue
        if abs(other.center_x - candidate.center_x) > max_dx:
            continue
        gap = abs(other.center_y - candidate.center_y)
        if gap < min_dy or gap > max_dy:
            continue
        if _body_distance(other.center_y, staff) < own_distance:
            return True
    return False


def _ledger_support(
    x: float,
    y: float,
    staff: StaffGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> bool:
    """Whether a detected ledger segment of ``staff`` spans this centre.

    Ledger evidence is deliberately strict: the segment must both cover the
    head's x position and sit within ``notehead_owner_ledger_tolerance_u`` of
    its centre. This is staff-specific ink, unlike the page-wide band distance,
    so it can separate a head drawn on another staff's ledger from an empty gap
    where both bands are equally close.
    """
    staff_u = float(staff.staff_space)
    if staff_u <= 0:
        return False
    tolerance = config.notehead_owner_ledger_tolerance_u * staff_u
    for line in staff.ledger_lines:
        if abs(float(line.y) - y) > tolerance:
            continue
        if float(line.x_start) <= x <= float(line.x_end):
            return True
    return False


def _band_influence_bbox(
    staff: StaffGeometry, band: StaffBand
) -> tuple[int, int, int, int]:
    height, width = band.band.shape
    return (
        band.origin[0],
        band.origin[1],
        band.origin[0] + width - 1,
        band.origin[1] + height - 1,
    )


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

def _trim_ink(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        raise ValueError("template contains no ink")
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def load_notehead_templates(
    directory: str | Path | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> dict[str, np.ndarray]:
    """Load both notehead templates as trimmed ink masks (ink = 255)."""
    root = Path(directory) if directory is not None else _TEMPLATE_DIR
    templates: dict[str, np.ndarray] = {}
    for kind, filename in _TEMPLATE_FILES.items():
        path = root / filename
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"cannot load notehead template: {path}")
        mask = (image > 0).astype(np.uint8) * 255
        trimmed = _trim_ink(mask)
        if int(np.count_nonzero(trimmed)) < 4:
            raise ValueError(f"notehead template has no meaningful ink: {path}")
        templates[kind] = trimmed
    return templates


# ---------------------------------------------------------------------------
# Channel 1: connected components
# ---------------------------------------------------------------------------

def _split_chord_rows(
    mask: np.ndarray,
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[tuple[int, int]] | None:
    """Split a merged vertical chord at the clearest row-projection valley.

    Two noteheads a second apart (``0.5u``) often touch after stem removal.
    Their combined row projection has two lobes; a valley between them is a
    reliable split. Returns relative ``(row_start, row_end)`` bands, or
    ``None`` when no valley is clear enough to trust.
    """
    height, _width = mask.shape
    if height < 3:
        return None
    counts = mask.sum(axis=1).astype(float)
    if counts.max() <= 0:
        return None

    smooth_k = max(1, int(round(0.15 * staff_space)))
    smooth = np.convolve(counts, np.ones(smooth_k) / smooth_k, mode="same")

    min_lobe = max(1, int(round(config.notehead_chord_min_lobe_u * staff_space)))
    if height <= 2 * min_lobe:
        return None

    best: tuple[float, int] | None = None
    for split in range(min_lobe, height - min_lobe):
        left = float(smooth[:split].max())
        right = float(smooth[split:].max())
        valley = float(smooth[split])
        peak = min(left, right)
        if peak <= 0:
            continue
        if valley > config.notehead_chord_valley_ratio * peak:
            continue
        gain = peak - valley
        if best is None or gain > best[0]:
            best = (gain, split)

    if best is None:
        return None
    split = best[1]
    return [(0, split), (split, height)]


def component_proposals(
    working: np.ndarray,
    origin: tuple[int, int],
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[NoteheadProposal]:
    """Filled-head proposals from connected components after cleanup opening."""
    if working.size == 0:
        raise ValueError("working image is empty")
    u = float(staff_space)
    if u <= 0:
        raise ValueError("staff_space must be positive")

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            max(3, int(round(config.notehead_cleanup_width_u * u))),
            max(2, int(round(config.notehead_cleanup_height_u * u))),
        ),
    )
    cleaned = cv2.morphologyEx(working, cv2.MORPH_OPEN, kernel)

    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        cleaned, connectivity=8
    )
    proposals: list[NoteheadProposal] = []

    min_width = config.notehead_min_width_u * u
    max_width = config.notehead_max_width_u * u
    min_height = config.notehead_min_height_u * u
    # A component taller than this is likely two stacked chord heads. It is
    # either split on a valley or left to the contour/template channels.
    max_single_height = 1.25 * u

    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if w < min_width or w > max_width:
            continue
        if h < min_height or h > config.notehead_chord_max_height_u * u:
            continue
        area_u2 = float(area) / (u * u)
        if not (config.notehead_min_area_u2 <= area_u2 <= config.notehead_max_area_u2):
            continue

        if h > max_single_height:
            if h > config.notehead_chord_max_height_u * u:
                continue
            component = (labels[y:y + h, x:x + w] == index).astype(np.uint8)
            bands = _split_chord_rows(component, u, config)
            if bands is None:
                continue
            for row_start, row_end in bands:
                lobe = component[row_start:row_end]
                if lobe.size == 0:
                    continue
                sub_height = row_end - row_start
                columns = np.where(lobe.sum(axis=0) > 0)[0]
                if columns.size == 0:
                    continue
                col_start = int(columns.min())
                sub_width = int(columns.max()) - col_start + 1
                if not (min_width <= sub_width <= max_width):
                    continue
                sub_area = int(lobe.sum())
                sub_fill = sub_area / float(sub_width * sub_height) if sub_width * sub_height else 0.0
                if sub_fill < config.notehead_min_fill_ratio:
                    continue
                if sub_height < min_height:
                    continue
                aspect = sub_width / float(sub_height) if sub_height else 0.0
                if aspect > config.notehead_rest_max_aspect:
                    continue
                score = _clamp(0.45 * sub_fill + 0.35 * (1.0 - abs(aspect - 1.35) / 1.4))
                bbox = _page_bbox(x + col_start, y + row_start, sub_width, sub_height, origin)
                proposals.append(
                    NoteheadProposal(
                        center_x=_bbox_center(bbox)[0],
                        center_y=_bbox_center(bbox)[1],
                        bbox=bbox,
                        kind="filled",
                        channel="component",
                        score=score,
                        diagnostics={
                            "fill_ratio": sub_fill,
                            "aspect": aspect,
                            "area_u2": sub_area / (u * u),
                            "chord_split": 1.0,
                        },
                    )
                )
            continue

        fill = float(area) / float(w * h) if w * h else 0.0
        if fill < config.notehead_min_fill_ratio:
            continue

        aspect = float(w) / float(h) if h else 0.0
        if aspect < 0.30 or aspect > config.notehead_rest_max_aspect:
            continue

        aspect_score = float(np.exp(-((aspect - 1.35) / 0.65) ** 2))
        size_score = 1.0 - min(
            1.0,
            abs(w / u - 1.35) / 1.35 + abs(h / u - 1.0) / 1.0,
        )
        score = _clamp(0.55 * fill + 0.30 * aspect_score + 0.15 * size_score)

        bbox = _page_bbox(x, y, w, h, origin)
        proposals.append(
            NoteheadProposal(
                center_x=_bbox_center(bbox)[0],
                center_y=_bbox_center(bbox)[1],
                bbox=bbox,
                kind="filled",
                channel="component",
                score=score,
                diagnostics={
                    "fill_ratio": fill,
                    "aspect": aspect,
                    "area_u2": area_u2,
                },
            )
        )

    return proposals


# ---------------------------------------------------------------------------
# Channel 2: contours + hierarchy
# ---------------------------------------------------------------------------

def _line_aware_fill(
    original_band: np.ndarray,
    bbox: tuple[int, int, int, int],
    origin: tuple[int, int],
    line_y: list[float],
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
    extra_rows: list[float] | None = None,
) -> tuple[float, int]:
    """Ink fraction inside a bbox, ignoring staff and ledger rows.

    ``extra_rows`` carries ledger lines: they are not staff lines, so they are
    not part of ``line_y``, but their ink crosses a hollow ring exactly like a
    staff line and must be excluded the same way.
    """
    clipped = _clip_bbox(bbox, original_band.shape, origin)
    if clipped is None:
        return 0.0, 0
    left, top, right, bottom = clipped
    crop = original_band[top:bottom + 1, left:right + 1] > 0
    rows = np.arange(top, bottom + 1, dtype=float) + float(origin[1])

    exclude = np.zeros(rows.shape, dtype=bool)
    reference_rows = [float(value) for value in line_y]
    reference_rows.extend(float(value) for value in (extra_rows or ()))
    if reference_rows:
        reference = np.asarray(reference_rows, dtype=float)
        tolerance = config.notehead_line_aware_band_u * staff_space
        exclude = np.min(np.abs(rows[:, None] - reference[None, :]), axis=1) <= tolerance

    valid = ~exclude[:, None]
    total = int(valid.sum()) * int(crop.shape[1])
    if total <= 0:
        total = int(crop.size)
        ink = int(crop.sum())
    else:
        ink = int((crop & valid).sum())
    return float(ink) / float(total), total


def contour_proposals(
    working: np.ndarray,
    original_band: np.ndarray,
    origin: tuple[int, int],
    line_y: list[float],
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
    ledger_y: list[float] | None = None,
) -> list[NoteheadProposal]:
    """Hollow-head proposals from contours that enclose a child hole."""
    if working.size == 0:
        raise ValueError("working image is empty")
    u = float(staff_space)
    if u <= 0:
        raise ValueError("staff_space must be positive")

    contours, hierarchy = cv2.findContours(
        working, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []

    proposals: list[NoteheadProposal] = []
    hierarchy = hierarchy[0]

    for index, contour in enumerate(contours):
        _next, _previous, first_child, parent = hierarchy[index]
        if parent != -1 or first_child == -1:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if not (config.notehead_hollow_min_width_u * u <= w <= config.notehead_hollow_max_width_u * u):
            continue
        if not (config.notehead_hollow_min_height_u * u <= h <= config.notehead_hollow_max_height_u * u):
            continue

        hole_area = 0.0
        child = int(first_child)
        while child != -1:
            child_contour = contours[child]
            area = float(abs(cv2.contourArea(child_contour)))
            if area <= 0.0:
                _cx, _cy, cw, ch = cv2.boundingRect(child_contour)
                area = float(max(1, cw * ch))
            hole_area = max(hole_area, area)
            child = int(hierarchy[child][0])

        hole_area_u2 = hole_area / (u * u)
        if hole_area_u2 < config.notehead_hollow_min_hole_u2:
            continue

        bbox = _page_bbox(x, y, w, h, origin)
        # Measure the ring on a slightly padded box: the contour is the outer
        # edge of the stroke, so the raw box contains almost no background
        # and a filled head is indistinguishable from a ring.
        pad = max(0, int(config.notehead_hollow_ring_pad_px))
        ring_bbox = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
        ring_fill, _valid = _line_aware_fill(
            original_band,
            ring_bbox,
            origin,
            line_y,
            u,
            config,
            extra_rows=list(ledger_y or ()),
        )
        if not (
            config.notehead_hollow_ring_min_fill
            <= ring_fill
            <= config.notehead_hollow_ring_max_fill
        ):
            continue

        aspect = float(w) / float(h) if h else 0.0
        fill_target = 0.35
        fill_score = _clamp(1.0 - abs(ring_fill - fill_target) / 0.35)
        aspect_score = float(np.exp(-((aspect - 1.35) / 0.65) ** 2))
        score = _clamp(0.50 * fill_score + 0.30 * aspect_score + 0.20)

        proposals.append(
            NoteheadProposal(
                center_x=_bbox_center(bbox)[0],
                center_y=_bbox_center(bbox)[1],
                bbox=bbox,
                kind="hollow",
                channel="contour",
                score=score,
                diagnostics={
                    "ring_fill": ring_fill,
                    "hole_area_u2": hole_area_u2,
                    "fill_ratio": ring_fill,
                    "aspect": aspect,
                },
            )
        )

    return proposals


def _merge_split_holes(
    components: list[dict[str, float]],
    exclude_rows: list[float],
    origin: tuple[int, int],
    tolerance: float,
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[list[dict[str, float]]]:
    """Group hole fragments that one staff or ledger line has cut apart.

    Two fragments are one hole when the only rows between them are line rows
    and their union is no wider than a head. A chord that merely stacks two
    heads is separated by ring ink, not by a line row, so its heads stay
    separate.
    """
    if len(components) < 2:
        return [[component] for component in components]

    reference = np.asarray(exclude_rows, dtype=float) if exclude_rows else None
    max_gap = int(config.notehead_hollow_split_max_gap_px)
    max_width = config.notehead_hollow_split_max_width_u * float(staff_space)
    parent = list(range(len(components)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first in range(len(components)):
        for second in range(first + 1, len(components)):
            one, other = components[first], components[second]
            top, bottom = (one, other) if one["y"] < other["y"] else (other, one)
            gap_start = int(top["y"] + top["h"])
            gap_end = int(bottom["y"])
            if gap_end <= gap_start or gap_end - gap_start > max_gap:
                continue
            left = min(one["x"], other["x"])
            right = max(one["x"] + one["w"] - 1, other["x"] + other["w"] - 1)
            if right - left + 1 > max_width:
                continue
            if reference is not None and reference.size:
                rows = np.arange(gap_start, gap_end, dtype=float) + float(origin[1])
                if not np.all(
                    np.min(np.abs(rows[:, None] - reference[None, :]), axis=1)
                    <= tolerance
                ):
                    continue
            parent[find(first)] = find(second)

    groups: dict[int, list[dict[str, float]]] = {}
    for index, component in enumerate(components):
        groups.setdefault(find(index), []).append(component)
    return list(groups.values())


def hole_proposals(
    original_band: np.ndarray,
    origin: tuple[int, int],
    line_y: list[float],
    staff_space: float,
    ledger_y: list[float] | None = None,
    clef_limit: int = 0,
    all_line_y: list[float] | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[NoteheadProposal]:
    """Hollow proposals seeded by enclosed background holes.

    A hollow head is a ring around a hole, so its interior contains background;
    a filled head is solid and contains none. The hole is read from the
    **un-suppressed** band because a staff or ledger line may split it in two and
    stem suppression may remove one wall of the ring; requiring a closed contour
    after suppression loses exactly those heads. This is the ledger-aware part:
    the fragments a line cuts apart are merged back into one hole, and the line
    rows are excluded from the ring measurements, so a line crossing the head
    neither closes the hole nor counts as ring ink. ``all_line_y`` carries every
    staff and ledger row on the page: a neighbouring staff's ledger crosses the
    head exactly like this staff's own lines, and a band can contain both.

    Only enclosed background regions are used (touching the band border means
    open paper), and each seeded head must pass four independent local tests:

    * the hole is outside the clef/time-signature zone,
    * every stroke bounding the hole is a short ring wall, not a longer beam or
      staff stroke passing through the hole level,
    * the box built from the hole's own walls has head size, a ring fill and an
      open interior,
    * ring ink appears on at least ``notehead_hollow_min_ring_sides`` of the
      box's four walls (a clef loop or an open gap has fewer).
    """
    if original_band.size == 0:
        raise ValueError("band is empty")
    u = float(staff_space)
    if u <= 0:
        raise ValueError("staff_space must be positive")

    height, width = original_band.shape
    ink = original_band > 0
    exclude_rows = [float(value) for value in (all_line_y or line_y)]
    exclude_rows.extend(float(value) for value in (ledger_y or ()))
    tolerance = config.notehead_line_aware_band_u * u

    min_hole = config.notehead_hollow_min_hole_u2 * u * u
    max_hole = config.notehead_hollow_max_hole_u2 * u * u
    margin = max(2, int(round(config.notehead_hollow_hole_margin_u * u)))
    pad = max(0, int(config.notehead_hollow_ring_pad_px))
    run_lengths = horizontal_run_lengths(ink)
    max_wall_run = config.notehead_hollow_max_wall_run_u * u

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (~ink).astype(np.uint8), connectivity=4
    )

    components: list[dict[str, float]] = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area < min_hole or area > max_hole:
            continue
        # Background touching the band border is paper, not a hole.
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue
        components.append(
            {
                "index": float(index),
                "x": float(x),
                "y": float(y),
                "w": float(w),
                "h": float(h),
                "area": float(area),
                "cx": float(centroids[index][0]),
                "cy": float(centroids[index][1]),
            }
        )

    proposals: list[NoteheadProposal] = []
    for members in _merge_split_holes(
        components, exclude_rows, origin, tolerance, u, config
    ):
        total_area = sum(member["area"] for member in members)
        if total_area > max_hole:
            continue
        hole_x = sum(member["cx"] * member["area"] for member in members) / total_area
        hole_y = sum(member["cy"] * member["area"] for member in members) / total_area
        if clef_limit and hole_x < float(clef_limit):
            continue

        hole_left = int(min(member["x"] for member in members))
        hole_right = int(max(member["x"] + member["w"] - 1 for member in members))
        hole_top = int(min(member["y"] for member in members))
        hole_bottom = int(max(member["y"] + member["h"] - 1 for member in members))
        hole_width = hole_right - hole_left + 1

        left = max(0, int(round(hole_x)) - margin)
        right = min(width - 1, int(round(hole_x)) + margin)
        top = max(0, int(round(hole_y)) - margin)
        bottom = min(height - 1, int(round(hole_y)) + margin)
        if right - left < 3 or bottom - top < 3:
            continue

        rows = np.arange(top, bottom + 1, dtype=float) + float(origin[1])
        valid_rows = np.ones(rows.shape, dtype=bool)
        if exclude_rows:
            reference = np.asarray(exclude_rows, dtype=float)
            valid_rows = (
                np.min(np.abs(rows[:, None] - reference[None, :]), axis=1) > tolerance
            )
        if not np.any(valid_rows):
            continue

        # A ring wall is short. If any stroke bounding the hole is longer than
        # a stroke of a head can be, the hole sits inside a beam (or a line),
        # and the enclosed background is a beam loop, not a notehead hole.
        wall_run = 0
        reference_rows = np.asarray(exclude_rows, dtype=float) if exclude_rows else None
        for member in members:
            hole_rows, hole_columns = np.nonzero(labels == int(member["index"]))
            for row in np.unique(hole_rows):
                if reference_rows is not None and reference_rows.size:
                    # A staff/ledger row is a line, not a ring wall; its long
                    # horizontal run says nothing about the head's stroke.
                    page_row = float(row) + float(origin[1])
                    if (
                        np.min(np.abs(reference_rows - page_row))
                        <= tolerance
                    ):
                        continue
                row_columns = hole_columns[hole_rows == row]
                for column in (int(row_columns.min()) - 1, int(row_columns.max()) + 1):
                    if 0 <= column < width and ink[row, column]:
                        wall_run = max(wall_run, int(run_lengths[row, column]))
        if wall_run > max_wall_run:
            continue

        # Head box from the ring that actually walls the hole: the nearest ink
        # above, below and beside the hole. Those rows and columns are the
        # ring's outer stroke, so the box is the head itself; padding it would
        # put the measured walls in background and hide the ring's own walls
        # from the side test.
        #
        # Line rows are deliberately *not* excluded wholesale here. A ring
        # stroke can sit right next to a staff line, and a head crossed by a
        # ledger is walled by that very line. Only the line stroke itself is
        # skipped: otherwise the gap between two adjacent heads, bounded above
        # and below by staff lines, would look like a hollow head.
        wall_ok = np.ones(bottom - top + 1, dtype=bool)
        if exclude_rows:
            reference = np.asarray(exclude_rows, dtype=float)
            wall_rows_page = np.arange(top, bottom + 1, dtype=float) + float(origin[1])
            wall_ok = (
                np.min(
                    np.abs(wall_rows_page[:, None] - reference[None, :]), axis=1
                )
                > float(config.notehead_hollow_wall_line_tolerance_px)
            )
        search_rows = np.nonzero(wall_ok)[0] + top
        above = search_rows[search_rows < hole_top]
        below = search_rows[search_rows > hole_bottom]
        above = above[
            ink[above, hole_left:hole_right + 1].any(axis=1)
        ]
        below = below[
            ink[below, hole_left:hole_right + 1].any(axis=1)
        ]
        if above.size == 0 or below.size == 0:
            continue
        box_top = int(above[-1])
        box_bottom = int(below[0])

        wall_columns = np.nonzero(
            ink[hole_top:hole_bottom + 1, left:right + 1].any(axis=0)
        )[0] + left
        left_walls = wall_columns[wall_columns < hole_left]
        right_walls = wall_columns[wall_columns > hole_right]
        if left_walls.size == 0 or right_walls.size == 0:
            continue
        box_left = int(left_walls[-1])
        box_right = int(right_walls[0])

        # The chosen top/bottom walls must be short ring strokes. A thick line
        # can put its edge row just outside the line tolerance, so proximity
        # alone is not enough: the wall row would still run across the whole
        # measure, which no notehead ring does.
        box_wall_run = 0
        for row in (box_top, box_bottom):
            segment = run_lengths[row, box_left:box_right + 1]
            if segment.size:
                box_wall_run = max(box_wall_run, int(segment.max()))
        if box_wall_run > max_wall_run:
            continue

        box_width = box_right - box_left + 1
        box_height = box_bottom - box_top + 1
        if not (
            config.notehead_hollow_min_width_u * u
            <= box_width
            <= config.notehead_hollow_max_width_u * u
        ):
            continue
        if not (
            config.notehead_hollow_min_height_u * u
            <= box_height
            <= config.notehead_hollow_max_height_u * u
        ):
            continue

        bbox = (
            box_left + origin[0],
            box_top + origin[1],
            box_right + origin[0],
            box_bottom + origin[1],
        )
        ring_bbox = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
        ring_fill, _valid = _line_aware_fill(
            original_band,
            ring_bbox,
            origin,
            line_y,
            u,
            config,
            extra_rows=exclude_rows,
        )
        fill_cap = config.notehead_hollow_ring_max_fill
        # A line crossing the head box biases the line-aware fill upwards: the
        # excluded line band removes mostly background interior rows, leaving
        # the ring's own strokes over-represented. The higher cap applies then,
        # exactly as it does for a hole the line has split. Other gates (hole
        # size, wall length, interior gap, ring sides) still decide the head.
        crosses_line = any(
            float(bbox[1]) <= float(row) <= float(bbox[3])
            for row in exclude_rows
        )
        if crosses_line or (
            len(members) > 1
            and hole_width >= config.notehead_hollow_split_min_interior_width_u * u
        ):
            fill_cap = max(fill_cap, config.notehead_hollow_ring_max_fill_split)
        if not (
            config.notehead_hollow_ring_min_fill
            <= ring_fill
            <= fill_cap
        ):
            continue

        # The hole must sit inside the box, and the box interior must be open
        # on rows that are not lines — this is what separates a ring from a
        # solid head with a one-pixel gap.
        inner_left, inner_right = box_left + 1, box_right - 1
        inner_top, inner_bottom = box_top + 1, box_bottom - 1
        if (
            inner_right < inner_left
            or inner_bottom < inner_top
            or not (inner_left <= hole_x <= inner_right)
            or not (inner_top <= hole_y <= inner_bottom)
        ):
            continue
        inner_rows = valid_rows[
            inner_top - top:inner_bottom - top + 1
        ]
        if not np.any(inner_rows):
            continue
        inner = ink[
            inner_top:inner_bottom + 1, inner_left:inner_right + 1
        ]
        interior_gap = float((~inner[inner_rows]).mean())
        if interior_gap < config.notehead_hollow_min_interior_gap:
            continue

        # Ring evidence on the box's own walls. A hollow head is walled on
        # every side, so a real ring clears this on all four; a clef loop or an
        # open gap between glyphs has ink on too few of them.
        box_valid = valid_rows[box_top - top:box_bottom - top + 1]
        wall_fills: list[float] = []
        for side in ("top", "bottom", "left", "right"):
            if side in ("top", "bottom"):
                row = box_top if side == "top" else box_bottom
                if not valid_rows[row - top]:
                    # A staff/ledger row walls the head by definition.
                    wall_fills.append(1.0)
                    continue
                wall = ink[row, box_left:box_right + 1]
            else:
                column = box_left if side == "left" else box_right
                wall = ink[box_top:box_bottom + 1, column][box_valid]
            wall_fills.append(float(wall.mean()) if wall.size else 0.0)
        ring_sides = sum(
            1
            for fill in wall_fills
            if fill >= config.notehead_hollow_min_ring_side_fill
        )
        if ring_sides < config.notehead_hollow_min_ring_sides:
            continue

        aspect = float(box_width) / float(box_height) if box_height else 0.0
        fill_score = _clamp(1.0 - abs(ring_fill - 0.35) / 0.35)
        aspect_score = float(np.exp(-((aspect - 1.35) / 0.65) ** 2))
        score = _clamp(0.50 * fill_score + 0.30 * aspect_score + 0.20)

        proposals.append(
            NoteheadProposal(
                center_x=_bbox_center(bbox)[0],
                center_y=_bbox_center(bbox)[1],
                bbox=bbox,
                kind="hollow",
                channel="contour",
                score=score,
                diagnostics={
                    "ring_fill": ring_fill,
                    "hole_area_u2": float(total_area) / (u * u),
                    "hole_fragments": float(len(members)),
                    "hole_width_u": float(hole_width) / u,
                    "interior_gap": interior_gap,
                    "hole_based": 1.0,
                    "wall_run": float(wall_run),
                    "ring_sides": float(ring_sides),
                    "fill_ratio": ring_fill,
                    "aspect": aspect,
                },
            )
        )

    return _cluster_hole_proposals(proposals, u)


def _cluster_hole_proposals(
    proposals: list[NoteheadProposal], staff_space: float
) -> list[NoteheadProposal]:
    """Keep one proposal per head when a split hole seeds several boxes."""
    if len(proposals) < 2:
        return proposals
    max_dx = 0.60 * staff_space
    max_dy = 0.60 * staff_space
    kept: list[NoteheadProposal] = []
    for proposal in sorted(proposals, key=lambda item: item.score, reverse=True):
        if any(
            abs(proposal.center_x - other.center_x) <= max_dx
            and abs(proposal.center_y - other.center_y) <= max_dy
            for other in kept
        ):
            continue
        kept.append(proposal)
    return kept


# ---------------------------------------------------------------------------
# Channel 3: multi-scale template matching
# ---------------------------------------------------------------------------

def _peak_locations(
    response: np.ndarray,
    threshold: float,
    kernel_width: int,
    kernel_height: int,
) -> list[tuple[int, int, float]]:
    """Return local maxima of a correlation response map."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(1, kernel_width), max(1, kernel_height)),
    )
    dilated = cv2.dilate(response, kernel)
    mask = (response >= threshold) & (response >= dilated - 1e-6)
    mask_image = mask.astype(np.uint8) * 255

    count, labels, _stats, _centroids = cv2.connectedComponentsWithStats(
        mask_image, connectivity=8
    )
    peaks: list[tuple[int, int, float]] = []
    for index in range(1, count):
        ys, xs = np.where(labels == index)
        if xs.size == 0:
            continue
        values = response[ys, xs]
        best = int(np.argmax(values))
        peaks.append((int(xs[best]), int(ys[best]), float(values[best])))
    peaks.sort(key=lambda item: item[2], reverse=True)
    return peaks


def template_proposals(
    working: np.ndarray,
    origin: tuple[int, int],
    staff_space: float,
    templates: dict[str, np.ndarray],
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[NoteheadProposal]:
    """Multi-scale NCC proposals for both filled and hollow templates."""
    if working.size == 0:
        raise ValueError("working image is empty")
    u = float(staff_space)
    if u <= 0:
        raise ValueError("staff_space must be positive")

    height, width = working.shape
    integral = cv2.integral((working > 0).astype(np.uint8))

    proposals: list[NoteheadProposal] = []
    peak_width = _odd(config.notehead_template_peak_dx_u * u)
    peak_height = _odd(config.notehead_template_peak_dy_u * u)

    for kind, template in templates.items():
        if template.size == 0:
            continue
        for scale in config.notehead_template_scales:
            target_width = max(3, int(round(config.notehead_template_width_u * u * scale)))
            target_height = max(3, int(round(config.notehead_template_height_u * u * scale)))
            if target_width >= width or target_height >= height:
                continue

            resized = cv2.resize(
                template, (target_width, target_height), interpolation=cv2.INTER_AREA
            )
            if float(resized.std()) < config.notehead_template_min_contrast:
                continue

            method = cv2.TM_CCOEFF_NORMED
            response = cv2.matchTemplate(
                working, resized, method
            ).astype(np.float32)
            if not np.isfinite(response).any():
                response = cv2.matchTemplate(
                    working, resized, cv2.TM_CCORR_NORMED
                ).astype(np.float32)

            response = np.nan_to_num(response, nan=-1.0, posinf=-1.0, neginf=-1.0)
            if response.size == 0 or float(response.max()) < config.notehead_template_min_score:
                continue

            for left, top, score in _peak_locations(
                response,
                config.notehead_template_min_score,
                peak_width,
                peak_height,
            ):
                # Reject blank patches: normalised correlation is unstable
                # where both the template and the patch have no ink.
                x2 = left + target_width
                y2 = top + target_height
                patch_ink = (
                    integral[y2, x2]
                    - integral[top, x2]
                    - integral[y2, left]
                    + integral[top, left]
                )
                if patch_ink / float(target_width * target_height) < 0.04:
                    continue

                bbox = _page_bbox(left, top, target_width, target_height, origin)
                center_x, center_y = _bbox_center(bbox)
                proposals.append(
                    NoteheadProposal(
                        center_x=center_x,
                        center_y=center_y,
                        bbox=bbox,
                        kind=kind,
                        channel="template",
                        score=float(min(1.0, max(0.0, score))),
                        diagnostics={
                            "template_scale": float(scale),
                            "template_width_u": target_width / u,
                            "template_height_u": target_height / u,
                            f"template_{kind}_score": float(score),
                        },
                    )
                )

    return proposals


# ---------------------------------------------------------------------------
# Fusion, filtering and NMS
# ---------------------------------------------------------------------------

def fuse_proposals(
    proposals: list[NoteheadProposal],
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[NoteheadCandidate]:
    """Merge proposals from different channels into physical heads."""
    if not proposals:
        return []

    u = float(staff_space)
    max_dx = config.notehead_fuse_dx_u * u
    max_dy = config.notehead_fuse_dy_u * u

    ordered = sorted(proposals, key=lambda item: item.score, reverse=True)
    clusters: list[list[NoteheadProposal]] = []
    anchors: list[tuple[float, float]] = []

    for proposal in ordered:
        best_index: int | None = None
        best_distance = float("inf")
        for index, (anchor_x, anchor_y) in enumerate(anchors):
            dx = abs(proposal.center_x - anchor_x)
            dy = abs(proposal.center_y - anchor_y)
            if dx <= max_dx and dy <= max_dy:
                distance = (dx / max_dx) ** 2 + (dy / max_dy) ** 2
                if distance < best_distance:
                    best_distance = distance
                    best_index = index

        if best_index is None:
            clusters.append([proposal])
            anchors.append((proposal.center_x, proposal.center_y))
        else:
            clusters[best_index].append(proposal)

    candidates: list[NoteheadCandidate] = []
    for cluster in clusters:
        channels = tuple(sorted({item.channel for item in cluster}))
        scores: dict[str, float] = {}
        template_class_scores: dict[str, float] = {}
        for item in cluster:
            key = f"{item.channel}_score"
            scores[key] = max(scores.get(key, 0.0), item.score)
            for name, value in item.diagnostics.items():
                if name in {"template_filled_score", "template_hollow_score"}:
                    template_class_scores[name] = max(
                        template_class_scores.get(name, value), value
                    )

        # Class is decided by the strongest independent evidence, not by
        # channel presence alone:
        #   * a contour with a real child hole is a hollow ring;
        #   * when both templates matched the same spot, the better score
        #     wins (a component blob can be a ring whose hole was filled by
        #     staff-line removal, so "component present" is not proof of a
        #     filled head);
        #   * otherwise a lone template class, or a filled component, wins.
        filled_score = template_class_scores.get("template_filled_score")
        hollow_score = template_class_scores.get("template_hollow_score")
        if "contour" in channels:
            kind = "hollow"
        elif filled_score is None and hollow_score is not None:
            kind = "hollow"
        elif filled_score is not None and hollow_score is not None:
            kind = "hollow" if hollow_score > filled_score else "filled"
        else:
            kind = "filled"

        # Bbox preference follows the channel that measured the geometry,
        # independent of the class decision above.
        if "contour" in channels:
            preferred = ("contour", "component", "template")
        elif "component" in channels:
            preferred = ("component", "template", "contour")
        else:
            preferred = ("template",)

        chosen = None
        # The hole channel measures the ring directly on the unsuppressed
        # band, so for a hollow head its box is the ledger-aware geometry. A
        # legacy contour can win the score comparison with an outer box that
        # spills into the next head of a stacked chord; when both describe the
        # same hollow head, keep the hole-measured box.
        if kind == "hollow":
            measured = [
                item
                for item in cluster
                if item.diagnostics.get("hole_based", 0.0) >= 1.0
            ]
            if measured:
                chosen = max(measured, key=lambda item: item.score)
        if chosen is None:
            for channel in preferred:
                matches = [item for item in cluster if item.channel == channel]
                if matches:
                    chosen = max(matches, key=lambda item: item.score)
                    break
        if chosen is None:
            chosen = max(cluster, key=lambda item: item.score)

        diagnostics = dict(chosen.diagnostics)
        diagnostics.update(template_class_scores)
        detection_staff_id = int(
            round(chosen.diagnostics.get("detection_staff_id", 0))
        )

        candidate = NoteheadCandidate(
            center_x=_bbox_center(chosen.bbox)[0],
            center_y=_bbox_center(chosen.bbox)[1],
            bbox=chosen.bbox,
            kind=kind,
            channels=channels,
            scores=scores,
            diagnostics=diagnostics,
            staff_id=detection_staff_id or None,
        )
        candidates.append(candidate)

    return candidates


def _band_crop(
    band: StaffBand, bbox: tuple[int, int, int, int]
) -> tuple[np.ndarray, np.ndarray] | None:
    clipped = _clip_bbox(bbox, band.band.shape, band.origin)
    if clipped is None:
        return None
    left, top, right, bottom = clipped
    return (
        band.band[top:bottom + 1, left:right + 1],
        band.restored[top:bottom + 1, left:right + 1],
    )


def _measure_fill(
    band: StaffBand, bbox: tuple[int, int, int, int]
) -> float:
    crop = _band_crop(band, bbox)
    if crop is None:
        return 0.0
    original, restored = crop
    _ = original
    return float((restored > 0).mean()) if restored.size else 0.0


def _band_components(band: StaffBand) -> tuple[np.ndarray, np.ndarray]:
    """Label the restored band once; reused for every candidate in it."""
    _count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        band.restored, connectivity=8
    )
    return labels, stats


def _component_shape(
    band: StaffBand,
    bbox: tuple[int, int, int, int],
    components: tuple[np.ndarray, np.ndarray],
) -> tuple[int, int, int]:
    """Return ``(width, height, area)`` of the component under ``bbox``.

    The component with the largest overlap with the candidate box is used,
    so a hollow centre (background) still resolves to its surrounding ring.
    """
    labels, stats = components
    clipped = _clip_bbox(bbox, band.restored.shape, band.origin)
    if clipped is None:
        return 0, 0, 0
    left, top, right, bottom = clipped
    region = labels[top:bottom + 1, left:right + 1]
    values, counts = np.unique(region[region > 0], return_counts=True)
    if values.size == 0:
        return 0, 0, 0
    label = int(values[int(np.argmax(counts))])
    _x, _y, width, height, area = stats[label]
    return int(width), int(height), int(area)


def _window_ink_components(
    band: StaffBand,
    bbox: tuple[int, int, int, int],
) -> int:
    """Number of separate ink strokes inside the candidate window.

    A notehead is one connected glyph. A window that lands on the notch
    between two strokes (a stem and the edge of a neighbouring head) contains
    several, which is context the single template score cannot see.
    """
    clipped = _clip_bbox(bbox, band.restored.shape, band.origin)
    if clipped is None:
        return 0
    left, top, right, bottom = clipped
    window = (band.restored[top:bottom + 1, left:right + 1] > 0).astype(np.uint8)
    count, _labels = cv2.connectedComponents(window, connectivity=8)
    return int(count) - 1


def _window_overlaps_another_head(
    candidate: NoteheadCandidate,
    candidates: list[NoteheadCandidate],
    staff_space: float,
) -> bool:
    """Whether this window overlaps another candidate's box.

    Windows in different columns belong to different glyphs, and two heads in
    different columns never overlap: they are at least a head apart. An
    overlapping box therefore means the window was placed partly on a
    neighbouring glyph. Same-column chord notes (dx < 0.4u) are excluded here
    because they legitimately overlap.
    """
    if staff_space <= 0:
        return False
    min_dx = 0.4 * staff_space
    left, top, right, bottom = candidate.bbox
    for other in candidates:
        if other is candidate:
            continue
        if abs(other.center_x - candidate.center_x) < min_dx:
            continue
        o_left, o_top, o_right, o_bottom = other.bbox
        if min(right, o_right) < max(left, o_left):
            continue
        if min(bottom, o_bottom) < max(top, o_top):
            continue
        return True
    return False


def _middle_run_u(
    band: StaffBand,
    bbox: tuple[int, int, int, int],
    staff_space: float,
) -> float:
    """Longest horizontal ink run through the candidate's middle rows, in ``u``.

    Measured on the restored band so a stem cut away by suppression does not
    count. A notehead keeps a head-wide run (at most 1.33u on the sample) even
    when a beam shares its window, while a beam bar is one continuous stroke
    wider than a head.
    """
    if staff_space <= 0:
        return 0.0
    clipped = _clip_bbox(bbox, band.restored.shape, band.origin)
    if clipped is None:
        return 0.0
    left, top, right, bottom = clipped
    runs = horizontal_run_lengths(band.restored)
    height = bottom - top + 1
    inset = max(0, height // 4)
    lo, hi = top + inset, bottom - inset
    if hi < lo:
        return 0.0
    return float(runs[lo:hi + 1, left:right + 1].max()) / staff_space


def _local_orientation(
    band: StaffBand,
    bbox: tuple[int, int, int, int],
    staff_space: float,
) -> tuple[float, float]:
    """Return ``(abs(sin(major_angle)), elongation)`` for the local glyph.

    A notehead is a horizontally slanted ellipse, so ``abs(sin(theta))`` is
    small. Upright digits, rests and accidentals give a value near 1.

    The moments are measured on the ink **inside the candidate box** rather
    than on the nearest restored component: a stem or beam remnant attached
    to a real head would otherwise rotate the estimate and hide the head.
    """
    clipped = _clip_bbox(bbox, band.restored.shape, band.origin)
    if clipped is None:
        return 0.0, 1.0
    left, top, right, bottom = clipped
    crop = band.restored[top:bottom + 1, left:right + 1]
    if crop.size == 0 or int(np.count_nonzero(crop)) < 3:
        return 0.0, 1.0

    moments = cv2.moments(crop, binaryImage=True)
    if moments["m00"] <= 0:
        return 0.0, 1.0
    mu20 = moments["mu20"] / moments["m00"]
    mu02 = moments["mu02"] / moments["m00"]
    mu11 = moments["mu11"] / moments["m00"]
    theta = 0.5 * np.arctan2(2.0 * mu11, mu20 - mu02)
    orientation_sin = abs(float(np.sin(theta)))

    common = np.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4.0 * mu11 ** 2))
    lambda1 = 0.5 * (mu20 + mu02 + common)
    lambda2 = 0.5 * (mu20 + mu02 - common)
    elongation = float(np.sqrt(lambda1 / lambda2)) if lambda2 > 1e-6 else 1.0
    return orientation_sin, elongation


def filter_candidates(
    candidates: list[NoteheadCandidate],
    bands: dict[int, StaffBand],
    config: DetectionConfig = DEFAULT_CONFIG,
) -> tuple[list[NoteheadCandidate], list[RejectedCandidate]]:
    """Apply geometry, fill and false-positive filters.

    ``bands`` maps the detection staff id to its :class:`StaffBand`. The
    candidate's owning staff is resolved later; the detection band is enough
    for local shape measurement.
    """
    accepted: list[NoteheadCandidate] = []
    rejected: list[RejectedCandidate] = []
    component_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for candidate in candidates:
        band = bands.get(candidate.staff_id if candidate.staff_id is not None else -1)
        if band is None:
            band = next(iter(bands.values()), None)
        if band is None:
            rejected.append(_reject(candidate, "no_band"))
            continue

        staff_space = candidate.diagnostics.get("staff_space", 0.0)
        if staff_space <= 0:
            # A hand-built candidate can omit the band scale; use the
            # smallest common staff space rather than silently accepting.
            staff_space = 6.0

        width = candidate.width
        height = candidate.height
        width_u = width / staff_space
        height_u = height / staff_space
        aspect = width_u / height_u if height_u else 0.0
        fill = _measure_fill(band, candidate.bbox)
        orientation_sin, elongation = _local_orientation(
            band, candidate.bbox, staff_space
        )
        cache_key = id(band)
        if cache_key not in component_cache:
            component_cache[cache_key] = _band_components(band)
        comp_w, comp_h, comp_area = _component_shape(
            band, candidate.bbox, component_cache[cache_key]
        )
        comp_width_u = comp_w / staff_space if staff_space else 0.0
        comp_height_u = comp_h / staff_space if staff_space else 0.0
        comp_aspect = comp_w / comp_h if comp_h else 0.0
        comp_density = comp_area / float(comp_w * comp_h) if comp_w and comp_h else 0.0
        ink_u2 = fill * (width * height) / (staff_space * staff_space)

        candidate.diagnostics["fill_ratio"] = fill
        candidate.diagnostics["aspect"] = aspect
        candidate.diagnostics["width_u"] = width_u
        candidate.diagnostics["height_u"] = height_u
        candidate.diagnostics["orientation_sin"] = orientation_sin
        candidate.diagnostics["elongation"] = elongation
        candidate.diagnostics["ink_u2"] = ink_u2
        candidate.diagnostics["component_width_u"] = comp_width_u
        candidate.diagnostics["component_height_u"] = comp_height_u
        candidate.diagnostics["component_aspect"] = comp_aspect

        # False-positive shapes are classified before the generic size gate
        # so the debug reason names the actual glyph (ledger/rest/dot).
        if height_u <= config.notehead_ledger_max_height_u and width_u >= 1.2:
            rejected.append(_reject(candidate, "ledger_stroke"))
            continue
        if height_u > config.notehead_rest_min_height_u:
            rejected.append(_reject(candidate, "rest_like"))
            continue
        if width_u > 1.55 and height_u < 0.62:
            rejected.append(_reject(candidate, "rest_like"))
            continue
        if width_u < 0.45 and height_u < 0.45:
            rejected.append(_reject(candidate, "dot"))
            continue

        if not (config.notehead_min_width_u <= width_u <= config.notehead_max_width_u):
            rejected.append(_reject(candidate, "size"))
            continue
        if not (config.notehead_min_height_u <= height_u <= config.notehead_max_height_u):
            rejected.append(_reject(candidate, "size"))
            continue
        if aspect < 0.30 or aspect > config.notehead_rest_max_aspect:
            rejected.append(_reject(candidate, "aspect"))
            continue
        if _bbox_area(candidate.bbox) / (staff_space * staff_space) > config.notehead_max_area_u2:
            rejected.append(_reject(candidate, "size"))
            continue
        if candidate.channels == ("template",):
            # A template window can lock onto a stem, flag, beam edge or slur
            # fragment. Such a fragment has a component that is much taller
            # than a head, or narrow and at least head-high, while the window
            # itself is mostly blank. A genuine small head (e.g. u=12) is
            # short enough (<=0.9u) to stay below the narrow gate.
            tall_stem = (
                comp_height_u > config.notehead_fragment_max_height_u
                and fill < config.notehead_fragment_max_window_fill
            )
            narrow_stem = (
                comp_width_u < config.notehead_fragment_max_width_u
                and comp_height_u > config.notehead_fragment_min_narrow_height_u
                and fill < config.notehead_fragment_narrow_window_fill
            )
            if tall_stem or narrow_stem:
                rejected.append(_reject(candidate, "fragment"))
                continue
        if (
            candidate.channels == ("template",)
            and elongation >= 1.15
            and orientation_sin > config.notehead_max_orientation_sin
        ):
            rejected.append(_reject(candidate, "orientation"))
            continue
        # A template window can settle on the notch between a stem and the
        # edge of an adjacent head, where the combined shape scores like a
        # small hollow ring. Two pieces of context separate that notch from a
        # real hollow head whose ring a staff line has cut into arcs:
        #   * the window holds separate strokes, so it is not one glyph; and
        #   * the window's box overlaps another candidate in a different
        #     column, so it was placed partly on that glyph.
        # Two heads in different columns never overlap (they are at least a
        # head apart), and same-column chord notes are exempt, so this only
        # fires on windows straddling a neighbouring glyph. Only template-only
        # hollow guesses need the check; component and contour evidence already
        # describe one measured glyph.
        if (
            candidate.channels == ("template",)
            and candidate.kind == "hollow"
            and _window_ink_components(band, candidate.bbox) > 1
            and _window_overlaps_another_head(candidate, candidates, staff_space)
        ):
            rejected.append(_reject(candidate, "artifact"))
            continue
        if (
            candidate.channels == ("template",)
            and ink_u2 < config.notehead_template_min_ink_u2
        ):
            rejected.append(_reject(candidate, "ink"))
            continue
        if (
            candidate.channels == ("template",)
            and comp_width_u > config.notehead_max_component_width_u
            and comp_aspect > config.notehead_beam_component_aspect
        ):
            rejected.append(_reject(candidate, "beam"))
            continue

        # Stem suppression splits a slanted beam into short bars whose local
        # shape is head-sized, but the bar's component is still a thin stroke
        # spanning several head widths. Read that as beam ink, not a head.
        # The test is local to the component under the window: a genuine head
        # contributes a head-sized component (window ratio ~1), and a head
        # sharing ink with a beam keeps a component taller than a stroke.
        if (
            comp_width_u >= config.notehead_beam_fragment_min_span_u
            and comp_width_u
            >= config.notehead_beam_fragment_window_ratio * width_u
            and comp_height_u <= config.notehead_beam_fragment_max_height_u
            and comp_aspect >= config.notehead_beam_fragment_min_aspect
        ):
            rejected.append(_reject(candidate, "beam_fragment"))
            continue

        # A beam bar is a short component wider than any head whose own middle
        # rows are either one continuous stroke or a sparse bar broken by stem
        # suppression. A genuine head keeps a dense, head-wide component even
        # when a beam crosses its window, so sharing ink with a beam never
        # triggers this gate.
        if (
            comp_height_u <= config.notehead_beam_bar_max_height_u
            and comp_width_u >= config.notehead_beam_bar_min_width_u
            and (
                _middle_run_u(band, candidate.bbox, staff_space)
                >= config.notehead_beam_bar_min_run_u
                or comp_density <= config.notehead_beam_bar_max_density
            )
        ):
            rejected.append(_reject(candidate, "beam_fragment"))
            continue

        # A horizontal beam bar: shorter than a head is tall. No notehead
        # component is that flat, so this cannot remove a head.
        if (
            comp_width_u >= config.notehead_flat_bar_min_width_u
            and comp_height_u <= config.notehead_flat_bar_max_height_u
            and comp_aspect >= config.notehead_flat_bar_min_aspect
        ):
            rejected.append(_reject(candidate, "beam_fragment"))
            continue

        # A narrow vertical column is a stem or beam elbow, never a head.
        if (
            comp_width_u <= config.notehead_narrow_column_max_width_u
            and comp_height_u >= config.notehead_narrow_column_min_height_u
        ):
            rejected.append(_reject(candidate, "fragment"))
            continue

        if candidate.kind == "filled":
            if fill < config.notehead_min_fill_ratio:
                rejected.append(_reject(candidate, "fill"))
                continue
        else:
            if fill < 0.06:
                rejected.append(_reject(candidate, "fill"))
                continue
            if fill > 0.78 and "contour" not in candidate.channels:
                # A template-only "hollow" guess on a solid blob is more
                # likely a filled head; relabel rather than reject.
                candidate.kind = "filled"
                if fill < config.notehead_min_fill_ratio:
                    rejected.append(_reject(candidate, "fill"))
                    continue

        candidate.confidence = _candidate_confidence(candidate)
        if candidate.confidence < config.notehead_min_confidence:
            rejected.append(_reject(candidate, "low_score"))
            continue

        accepted.append(candidate)

    return accepted, rejected


def _reject(candidate: NoteheadCandidate, reason: str) -> RejectedCandidate:
    return RejectedCandidate(
        center_x=candidate.center_x,
        center_y=candidate.center_y,
        bbox=candidate.bbox,
        reason=reason,
        source=candidate.source,
        score=float(max(candidate.scores.values()) if candidate.scores else 0.0),
        kind=candidate.kind,
    )


def _candidate_confidence(candidate: NoteheadCandidate) -> float:
    """Combine evidence without overwriting any per-channel score."""
    template = candidate.scores.get("template_score", 0.0)
    component = candidate.scores.get("component_score", 0.0)
    contour = candidate.scores.get("contour_score", 0.0)
    fill = candidate.diagnostics.get("fill_ratio", 0.0)

    if candidate.source == "fused":
        channel = 0.55 * template + 0.25 * component + 0.20 * contour
    elif candidate.source == "template":
        channel = template
    elif candidate.source == "component":
        channel = component
    else:
        channel = contour

    if candidate.kind == "filled":
        shape = _clamp(1.0 - abs(fill - 0.78) / 0.55)
    else:
        shape = _clamp(1.0 - abs(fill - 0.38) / 0.40)

    return _clamp(0.72 * channel + 0.28 * shape)


def suppress_duplicates(
    candidates: list[NoteheadCandidate],
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> tuple[list[NoteheadCandidate], list[RejectedCandidate]]:
    """Anisotropic NMS: suppress only when both dx and dy are small."""
    u = float(staff_space)
    max_dx = config.notehead_nms_dx_u * u
    max_dy = config.notehead_nms_dy_u * u

    ordered = sorted(
        candidates,
        key=lambda item: (
            len(item.channels),
            item.confidence,
            max(item.scores.values()) if item.scores else 0.0,
        ),
        reverse=True,
    )

    accepted: list[NoteheadCandidate] = []
    rejected: list[RejectedCandidate] = []
    for candidate in ordered:
        duplicate = False
        for kept in accepted:
            dx = abs(candidate.center_x - kept.center_x)
            dy = abs(candidate.center_y - kept.center_y)
            if dx <= max_dx and dy <= max_dy:
                duplicate = True
                break
        if duplicate:
            rejected.append(_reject(candidate, "duplicate"))
        else:
            accepted.append(candidate)

    # Bboxes can overlap even when centres drifted; keep the larger, more
    # confident head unless the pair looks like a genuine chord second.
    # Iterate in the pass-1 order (channel richness first) so a fused head
    # with contour/template class evidence is never replaced by a lone
    # template duplicate.
    final: list[NoteheadCandidate] = []
    for candidate in accepted:
        contained = False
        for kept in final:
            dy = abs(candidate.center_y - kept.center_y)
            dx = abs(candidate.center_x - kept.center_x)
            containment = _bbox_containment(candidate.bbox, kept.bbox)
            near_window = (
                dx <= config.notehead_duplicate_dx_u * u
                and dy <= config.notehead_duplicate_dy_u * u
            )
            if near_window:
                chord_second = (
                    config.notehead_chord_min_dy_u * u <= dy
                    and dx <= max_dx
                    # A lone template window is exactly the drifted match
                    # this pass removes; two candidates with independent
                    # (component/contour) evidence at chord depth are
                    # distinct heads and must not be merged by overlap.
                    and candidate.channels != ("template",)
                    and kept.channels != ("template",)
                )
                if chord_second:
                    # Genuine chord seconds overlap vertically by design;
                    # independent evidence wins over bbox containment.
                    continue
                # Near-coincident centres without independent evidence:
                # when the boxes overlap heavily this is one head matched
                # twice (e.g. two template scales or a drifted window).
                if containment >= config.notehead_duplicate_containment:
                    contained = True
                    break
            if containment >= config.notehead_containment_ratio:
                contained = True
                break
        if contained:
            rejected.append(_reject(candidate, "duplicate"))
        else:
            final.append(candidate)

    return final, rejected


# ---------------------------------------------------------------------------
# Staff association and ownership
# ---------------------------------------------------------------------------

def associate_candidates(
    candidates: list[NoteheadCandidate],
    page: PageGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> tuple[list[NoteheadCandidate], list[RejectedCandidate]]:
    """Assign every physical head to exactly one staff.

    Both the band gate and the line/space lattice gate are hard. When two
    eligible staves are equally close (within ``notehead_owner_tie_u``), a
    detected ledger segment that spans the candidate centre decides ownership;
    otherwise the existing ``(lattice_error, staff_id)`` order applies. The
    full order is deterministic and staff-specific ledger evidence never
    overrides the band or lattice gates.
    """
    u = float(page.staff_space)
    staves = list(page.iter_staves())
    accepted: list[NoteheadCandidate] = []
    rejected: list[RejectedCandidate] = []

    if not staves:
        return accepted, rejected

    for candidate in candidates:
        best_staff: StaffGeometry | None = None
        best_lattice = float("inf")
        best_distance = float("inf")
        options: list[tuple[float, float, StaffGeometry]] = []

        for staff in staves:
            staff_u = float(staff.staff_space) or u
            max_distance = config.notehead_max_band_distance_u * staff_u
            lattice_tolerance = config.notehead_lattice_tolerance_u * staff_u
            distance = _body_distance(candidate.center_y, staff)
            lattice = _lattice_error(candidate.center_y, staff, staff_u)
            if distance > max_distance or lattice > lattice_tolerance:
                continue
            options.append((distance, lattice, staff))

        if options:
            nearest_distance = min(option[0] for option in options)
            # A head in the gap between two staves can be a byte of pixel
            # quantisation from either. Treat distances within that tolerance
            # as a tie and use the musical lattice, then the lower staff id.
            tie_tolerance = config.notehead_owner_tie_u * u
            tied = [
                option
                for option in options
                if option[0] <= nearest_distance + tie_tolerance
            ]
            # A head drawn on a ledger line belongs to the staff that owns that
            # ledger, even when the empty gap between two staves makes the
            # other band just as close. Only tied (equally close) staves are
            # compared, so a merely nearby ledger can never pull a head across
            # a staff it is clearly outside of. A member of a chord keeps the
            # historical rule: cross-staff chords are annotated by voice, and
            # in that shape the ledger ink often belongs to the lower chord
            # notes rather than to the upper one.
            supported = [
                option
                for option in tied
                if _ledger_support(candidate.center_x, candidate.center_y,
                                   option[2], config)
                and not _chord_member_on_staff(candidate, candidates,
                                               option[2])
            ]
            best_distance, best_lattice, best_staff = min(
                supported or tied,
                key=lambda option: (option[1], option[2].staff_id),
            )

        if best_staff is None:
            # Distinguish a band miss from a lattice miss for debugging.
            band_ok = any(
                _body_distance(candidate.center_y, staff)
                <= config.notehead_max_band_distance_u
                * (float(staff.staff_space) or u)
                for staff in staves
            )
            rejected.append(_reject(candidate, "lattice" if band_ok else "band"))
            continue

        owner_u = float(best_staff.staff_space) or u
        owner_lattice_tolerance = config.notehead_lattice_tolerance_u * owner_u
        candidate.staff_id = best_staff.staff_id
        candidate.diagnostics["lattice_error"] = best_lattice
        candidate.diagnostics["band_distance"] = best_distance
        candidate.diagnostics["owner_ledger_support"] = float(
            _ledger_support(
                candidate.center_x, candidate.center_y, best_staff, config
            )
        )

        candidate.measure_index = None
        if best_staff.measures:
            for measure in best_staff.measures:
                if float(measure.x_start) <= candidate.center_x < float(measure.x_end):
                    candidate.measure_index = int(measure.index)
                    break
            if candidate.measure_index is None:
                # A head outside every measure is far more likely to be a
                # stray mark than a note; keep it inspectable.
                rejected.append(_reject(candidate, "measure"))
                continue

        # Confidence is refined with the owning staff's lattice alignment.
        lattice_plausibility = _clamp(
            1.0 - best_lattice / max(owner_lattice_tolerance, 1e-6)
        )
        candidate.confidence = _clamp(
            0.88 * candidate.confidence + 0.12 * lattice_plausibility
        )
        if candidate.confidence < config.notehead_min_confidence:
            rejected.append(_reject(candidate, "low_score"))
            continue

        accepted.append(candidate)

    return accepted, rejected


# ---------------------------------------------------------------------------
# Band-level collection
# ---------------------------------------------------------------------------

def _clef_zone_limit(
    working: np.ndarray,
    staff: StaffGeometry,
    origin: tuple[int, int],
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> int:
    """Exclusive band-x end of the clef/time-signature zone, or 0 if absent.

    Detection is conditional: a large tall glyph must be present, or Phase 03
    must already have identified the clef. A band without a clef has no zone,
    so synthetic staves without clefs are not damaged.
    """
    height, width = working.shape
    zone_width = int(round(config.notehead_clef_zone_u * staff_space))
    left = int(staff.left) - origin[0]
    limit = max(0, min(width, left + zone_width))
    if limit <= 0:
        return 0

    if staff.clef is not None:
        return limit

    zone = working[:, :limit]
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        zone, connectivity=8
    )
    min_height = 3.0 * staff_space
    for index in range(1, count):
        _x, _y, _w, h, _area = stats[index]
        if h >= min_height:
            return limit
    return 0


def _clef_mask(
    working: np.ndarray,
    staff: StaffGeometry,
    origin: tuple[int, int],
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> None:
    """Zero the clef/time-signature zone when it actually contains a clef."""
    limit = _clef_zone_limit(working, staff, origin, staff_space, config)
    if limit > 0:
        working[:, :limit] = 0


# ---------------------------------------------------------------------------
# Numeral / notation-text guard (Fix 4)
# ---------------------------------------------------------------------------

def _line_spans(
    staff: StaffGeometry, band: StaffBand
) -> list[tuple[float, int, int]]:
    """Return ``(y, x0, x1)`` in band coordinates for staff and ledger lines."""
    ox = band.origin[0]
    width = band.band.shape[1]
    spans: list[tuple[float, int, int]] = [
        (float(y), 0, width - 1) for y in staff.line_y
    ]
    for line in staff.ledger_lines:
        spans.append(
            (float(line.y), int(line.x_start) - ox, int(line.x_end) - ox)
        )
    return spans


def _glyph_groups(
    glyphs: list[tuple[int, int, int, int]], gap_px: float
) -> list[dict]:
    """Group small glyphs into horizontal text rows."""
    groups: list[dict] = []
    for x, y, w, h in sorted(glyphs):
        placed = False
        for group in groups:
            gx0, gy0, gx1, gy1 = group["bbox"]
            group_height = gy1 - gy0 + 1
            overlap = min(gy1, y + h - 1) - max(gy0, y) + 1
            if overlap < 0.5 * min(h, group_height):
                continue
            if x - (gx1 + 1) > gap_px:
                continue
            group["bbox"] = (
                gx0,
                min(gy0, y),
                x + w - 1,
                max(gy1, y + h - 1),
            )
            group["count"] += 1
            placed = True
            break
        if not placed:
            groups.append({"bbox": (x, y, x + w - 1, y + h - 1), "count": 1})
    return groups


def tempo_text_regions(
    staff: StaffGeometry,
    band: StaffBand,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[tuple[int, int, int, int]]:
    """Return page-space boxes of tempo/notation text above a system's top staff.

    Only the upper (or single) staff of a system is searched: the region above
    a lower staff belongs to the neighbouring staff, not to notation text.

    A glyph is text evidence when it is small **and** is not supported by a
    staff or ledger line. Genuine notes that high above the staff sit on a
    ledger line, so they are never grouped into a text row.
    """
    if staff.position not in ("upper", "single"):
        return []
    if len(staff.line_y) < 2:
        return []
    u = float(staff.staff_space)
    if u <= 0:
        return []

    lines = sorted(float(v) for v in staff.line_y)
    ox, oy = band.origin
    band_height = band.band.shape[0]
    bottom = int(round(lines[0] - config.notehead_tempo_zone_gap_u * u)) - oy
    if bottom < 3:
        return []
    zone = band.band[: min(bottom, band_height), :]
    if zone.size == 0:
        return []

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        zone, connectivity=8
    )
    spans = _line_spans(staff, band)
    min_width = max(1, int(round(0.15 * u)))
    glyphs: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, w, h, _area = stats[index]
        if h < config.notehead_tempo_glyph_min_height_u * u:
            continue
        if h > config.notehead_tempo_glyph_max_height_u * u:
            continue
        if w < min_width or w > config.notehead_tempo_glyph_max_width_u * u:
            continue
        top = oy + int(y)
        bottom_row = top + int(h) - 1
        supported = False
        for line_y, span_left, span_right in spans:
            if not (top - 1 <= line_y <= bottom_row + 1):
                continue
            if int(x) + int(w) - 1 < span_left - 1 or int(x) > span_right + 1:
                continue
            supported = True
            break
        if supported:
            continue
        glyphs.append((int(x), int(y), int(w), int(h)))

    regions: list[tuple[int, int, int, int]] = []
    groups = _glyph_groups(glyphs, config.notehead_tempo_row_gap_u * u)
    for group in groups:
        if group["count"] < config.notehead_tempo_row_min_glyphs:
            continue
        x0, y0, x1, y1 = group["bbox"]
        regions.append((x0 + ox, y0 + oy, x1 + ox, y1 + oy))
    return regions


def _measure_start_x(
    staff: StaffGeometry, measure: Measure, config: DetectionConfig
) -> float:
    """Music start of a measure, i.e. after the clef for the first measure."""
    start = float(measure.x_start)
    if measure.index == 1 and staff.clef is not None:
        start = max(
            start,
            float(staff.left) + config.clef_search_width_u * float(staff.staff_space),
        )
    return start


def _space_row_bands(
    line_y: list[float], origin_y: int
) -> list[tuple[int, int]]:
    """Return inclusive band row ranges strictly between consecutive lines.

    A printed staff line is two to three rows thick and is drawn around
    ``floor(y)``, so the three rows closest to each line are excluded. That
    keeps every space clear of line ink without needing the suppression mask
    (which also covers beams).
    """
    bands: list[tuple[int, int]] = []
    for upper, lower in zip(line_y, line_y[1:]):
        bands.append((int(upper) + 2 - origin_y, int(lower) - 2 - origin_y))
    return bands


def time_signature_regions(
    staff: StaffGeometry,
    band: StaffBand,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[tuple[int, int, int, int]]:
    """Return page-space boxes of stacked time-signature numeral columns.

    A time signature is printed only at the start of a measure. Its two
    numerals form a narrow ink column that reaches across *every* inter-line
    space, from the top staff line to the bottom one, and spans most of the
    staff height. A single notehead covers at most two spaces, so chords,
    beams, rests and accidentals never qualify; stems and barlines are too
    narrow to form a column at all. This keeps the guard local: nothing is
    rejected merely for sitting on the left side of a staff.
    """
    u = float(staff.staff_space)
    if u <= 0 or len(staff.line_y) < 2 or not staff.measures:
        return []

    lines = sorted(float(v) for v in staff.line_y)
    ox, oy = band.origin
    band_height, band_width = band.band.shape
    space_bands = _space_row_bands(lines, oy)
    if not space_bands or any(lower < upper for upper, lower in space_bands):
        return []
    body_top = space_bands[0][0]
    body_bottom = space_bands[-1][1]

    min_width = config.notehead_numeral_column_min_width_px
    max_width = config.notehead_numeral_column_max_width_u * u
    merge_gap = max(
        config.notehead_numeral_column_min_width_px,
        int(round(config.notehead_numeral_column_merge_gap_u * u)),
    )
    regions: list[tuple[int, int, int, int]] = []

    for measure in staff.measures:
        start = _measure_start_x(staff, measure, config)
        c0 = max(0, int(round(start)) - ox)
        c1 = min(
            band_width - 1,
            int(round(start + config.notehead_numeral_zone_u * u)) - ox,
        )
        if c1 - c0 + 1 < min_width:
            continue

        counts = np.zeros(c1 - c0 + 1, dtype=int)
        for r0, r1 in space_bands:
            r0 = max(0, r0)
            r1 = min(band_height - 1, r1)
            if r1 < r0:
                continue
            counts += (band.band[r0:r1 + 1, c0:c1 + 1] > 0).any(axis=0).astype(int)

        # A numeral column inks every space. Merge across small stroke gaps
        # so separately drawn digits form a single column.
        columns = np.where(counts >= len(space_bands))[0]
        if columns.size == 0:
            continue
        runs: list[tuple[int, int]] = []
        run_start = previous = int(columns[0])
        for value in columns[1:]:
            value = int(value)
            if value - previous <= merge_gap:
                previous = value
                continue
            runs.append((run_start, previous))
            run_start = previous = value
        runs.append((run_start, previous))

        for run_start, run_end in runs:
            width = run_end - run_start + 1
            if width < min_width or width > max_width:
                continue
            column = band.band[
                body_top:body_bottom + 1, c0 + run_start:c0 + run_end + 1
            ]
            rows = np.where((column > 0).any(axis=1))[0]
            if rows.size == 0:
                continue
            height = (rows[-1] - rows[0] + 1) / u
            if height < config.notehead_numeral_column_min_height_u:
                continue
            regions.append(
                (
                    c0 + run_start + ox,
                    body_top + int(rows[0]) + oy,
                    c0 + run_end + ox,
                    body_top + int(rows[-1]) + oy,
                )
            )
    return regions


def _bbox_intersects(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def reject_numeral_candidates(
    candidates: list[NoteheadCandidate],
    bands: dict[int, StaffBand],
    page: PageGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> tuple[list[NoteheadCandidate], list[RejectedCandidate]]:
    """Drop tempo digits and time-signature numerals from the candidate set.

    Both tests are local and evidence-based:

    * **Tempo text**: a candidate inside a notation-text row above the top
      staff is a digit or a metronome glyph, not a head.
    * **Time signature**: inside a detected numeral column at the start of a
      measure, the candidate must also be a narrow, vertically stretched
      component (at most 1.6u wide, at least 1.35u tall). A notehead's
      component is shorter; a merged chord head is wider.

    Genuine heads near either region, ledger notes and chords are untouched.
    """
    staves = {staff.staff_id: staff for staff in page.iter_staves()}
    cache: dict[int, tuple[list, list]] = {}
    accepted: list[NoteheadCandidate] = []
    rejected: list[RejectedCandidate] = []

    for candidate in candidates:
        staff_id = int(candidate.staff_id) if candidate.staff_id is not None else -1
        staff = staves.get(staff_id)
        band = bands.get(staff_id)
        if staff is None or band is None:
            accepted.append(candidate)
            continue

        if staff_id not in cache:
            cache[staff_id] = (
                tempo_text_regions(staff, band, config),
                time_signature_regions(staff, band, config),
            )
        text_regions, numeral_regions = cache[staff_id]

        if any(
            _bbox_intersects(candidate.bbox, region) for region in text_regions
        ):
            rejected.append(_reject(candidate, "numeral"))
            continue

        height_u = float(candidate.diagnostics.get("component_height_u", 0.0))
        width_u = float(
            candidate.diagnostics.get("component_width_u", float("inf"))
        )
        if (
            height_u >= config.notehead_numeral_min_component_height_u
            and width_u <= config.notehead_numeral_max_component_width_u
            and any(
                x0 <= candidate.center_x <= x1 and y0 <= candidate.center_y <= y1
                for x0, y0, x1, y1 in numeral_regions
            )
        ):
            rejected.append(_reject(candidate, "numeral"))
            continue

        accepted.append(candidate)

    return accepted, rejected


def _band_proposals(
    staff: StaffGeometry,
    band: StaffBand,
    templates: dict[str, np.ndarray],
    all_line_y: list[float],
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[NoteheadProposal]:
    working = band.restored.copy()
    _clef_mask(working, staff, band.origin, staff.staff_space, config)

    proposals: list[NoteheadProposal] = []
    proposals.extend(
        component_proposals(working, band.origin, staff.staff_space, config)
    )
    ledger_y = [float(line.y) for line in staff.ledger_lines]
    proposals.extend(
        contour_proposals(
            working,
            band.band,
            band.origin,
            all_line_y,
            staff.staff_space,
            config,
            ledger_y=ledger_y,
        )
    )
    proposals.extend(
        hole_proposals(
            band.band,
            band.origin,
            staff.line_y,
            staff.staff_space,
            ledger_y=ledger_y,
            clef_limit=_clef_zone_limit(
                working, staff, band.origin, staff.staff_space, config
            ),
            all_line_y=all_line_y,
            config=config,
        )
    )
    proposals.extend(
        template_proposals(
            working, band.origin, staff.staff_space, templates, config
        )
    )

    for proposal in proposals:
        proposal.diagnostics["staff_space"] = float(staff.staff_space)
        proposal.diagnostics["detection_staff_id"] = float(staff.staff_id)
    return proposals


# ---------------------------------------------------------------------------
# Public pipeline
# ---------------------------------------------------------------------------

def _run_detection(
    binary: np.ndarray,
    page: PageGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> NoteheadDetectionResult:
    _validate_binary(binary)

    for staff in page.iter_staves():
        staff.noteheads.clear()

    if not page.systems:
        return NoteheadDetectionResult([], [], [], [], [])

    staves = list(page.iter_staves())
    # Every staff line and ledger line on the page is a line the hollow-ring
    # measurements must ignore: the bands of two staves overlap, so a band can
    # contain the neighbouring staff's ledger ink as well as its own.
    all_line_y = [float(y) for staff in staves for y in staff.line_y]
    all_line_y.extend(
        float(line.y) for staff in staves for line in staff.ledger_lines
    )
    all_line_y = sorted(set(all_line_y))

    templates = load_notehead_templates(config=config)
    bands: list[tuple[StaffGeometry, StaffBand]] = []
    proposals: list[NoteheadProposal] = []

    for staff in staves:
        band = prepare_staff_band(binary, staff, config)
        bands.append((staff, band))
        proposals.extend(
            _band_proposals(staff, band, templates, all_line_y, config)
        )

    fused = fuse_proposals(proposals, page.staff_space, config)
    band_map = {staff.staff_id: band for staff, band in bands}
    legal, rejected = filter_candidates(
        fused,
        band_map,
        config=config,
    )
    legal, rejected_numeral = reject_numeral_candidates(
        legal, band_map, page, config=config
    )
    rejected.extend(rejected_numeral)
    legal, rejected_nms = suppress_duplicates(legal, page.staff_space, config)
    rejected.extend(rejected_nms)
    legal, rejected_assoc = associate_candidates(legal, page, config)
    rejected.extend(rejected_assoc)

    # Left to right within a measure, and low pitch to high pitch within a
    # chord. Page y grows downward, so low pitch means the larger y value.
    ordered = sorted(
        legal,
        key=lambda item: (
            int(item.staff_id or 0),
            int(item.measure_index if item.measure_index is not None else 10**9),
            item.center_x,
            -item.center_y,
        ),
    )

    noteheads: list[Notehead] = []
    for index, candidate in enumerate(ordered, start=1):
        evidence: dict[str, float] = {}
        for name, value in candidate.scores.items():
            evidence[name] = float(value)
        for name, value in candidate.diagnostics.items():
            if name in {"staff_space", "detection_staff_id"}:
                continue
            evidence[name] = float(value)

        noteheads.append(
            Notehead(
                notehead_id=index,
                staff_id=int(candidate.staff_id or 0),
                system_id=_staff_system_id(staves, int(candidate.staff_id or 0)),
                measure_index=candidate.measure_index,
                center_x=float(candidate.center_x),
                center_y=float(candidate.center_y),
                bbox=tuple(int(v) for v in candidate.bbox),
                notehead_type=candidate.kind,
                confidence=float(candidate.confidence),
                source=candidate.source,
                evidence=evidence,
            )
        )

    staff_map = {staff.staff_id: staff for staff in staves}
    for notehead in noteheads:
        staff_map[notehead.staff_id].noteheads.append(notehead)

    return NoteheadDetectionResult(
        noteheads=noteheads,
        rejected=rejected,
        proposals=proposals,
        fused=fused,
        bands=bands,
    )


def _staff_system_id(staves: list[StaffGeometry], staff_id: int) -> int:
    for staff in staves:
        if staff.staff_id == staff_id:
            return int(staff.system_id)
    return 0


def detect_noteheads(
    binary: np.ndarray,
    page: PageGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[Notehead]:
    """Detect noteheads on every staff and attach them to the page model.

    The input binary is never modified. Returns a flat list sorted by
    ``(staff_id, measure_index, center_x, center_y)``; the objects are the
    same objects stored in ``staff.noteheads``.
    """
    return _run_detection(binary, page, config).noteheads


def detect_noteheads_debug(
    binary: np.ndarray,
    page: PageGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> NoteheadDetectionResult:
    """Like :func:`detect_noteheads`, but also returns rejection/debug data."""
    return _run_detection(binary, page, config)


# ---------------------------------------------------------------------------
# Tables and visualization
# ---------------------------------------------------------------------------

def notehead_table(noteheads: list[Notehead]) -> list[dict]:
    """Return one compact JSON-ready record per notehead."""
    return [notehead.to_dict() for notehead in noteheads]


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3:
        return image.copy()
    raise ValueError("image must be grayscale or BGR")


def _font_scale(staff_space: float) -> float:
    return max(0.28, min(0.55, float(staff_space) / 30.0))


def draw_noteheads(
    image: np.ndarray,
    page: PageGeometry,
    rejected: list[RejectedCandidate] | None = None,
    show_rejected: bool = False,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Draw staff bands, accepted noteheads and (optionally) rejections."""
    canvas = _to_bgr(image)
    u = float(page.staff_space)
    thickness = max(1, int(round(u / 8.0)))
    scale = _font_scale(u)

    for staff in page.iter_staves():
        band_top = int(round(staff.top - config.notehead_band_margin_u * u))
        band_bottom = int(round(staff.bottom + config.notehead_band_margin_u * u))
        cv2.rectangle(
            canvas,
            (int(staff.left), band_top),
            (int(staff.right), band_bottom),
            (200, 200, 200),
            1,
        )

    for notehead in page.iter_staves():
        for head in notehead.noteheads:
            colour = _TYPE_COLOURS.get(head.notehead_type, (0, 255, 255))
            cv2.rectangle(
                canvas,
                (int(head.bbox[0]), int(head.bbox[1])),
                (int(head.bbox[2]), int(head.bbox[3])),
                colour,
                thickness,
            )
            centre = (int(round(head.center_x)), int(round(head.center_y)))
            cv2.circle(canvas, centre, max(1, thickness), (0, 0, 255), -1)

            label = (
                f"S{head.staff_id} M{'-' if head.measure_index is None else head.measure_index} "
                f"{'F' if head.notehead_type == 'filled' else 'H'} "
                f"{head.confidence:.2f}"
            )
            cv2.putText(
                canvas,
                label,
                (int(head.bbox[0]), max(9, int(head.bbox[1]) - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                colour,
                thickness,
                cv2.LINE_AA,
            )

    if show_rejected and rejected:
        for item in rejected:
            cv2.rectangle(
                canvas,
                (int(item.bbox[0]), int(item.bbox[1])),
                (int(item.bbox[2]), int(item.bbox[3])),
                (0, 0, 255),
                1,
            )
            cv2.putText(
                canvas,
                f"{item.reason} {item.source[:1]}",
                (int(item.bbox[0]), max(9, int(item.bbox[1]) - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.26, scale * 0.8),
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

    return canvas


def _dashed_rectangle(
    canvas: np.ndarray,
    bbox: tuple[int, int, int, int],
    colour: tuple[int, int, int],
    thickness: int,
    step: int,
) -> None:
    """Draw a dashed rectangle without text or extra decoration."""
    x1, y1, x2, y2 = (int(value) for value in bbox)
    step = max(2, int(step))
    dash = max(1, step // 2)
    for x in range(x1, x2 + 1, step):
        cv2.line(canvas, (x, y1), (min(x + dash, x2), y1), colour, thickness)
        cv2.line(canvas, (x, y2), (min(x + dash, x2), y2), colour, thickness)
    for y in range(y1, y2 + 1, step):
        cv2.line(canvas, (x1, y), (x1, min(y + dash, y2)), colour, thickness)
        cv2.line(canvas, (x2, y), (x2, min(y + dash, y2)), colour, thickness)


def _select_staves(
    page: PageGeometry,
    staff_id: int | None,
    system_id: int | None,
) -> list[StaffGeometry]:
    staves = list(page.iter_staves())
    if staff_id is not None and not any(s.staff_id == staff_id for s in staves):
        raise ValueError(f"unknown staff_id: {staff_id}")
    if system_id is not None and not any(s.system_id == system_id for s in staves):
        raise ValueError(f"unknown system_id: {system_id}")
    return [
        staff
        for staff in staves
        if (staff_id is None or staff.staff_id == staff_id)
        and (system_id is None or staff.system_id == system_id)
    ]


def render_noteheads(
    image: np.ndarray,
    page: PageGeometry,
    *,
    staff_id: int | None = None,
    system_id: int | None = None,
    thickness: int | None = None,
) -> np.ndarray:
    """Render a clean notehead overlay: boxes and centres only.

    Filled and hollow heads have distinct line styles (solid vs dashed box
    and dot vs ring). No staff bands or text labels are drawn. Pass
    ``staff_id`` and/or ``system_id`` to restrict the overlay; the value is
    validated so a typo cannot silently produce an empty image.
    """
    canvas = _to_bgr(image)
    u = float(page.staff_space)
    if thickness is None:
        thickness = max(1, int(round(u / 8.0)))
    thickness = max(1, int(thickness))
    dot_radius = max(2, thickness + 1)
    dash_step = max(4, int(round(u / 2.0)))
    hollow_thickness = max(1, thickness - 1)

    selected = _select_staves(page, staff_id, system_id)
    for staff in selected:
        for head in staff.noteheads:
            filled = head.notehead_type != "hollow"
            colour = _TYPE_COLOURS.get(head.notehead_type, (0, 255, 255))
            bbox = (
                int(head.bbox[0]),
                int(head.bbox[1]),
                int(head.bbox[2]),
                int(head.bbox[3]),
            )
            centre = (int(round(head.center_x)), int(round(head.center_y)))
            if filled:
                cv2.rectangle(canvas, bbox[:2], bbox[2:], colour, thickness)
                cv2.circle(canvas, centre, max(1, thickness), colour, -1)
            else:
                _dashed_rectangle(
                    canvas, bbox, colour, hollow_thickness, dash_step
                )
                cv2.circle(canvas, centre, dot_radius, colour, 1)

    return canvas


def draw_notehead_candidates(
    image: np.ndarray,
    page: PageGeometry,
    proposals: list[NoteheadProposal],
) -> np.ndarray:
    """Draw every raw proposal, colour-coded by channel."""
    canvas = _to_bgr(image)
    u = float(page.staff_space)
    thickness = max(1, int(round(u / 9.0)))
    scale = _font_scale(u)

    for staff in page.iter_staves():
        for y in staff.line_y:
            cv2.line(
                canvas,
                (int(staff.left), int(round(y))),
                (int(staff.right), int(round(y))),
                (70, 70, 70),
                1,
            )

    for proposal in proposals:
        colour = _CHANNEL_COLOURS.get(proposal.channel, (0, 255, 255))
        cv2.rectangle(
            canvas,
            (int(proposal.bbox[0]), int(proposal.bbox[1])),
            (int(proposal.bbox[2]), int(proposal.bbox[3])),
            colour,
            thickness,
        )
        cv2.putText(
            canvas,
            f"{proposal.channel[:1].upper()} {proposal.score:.2f}",
            (int(proposal.bbox[0]), max(9, int(proposal.bbox[1]) - 1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.24, scale * 0.75),
            colour,
            1,
            cv2.LINE_AA,
        )
    return canvas


def save_notehead_visualization(
    image: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save a visualization, creating parent directories as needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Cannot save image: {path}")
    return path


def _montage(bands: list[np.ndarray], separator: int = 6) -> np.ndarray:
    if not bands:
        return np.zeros((32, 64), dtype=np.uint8)
    width = max(item.shape[1] for item in bands)
    height = sum(item.shape[0] for item in bands) + separator * (len(bands) - 1)
    canvas = np.zeros((height, width), dtype=np.uint8)
    y = 0
    for item in bands:
        canvas[y:y + item.shape[0], :item.shape[1]] = item
        y += item.shape[0] + separator
    return canvas


def save_notehead_debug(
    result: NoteheadDetectionResult,
    image: np.ndarray,
    page: PageGeometry,
    output_dir: str | Path = "output/debug",
    config: DetectionConfig = DEFAULT_CONFIG,
) -> dict[str, Path]:
    """Write all seven Phase 04 debug images."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    band_images = [state.band for _staff, state in result.bands]
    line_images = [state.line_mask for _staff, state in result.bands]
    stem_images = [state.stem_mask for _staff, state in result.bands]
    beam_images = [state.beam_mask for _staff, state in result.bands]
    suppressed_images = [state.suppressed for _staff, state in result.bands]
    restored_images = [state.restored for _staff, state in result.bands]

    written = save_preprocessing_debug(
        _montage(band_images),
        _montage(line_images),
        _montage(suppressed_images),
        _montage(restored_images),
        output_dir=out,
        staff_id=None,
        stem_mask=_montage(stem_images),
        beam_mask=_montage(beam_images),
    )

    candidates = draw_notehead_candidates(image, page, result.proposals)
    candidates_path = save_notehead_visualization(
        candidates, out / "notehead_candidates.png"
    )
    written["notehead_candidates.png"] = candidates_path

    detected = draw_noteheads(image, page, rejected=result.rejected, show_rejected=False)
    detected_path = save_notehead_visualization(
        detected, out / "notehead_detected.png"
    )
    written["notehead_detected.png"] = detected_path

    rejected_image = draw_noteheads(
        image, page, rejected=result.rejected, show_rejected=True
    )
    rejected_path = save_notehead_visualization(
        rejected_image, out / "notehead_rejected.png"
    )
    written["notehead_rejected.png"] = rejected_path

    return written


def save_notehead_clean_set(
    image: np.ndarray,
    page: PageGeometry,
    output_dir: str | Path = "output/debug",
    prefix: str = "notehead_clean",
) -> dict[str, Path]:
    """Write the clean overlay for the page, every staff and every system."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    page_image = render_noteheads(image, page)
    page_name = f"{prefix}_page.png"
    written[page_name] = save_notehead_visualization(page_image, out / page_name)

    for staff in sorted(page.iter_staves(), key=lambda item: item.staff_id):
        name = f"{prefix}_staff_{staff.staff_id:02d}.png"
        rendered = render_noteheads(image, page, staff_id=staff.staff_id)
        written[name] = save_notehead_visualization(rendered, out / name)

    for system in sorted(page.systems, key=lambda item: item.system_id):
        name = f"{prefix}_system_{system.system_id:02d}.png"
        rendered = render_noteheads(image, page, system_id=system.system_id)
        written[name] = save_notehead_visualization(rendered, out / name)

    return written


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _main(argv: list[str]) -> int:
    try:
        from .clef_detector import detect_clefs
        from .image_processor import preprocess_image
        from .staff_detector import detect_staff_geometry
    except ImportError:  # pragma: no cover
        from clef_detector import detect_clefs  # type: ignore
        from image_processor import preprocess_image  # type: ignore
        from staff_detector import detect_staff_geometry  # type: ignore

    image_path = argv[1] if len(argv) > 1 else "samples/score.png"
    output_dir = argv[2] if len(argv) > 2 else "output/debug"

    processed = preprocess_image(image_path)
    binary = processed["binary"]
    page = detect_staff_geometry(binary)
    detect_clefs(binary, page)
    result = detect_noteheads_debug(binary, page)

    for row in notehead_table(result.noteheads):
        print(row)

    paths = save_notehead_debug(
        result, processed["original"], page, output_dir=output_dir
    )
    print(f"\nNoteheads: {len(result.noteheads)}")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main(sys.argv))
