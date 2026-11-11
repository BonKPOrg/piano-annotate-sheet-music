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
    from .models import Notehead, PageGeometry, StaffGeometry
    from .notehead_preprocessor import (
        StaffBand,
        prepare_staff_band,
        save_preprocessing_debug,
    )
except ImportError:  # pragma: no cover - direct script use
    from config import DEFAULT_CONFIG, DetectionConfig  # type: ignore
    from models import Notehead, PageGeometry, StaffGeometry  # type: ignore
    from notehead_preprocessor import (  # type: ignore
        StaffBand,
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
) -> tuple[float, int]:
    """Ink fraction inside a bbox, ignoring rows near known staff lines."""
    clipped = _clip_bbox(bbox, original_band.shape, origin)
    if clipped is None:
        return 0.0, 0
    left, top, right, bottom = clipped
    crop = original_band[top:bottom + 1, left:right + 1] > 0
    rows = np.arange(top, bottom + 1, dtype=float) + float(origin[1])

    exclude = np.zeros(rows.shape, dtype=bool)
    if line_y:
        reference = np.asarray(line_y, dtype=float)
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
            original_band, ring_bbox, origin, line_y, u, config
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
        comp_w, comp_h, _comp_area = _component_shape(
            band, candidate.bbox, component_cache[cache_key]
        )
        comp_width_u = comp_w / staff_space if staff_space else 0.0
        comp_height_u = comp_h / staff_space if staff_space else 0.0
        comp_aspect = comp_w / comp_h if comp_h else 0.0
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

    Both the band gate and the line/space lattice gate are hard. Ownership is
    deterministic on ``(d_body, lattice_error, staff_id)``.
    """
    u = float(page.staff_space)
    staves = list(page.iter_staves())
    accepted: list[NoteheadCandidate] = []
    rejected: list[RejectedCandidate] = []

    if not staves:
        return accepted, rejected

    for candidate in candidates:
        best_staff: StaffGeometry | None = None
        best_key: tuple[float, float, int] | None = None
        best_lattice = float("inf")
        best_distance = float("inf")

        for staff in staves:
            staff_u = float(staff.staff_space) or u
            max_distance = config.notehead_max_band_distance_u * staff_u
            lattice_tolerance = config.notehead_lattice_tolerance_u * staff_u
            distance = _body_distance(candidate.center_y, staff)
            lattice = _lattice_error(candidate.center_y, staff, staff_u)
            if distance > max_distance or lattice > lattice_tolerance:
                continue
            key = (distance, lattice, staff.staff_id)
            if best_key is None or key < best_key:
                best_key = key
                best_staff = staff
                best_lattice = lattice
                best_distance = distance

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

def _clef_mask(
    working: np.ndarray,
    staff: StaffGeometry,
    origin: tuple[int, int],
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> None:
    """Zero the clef/time-signature zone when it actually contains a clef.

    Masking is conditional: a large tall glyph must be present, or Phase 03
    must already have identified the clef. A band without a clef keeps every
    pixel, so synthetic staves without clefs are not damaged.
    """
    height, width = working.shape
    zone_width = int(round(config.notehead_clef_zone_u * staff_space))
    left = int(staff.left) - origin[0]
    limit = max(0, min(width, left + zone_width))
    if limit <= 0:
        return

    has_clef = staff.clef is not None
    if not has_clef:
        zone = working[:, :limit]
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            zone, connectivity=8
        )
        min_height = 3.0 * staff_space
        for index in range(1, count):
            _x, _y, _w, h, _area = stats[index]
            if h >= min_height:
                has_clef = True
                break

    if has_clef:
        working[:, :limit] = 0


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
    proposals.extend(
        contour_proposals(
            working,
            band.band,
            band.origin,
            all_line_y,
            staff.staff_space,
            config,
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
    all_line_y = [float(y) for staff in staves for y in staff.line_y]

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
