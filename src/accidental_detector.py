"""Explicit accidental detection and measure-scoped state (Phase 06).

Stage: ``(binary image, PageGeometry with noteheads) -> accidental matches``.

The module is deliberately separate from Phase 04 and Phase 05:

* Phase 04 still decides where the noteheads are.
* Phase 05 still produces the natural pitch of every notehead.
* This module reads the ink immediately left of each notehead, classifies a
  sharp, flat or natural glyph, associates it with the nearest eligible head,
  and applies the measure-scoped accidental state in a second, traceable step.

Supported symbols are ``sharp`` (``#``), ``flat`` (``b``/``♭``) and
``natural`` (``♮``). Key signatures are **not** interpreted: only glyphs found
inside a notehead's local search window are candidates, and the state resets
at every barline because the state key is ``(staff_id, measure_index, letter)``.

Example::

    from src.accidental_detector import (
        apply_accidental_state, detect_accidentals, accidental_summary,
    )

    detection = detect_accidentals(binary, noteheads, list(page.iter_staves()))
    sounding = apply_accidental_state(pitch_results, detection.associations)
    print(accidental_summary(detection, sounding))
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

try:  # package import (tests, pipeline)
    from .config import DEFAULT_CONFIG, DetectionConfig
    from .clef_detector import match_clef_template, normalize_glyph
    from .models import Notehead, PitchResult, StaffGeometry
except ImportError:  # pragma: no cover - direct script execution
    from config import DEFAULT_CONFIG, DetectionConfig  # type: ignore
    from clef_detector import match_clef_template, normalize_glyph  # type: ignore
    from models import Notehead, PitchResult, StaffGeometry  # type: ignore

__all__ = [
    "ACCIDENTAL_KINDS",
    "ACCIDENTAL_SYMBOLS",
    "ASSOCIATION_STATUSES",
    "SEMITONE_OFFSETS",
    "AccidentalAssociation",
    "AccidentalDetectionResult",
    "AccidentalGlyph",
    "accidental_search_region",
    "clean_accidental_region",
    "extract_accidental_glyphs",
    "normalize_accidental_glyph",
    "load_accidental_templates",
    "classify_accidental_glyph",
    "detect_accidentals",
    "apply_accidental_state",
    "sounding_pitch",
    "accidental_table",
    "accidental_summary",
    "draw_accidental_matches",
    "save_accidental_visualization",
]

ACCIDENTAL_KINDS = ("sharp", "flat", "natural")
ACCIDENTAL_SYMBOLS = {"sharp": "#", "flat": "b", "natural": "\u266e"}
SEMITONE_OFFSETS = {"sharp": 1, "flat": -1, "natural": 0}
ASSOCIATION_STATUSES = (
    "associated",
    "none",
    "ambiguous",
    "invalid_geometry",
)

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_TEMPLATE_FILES = {
    "sharp": ("accidental_sharp.png", "accidental_sharp_geometric.png"),
    "flat": ("accidental_flat.png", "accidental_flat_geometric.png"),
    "natural": ("accidental_natural.png", "accidental_natural_geometric.png"),
}
_GLYPH_STATUSES = ("classified", "ambiguous")


def _finite(value: Any, description: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{description} must be a finite number")
    return number


def _staff_lookup(
    staff_geometries: Iterable[StaffGeometry],
) -> dict[int, StaffGeometry]:
    lookup: dict[int, StaffGeometry] = {}
    for staff in staff_geometries:
        try:
            staff_id = int(staff.staff_id)
            float(staff.staff_space)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "staff must expose staff_id and staff_space"
            ) from exc
        if staff_id in lookup:
            raise ValueError(f"staff_id {staff_id} appears twice")
        lookup[staff_id] = staff
    return lookup


def _notehead_fields(notehead: Notehead) -> tuple[int, int, float, float]:
    try:
        notehead_id = int(notehead.notehead_id)
        staff_id = int(notehead.staff_id)
        center_x = float(notehead.center_x)
        center_y = float(notehead.center_y)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "notehead must expose notehead_id, staff_id, center_x and center_y"
        ) from exc
    if notehead_id < 1:
        raise ValueError("notehead_id must be a positive integer")
    if not math.isfinite(center_x) or not math.isfinite(center_y):
        raise ValueError(f"notehead {notehead_id} has a non-finite centre")
    return notehead_id, staff_id, center_x, center_y


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AccidentalGlyph:
    """One accidental-shaped component found left of a notehead."""

    bbox: tuple[int, int, int, int]
    staff_id: int
    kind: str | None
    status: str
    confidence: float
    margin: float
    scores: dict[str, float] = field(default_factory=dict)
    detail: str | None = None

    @property
    def center_x(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def center_y(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [int(v) for v in self.bbox],
            "staff_id": int(self.staff_id),
            "kind": self.kind,
            "status": self.status,
            "confidence": round(float(self.confidence), 3),
            "margin": round(float(self.margin), 3),
            "scores": {
                name: round(float(score), 3)
                for name, score in sorted(self.scores.items())
            },
            "center_x": round(float(self.center_x), 2),
            "center_y": round(float(self.center_y), 2),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AccidentalAssociation:
    """The accidental decision for one notehead.

    ``explicit_accidental`` is the glyph read beside this note (or ``None``).
    The measure state is applied later by :func:`apply_accidental_state`.
    """

    notehead_id: int
    staff_id: int
    status: str
    explicit_accidental: str | None = None
    confidence: float | None = None
    margin: float | None = None
    bbox: tuple[int, int, int, int] | None = None
    candidate_count: int = 0
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "notehead_id": int(self.notehead_id),
            "staff_id": int(self.staff_id),
            "status": self.status,
            "explicit_accidental": self.explicit_accidental,
            "confidence": (
                round(float(self.confidence), 3)
                if self.confidence is not None
                else None
            ),
            "margin": (
                round(float(self.margin), 3)
                if self.margin is not None
                else None
            ),
            "bbox": [int(v) for v in self.bbox] if self.bbox is not None else None,
            "candidate_count": int(self.candidate_count),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AccidentalDetectionResult:
    """All glyph candidates and per-notehead associations for one page."""

    glyphs: list[AccidentalGlyph] = field(default_factory=list)
    associations: list[AccidentalAssociation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "glyphs": [glyph.to_dict() for glyph in self.glyphs],
            "associations": [
                association.to_dict() for association in self.associations
            ],
        }


# ---------------------------------------------------------------------------
# Geometry and image extraction
# ---------------------------------------------------------------------------

def accidental_search_region(
    notehead: Notehead,
    staff: StaffGeometry,
    image_shape: tuple[int, int] | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> tuple[int, int, int, int]:
    """Return the inclusive page-space box searched left of ``notehead``.

    ``image_shape`` is ``(height, width)`` and clips the box to the image when
    supplied.
    """
    _notehead_fields(notehead)
    u = _finite(staff.staff_space, "staff_space")
    if u <= 0.0:
        raise ValueError("staff_space must be positive")

    left = int(math.floor(float(notehead.center_x) - config.accidental_search_left_u * u))
    right = int(
        math.floor(float(notehead.center_x) - config.accidental_note_gap_u * u)
    )
    head_box = getattr(notehead, "bbox", None)
    if head_box is not None:
        # Keep the head's own leftmost ink column out of the crop. A bbox is
        # inclusive and may start one pixel inside the drawn ellipse; leaving
        # that column in can touch a tightly spaced accidental and merge the
        # two components.
        right = min(right, int(head_box[0]) - 2)
    top = int(
        math.floor(float(notehead.center_y) - config.accidental_search_vertical_u * u)
    )
    bottom = int(
        math.ceil(float(notehead.center_y) + config.accidental_search_vertical_u * u)
    )
    if right < left:
        right = left

    if image_shape is not None:
        height, width = int(image_shape[0]), int(image_shape[1])
        left = max(0, left)
        top = max(0, top)
        right = min(width - 1, right)
        bottom = min(height - 1, bottom)
        # A head at the page edge can leave no room to its left. Keep the
        # returned box ordered and non-negative; the extractor then treats a
        # one-pixel box as empty ink and returns no candidate.
        if right < left:
            right = left
        if bottom < top:
            bottom = top
    return left, top, right, bottom


def clean_accidental_region(
    region: np.ndarray,
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
    reference: np.ndarray | None = None,
) -> np.ndarray:
    """Remove staff/ledger lines from a candidate region.

    The line opening is horizontal and longer than any accidental stroke, so
    the glyph survives. A vertical closing then reconnects the vertical
    strokes a removed staff line cut in two. The input is not modified.
    """
    if region.ndim != 2:
        raise ValueError("region must be a single-channel image")
    if region.size == 0:
        return region.copy()

    ink = np.where(region > 0, 255, 0).astype(np.uint8)
    cleaned = ink.copy()
    # A staff line spans the whole search window, while the longest
    # accidental stroke is only a fraction of it. Row coverage therefore
    # removes lines without shortening the glyph's horizontal strokes (a
    # morphology opening on a narrow crop can eat those strokes at the
    # image border).
    coverage = ink if reference is None else reference
    row_coverage = np.count_nonzero(coverage, axis=1) / float(ink.shape[1])
    cleaned[row_coverage >= 0.80, :] = 0

    close_size = max(1, int(config.accidental_close_kernel_px))
    if close_size > 1:
        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_CLOSE,
            np.ones((close_size, 1), dtype=np.uint8),
        )
    return cleaned


def normalize_accidental_glyph(
    glyph: np.ndarray,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Normalize a glyph to the shared square canvas, preserving aspect."""
    return normalize_glyph(
        glyph,
        size=int(config.accidental_template_size),
        config=config,
    )


def load_accidental_templates(
    directory: str | Path | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> dict[str, list[np.ndarray]]:
    """Load and normalize the font and geometric variant templates.

    Each symbol has a font rendering and a geometric rendering. The classifier
    takes the best score inside each symbol's bank, which keeps the detector
    usable on both printed-font and low-resolution primitive shapes.
    """
    folder = Path(directory) if directory is not None else _TEMPLATE_DIR
    templates: dict[str, list[np.ndarray]] = {}
    for name, filenames in _TEMPLATE_FILES.items():
        bank: list[np.ndarray] = []
        for filename in filenames:
            path = folder / filename
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f"cannot load accidental template: {path}")
            mask = np.where(image > 0, 255, 0).astype(np.uint8)
            if int(np.count_nonzero(mask)) < 4:
                raise ValueError(
                    f"accidental template has no meaningful ink: {path}"
                )
            bank.append(normalize_accidental_glyph(mask, config=config))
        templates[name] = bank
    return templates


def classify_accidental_glyph(
    glyph: np.ndarray,
    templates: dict[str, np.ndarray | Sequence[np.ndarray]],
    config: DetectionConfig = DEFAULT_CONFIG,
) -> tuple[str | None, float, float, dict[str, float], str | None]:
    """Classify one normalized glyph.

    Returns ``(kind, score, margin, scores, detail)``. ``kind`` is ``None``
    when the best score or the lead over the runner-up fails the configured
    thresholds, so an ambiguous glyph is never assigned a symbol.
    """
    if glyph.ndim != 2:
        raise ValueError("glyph must be a single-channel image")
    if not templates:
        raise ValueError("templates must not be empty")

    normalized = normalize_accidental_glyph(glyph, config=config)
    scores: dict[str, float] = {}
    for name, bank in templates.items():
        variants = (
            [bank] if isinstance(bank, np.ndarray) else list(bank)
        )
        if not variants:
            continue
        scores[name] = max(
            match_clef_template(normalized, template)
            for template in variants
        )
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_name, best_score = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = best_score - second

    if best_score < float(config.accidental_min_score):
        return (
            None,
            best_score,
            margin,
            scores,
            f"best score {best_score:.3f} is below "
            f"{float(config.accidental_min_score):.3f}",
        )
    if margin < float(config.accidental_min_margin):
        return (
            None,
            best_score,
            margin,
            scores,
            f"best match leads by only {margin:.3f}, below "
            f"{float(config.accidental_min_margin):.3f}",
        )
    return best_name, best_score, margin, scores, None


def _component_shape_ok(
    width: int,
    height: int,
    area: int,
    staff_space: float,
    config: DetectionConfig,
) -> bool:
    u = float(staff_space)
    width_u = width / u
    height_u = height / u
    area_u2 = area / (u * u)
    fill = area / float(max(1, width * height))
    return (
        config.accidental_min_width_u <= width_u <= config.accidental_max_width_u
        and config.accidental_min_height_u <= height_u <= config.accidental_max_height_u
        and config.accidental_min_area_u2 <= area_u2 <= config.accidental_max_area_u2
        and config.accidental_min_fill_ratio <= fill <= config.accidental_max_fill_ratio
    )


def _bbox_intersection_area(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> int:
    """Return the inclusive-pixel intersection area of two boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0]) + 1
    height = min(a[3], b[3]) - max(a[1], b[1]) + 1
    if width <= 0 or height <= 0:
        return 0
    return width * height


def _is_notehead_component(
    bbox: tuple[int, int, int, int],
    noteheads: Sequence[Notehead] | None,
    max_overlap: float,
) -> bool:
    """Return True when ``bbox`` is substantially inside a notehead box.

    Phase 04 occasionally reports an accidental-shaped glyph as a notehead.
    Masking every notehead box before extraction would then erase the very
    glyph we need, so the decision is made per component: a genuine accidental
    only grazes a tightly spaced neighbour, while a notehead component lies
    almost entirely inside its own box.
    """
    if noteheads is None or max_overlap <= 0.0:
        return False
    box_area = max(1, (bbox[2] - bbox[0] + 1) * (bbox[3] - bbox[1] + 1))
    for other in noteheads:
        other_box = getattr(other, "bbox", None)
        if other_box is None:
            continue
        intersection = _bbox_intersection_area(
            bbox, tuple(int(v) for v in other_box)
        )
        if intersection / float(box_area) >= max_overlap:
            return True
    return False


def extract_accidental_glyphs(
    binary: np.ndarray,
    notehead: Notehead,
    staff: StaffGeometry,
    templates: dict[str, np.ndarray] | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
    all_noteheads: Sequence[Notehead] | None = None,
) -> list[AccidentalGlyph]:
    """Extract and classify accidental candidates left of one notehead.

    This is the per-head primitive used by :func:`detect_accidentals`; it does
    not decide association.
    """
    if binary.ndim != 2:
        raise ValueError("binary must be a single-channel image")
    notehead_id, staff_id, _cx, _cy = _notehead_fields(notehead)
    if int(staff.staff_id) != staff_id:
        raise ValueError(
            f"notehead {notehead_id} belongs to staff {staff_id}, not "
            f"staff {int(staff.staff_id)}"
        )
    if templates is None:
        templates = load_accidental_templates(config=config)

    left, top, right, bottom = accidental_search_region(
        notehead, staff, binary.shape, config=config
    )
    if right <= left or bottom <= top:
        return []

    raw_region = binary[top:bottom + 1, left:right + 1]
    region = raw_region.copy()
    # Staff-line rows are measured on the unmasked crop: masking a notehead
    # punches holes in a line and would otherwise hide it from row detection.
    cleaned = clean_accidental_region(
        region,
        float(staff.staff_space),
        config,
        reference=raw_region,
    )
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        cleaned, connectivity=8
    )

    glyphs: list[AccidentalGlyph] = []
    for label in range(1, count):
        x, y, width, height, area = (
            int(stats[label, cv2.CC_STAT_LEFT]),
            int(stats[label, cv2.CC_STAT_TOP]),
            int(stats[label, cv2.CC_STAT_WIDTH]),
            int(stats[label, cv2.CC_STAT_HEIGHT]),
            int(stats[label, cv2.CC_STAT_AREA]),
        )
        if not _component_shape_ok(
            width, height, area, float(staff.staff_space), config
        ):
            continue

        glyph = (labels == label).astype(np.uint8) * 255
        glyph = glyph[y:y + height, x:x + width]
        kind, score, margin, scores, detail = classify_accidental_glyph(
            glyph, templates, config=config
        )
        bbox = (left + x, top + y, left + x + width - 1, top + y + height - 1)
        if _is_notehead_component(
            bbox,
            all_noteheads,
            float(config.accidental_max_notehead_overlap),
        ):
            continue
        glyphs.append(
            AccidentalGlyph(
                bbox=bbox,
                staff_id=staff_id,
                kind=kind,
                status="classified" if kind is not None else "ambiguous",
                confidence=score,
                margin=margin,
                scores=scores,
                detail=detail,
            )
        )
    return glyphs


def _bbox_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _deduplicate_glyphs(
    glyphs: list[AccidentalGlyph],
    staff_map: dict[int, StaffGeometry],
) -> list[AccidentalGlyph]:
    kept: list[AccidentalGlyph] = []
    for glyph in sorted(
        glyphs, key=lambda item: (item.staff_id, item.center_x, item.center_y)
    ):
        duplicate = False
        staff = staff_map.get(glyph.staff_id)
        tolerance = 0.25 * float(staff.staff_space) if staff is not None else 1.0
        for existing in kept:
            if existing.staff_id != glyph.staff_id:
                continue
            dx = abs(existing.center_x - glyph.center_x)
            dy = abs(existing.center_y - glyph.center_y)
            if dx <= tolerance and dy <= tolerance:
                duplicate = True
                # Keep the stronger classification if one of them failed.
                if existing.kind is None and glyph.kind is not None:
                    kept[kept.index(existing)] = glyph
                break
        if not duplicate:
            kept.append(glyph)
    return kept


# ---------------------------------------------------------------------------
# Detection and association
# ---------------------------------------------------------------------------

def _associate_one(
    glyph: AccidentalGlyph,
    noteheads: Sequence[Notehead],
    staff_space: float,
    config: DetectionConfig,
) -> tuple[list[int], str | None]:
    """Return ``(eligible notehead ids, ambiguity detail)`` for one glyph."""
    u = float(staff_space)
    options: list[tuple[float, float, int]] = []
    for notehead in noteheads:
        notehead_id, staff_id, cx, cy = _notehead_fields(notehead)
        if staff_id != glyph.staff_id:
            continue
        # A head whose box sits on top of the glyph is not the head being
        # modified: that happens when Phase 04 reports the accidental itself
        # as a notehead. The glyph must end at the head's left edge.
        head_box = getattr(notehead, "bbox", None)
        if head_box is not None:
            slack = float(config.accidental_head_overlap_tolerance_u) * u
            if int(head_box[0]) < glyph.bbox[2] - slack:
                continue
        gap = cx - glyph.center_x
        if gap < 0.45 * u:
            continue
        if gap > config.accidental_association_gap_u * u:
            continue
        vertical = abs(cy - glyph.center_y)
        if vertical > config.accidental_association_vertical_u * u:
            continue
        options.append((gap, vertical, notehead_id))

    if not options:
        return [], None

    nearest_gap = min(option[0] for option in options)
    cluster = [
        option
        for option in options
        if option[0] <= nearest_gap + config.accidental_chord_dx_u * u
    ]
    nearest_vertical = min(option[1] for option in cluster)
    tied = [
        option
        for option in cluster
        if option[1] <= nearest_vertical + config.accidental_chord_dy_tie_u * u
    ]
    if len(tied) > 1:
        ids = sorted(option[2] for option in tied)
        return ids, (
            "glyph is nearly equidistant from noteheads "
            + ", ".join(str(value) for value in ids)
        )
    return [tied[0][2]], None


def detect_accidentals(
    binary: np.ndarray,
    noteheads: Iterable[Notehead],
    staff_geometries: Iterable[StaffGeometry],
    config: DetectionConfig = DEFAULT_CONFIG,
) -> AccidentalDetectionResult:
    """Detect accidental glyphs and associate each with at most one head.

    Each notehead gets exactly one :class:`AccidentalAssociation`, in input
    order. A glyph that is nearly equidistant from several heads in a chord is
    reported as ``ambiguous`` rather than assigned silently.
    """
    staff_map = _staff_lookup(staff_geometries)
    heads = list(noteheads)
    templates = load_accidental_templates(config=config)

    raw: list[AccidentalGlyph] = []
    for notehead in heads:
        notehead_id, staff_id, _cx, _cy = _notehead_fields(notehead)
        staff = staff_map.get(staff_id)
        if staff is None:
            continue
        raw.extend(
            extract_accidental_glyphs(
                binary,
                notehead,
                staff,
                templates=templates,
                config=config,
                all_noteheads=heads,
            )
        )

    glyphs = _deduplicate_glyphs(raw, staff_map)

    by_staff: dict[int, list[Notehead]] = {}
    for notehead in heads:
        _notehead_id, staff_id, _cx, _cy = _notehead_fields(notehead)
        by_staff.setdefault(staff_id, []).append(notehead)

    decisions: dict[int, list[tuple[AccidentalGlyph, str | None]]] = {}
    for glyph in glyphs:
        staff = staff_map.get(glyph.staff_id)
        if staff is None:
            continue
        ids, ambiguity = _associate_one(
            glyph,
            by_staff.get(glyph.staff_id, []),
            float(staff.staff_space),
            config,
        )
        for notehead_id in ids:
            decisions.setdefault(notehead_id, []).append((glyph, ambiguity))

    associations: list[AccidentalAssociation] = []
    for notehead in heads:
        notehead_id, staff_id, _cx, _cy = _notehead_fields(notehead)
        options = decisions.get(notehead_id, [])
        if not options:
            associations.append(
                AccidentalAssociation(
                    notehead_id=notehead_id,
                    staff_id=staff_id,
                    status="none",
                )
            )
            continue
        if len(options) > 1:
            glyph, _ambiguity = options[0]
            associations.append(
                AccidentalAssociation(
                    notehead_id=notehead_id,
                    staff_id=staff_id,
                    status="ambiguous",
                    bbox=glyph.bbox,
                    candidate_count=len(options),
                    detail=(
                        f"{len(options)} accidental glyphs compete for this "
                        "notehead"
                    ),
                )
            )
            continue
        glyph, ambiguity = options[0]
        if ambiguity is not None or glyph.kind is None:
            associations.append(
                AccidentalAssociation(
                    notehead_id=notehead_id,
                    staff_id=staff_id,
                    status="ambiguous",
                    confidence=glyph.confidence,
                    margin=glyph.margin,
                    bbox=glyph.bbox,
                    candidate_count=1,
                    detail=ambiguity or glyph.detail,
                )
            )
            continue
        associations.append(
            AccidentalAssociation(
                notehead_id=notehead_id,
                staff_id=staff_id,
                status="associated",
                explicit_accidental=glyph.kind,
                confidence=glyph.confidence,
                margin=glyph.margin,
                bbox=glyph.bbox,
                candidate_count=1,
            )
        )
    return AccidentalDetectionResult(glyphs=glyphs, associations=associations)


# ---------------------------------------------------------------------------
# Measure-scoped state
# ---------------------------------------------------------------------------

def sounding_pitch(letter: str, octave: int, accidental: str | None) -> str:
    """Return the ASCII sounding pitch, e.g. ``F#4``, ``Bb3`` or ``C4``."""
    if accidental is None or accidental == "natural" or accidental == "":
        return f"{letter}{octave}"
    if accidental not in ACCIDENTAL_SYMBOLS:
        raise ValueError(f"unknown accidental {accidental!r}")
    return f"{letter}{ACCIDENTAL_SYMBOLS[accidental]}{octave}"


def apply_accidental_state(
    pitch_results: Iterable[PitchResult],
    associations: Iterable[AccidentalAssociation],
) -> list[PitchResult]:
    """Apply explicit and measure-scoped accidentals to Phase 05 results.

    The input results are not modified. Results are read in musical order
    (staff, system, measure, x, y). A ``sharp``/``flat``/``natural`` glyph
    updates the state for ``(staff_id, measure_index, letter)``; every later
    note with the same letter in that staff and measure inherits it, across
    octaves. A barline starts a new measure key, so state never leaks. Notes
    without a measure association receive only their own explicit symbol and
    do not persist state.
    """
    rows = list(pitch_results)
    association_map = {
        association.notehead_id: association for association in associations
    }

    order = sorted(
        enumerate(rows),
        key=lambda pair: (
            int(pair[1].staff_id),
            int(pair[1].system_id),
            -1 if pair[1].measure_index is None else int(pair[1].measure_index),
            float("inf") if pair[1].center_x is None else float(pair[1].center_x),
            float("inf") if pair[1].center_y is None else float(pair[1].center_y),
            pair[0],
        ),
    )

    state: dict[tuple[int, int, str], str] = {}
    updated: list[PitchResult | None] = [None] * len(rows)

    def _association_fields(
        row: PitchResult,
    ) -> tuple[AccidentalAssociation | None, str | None, float | None]:
        association = association_map.get(row.notehead_id)
        explicit = (
            association.explicit_accidental
            if association is not None and association.status == "associated"
            else None
        )
        confidence = (
            association.confidence if association is not None else None
        )
        return association, explicit, confidence

    def _position_key(row: PitchResult) -> tuple:
        return (
            int(row.staff_id),
            int(row.system_id),
            -1 if row.measure_index is None else int(row.measure_index),
            None if row.center_x is None else round(float(row.center_x), 2),
        )

    position = 0
    while position < len(order):
        group_key = _position_key(order[position][1])
        group: list[tuple[int, PitchResult]] = []
        while (
            position < len(order)
            and _position_key(order[position][1]) == group_key
        ):
            group.append(order[position])
            position += 1

        # Register the explicit accidentals printed at this x before resolving
        # the simultaneous chord members. Otherwise an accidental drawn on the
        # lower note of an octave-doubled chord would not reach the upper note.
        for member_index, member in group:
            if (
                member.status != "identified"
                or member.step is None
                or member.measure_index is None
            ):
                continue
            _association, member_explicit, _confidence = _association_fields(
                member
            )
            if member_explicit in ACCIDENTAL_KINDS:
                state[
                    (
                        int(member.staff_id),
                        int(member.measure_index),
                        str(member.step),
                    )
                ] = member_explicit

        for index, row in group:
            association, explicit, confidence = _association_fields(row)

            if row.status != "identified" or row.step is None:
                updated[index] = replace(
                    row,
                    explicit_accidental=explicit,
                    effective_accidental=None,
                    accidental_status=(
                        "not_identified"
                        if association is None
                        else "unresolved_pitch"
                    ),
                    accidental_confidence=confidence,
                    natural_pitch=row.pitch,
                    natural_midi=row.midi,
                )
                continue

            key: tuple[int, int, str] | None = None
            if row.measure_index is not None:
                key = (int(row.staff_id), int(row.measure_index), str(row.step))

            inherited: str | None = state.get(key) if key is not None else None

            effective = explicit if explicit is not None else inherited
            offset = SEMITONE_OFFSETS.get(effective or "", 0)
            natural_midi = int(row.midi) if row.midi is not None else None
            midi = natural_midi + offset if natural_midi is not None else None
            if midi is not None and not 0 <= midi <= 127:
                raise ValueError(
                    f"accidental {effective!r} on {row.pitch} is outside MIDI 0-127"
                )

            if explicit is not None:
                status = "explicit"
            elif inherited is not None:
                status = "inherited"
            else:
                status = "none"

            updated[index] = replace(
                row,
                pitch=sounding_pitch(str(row.step), int(row.octave), effective),
                midi=midi,
                accidental=effective,
                explicit_accidental=explicit,
                effective_accidental=effective,
                accidental_status=status,
                accidental_confidence=confidence,
                natural_pitch=row.pitch,
                natural_midi=row.midi,
            )

    return [row for row in updated if row is not None]


def accidental_table(
    associations: Iterable[AccidentalAssociation],
) -> list[dict[str, Any]]:
    """Return JSON-ready association rows."""
    return [association.to_dict() for association in associations]


def accidental_summary(
    detection: AccidentalDetectionResult,
    sounding: Iterable[PitchResult] | None = None,
) -> dict[str, Any]:
    """Aggregate glyph, association and sounding-pitch counters."""
    glyphs = detection.glyphs
    associations = detection.associations
    by_kind = {kind: 0 for kind in ACCIDENTAL_KINDS}
    for glyph in glyphs:
        if glyph.kind in by_kind:
            by_kind[glyph.kind] += 1

    by_status: dict[str, int] = {
        status: 0 for status in ASSOCIATION_STATUSES
    }
    for association in associations:
        by_status[association.status] = by_status.get(association.status, 0) + 1

    rows = list(sounding) if sounding is not None else []
    changed = 0
    inherited = 0
    for row in rows:
        if row.effective_accidental in ("sharp", "flat"):
            changed += 1
        if row.accidental_status == "inherited":
            inherited += 1

    return {
        "glyph_candidates": len(glyphs),
        "classified": sum(glyph.kind is not None for glyph in glyphs),
        "uncertain": sum(glyph.kind is None for glyph in glyphs),
        "by_kind": by_kind,
        "associations": len(associations),
        "by_association_status": by_status,
        "explicit_notes": by_status.get("associated", 0),
        "sounding_changed": changed,
        "inherited_notes": inherited,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def draw_accidental_matches(
    image: np.ndarray,
    associations: Iterable[AccidentalAssociation],
) -> np.ndarray:
    """Draw glyph boxes and their resolved symbol on a copy of ``image``."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3:
        canvas = image.copy()
    else:
        raise ValueError("image must be grayscale or BGR")

    colours = {
        "associated": (0, 150, 0),
        "ambiguous": (0, 140, 255),
        "none": (180, 180, 180),
        "invalid_geometry": (0, 0, 255),
    }
    for association in associations:
        if association.bbox is None:
            continue
        left, top, right, bottom = association.bbox
        colour = colours.get(association.status, (0, 0, 0))
        cv2.rectangle(canvas, (left - 1, top - 1), (right + 1, bottom + 1),
                      colour, 1, cv2.LINE_AA)
        label = (
            ACCIDENTAL_SYMBOLS.get(association.explicit_accidental, "?")
            if association.explicit_accidental
            else "?"
        )
        if association.status == "ambiguous":
            label = "?"
        cv2.putText(
            canvas,
            label,
            (left, max(10, top - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            colour,
            1,
            cv2.LINE_AA,
        )
    return canvas


def save_accidental_visualization(
    image: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save an accidental visualization, creating parent directories."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Cannot save image: {path}")
    return path
