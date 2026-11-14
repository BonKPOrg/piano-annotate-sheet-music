"""Readable note-name annotation for Phase 07.

Stage: ``(original image, PitchResult list) -> annotated image``.

Labels are rendered with Pillow, not ``cv2.putText``. Hershey fonts cannot
draw the Unicode accidentals ``♯``/``♭``/``♮``, while DejaVu Sans can. The
annotator does not calculate pitches or accidental state: it formats the
fields already produced by Phase 05/06 and places the resulting text.

The label text is derived from ``step`` and ``octave`` plus the *effective*
accidental. Phase 06 results are therefore never applied twice. An unresolved
result is skipped, not turned into a guessed pitch. If Phase 06 results are
absent, the natural pitch stored by Phase 05 is used.

Geometry is scaled by each staff's ``u`` (the distance between adjacent staff
lines). Because :class:`~src.models.PitchResult` does not carry ``u``, callers
must supply staff geometry (a ``PageGeometry`` or ``StaffGeometry`` sequence)
or an explicit ``staff_space``. This is a contract error rather than a silent
guess, and it is reported only when there is at least one label to place.

Example::

    from src.annotator import annotate_notes, save_annotated_image

    annotated = annotate_notes(
        original,
        sounding_results,
        accidental_detection,
        staff_geometries=page,
        noteheads=noteheads,
    )
    save_annotated_image(annotated, "output/annotated_score.png")

The normal output contains only the score and the labels. ``plan_annotations``
and ``annotation_table`` expose deterministic placement details for debugging.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # package import (tests, pipeline)
    from .config import DEFAULT_CONFIG, DetectionConfig
    from .models import Notehead, PitchResult, StaffGeometry
except ImportError:  # pragma: no cover - direct script execution
    from config import DEFAULT_CONFIG, DetectionConfig  # type: ignore
    from models import Notehead, PitchResult, StaffGeometry  # type: ignore

__all__ = [
    "PLACEMENT_STATUSES",
    "ACCIDENTAL_LABELS",
    "AnnotationPlacement",
    "annotate_notes",
    "plan_and_annotate",
    "plan_annotations",
    "format_pitch_label",
    "annotation_table",
    "annotation_summary",
    "save_annotated_image",
    "save_annotation_debug",
]

PLACEMENT_STATUSES = ("placed", "displaced", "least_obstructive")

# Display symbols. The ASCII forms occur in Phase 06 ``pitch`` strings; the
# word forms occur in ``effective_accidental``/``accidental``.
ACCIDENTAL_LABELS = {
    "sharp": "\u266f",
    "#": "\u266f",
    "\u266f": "\u266f",
    "flat": "\u266d",
    "b": "\u266d",
    "\u266d": "\u266d",
    # A written natural cancels a previous accidental but is omitted from the
    # label, matching the C4 / F♯4 / B♭3 display convention.
    "natural": "",
    "\u266e": "",
    "": "",
    "none": "",
}

_PITCH_PATTERN = re.compile(r"^\s*([A-Ga-g])([#b\u266f\u266d\u266e]?)(-?\d+)\s*$")

Rect = tuple[int, int, int, int]  # half-open: x0, y0, x1, y1

_FONT_FILENAMES = (
    "DejaVuSans.ttf",
    "DejaVuSansCondensed.ttf",
    "ARIALUNI.TTF",
    "Arial Unicode.ttf",
    "seguisym.ttf",
    "arial.ttf",
)

_LINUX_FONT_DIRS = (
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/dejavu"),
    Path("/usr/share/fonts/truetype/liberation"),
    Path("/usr/share/fonts/truetype/freefont"),
    Path("/usr/local/share/fonts"),
)

_MACOS_FONT_DIRS = (
    Path("/System/Library/Fonts"),
    Path("/System/Library/Fonts/Supplemental"),
    Path("/Library/Fonts"),
)


# ---------------------------------------------------------------------------
# Public debug model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnnotationPlacement:
    """One rendered label and the geometry used to place it.

    ``bbox`` and ``initial_bbox`` are half-open Pillow rectangles
    ``(left, top, right, bottom)``. ``position`` is the Pillow text anchor
    (top-left origin before the font's own bearing); the visible box is
    ``bbox``. All positions are in original-page pixels.
    """

    notehead_id: int
    staff_id: int
    label: str
    center_x: float
    center_y: float
    position: tuple[int, int]
    initial_position: tuple[int, int]
    bbox: Rect
    initial_bbox: Rect
    status: str
    displaced: bool
    offset_x: float
    offset_y: float
    notehead_bbox: Rect | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "notehead_id": int(self.notehead_id),
            "staff_id": int(self.staff_id),
            "label": self.label,
            "center_x": round(float(self.center_x), 2),
            "center_y": round(float(self.center_y), 2),
            "position": [int(self.position[0]), int(self.position[1])],
            "initial_position": [
                int(self.initial_position[0]),
                int(self.initial_position[1]),
            ],
            "bbox": [int(value) for value in self.bbox],
            "initial_bbox": [int(value) for value in self.initial_bbox],
            "status": self.status,
            "displaced": bool(self.displaced),
            "offset_x": round(float(self.offset_x), 2),
            "offset_y": round(float(self.offset_y), 2),
            "notehead_bbox": (
                [int(value) for value in self.notehead_bbox]
                if self.notehead_bbox is not None
                else None
            ),
        }


@dataclass
class _LabelEntry:
    index: int
    notehead_id: int
    staff_id: int
    label: str
    center_x: float
    center_y: float
    staff_space: float
    notehead_box: Rect


@dataclass
class _PlacedLabel:
    entry: _LabelEntry
    placement: AnnotationPlacement
    font: Any
    halo: int


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _finite(
    value: Any,
    description: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{description} must be a finite number")
    if positive and number <= 0.0:
        raise ValueError(f"{description} must be positive")
    if non_negative and number < 0.0:
        raise ValueError(f"{description} must not be negative")
    return number


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy array")
    if image.ndim not in (2, 3):
        raise ValueError("image must be a grayscale or BGR(A) numpy array")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("a colour image must have 3 (BGR) or 4 (BGRA) channels")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError("image must not be empty")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8")


def _config(config: DetectionConfig | None) -> DetectionConfig:
    return DEFAULT_CONFIG if config is None else config


def _setting(config: DetectionConfig, name: str) -> float:
    if not hasattr(config, name):
        raise ValueError(f"config is missing {name}")
    value = getattr(config, name)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"config {name} must be a number") from exc


def _int_setting(config: DetectionConfig, name: str) -> int:
    value = _setting(config, name)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"config {name} must be a non-negative number")
    return int(round(value))


def _gray_image(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)


def _intersection_area(a: Rect, b: Rect) -> int:
    # This is the annotation planner's hottest leaf (millions of calls on a
    # dense page). Direct comparisons avoid four built-in calls per pair.
    left = a[0] if a[0] > b[0] else b[0]
    top = a[1] if a[1] > b[1] else b[1]
    right = a[2] if a[2] < b[2] else b[2]
    bottom = a[3] if a[3] < b[3] else b[3]
    if right <= left or bottom <= top:
        return 0
    return (right - left) * (bottom - top)


def _expand(rect: Rect, amount: float) -> Rect:
    pad = max(0.0, float(amount))
    return (
        int(math.floor(rect[0] - pad)),
        int(math.floor(rect[1] - pad)),
        int(math.ceil(rect[2] + pad)),
        int(math.ceil(rect[3] + pad)),
    )


def _inclusive_to_half_open(bbox: Sequence[int]) -> Rect:
    if len(bbox) != 4:
        raise ValueError("notehead bbox must have four values")
    try:
        left, top, right, bottom = (int(value) for value in bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError("notehead bbox values must be integers") from exc
    if right < left or bottom < top:
        raise ValueError("notehead bbox must be ordered")
    return left, top, right + 1, bottom + 1


# ---------------------------------------------------------------------------
# Label text
# ---------------------------------------------------------------------------

def _parse_pitch(
    value: Any,
) -> tuple[str | None, str | None, int | None]:
    if value is None:
        return None, None, None
    match = _PITCH_PATTERN.match(str(value))
    if match is None:
        return None, None, None
    return match.group(1).upper(), match.group(2) or None, int(match.group(3))


def _accidental_symbol(kind: Any) -> str:
    if kind is None:
        return ""
    key = str(kind).strip()
    if key.lower() in ACCIDENTAL_LABELS:
        return ACCIDENTAL_LABELS[key.lower()]
    if key in ACCIDENTAL_LABELS:
        return ACCIDENTAL_LABELS[key]
    raise ValueError(f"unknown accidental {kind!r}")


def format_pitch_label(
    result: PitchResult,
    explicit_accidental: str | None = None,
) -> str | None:
    """Return the display label for one pitch result, or ``None``.

    Unresolved/unsupported results return ``None`` because no pitch exists to
    display. For an identified result the effective accidental wins, then the
    result's legacy ``accidental`` field, then an ASCII symbol in ``pitch``,
    and finally ``explicit_accidental`` (useful when Phase 06 associations were
    supplied without calling :func:`apply_accidental_state`). A natural symbol
    is omitted, so the label is ``C4`` or ``F♯4``.

    Raises:
        ValueError: If an identified result lacks a usable letter/octave or
            carries an unknown accidental name.
    """
    status = getattr(result, "status", None)
    if status != "identified":
        return None

    notehead_id = getattr(result, "notehead_id", "?")
    pitch = getattr(result, "pitch", None)
    parsed_letter, parsed_symbol, parsed_octave = _parse_pitch(pitch)

    step = getattr(result, "step", None) or parsed_letter
    octave = getattr(result, "octave", None)
    if octave is None:
        octave = parsed_octave
    if step is None or octave is None:
        raise ValueError(
            f"identified result {notehead_id!r} has no usable step/octave"
        )
    if not isinstance(step, str) or len(step) != 1 or step.upper() not in "CDEFGAB":
        raise ValueError(
            f"identified result {notehead_id!r} has invalid step {step!r}"
        )
    try:
        octave_number = int(octave)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"identified result {notehead_id!r} has invalid octave {octave!r}"
        ) from exc

    accidental = getattr(result, "effective_accidental", None)
    if accidental is None or accidental == "":
        accidental = getattr(result, "accidental", None)
    if accidental is None or accidental == "":
        accidental = parsed_symbol
    if accidental is None or accidental == "":
        accidental = explicit_accidental

    symbol = _accidental_symbol(accidental)
    return f"{step.upper()}{symbol}{octave_number}"


def _association_map(accidental_results: Any) -> dict[int, str]:
    """Return ``notehead_id -> explicit accidental`` from Phase 06 output.

    Both :class:`~src.accidental_detector.AccidentalDetectionResult` and a
    sequence of :class:`~src.accidental_detector.AccidentalAssociation` are
    accepted. No measure state is computed here.
    """
    if accidental_results is None:
        return {}
    if hasattr(accidental_results, "associations"):
        items: Iterable[Any] = accidental_results.associations
    elif hasattr(accidental_results, "notehead_id"):
        items = [accidental_results]
    elif isinstance(accidental_results, Mapping):
        mapping: dict[int, str] = {}
        for key, value in accidental_results.items():
            if value:
                mapping[int(key)] = str(value)
        return mapping
    else:
        items = accidental_results
    try:
        iterator = iter(items)
    except TypeError as exc:
        raise TypeError(
            "accidental_results must be a detection result or an iterable "
            "of associations"
        ) from exc

    mapping = {}
    for association in iterator:
        notehead_id = getattr(association, "notehead_id", None)
        if notehead_id is None:
            raise ValueError("accidental association is missing notehead_id")
        try:
            notehead_id = int(notehead_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "accidental association has an invalid notehead_id"
            ) from exc
        status = getattr(association, "status", "associated")
        explicit = getattr(association, "explicit_accidental", None)
        if status == "associated" and explicit:
            mapping[notehead_id] = str(explicit)
    return mapping


# ---------------------------------------------------------------------------
# Font resolution
# ---------------------------------------------------------------------------

def _candidate_font_paths() -> list[str]:
    paths: list[str] = []

    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for filename in _FONT_FILENAMES:
        paths.append(str(windows / filename))

    for directory in _LINUX_FONT_DIRS:
        for filename in _FONT_FILENAMES:
            paths.append(str(directory / filename))

    for directory in _MACOS_FONT_DIRS:
        for filename in _FONT_FILENAMES:
            paths.append(str(directory / filename))

    # Matplotlib ships DejaVu Sans, so it is normally available even on
    # minimal environments where no system font directory contains it.
    try:
        import matplotlib

        bundled = (
            Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        )
        paths.append(str(bundled))
    except Exception:  # pragma: no cover - matplotlib is a project dependency
        pass

    return paths


@lru_cache(maxsize=64)
def _load_font(path: str | None, size: int) -> Any:
    if size < 1:
        raise ValueError("font size must be positive")
    try:
        if path is None:
            try:
                return ImageFont.load_default(size=size)
            except TypeError:  # pragma: no cover - old Pillow
                return ImageFont.load_default()
        return ImageFont.truetype(path, size=size)
    except OSError as exc:
        raise OSError(f"cannot load font {path or 'Pillow default'!r}: {exc}") from exc


def _font_supports_text(font: Any, text: str) -> bool:
    if not text:
        return True
    try:
        missing = font.getmask("\U0010FFFF").tobytes()
    except Exception:
        return True
    for char in sorted(set(text)):
        if char.isspace():
            continue
        try:
            mask = font.getmask(char)
        except Exception:
            return False
        if mask.getbbox() is None:
            return False
        if mask.tobytes() == missing:
            return False
    return True


def _resolve_font(
    font_path: str | Path | None,
    required_text: str,
) -> str | None:
    """Return a usable font path, ``None`` for Pillow's default, or raise."""
    if font_path is not None:
        path = Path(font_path)
        if not path.is_file():
            raise FileNotFoundError(f"font file does not exist: {path}")
        font = _load_font(str(path), 32)
        if not _font_supports_text(font, required_text):
            raise ValueError(
                f"font {path} does not contain every glyph needed by the labels"
            )
        return str(path)

    for candidate in _candidate_font_paths():
        path = Path(candidate)
        if not path.is_file():
            continue
        try:
            font = _load_font(str(path), 32)
        except OSError:
            continue
        if _font_supports_text(font, required_text):
            return str(path)

    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            font = ImageFont.truetype(name, size=32)
        except OSError:
            continue
        if _font_supports_text(font, required_text):
            return name

    try:
        default = _load_font(None, 32)
    except OSError:
        default = None
    if default is not None and _font_supports_text(default, required_text):
        return None

    raise RuntimeError(
        "no usable font was found; install DejaVu Sans or pass font_path"
    )


# ---------------------------------------------------------------------------
# Staff geometry and label entries
# ---------------------------------------------------------------------------

def _staff_context(
    staff_geometries: Any,
    staff_space: float | None,
) -> tuple[dict[int, StaffGeometry], float | None, list[StaffGeometry]]:
    fallback = (
        _finite(staff_space, "staff_space", positive=True)
        if staff_space is not None
        else None
    )
    staves: list[StaffGeometry] = []

    if staff_geometries is not None:
        if hasattr(staff_geometries, "iter_staves") and not isinstance(
            staff_geometries, (list, tuple)
        ):
            page_space = getattr(staff_geometries, "staff_space", None)
            if fallback is None and page_space is not None:
                fallback = _finite(
                    page_space, "page staff_space", positive=True
                )
            staves = list(staff_geometries.iter_staves())
        elif hasattr(staff_geometries, "staff_id"):
            staves = [staff_geometries]
        else:
            try:
                staves = list(staff_geometries)
            except TypeError as exc:
                raise TypeError(
                    "staff_geometries must be a PageGeometry, a StaffGeometry "
                    "or an iterable of StaffGeometry"
                ) from exc

    if staff_geometries is None and fallback is None:
        return {}, None, []

    mapping: dict[int, StaffGeometry] = {}
    for staff in staves:
        staff_id = getattr(staff, "staff_id", None)
        if staff_id is None:
            raise ValueError("staff geometry is missing staff_id")
        try:
            staff_id = int(staff_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("staff geometry has an invalid staff_id") from exc
        if staff_id in mapping:
            raise ValueError(f"staff_id {staff_id} appears twice")
        _finite(
            getattr(staff, "staff_space", None),
            f"staff {staff_id} staff_space",
            positive=True,
        )
        mapping[staff_id] = staff
    return mapping, fallback, staves


def _staff_space_for(
    staff_id: int,
    staff_map: Mapping[int, StaffGeometry],
    fallback: float | None,
) -> float:
    staff = staff_map.get(staff_id)
    if staff is not None:
        return _finite(
            staff.staff_space, f"staff {staff_id} staff_space", positive=True
        )
    if fallback is not None:
        return fallback
    raise ValueError(
        f"staff space for staff_id {staff_id} is unknown; pass staff_geometries "
        "or staff_space to size the labels"
    )


def _collect_noteheads(
    noteheads: Iterable[Notehead] | None,
) -> dict[int, Rect]:
    boxes: dict[int, Rect] = {}
    if noteheads is None:
        return boxes
    try:
        iterator = iter(noteheads)
    except TypeError as exc:
        raise TypeError("noteheads must be an iterable of Notehead") from exc
    for notehead in iterator:
        notehead_id = getattr(notehead, "notehead_id", None)
        if notehead_id is None:
            raise ValueError("notehead is missing notehead_id")
        try:
            notehead_id = int(notehead_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("notehead has an invalid notehead_id") from exc
        if notehead_id in boxes:
            raise ValueError(f"notehead_id {notehead_id} appears twice")
        bbox = getattr(notehead, "bbox", None)
        if bbox is None:
            continue
        boxes[notehead_id] = _inclusive_to_half_open(bbox)
    return boxes


def _build_entries(
    pitch_results: Iterable[PitchResult],
    accidental_results: Any,
    staff_map: Mapping[int, StaffGeometry],
    fallback_space: float | None,
    notehead_boxes: Mapping[int, Rect],
) -> list[_LabelEntry]:
    associations = _association_map(accidental_results)
    try:
        rows = list(pitch_results)
    except TypeError as exc:
        raise TypeError("pitch_results must be an iterable of PitchResult") from exc

    seen: set[int] = set()
    entries: list[_LabelEntry] = []
    for row in rows:
        notehead_id = getattr(row, "notehead_id", None)
        if notehead_id is None:
            raise ValueError("pitch result is missing notehead_id")
        try:
            notehead_id = int(notehead_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("pitch result has an invalid notehead_id") from exc
        if notehead_id in seen:
            raise ValueError(f"notehead_id {notehead_id} appears twice")
        seen.add(notehead_id)

        label = format_pitch_label(row, associations.get(notehead_id))
        if label is None:
            continue

        center_x = getattr(row, "center_x", None)
        center_y = getattr(row, "center_y", None)
        if center_x is None or center_y is None:
            raise ValueError(
                f"identified notehead {notehead_id} has no centre to place a label"
            )
        cx = _finite(center_x, f"notehead {notehead_id} center_x")
        cy = _finite(center_y, f"notehead {notehead_id} center_y")

        staff_id = getattr(row, "staff_id", None)
        if staff_id is None:
            raise ValueError(f"notehead {notehead_id} has no staff_id")
        try:
            staff_id = int(staff_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"notehead {notehead_id} has an invalid staff_id"
            ) from exc

        u = _staff_space_for(staff_id, staff_map, fallback_space)
        box = notehead_boxes.get(notehead_id)
        if box is None:
            # A notehead bbox is optional; this conservative ellipse-sized box
            # still keeps the label off the head it belongs to.
            half_width = max(1.0, 0.70 * u)
            half_height = max(1.0, 0.50 * u)
            box = (
                int(math.floor(cx - half_width)),
                int(math.floor(cy - half_height)),
                int(math.ceil(cx + half_width)) + 1,
                int(math.ceil(cy + half_height)) + 1,
            )

        entries.append(
            _LabelEntry(
                index=len(entries),
                notehead_id=notehead_id,
                staff_id=staff_id,
                label=label,
                center_x=cx,
                center_y=cy,
                staff_space=u,
                notehead_box=box,
            )
        )
    return entries


# ---------------------------------------------------------------------------
# Obstacles and placement
# ---------------------------------------------------------------------------

def _line_obstacles(
    staves: Sequence[StaffGeometry],
) -> tuple[list[Rect], list[Rect]]:
    lines: list[Rect] = []
    barlines: list[Rect] = []
    for staff in staves:
        try:
            u = _finite(staff.staff_space, "staff_space", positive=True)
            left = int(staff.bbox[0])
            right = int(staff.bbox[2]) + 1
            top = float(staff.line_y[0])
            bottom = float(staff.line_y[-1])
        except (AttributeError, TypeError, ValueError, IndexError):
            continue
        thickness = max(1.0, 0.12 * u)
        for y in staff.line_y:
            lines.append(
                (
                    left,
                    int(math.floor(float(y) - thickness / 2.0)),
                    right,
                    int(math.ceil(float(y) + thickness / 2.0)) + 1,
                )
            )
        for measure in getattr(staff, "measures", []):
            for x in (measure.x_start, measure.x_end):
                barlines.append(
                    (
                        int(math.floor(float(x) - 0.10 * u)),
                        int(math.floor(top)),
                        int(math.ceil(float(x) + 0.10 * u)) + 1,
                        int(math.ceil(bottom)) + 1,
                    )
                )
    return lines, barlines


def _clamp_rect(
    rect: Rect,
    width: int,
    height: int,
    margin: int,
) -> Rect | None:
    box_width = rect[2] - rect[0]
    box_height = rect[3] - rect[1]
    if box_width > width or box_height > height:
        return None
    margin_x = min(max(0, margin), (width - box_width) // 2)
    margin_y = min(max(0, margin), (height - box_height) // 2)
    left = max(margin_x, min(int(rect[0]), width - margin_x - box_width))
    top = max(margin_y, min(int(rect[1]), height - margin_y - box_height))
    return left, top, left + box_width, top + box_height


def _ink_fraction(integral: np.ndarray, rect: Rect) -> float:
    x0, y0, x1, y1 = rect
    area = (x1 - x0) * (y1 - y0)
    if area <= 0:
        return 1.0
    total = (
        integral[y1, x1]
        - integral[y0, x1]
        - integral[y1, x0]
        + integral[y0, x0]
    )
    return float(total) / (255.0 * area)


def _horizontal_offsets(config: DetectionConfig, u: float) -> list[int]:
    step = max(1, int(round(_setting(config, "annotation_horizontal_step_u") * u)))
    limit = max(0, int(round(_setting(config, "annotation_horizontal_max_u") * u)))
    offsets = [0]
    distance = step
    while distance <= limit:
        offsets.extend((distance, -distance))
        distance += step
    return offsets


def _candidate_positions(
    entry: _LabelEntry,
    width: int,
    height: int,
    config: DetectionConfig,
    label_width: int,
    label_height: int,
) -> list[tuple[int, int, int, int]]:
    """Return deterministic half-open candidate boxes around one notehead."""
    u = entry.staff_space
    gap = max(0.0, _setting(config, "annotation_label_gap_u") * u)
    edge = max(0, int(round(_setting(config, "annotation_edge_margin_u") * u)))

    note_left, note_top, note_right, note_bottom = entry.notehead_box
    centre_x = entry.center_x
    offsets = _horizontal_offsets(config, u)
    tier_shift = max(
        label_height + 1,
        int(round(label_height + 0.25 * u)),
    )
    vertical_limit = max(
        0.0, _setting(config, "annotation_vertical_max_u") * u
    )
    max_tier = min(6, int(vertical_limit // max(1, tier_shift)))

    def make(left: float, top: float) -> Rect | None:
        rect = (
            int(round(left)),
            int(round(top)),
            int(round(left)) + label_width,
            int(round(top)) + label_height,
        )
        return _clamp_rect(rect, width, height, edge)

    candidates: list[Rect] = []

    def append(rect: Rect | None) -> None:
        if rect is not None and rect not in candidates:
            candidates.append(rect)

    # The preferred position: horizontally centred, just above the head.
    for tier in range(0, max_tier + 1):
        above_top = float(note_top) - gap - label_height - tier * tier_shift
        for dx in offsets:
            append(make(centre_x - label_width / 2.0 + dx, above_top))

    # Then directly below, which is the safe fallback at the top page edge.
    for tier in range(0, max_tier + 1):
        below_top = float(note_bottom) + gap + tier * tier_shift
        for dx in offsets:
            append(make(centre_x - label_width / 2.0 + dx, below_top))

    # Side positions keep the label on the same visual row as the head.
    side_step = max(
        1.0, _setting(config, "annotation_vertical_step_u") * u
    )
    for side in ("left", "right"):
        if side == "left":
            left = float(note_left) - gap - label_width
        else:
            left = float(note_right) + gap
        for dy in (0.0, -side_step, side_step):
            append(make(left, entry.center_y - label_height / 2.0 + dy))

    # Higher tiers are last; they are only reached in dense chords/passages.
    for tier in range(1, max_tier + 1):
        above_top = float(note_top) - gap - label_height - tier * tier_shift
        below_top = float(note_bottom) + gap + tier * tier_shift
        for dx in offsets:
            append(make(centre_x - label_width / 2.0 + dx, above_top))
            append(make(centre_x - label_width / 2.0 + dx, below_top))

    return candidates


def _place_one(
    entry: _LabelEntry,
    font: Any,
    halo: int,
    image: np.ndarray,
    integral: np.ndarray,
    config: DetectionConfig,
    placed_boxes: list[Rect],
    notehead_obstacles: Sequence[Rect],
    line_obstacles: Sequence[Rect],
) -> _PlacedLabel:
    try:
        raw_bbox = font.getbbox(entry.label, stroke_width=halo)
    except TypeError:  # pragma: no cover - old Pillow
        raw_bbox = font.getbbox(entry.label)
    bearing_x, bearing_y = int(raw_bbox[0]), int(raw_bbox[1])
    label_width = max(1, int(raw_bbox[2]) - int(raw_bbox[0]))
    label_height = max(1, int(raw_bbox[3]) - int(raw_bbox[1]))

    height, width = image.shape[:2]
    candidates = _candidate_positions(
        entry, width, height, config, label_width, label_height
    )
    if not candidates:
        raise ValueError(
            f"cannot fit label {entry.label!r} inside a {width}x{height} image"
        )

    padding = max(
        0.0, _setting(config, "annotation_collision_padding_u") * entry.staff_space
    )
    clearance = max(
        0.0, _setting(config, "annotation_notehead_clearance_u") * entry.staff_space
    )
    padded_notes = [_expand(box, clearance) for box in notehead_obstacles]
    padded_lines = [_expand(box, 0.0) for box in line_obstacles]

    def anchor_for(rect: Rect) -> tuple[int, int]:
        return rect[0] - bearing_x, rect[1] - bearing_y

    initial_rect = candidates[0]
    initial_anchor = anchor_for(initial_rect)

    best_score: tuple[float, ...] | None = None
    best_rect = initial_rect
    best_anchor = initial_anchor
    best_label_overlap = 0
    best_note_overlap = 0

    for order, rect in enumerate(candidates):
        padded = _expand(rect, padding)
        label_overlap = sum(
            _intersection_area(padded, placed) for placed in placed_boxes
        )
        # The notehead clearance already provides the breathing room; adding
        # the label-label padding on top makes the initial above-head slot
        # spuriously overlap its own head at small u.
        note_overlap = sum(
            _intersection_area(rect, box) for box in padded_notes
        )
        line_overlap = sum(
            _intersection_area(padded, box) for box in padded_lines
        )
        ink = _ink_fraction(integral, rect)
        area = max(1, label_width * label_height)
        ink = ink * area
        line_overlap = line_overlap / float(area)
        anchor = anchor_for(rect)
        dx = (anchor[0] - initial_anchor[0]) / entry.staff_space
        dy = (anchor[1] - initial_anchor[1]) / entry.staff_space
        distance = math.hypot(dx, dy)
        # Text-on-text is the least readable failure, so a label that clears
        # every other label wins over one that only clears noteheads. The
        # latter is still recorded as ``least_obstructive``.
        score = (
            1.0 if label_overlap else 0.0,
            1.0 if note_overlap else 0.0,
            label_overlap * 10.0 + note_overlap,
            ink,
            line_overlap,
            distance,
            float(order),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_rect = rect
            best_anchor = anchor
            best_label_overlap = label_overlap
            best_note_overlap = note_overlap

    displaced = best_anchor != initial_anchor
    clean = best_label_overlap == 0 and best_note_overlap == 0
    if clean:
        status = "displaced" if displaced else "placed"
    else:
        status = "least_obstructive"

    placement = AnnotationPlacement(
        notehead_id=entry.notehead_id,
        staff_id=entry.staff_id,
        label=entry.label,
        center_x=entry.center_x,
        center_y=entry.center_y,
        position=best_anchor,
        initial_position=initial_anchor,
        bbox=best_rect,
        initial_bbox=initial_rect,
        status=status,
        displaced=displaced,
        offset_x=float(best_anchor[0] - initial_anchor[0]),
        offset_y=float(best_anchor[1] - initial_anchor[1]),
        notehead_bbox=entry.notehead_box,
    )
    return _PlacedLabel(entry=entry, placement=placement, font=font, halo=halo)


def _plan_labels(
    image: np.ndarray,
    pitch_results: Iterable[PitchResult],
    accidental_results: Any,
    config: DetectionConfig | None,
    staff_geometries: Any,
    staff_space: float | None,
    noteheads: Iterable[Notehead] | None,
    font_path: str | Path | None,
) -> list[_PlacedLabel]:
    _validate_image(image)
    settings = _config(config)
    staff_map, fallback, staves = _staff_context(staff_geometries, staff_space)
    notehead_boxes = _collect_noteheads(noteheads)
    entries = _build_entries(
        pitch_results,
        accidental_results,
        staff_map,
        fallback,
        notehead_boxes,
    )
    if not entries:
        return []

    required_text = "".join(sorted({char for entry in entries for char in entry.label}))
    resolved_font = _resolve_font(font_path, required_text)
    font_size_u = _setting(settings, "annotation_font_size_u")
    if not math.isfinite(font_size_u) or font_size_u <= 0.0:
        raise ValueError("config annotation_font_size_u must be positive")
    halo_u = _setting(settings, "annotation_halo_width_u")
    if not math.isfinite(halo_u) or halo_u < 0.0:
        raise ValueError("config annotation_halo_width_u must not be negative")

    fonts: dict[tuple[str | None, int], Any] = {}

    def font_for(u: float) -> tuple[Any, int]:
        size = max(4, int(round(font_size_u * u)))
        key = (resolved_font, size)
        if key not in fonts:
            fonts[key] = _load_font(resolved_font, size)
        halo = max(0, int(round(halo_u * u)))
        if halo_u > 0.0:
            halo = max(1, halo)
        return fonts[key], halo

    gray = _gray_image(image)
    integral = cv2.integral(255 - gray, sdepth=cv2.CV_64F)

    prepared: list[tuple[_LabelEntry, Any, int]] = []
    for entry in entries:
        font, halo = font_for(entry.staff_space)
        prepared.append((entry, font, halo))

    line_boxes, barline_boxes = _line_obstacles(staves)
    obstacles = line_boxes + barline_boxes
    note_obstacles = list(notehead_boxes.values()) + [
        entry.notehead_box
        for entry, _font, _halo in prepared
        if entry.notehead_id not in notehead_boxes
    ]

    # For chord/beam stacks, topmost notes are placed first. This makes the
    # outcome independent of the order in which PitchResult objects arrive.
    order = sorted(
        range(len(prepared)),
        key=lambda index: (
            prepared[index][0].center_y,
            prepared[index][0].center_x,
            prepared[index][0].notehead_id,
        ),
    )

    placed_boxes: list[Rect] = []
    placed_by_index: dict[int, _PlacedLabel] = {}
    padding = max(
        0.0,
        _setting(settings, "annotation_collision_padding_u")
        * max(entry.staff_space for entry, _font, _halo in prepared),
    )
    for index in order:
        entry, font, halo = prepared[index]
        placed = _place_one(
            entry,
            font,
            halo,
            image,
            integral,
            settings,
            placed_boxes,
            note_obstacles,
            obstacles,
        )
        placed_boxes.append(_expand(placed.placement.bbox, padding))
        placed_by_index[entry.index] = placed

    return [placed_by_index[entry.index] for entry in entries]


# ---------------------------------------------------------------------------
# Public planning and rendering API
# ---------------------------------------------------------------------------

def plan_annotations(
    image: np.ndarray,
    pitch_results: Iterable[PitchResult],
    accidental_results: Any = None,
    config: DetectionConfig | None = DEFAULT_CONFIG,
    *,
    staff_geometries: Any = None,
    staff_space: float | None = None,
    noteheads: Iterable[Notehead] | None = None,
    font_path: str | Path | None = None,
) -> list[AnnotationPlacement]:
    """Return the deterministic label placements without drawing them.

    This is the inspection API for Phase 07. It performs the same validation
    and collision search as :func:`annotate_notes`, so callers can review
    ``status`` (``placed``/``displaced``/``least_obstructive``), the initial
    and final bounding boxes, and whether a label moved.

    Raises:
        ValueError: For missing centres, invalid geometry, an unknown
            accidental, an unusable label size, or missing staff spacing.
        TypeError: For a non-array image or malformed result containers.
        FileNotFoundError: If an explicit ``font_path`` does not exist.
    """
    labels = _plan_labels(
        image,
        pitch_results,
        accidental_results,
        config,
        staff_geometries,
        staff_space,
        noteheads,
        font_path,
    )
    return [label.placement for label in labels]


def plan_and_annotate(
    image: np.ndarray,
    pitch_results: Iterable[PitchResult],
    accidental_results: Any = None,
    config: DetectionConfig | None = DEFAULT_CONFIG,
    *,
    staff_geometries: Any = None,
    staff_space: float | None = None,
    noteheads: Iterable[Notehead] | None = None,
    font_path: str | Path | None = None,
    leader_lines: bool | None = None,
) -> tuple[list[AnnotationPlacement], np.ndarray]:
    """Plan and draw labels in one pass, returning both results.

    This is the efficient entry point for pipelines that need the placement
    table for export as well as the rendered image. It produces exactly the
    same placements as :func:`plan_annotations` and the same pixels as
    :func:`annotate_notes`, but performs the deterministic collision search
    only once. Arguments and exceptions are identical to
    :func:`annotate_notes`.
    """
    _validate_image(image)
    settings = _config(config)
    labels = _plan_labels(
        image,
        pitch_results,
        accidental_results,
        settings,
        staff_geometries,
        staff_space,
        noteheads,
        font_path,
    )
    placements = [label.placement for label in labels]
    annotated = _render_planned_labels(
        image, labels, leader_lines=leader_lines, settings=settings
    )
    return placements, annotated


def _render_planned_labels(
    image: np.ndarray,
    labels: Sequence[_PlacedLabel],
    *,
    leader_lines: bool | None,
    settings: DetectionConfig,
) -> np.ndarray:
    """Render an already planned label set onto a copy of ``image``."""
    if not labels:
        return image.copy()

    if leader_lines is None:
        leader_lines = bool(getattr(settings, "annotation_leader_line", False))

    if image.ndim == 2:
        canvas = Image.fromarray(image.copy(), mode="L")
        ink_colour: Any = 20
        halo_colour: Any = 255
        leader_colour: Any = 110
    elif image.shape[2] == 3:
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        canvas = Image.fromarray(rgb, mode="RGB")
        ink_colour = (20, 20, 20)
        halo_colour = (255, 255, 255)
        leader_colour = (110, 110, 110)
    else:
        rgba = np.ascontiguousarray(image[:, :, [2, 1, 0, 3]])
        canvas = Image.fromarray(rgba, mode="RGBA")
        ink_colour = (20, 20, 20, 255)
        halo_colour = (255, 255, 255, 255)
        leader_colour = (110, 110, 110, 255)

    draw = ImageDraw.Draw(canvas)
    if leader_lines:
        for item in labels:
            placement = item.placement
            if not placement.displaced:
                continue
            left, top, right, bottom = placement.bbox
            px = min(max(placement.center_x, left), right)
            py = min(max(placement.center_y, top), bottom)
            if math.hypot(px - placement.center_x, py - placement.center_y) < 0.5:
                continue
            width = max(1, int(round(0.06 * item.entry.staff_space)))
            start = (int(round(placement.center_x)), int(round(placement.center_y)))
            end = (int(round(px)), int(round(py)))
            draw.line([start, end], fill=halo_colour, width=width + 2)
            draw.line([start, end], fill=leader_colour, width=width)

    for item in labels:
        draw.text(
            item.placement.position,
            item.placement.label,
            font=item.font,
            fill=ink_colour,
            stroke_width=item.halo,
            stroke_fill=halo_colour,
        )

    array = np.asarray(canvas)
    if image.ndim == 2:
        return np.array(array, dtype=np.uint8, copy=True)
    if image.shape[2] == 3:
        return np.ascontiguousarray(array[:, :, ::-1], dtype=np.uint8)
    return np.ascontiguousarray(array[:, :, [2, 1, 0, 3]], dtype=np.uint8)


def annotate_notes(
    image: np.ndarray,
    pitch_results: Iterable[PitchResult],
    accidental_results: Any = None,
    config: DetectionConfig | None = DEFAULT_CONFIG,
    *,
    staff_geometries: Any = None,
    staff_space: float | None = None,
    noteheads: Iterable[Notehead] | None = None,
    font_path: str | Path | None = None,
    leader_lines: bool | None = None,
) -> np.ndarray:
    """Draw note-name labels on a copy of ``image``.

    Args:
        image: Original page, grayscale, BGR or BGRA ``uint8`` array. It is
            never modified.
        pitch_results: Phase 05 results, optionally after Phase 06
            :func:`~src.accidental_detector.apply_accidental_state`.
        accidental_results: Optional Phase 06 detection result or association
            sequence. Only its already-classified ``explicit_accidental`` is
            used as a fallback when a result has no accidental fields; no
            state is recalculated.
        config: Shared :class:`~src.config.DetectionConfig`.
        staff_geometries: A ``PageGeometry``, one ``StaffGeometry`` or an
            iterable of staves. Supplies each staff's ``u`` and the line/
            barline obstacles used by placement.
        staff_space: Page-wide fallback ``u`` when per-staff geometry is not
            available. At least one of this or ``staff_geometries`` is
            required once there is a label.
        noteheads: Optional Phase 04 noteheads. Their boxes are used to keep
            labels off all heads; without them an ellipse-sized box is
            approximated from each centre.
        font_path: Optional TrueType font. DejaVu Sans is preferred when this
            is omitted.
        leader_lines: Draw thin lines from displaced labels back to their
            heads. Defaults to ``config.annotation_leader_line`` (off).

    Returns:
        A new image with the same shape, dtype and channel order as ``image``.
        Unresolved results receive no label; the original image bytes are
        preserved.

    Raises:
        ValueError, TypeError, FileNotFoundError:
            See :func:`plan_annotations`.
    """
    _validate_image(image)
    settings = _config(config)
    labels = _plan_labels(
        image,
        pitch_results,
        accidental_results,
        settings,
        staff_geometries,
        staff_space,
        noteheads,
        font_path,
    )
    return _render_planned_labels(
        image, labels, leader_lines=leader_lines, settings=settings
    )


def annotation_table(
    placements: Iterable[AnnotationPlacement],
) -> list[dict[str, Any]]:
    """Return JSON-ready rows for the debug/inspection report."""
    return [placement.to_dict() for placement in placements]


def annotation_summary(
    placements: Iterable[AnnotationPlacement],
) -> dict[str, Any]:
    """Aggregate placement counters for the demo and reports."""
    rows = list(placements)
    by_status = {status: 0 for status in PLACEMENT_STATUSES}
    for row in rows:
        by_status[row.status] = by_status.get(row.status, 0) + 1
    return {
        "labels": len(rows),
        "with_accidental": sum(
            any(symbol in row.label for symbol in ("\u266f", "\u266d"))
            for row in rows
        ),
        "displaced": sum(row.displaced for row in rows),
        "by_status": by_status,
    }


# ---------------------------------------------------------------------------
# File output
# ---------------------------------------------------------------------------

def _pil_for_save(image: np.ndarray) -> Image.Image:
    _validate_image(image)
    if image.ndim == 2:
        return Image.fromarray(image, mode="L")
    if image.shape[2] == 3:
        return Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]), mode="RGB")
    return Image.fromarray(
        np.ascontiguousarray(image[:, :, [2, 1, 0, 3]]), mode="RGBA"
    )


def save_annotated_image(
    image: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save an annotated image, creating parent directories automatically."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _pil_for_save(image).save(str(path))
    except OSError as exc:
        raise OSError(f"cannot save annotated image: {path}") from exc
    return path


def save_annotation_debug(
    placements: Iterable[AnnotationPlacement],
    output_path: str | Path,
) -> Path:
    """Write the placement table as UTF-8 JSON with a trailing newline."""
    items = list(placements)
    payload = {
        "phase": "07-note-annotation",
        "summary": annotation_summary(items),
        "labels": annotation_table(items),
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Demo: produce output/annotated_score.png from the real sample.
# ---------------------------------------------------------------------------

def _sample_demo() -> int:  # pragma: no cover - exercised manually
    from .accidental_detector import (
        apply_accidental_state,
        detect_accidentals,
    )
    from .clef_detector import detect_clefs
    from .image_processor import preprocess_image
    from .notehead_detector import detect_noteheads_debug
    from .pitch_detector import identify_pitches
    from .staff_detector import detect_staff_geometry

    root = Path(__file__).resolve().parents[1]
    source = root / "samples" / "score.png"
    result = preprocess_image(str(source))
    original = result["original"]
    binary = result["binary"]

    page = detect_staff_geometry(binary)
    detect_clefs(binary, page)
    notehead_result = detect_noteheads_debug(binary, page)
    pitch_results = identify_pitches(notehead_result.noteheads, page.iter_staves())
    accidental_result = detect_accidentals(
        binary, notehead_result.noteheads, list(page.iter_staves())
    )
    sounding = apply_accidental_state(
        pitch_results, accidental_result.associations
    )

    placements = plan_annotations(
        original,
        sounding,
        accidental_result,
        staff_geometries=page,
        noteheads=notehead_result.noteheads,
    )
    annotated = annotate_notes(
        original,
        sounding,
        accidental_result,
        staff_geometries=page,
        noteheads=notehead_result.noteheads,
    )
    image_path = save_annotated_image(annotated, root / "output" / "annotated_score.png")
    debug_path = save_annotation_debug(
        placements, root / "output" / "debug" / "annotations.json"
    )

    summary = annotation_summary(placements)
    print(f"Source: {source}")
    print(f"Staff space: {page.staff_space:.2f} px")
    print(
        f"Pitch candidates: {len(pitch_results)}, "
        f"annotated labels: {summary['labels']}"
    )
    print(
        f"Placement: {summary['by_status']}, "
        f"accidental labels: {summary['with_accidental']}"
    )
    print(f"Annotated image: {image_path}")
    print(f"Debug table: {debug_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_sample_demo())
