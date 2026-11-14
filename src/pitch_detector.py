"""Status-aware pitch identification for Phase 05.

Stage: one ``Notehead`` plus the ``StaffGeometry`` that owns it ->
:class:`~src.models.PitchResult`.

``src/pitch_mapper.py`` owns the lattice arithmetic: one diatonic step is half
a staff space, the staff's bottom line supplies the reference pitch, and the
detected clef selects the letter sequence. It always returns the nearest pitch.
This module wraps that arithmetic with the contract the pipeline and the
evaluation use:

* every candidate gets an explicit ``status`` instead of a silent guess;
* a centre farther than ``config.pitch_lattice_tolerance_u`` from any
  line/space is ``unresolved`` and carries no pitch;
* a missing or unsupported clef, or broken staff geometry, is reported in the
  result rather than raised, so one bad staff cannot abort a whole page;
* identified natural pitches also carry their MIDI note number.

Only natural diatonic pitches are produced. ``accidental`` is always ``None``:
written accidentals and key signatures belong to Phase 06. A notehead's type
(``filled``/``hollow``) never influences its pitch.

Example::

    from src.pitch_detector import identify_pitches, pitch_result_summary

    results = identify_pitches(noteheads, list(page.iter_staves()))
    print(pitch_result_summary(results))
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

try:  # package import (tests, pipeline)
    from .config import DEFAULT_CONFIG, DetectionConfig
    from .models import (
        PITCH_STATUSES,
        Notehead,
        PitchResult,
        StaffGeometry,
    )
    from .pitch_mapper import CLEF_BOTTOM_LINE_INDEX, classify_pitch
except ImportError:  # pragma: no cover - direct script execution
    from config import DEFAULT_CONFIG, DetectionConfig  # type: ignore
    from models import (  # type: ignore
        PITCH_STATUSES,
        Notehead,
        PitchResult,
        StaffGeometry,
    )
    from pitch_mapper import CLEF_BOTTOM_LINE_INDEX, classify_pitch  # type: ignore

__all__ = [
    "STATUS_IDENTIFIED",
    "STATUS_INVALID_GEOMETRY",
    "STATUS_UNRESOLVED",
    "STATUS_UNSUPPORTED_CLEF",
    "SEMITONES",
    "midi_number",
    "identify_pitch",
    "identify_pitches",
    "pitch_result_table",
    "pitch_result_summary",
    "draw_pitch_labels",
    "save_pitch_visualization",
    "save_pitch_report",
]

STATUS_IDENTIFIED = "identified"
STATUS_UNRESOLVED = "unresolved"
STATUS_UNSUPPORTED_CLEF = "unsupported_clef"
STATUS_INVALID_GEOMETRY = "invalid_geometry"

# Semitone offset of each natural letter inside its octave (C4 = 60).
SEMITONES = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

# The nearest line/space is at most half a diatonic step, i.e. 0.25u, away.
_MAX_LATTICE_ERROR_U = 0.25

_STATUS_COLOURS = {
    STATUS_IDENTIFIED: (0, 150, 0),
    STATUS_UNRESOLVED: (0, 140, 255),
    STATUS_UNSUPPORTED_CLEF: (0, 0, 255),
    STATUS_INVALID_GEOMETRY: (255, 0, 255),
}

_STATUS_LABELS = {
    STATUS_UNRESOLVED: "?",
    STATUS_UNSUPPORTED_CLEF: "clef?",
    STATUS_INVALID_GEOMETRY: "geom?",
}


class _GeometryError(Exception):
    """Raised internally when a staff cannot define a pitch lattice."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _finite(value: Any, description: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{description} must be a finite number")
    return number


def _notehead_fields(notehead: Notehead) -> dict[str, Any]:
    """Return the notehead fields needed to build a result.

    A notehead that does not even expose its identity is a programming error,
    so it raises; geometric problems on a valid notehead become statuses.
    """
    try:
        notehead_id = int(notehead.notehead_id)
        staff_id = int(notehead.staff_id)
        system_id = int(notehead.system_id)
        center_x = float(notehead.center_x)
        center_y = float(notehead.center_y)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "notehead must expose notehead_id, staff_id, system_id, "
            "center_x and center_y"
        ) from exc

    if notehead_id < 1:
        raise ValueError("notehead_id must be a positive integer")
    if not math.isfinite(center_x) or not math.isfinite(center_y):
        raise ValueError(
            f"notehead {notehead_id} has a non-finite centre coordinate"
        )

    measure_index = getattr(notehead, "measure_index", None)
    if measure_index is not None:
        try:
            measure_index = int(measure_index)
        except (TypeError, ValueError):
            measure_index = None

    return {
        "notehead_id": notehead_id,
        "staff_id": staff_id,
        "system_id": system_id,
        "center_x": center_x,
        "center_y": center_y,
        "measure_index": measure_index,
        "notehead_type": str(getattr(notehead, "notehead_type", "unknown")),
    }


def _require_staff(staff: StaffGeometry) -> int:
    """Validate the staff contract and return its id."""
    try:
        staff_id = int(staff.staff_id)
        staff.line_y
        staff.staff_space
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "staff must expose staff_id, line_y and staff_space"
        ) from exc
    if staff_id < 1:
        raise ValueError("staff_id must be a positive integer")
    return staff_id


def _lattice(staff: StaffGeometry) -> tuple[float, float]:
    """Return ``(bottom_y, staff_space)`` or raise ``_GeometryError``."""
    staff_id = int(staff.staff_id)
    try:
        ys = [float(value) for value in staff.line_y]
        staff_space = float(staff.staff_space)
    except (TypeError, ValueError) as exc:
        raise _GeometryError(
            f"staff {staff_id} line_y/staff_space are not numeric"
        ) from exc

    if len(ys) < 2:
        raise _GeometryError(
            f"staff {staff_id} has fewer than two staff lines"
        )
    if not all(math.isfinite(value) for value in ys):
        raise _GeometryError(
            f"staff {staff_id} has a non-finite staff-line coordinate"
        )
    if any(b <= a for a, b in zip(ys, ys[1:])):
        raise _GeometryError(
            f"staff {staff_id} line_y must increase from top to bottom"
        )
    if not math.isfinite(staff_space) or staff_space <= 0.0:
        raise _GeometryError(
            f"staff {staff_id} needs a positive finite staff_space"
        )
    return ys[-1], staff_space


def _clef_name(raw: Any) -> tuple[str | None, str | None]:
    """Return ``(clef, detail)`` for a staff's raw clef value."""
    if raw is None:
        return None, "no clef detected for this staff"
    if not isinstance(raw, str):
        return None, f"invalid clef value {raw!r}"
    name = raw.strip().lower()
    if name not in CLEF_BOTTOM_LINE_INDEX:
        return None, (
            f"unsupported clef {raw!r}; expected 'treble' or 'bass'"
        )
    return name, None


def _tolerance(config: DetectionConfig) -> float:
    raw = getattr(config, "pitch_lattice_tolerance_u", None)
    value = _finite(raw, "pitch_lattice_tolerance_u")
    if value < 0.0 or value > _MAX_LATTICE_ERROR_U:
        raise ValueError(
            "pitch_lattice_tolerance_u must be between 0.0 and "
            f"{_MAX_LATTICE_ERROR_U:.2f} (the maximum distance from any "
            "line/space to its nearest lattice position)"
        )
    return value


def midi_number(step: str, octave: int) -> int:
    """Return the MIDI note number for a natural pitch.

    ``C4 = 60``, ``D4 = 62``, ``E4 = 64``, ``F4 = 65``, ``G4 = 67``,
    ``A4 = 69``, ``B4 = 71``, ``C5 = 72`` and ``G2 = 43``. Accidentals are not
    applied in Phase 05, so every value is a natural.
    """
    if not isinstance(step, str) or step.upper() not in SEMITONES:
        raise ValueError(f"unknown diatonic step {step!r}")
    try:
        octave_number = int(octave)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid octave {octave!r}") from exc
    midi = 12 * (octave_number + 1) + SEMITONES[step.upper()]
    if not 0 <= midi <= 127:
        raise ValueError(
            f"{step}{octave} is outside the MIDI range (0-127)"
        )
    return midi


# ---------------------------------------------------------------------------
# Public identification API
# ---------------------------------------------------------------------------

def identify_pitch(
    notehead: Notehead,
    staff: StaffGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> PitchResult:
    """Identify one notehead's pitch on its owning staff.

    Args:
        notehead: A Phase 04 detection. Its ``staff_id`` and ``system_id``
            must match ``staff``.
        staff: The staff that owns the notehead; its ``line_y`` and
            ``staff_space`` define the lattice and its ``clef`` selects the
            letter sequence.
        config: Shared detection configuration.

    Returns:
        :class:`~src.models.PitchResult`. Geometric and clef problems are
        reported through ``status`` (``"invalid_geometry"``,
        ``"unsupported_clef"``) and a centre too far from the lattice is
        reported as ``"unresolved"``; only ``"identified"`` results carry a
        pitch, octave and MIDI number.

    Raises:
        ValueError: If the notehead does not expose its identity/centre, the
            staff object lacks geometry attributes, or the configured lattice
            tolerance is invalid. These are contract errors, not detection
            outcomes.
    """
    fields = _notehead_fields(notehead)
    staff_id = _require_staff(staff)

    def result(status: str, detail: str | None, **extra: Any) -> PitchResult:
        return PitchResult(
            notehead_id=fields["notehead_id"],
            staff_id=fields["staff_id"],
            system_id=fields["system_id"],
            status=status,
            center_x=fields["center_x"],
            center_y=fields["center_y"],
            measure_index=fields["measure_index"],
            notehead_type=fields["notehead_type"],
            status_detail=detail,
            **extra,
        )

    if fields["staff_id"] != staff_id:
        return result(
            STATUS_INVALID_GEOMETRY,
            f"notehead {fields['notehead_id']} belongs to staff "
            f"{fields['staff_id']}, but was mapped against staff {staff_id}",
        )
    if fields["system_id"] != int(getattr(staff, "system_id", -1)):
        return result(
            STATUS_INVALID_GEOMETRY,
            f"notehead {fields['notehead_id']} belongs to system "
            f"{fields['system_id']}, but staff {staff_id} belongs to "
            f"system {getattr(staff, 'system_id', '?')}",
        )

    try:
        _bottom, staff_space = _lattice(staff)
    except _GeometryError as exc:
        return result(STATUS_INVALID_GEOMETRY, str(exc))

    clef, clef_detail = _clef_name(staff.clef)
    if clef is None:
        return result(STATUS_UNSUPPORTED_CLEF, clef_detail)

    tolerance = _tolerance(config)
    position = classify_pitch(
        fields["center_y"], staff, clef=clef, config=config
    )

    # ``residual_steps`` is measured in half spaces, so it is twice the
    # staff-space-normalised error.
    normalized_error = position.residual_steps * 0.5
    vertical_error = position.residual_steps * (staff_space / 2.0)

    if normalized_error > tolerance + 1e-9:
        return result(
            STATUS_UNRESOLVED,
            f"centre is {normalized_error:.3f}u from the nearest line/space, "
            f"beyond the {tolerance:.3f}u tolerance",
            vertical_error=vertical_error,
            normalized_error=normalized_error,
            clef=clef,
        )

    return result(
        STATUS_IDENTIFIED,
        None,
        step_index=position.staff_steps,
        step=position.letter,
        octave=position.octave,
        pitch=position.pitch,
        midi=midi_number(position.letter, position.octave),
        accidental=None,
        confidence=position.confidence,
        vertical_error=vertical_error,
        normalized_error=normalized_error,
        clef=clef,
        ledger_lines=position.ledger_lines,
    )


def identify_pitches(
    noteheads: Iterable[Notehead],
    staff_geometries: Iterable[StaffGeometry],
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[PitchResult]:
    """Identify every notehead against its owning staff.

    Noteheads are matched to staves strictly by ``staff_id``; no notehead is
    ever grouped or merged with another. Results follow the input notehead
    order, which keeps the output deterministic.

    A notehead whose ``staff_id`` is not present produces an
    ``"invalid_geometry"`` result instead of raising, so a partially resolved
    page still yields every other pitch.

    Raises:
        ValueError: If the staff sequence is malformed or repeats a
            ``staff_id``, or if a notehead does not expose its identity.
    """
    staff_map: dict[int, StaffGeometry] = {}
    for staff in staff_geometries:
        staff_id = _require_staff(staff)
        if staff_id in staff_map:
            raise ValueError(
                f"staff_id {staff_id} appears twice in staff_geometries"
            )
        staff_map[staff_id] = staff

    results: list[PitchResult] = []
    for notehead in noteheads:
        fields = _notehead_fields(notehead)
        staff = staff_map.get(fields["staff_id"])
        if staff is None:
            results.append(
                PitchResult(
                    notehead_id=fields["notehead_id"],
                    staff_id=fields["staff_id"],
                    system_id=fields["system_id"],
                    status=STATUS_INVALID_GEOMETRY,
                    center_x=fields["center_x"],
                    center_y=fields["center_y"],
                    measure_index=fields["measure_index"],
                    notehead_type=fields["notehead_type"],
                    status_detail=(
                        f"staff {fields['staff_id']} is not present in "
                        "staff_geometries"
                    ),
                )
            )
            continue
        results.append(identify_pitch(notehead, staff, config=config))
    return results


def pitch_result_table(
    results: Iterable[PitchResult],
) -> list[dict[str, Any]]:
    """Return JSON-ready pitch rows."""
    return [result.to_dict() for result in results]


def pitch_result_summary(
    results: Iterable[PitchResult],
) -> dict[str, Any]:
    """Aggregate counts for the demo, reports and tests."""
    rows = list(results)
    by_status: dict[str, int] = {status: 0 for status in PITCH_STATUSES}
    by_clef: dict[str, int] = {}
    by_letter: dict[str, int] = {}
    octaves: list[int] = []
    midi_values: list[int] = []
    for row in rows:
        by_status[row.status] = by_status.get(row.status, 0) + 1
        if row.status != STATUS_IDENTIFIED:
            continue
        if row.clef is not None:
            by_clef[row.clef] = by_clef.get(row.clef, 0) + 1
        if row.step is not None:
            by_letter[row.step] = by_letter.get(row.step, 0) + 1
        if row.octave is not None:
            octaves.append(row.octave)
        if row.midi is not None:
            midi_values.append(row.midi)

    identified = by_status[STATUS_IDENTIFIED]
    confidences = [
        row.confidence
        for row in rows
        if row.status == STATUS_IDENTIFIED and row.confidence is not None
    ]
    return {
        "count": len(rows),
        "identified": identified,
        "unresolved": by_status[STATUS_UNRESOLVED],
        "unsupported_clef": by_status[STATUS_UNSUPPORTED_CLEF],
        "invalid_geometry": by_status[STATUS_INVALID_GEOMETRY],
        "by_status": dict(sorted(by_status.items())),
        "by_clef": dict(sorted(by_clef.items())),
        "by_letter": dict(sorted(by_letter.items())),
        "octave_min": min(octaves) if octaves else None,
        "octave_max": max(octaves) if octaves else None,
        "midi_min": min(midi_values) if midi_values else None,
        "midi_max": max(midi_values) if midi_values else None,
        "ledger_notes": sum(
            row.ledger_lines > 0
            for row in rows
            if row.status == STATUS_IDENTIFIED
        ),
        "accidentals": sum(row.accidental is not None for row in rows),
        "mean_confidence": (
            round(sum(confidences) / len(confidences), 3)
            if confidences
            else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3:
        return image.copy()
    raise ValueError("image must be grayscale or BGR")


def _pitch_label_boxes(
    results: Sequence[PitchResult],
    staff_space: float,
) -> dict[int, tuple[int, int, int, int, int]]:
    """Return ``notehead_id -> (left, top, right, bottom, rank)`` label boxes.

    Chord members share an ``x``; they are ranked top-to-bottom so their
    labels can be staggered instead of drawn on top of one another. Heads are
    never merged: each keeps its own box and rank.
    """
    tolerance = max(1.0, 0.5 * staff_space)
    ordered = sorted(
        (row for row in results if row.center_x is not None),
        key=lambda row: (float(row.center_x), float(row.center_y or 0.0),
                         row.notehead_id),
    )
    boxes: dict[int, tuple[int, int, int, int, int]] = {}
    cluster: list[PitchResult] = []
    for row in ordered:
        if cluster:
            anchor_x = float(cluster[0].center_x)
            if abs(float(row.center_x) - anchor_x) > tolerance:
                _assign_label_ranks(cluster, staff_space, boxes)
                cluster = []
        cluster.append(row)
    if cluster:
        _assign_label_ranks(cluster, staff_space, boxes)
    return boxes


def _assign_label_ranks(
    cluster: list[PitchResult],
    staff_space: float,
    boxes: dict[int, tuple[int, int, int, int, int]],
) -> None:
    if not cluster:
        return
    half_width = max(2, int(round(0.55 * staff_space)))
    half_height = max(2, int(round(0.5 * staff_space)))
    members = sorted(
        cluster,
        key=lambda row: (float(row.center_y or 0.0), row.notehead_id),
    )
    for rank, row in enumerate(members):
        cx = int(round(float(row.center_x)))
        cy = int(round(float(row.center_y or 0.0)))
        boxes[row.notehead_id] = (
            cx - half_width,
            cy - half_height,
            cx + half_width,
            cy + half_height,
            rank,
        )


def draw_pitch_labels(
    image: np.ndarray,
    noteheads: Iterable[Notehead],
    pitch_results: Iterable[PitchResult],
    config: DetectionConfig = DEFAULT_CONFIG,
    font_scale: float | None = None,
) -> np.ndarray:
    """Draw centres and pitch labels for Phase 05 results.

    Identified notes get their pitch string (``C4``, ``F5``); unresolved,
    unsupported-clef and invalid-geometry candidates get an explicit marker
    plus an outline instead of an invented label. Labels are placed beside the
    head (above-left, then above-right for chord members) with a light halo so
    the notation underneath stays readable. The input image is not modified.

    Args:
        image: Original page, grayscale or BGR.
        noteheads: The detections the results belong to, used for boxes.
        pitch_results: Results from :func:`identify_pitches`.
        config: Shared detection configuration.
        font_scale: Optional explicit OpenCV font scale.

    Returns:
        A new BGR canvas with the same width and height as ``image``.
    """
    canvas = _to_bgr(image)
    heads = {
        int(head.notehead_id): head
        for head in noteheads
        if getattr(head, "notehead_id", None) is not None
    }
    rows = list(pitch_results)

    heights = [
        float(head.height)
        for head in heads.values()
        if getattr(head, "height", 0)
    ]
    staff_space = (
        float(np.median(heights)) if heights else 8.0
    )
    scale = (
        float(font_scale)
        if font_scale is not None
        else max(0.26, min(0.55, staff_space / 30.0))
    )
    thickness = 1
    halo_thickness = 2
    dot_radius = max(1, int(round(staff_space / 8.0)))
    boxes = _pitch_label_boxes(rows, staff_space)
    row_height = max(8, int(round(scale * 26)))
    labels: list[tuple[str, tuple[int, int], tuple[int, int, int]]] = []

    for row in rows:
        box = boxes.get(row.notehead_id)
        if box is None:
            continue
        left, top, right, bottom, rank = box
        cx = int(round(float(row.center_x)))
        cy = int(round(float(row.center_y or 0.0)))
        colour = _STATUS_COLOURS.get(row.status, (0, 0, 0))

        cv2.circle(canvas, (cx, cy), dot_radius, colour, -1)
        if row.status != STATUS_IDENTIFIED:
            cv2.circle(
                canvas,
                (cx, cy),
                max(2, int(round(0.7 * staff_space))),
                colour,
                thickness,
                cv2.LINE_AA,
            )

        text = row.pitch if row.status == STATUS_IDENTIFIED else (
            _STATUS_LABELS.get(row.status, "?")
        )
        if not text:
            continue

        # Even ranks sit above-left of the head, odd ranks above-right and one
        # text row further out, so a chord's labels are separated vertically
        # as well as horizontally instead of stacking on the same pixels.
        tier = rank // 2 + (rank % 2)
        anchor_x = left if rank % 2 == 0 else right + 2
        anchor_x = max(0, min(canvas.shape[1] - 2, anchor_x))
        anchor_y = top - 2 - tier * (row_height + 2)
        anchor_y = max(row_height, anchor_y)
        labels.append((text, (anchor_x, anchor_y), colour))

    # Every halo is painted before any coloured glyph, so a dense passage does
    # not erase earlier labels with the next label's outline.
    for text, anchor, _colour in labels:
        cv2.putText(
            canvas,
            text,
            anchor,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            halo_thickness,
            cv2.LINE_AA,
        )
    for text, anchor, colour in labels:
        cv2.putText(
            canvas,
            text,
            anchor,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            colour,
            thickness,
            cv2.LINE_AA,
        )

    return canvas


def save_pitch_visualization(
    image: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save a pitch visualization, creating parent directories."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Cannot save image: {path}")
    return path


def save_pitch_report(
    results: Iterable[PitchResult],
    json_path: str | Path,
    text_path: str | Path | None = None,
) -> dict[str, Path]:
    """Write the per-note pitch table as JSON and, optionally, readable text.

    The JSON document holds the aggregate summary plus one row per candidate
    (including unresolved rows, whose ``pitch``/``midi`` are ``None``). The
    text file repeats the summary and lists every row plus the unresolved
    reasons, so an ambiguous position can be reviewed without a JSON viewer.
    """
    rows = list(results)
    summary = pitch_result_summary(rows)
    table = pitch_result_table(rows)

    json_destination = Path(json_path)
    json_destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "phase": "05-pitch-identification",
        "accidentals": "not interpreted (Phase 06)",
        "summary": summary,
        "pitches": table,
    }
    json_destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    written = {"json": json_destination}
    if text_path is None:
        return written

    lines = [
        "Pitch identification report (Phase 05)",
        "Natural letters and octaves only; no accidentals or key signatures.",
        "",
        f"candidates: {summary['count']}",
        f"identified: {summary['identified']}",
        f"unresolved: {summary['unresolved']}",
        f"unsupported_clef: {summary['unsupported_clef']}",
        f"invalid_geometry: {summary['invalid_geometry']}",
        f"clefs: {summary['by_clef']}",
        f"letters: {summary['by_letter']}",
        f"octaves: {summary['octave_min']}..{summary['octave_max']}",
        f"MIDI: {summary['midi_min']}..{summary['midi_max']}",
        f"ledger-line notes: {summary['ledger_notes']}",
        f"mean localisation confidence: {summary['mean_confidence']:.3f}",
        "",
        "id\tstaff\tsystem\tclef\ttype\tpitch\tmidi\tx\ty\terr_u\tstatus",
    ]
    for row in table:
        lines.append(
            "\t".join(
                str(value)
                for value in (
                    row["notehead_id"],
                    row["staff_id"],
                    row["system_id"],
                    row["clef"] or "-",
                    row["notehead_type"],
                    row["pitch"] or "-",
                    row["midi"] if row["midi"] is not None else "-",
                    f"{row['center_x']:.1f}",
                    f"{row['center_y']:.1f}",
                    f"{row['normalized_error']:.3f}",
                    row["status"],
                )
            )
        )
    problem_rows = [row for row in table if row["status"] != STATUS_IDENTIFIED]
    if problem_rows:
        lines.extend(["", "Non-identified candidates:"])
        for row in problem_rows:
            lines.append(
                f"  id={row['notehead_id']} staff={row['staff_id']} "
                f"status={row['status']} at "
                f"({row['center_x']:.1f}, {row['center_y']:.1f}) "
                f"error={row['normalized_error']:.3f}u "
                f"detail={row['status_detail']}"
            )

    text_destination = Path(text_path)
    text_destination.parent.mkdir(parents=True, exist_ok=True)
    text_destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written["text"] = text_destination
    return written
