"""Pitch identification from staff geometry (Phase 05).

Stage: ``PageGeometry`` with attached noteheads -> diatonic pitches.

The mapping is intentionally simple and geometry-driven. A staff is a
five-line lattice and one diatonic step is half the staff space ``u``. The
staff's detected clef supplies the bottom-line reference pitch; the code never
assumes that an upper staff is treble or a lower staff is bass.

Reference pitches (bottom line of each staff):

    treble  E4 -> diatonic index 30
    bass    G2 -> diatonic index 18

with ``C0 = 0, D0 = 1, ... B0 = 6, C1 = 7, ...``. A note ``steps`` half-spaces
above the bottom line has ``index = reference + steps``. The letter is
``"CDEFGAB"[index % 7]`` and the octave is ``index // 7``; Python's floor
division makes negative indices (notes below C0) well-defined.

Example::

    from src.pitch_mapper import map_page_pitches, pitch_table

    pitches = map_page_pitches(page)
    for row in pitch_table(pitches):
        print(row["pitch"], row["staff_id"], row["center_x"], row["center_y"])
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

try:  # package import (tests, pipeline)
    from .config import DEFAULT_CONFIG, DetectionConfig
    from .models import Notehead, PageGeometry, StaffGeometry
except ImportError:  # pragma: no cover - direct script execution
    from config import DEFAULT_CONFIG, DetectionConfig  # type: ignore
    from models import Notehead, PageGeometry, StaffGeometry  # type: ignore

__all__ = [
    "LETTERS",
    "CLEF_BOTTOM_LINE_INDEX",
    "PitchPosition",
    "NotePitch",
    "classify_pitch",
    "ledger_line_count",
    "pitch_for_notehead",
    "map_noteheads",
    "map_page_pitches",
    "pitch_table",
    "pitch_summary",
]

LETTERS = "CDEFGAB"

# Diatonic index (C0 = 0) of the bottom staff line for each supported clef.
CLEF_BOTTOM_LINE_INDEX = {
    "treble": 30,  # E4
    "bass": 18,  # G2
}

# A staff has five lines, i.e. eight half-space steps from bottom to top.
_TOP_LINE_STEPS = 8
_HALF_STEP = 0.5


@dataclass(frozen=True)
class PitchPosition:
    """A vertical staff position converted to a diatonic pitch.

    ``offset_steps`` is continuous and measured from the bottom line;
    ``staff_steps`` is the rounded integer used for the pitch. ``residual_steps``
    is how far the centre lies from the nearest line/space.
    """

    clef: str
    letter: str
    octave: int
    pitch: str
    diatonic_index: int
    staff_steps: int
    offset_steps: float
    residual_steps: float
    confidence: float
    ambiguous: bool
    ledger_lines: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "clef": self.clef,
            "letter": self.letter,
            "octave": int(self.octave),
            "pitch": self.pitch,
            "diatonic_index": int(self.diatonic_index),
            "staff_steps": int(self.staff_steps),
            "offset_steps": round(float(self.offset_steps), 3),
            "residual_steps": round(float(self.residual_steps), 3),
            "confidence": round(float(self.confidence), 3),
            "ambiguous": bool(self.ambiguous),
            "ledger_lines": int(self.ledger_lines),
        }


@dataclass(frozen=True)
class NotePitch:
    """One detected notehead with its identified pitch."""

    notehead_id: int
    staff_id: int
    system_id: int
    measure_index: int | None
    center_x: float
    center_y: float
    notehead_type: str
    staff_position: str
    clef: str
    letter: str
    octave: int
    pitch: str
    diatonic_index: int
    staff_steps: int
    offset_steps: float
    residual_steps: float
    confidence: float
    ambiguous: bool
    ledger_lines: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "notehead_id": int(self.notehead_id),
            "staff_id": int(self.staff_id),
            "system_id": int(self.system_id),
            "measure_index": (
                int(self.measure_index)
                if self.measure_index is not None
                else None
            ),
            "center_x": round(float(self.center_x), 2),
            "center_y": round(float(self.center_y), 2),
            "notehead_type": self.notehead_type,
            "staff_position": self.staff_position,
            "clef": self.clef,
            "letter": self.letter,
            "octave": int(self.octave),
            "pitch": self.pitch,
            "diatonic_index": int(self.diatonic_index),
            "staff_steps": int(self.staff_steps),
            "offset_steps": round(float(self.offset_steps), 3),
            "residual_steps": round(float(self.residual_steps), 3),
            "confidence": round(float(self.confidence), 3),
            "ambiguous": bool(self.ambiguous),
            "ledger_lines": int(self.ledger_lines),
        }


# ---------------------------------------------------------------------------
# Validation and primitive helpers
# ---------------------------------------------------------------------------

def _resolve_clef(
    staff: StaffGeometry,
    clef: str | None,
) -> str:
    """Return a supported clef name, without inferring it from staff position."""
    selected = staff.clef if clef is None else clef
    if selected is None:
        raise ValueError(
            f"staff {staff.staff_id} has no detected clef; run detect_clefs "
            "first or pass an explicit clef ('treble' or 'bass')"
        )
    if not isinstance(selected, str):
        raise ValueError(
            f"staff {staff.staff_id} has an invalid clef value {selected!r}"
        )
    name = selected.strip().lower()
    if name not in CLEF_BOTTOM_LINE_INDEX:
        raise ValueError(
            f"staff {staff.staff_id} has unsupported clef {selected!r}; "
            f"expected one of {sorted(CLEF_BOTTOM_LINE_INDEX)}"
        )
    return name


def _validate_staff(staff: StaffGeometry) -> tuple[float, float]:
    """Validate staff geometry and return ``(bottom_y, staff_space)``."""
    staff_id = getattr(staff, "staff_id", "?")
    try:
        line_y = list(staff.line_y)
        staff_space = float(staff.staff_space)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "staff must expose line_y and staff_space"
        ) from exc

    if len(line_y) < 2:
        raise ValueError(
            f"staff {staff_id} has fewer than two staff lines; pitch cannot "
            "be identified"
        )
    ys = [float(value) for value in line_y]
    if not all(math.isfinite(value) for value in ys):
        raise ValueError(
            f"staff {staff_id} has a non-finite staff-line coordinate"
        )
    if any(b <= a for a, b in zip(ys, ys[1:])):
        raise ValueError(
            f"staff {staff_id} line_y must be strictly increasing "
            "from top to bottom"
        )
    if not math.isfinite(staff_space) or staff_space <= 0.0:
        raise ValueError(
            f"staff {staff_id} must have a positive finite staff_space"
        )
    return ys[-1], staff_space


def _pitch_from_index(index: int) -> tuple[str, int]:
    """Convert a diatonic index to ``(letter, octave)``."""
    letter = LETTERS[index % 7]
    octave = index // 7
    return letter, octave


def ledger_line_count(staff_steps: int) -> int:
    """Number of ledger lines needed for a rounded staff position.

    The five staff lines span eight half-space steps, so one ledger line is
    reached two steps beyond the top line and two steps below the bottom line.
    """
    if staff_steps > _TOP_LINE_STEPS:
        return (staff_steps - _TOP_LINE_STEPS) // 2
    if staff_steps < 0:
        return (-staff_steps) // 2
    return 0


def _ledger_lines(staff_steps: int) -> int:
    """Backward-compatible alias of :func:`ledger_line_count`."""
    return ledger_line_count(staff_steps)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_pitch(
    center_y: float,
    staff: StaffGeometry,
    clef: str | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> PitchPosition:
    """Map a notehead centre's ``y`` to a pitch on ``staff``.

    Args:
        center_y: Notehead centre in original-page pixels.
        staff: Staff whose bottom line and ``staff_space`` define the lattice.
        clef: Optional explicit clef. When omitted, ``staff.clef`` is used.
            The staff position (upper/lower) is never used as a clef prior.
        config: Shared detection configuration.

    Raises:
        ValueError: If the centre is not finite, the staff geometry is invalid,
            or the clef is missing/unsupported.
    """
    try:
        y = float(center_y)
    except (TypeError, ValueError) as exc:
        raise ValueError("notehead centre y must be a finite number") from exc
    if not math.isfinite(y):
        raise ValueError("notehead centre y must be a finite number")

    bottom_y, staff_space = _validate_staff(staff)
    clef_name = _resolve_clef(staff, clef)

    step = staff_space / 2.0
    offset_steps = (bottom_y - y) / step
    staff_steps = int(math.floor(offset_steps + 0.5))
    residual_steps = abs(offset_steps - staff_steps)

    reference = CLEF_BOTTOM_LINE_INDEX[clef_name]
    diatonic_index = reference + staff_steps
    letter, octave = _pitch_from_index(diatonic_index)

    threshold = float(config.pitch_ambiguity_threshold_steps)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(
            "pitch_ambiguity_threshold_steps must be a non-negative finite "
            "number"
        )
    ambiguous = residual_steps > threshold
    confidence = max(0.0, min(1.0, 1.0 - residual_steps / _HALF_STEP))

    return PitchPosition(
        clef=clef_name,
        letter=letter,
        octave=octave,
        pitch=f"{letter}{octave}",
        diatonic_index=diatonic_index,
        staff_steps=staff_steps,
        offset_steps=offset_steps,
        residual_steps=residual_steps,
        confidence=confidence,
        ambiguous=ambiguous,
        ledger_lines=_ledger_lines(staff_steps),
    )


def _notehead_values(
    notehead: Notehead,
    staff: StaffGeometry,
) -> tuple[int, int, int, float, float, int | None, str]:
    """Validate a notehead and return the fields needed for pitch output."""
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
    if staff_id != int(staff.staff_id):
        raise ValueError(
            f"notehead {notehead_id} belongs to staff {staff_id}, but was "
            f"mapped against staff {staff.staff_id}"
        )
    if system_id != int(staff.system_id):
        raise ValueError(
            f"notehead {notehead_id} belongs to system {system_id}, but "
            f"staff {staff.staff_id} belongs to system {staff.system_id}"
        )

    measure_index = getattr(notehead, "measure_index", None)
    if measure_index is not None:
        try:
            measure_index = int(measure_index)
        except (TypeError, ValueError):
            measure_index = None
    notehead_type = str(getattr(notehead, "notehead_type", "unknown"))
    return (
        notehead_id,
        staff_id,
        system_id,
        center_x,
        center_y,
        measure_index,
        notehead_type,
    )


def pitch_for_notehead(
    notehead: Notehead,
    staff: StaffGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> NotePitch:
    """Identify the pitch of one notehead attached to ``staff``."""
    (
        notehead_id,
        staff_id,
        system_id,
        center_x,
        center_y,
        measure_index,
        notehead_type,
    ) = _notehead_values(notehead, staff)

    position = classify_pitch(center_y, staff, config=config)
    return NotePitch(
        notehead_id=notehead_id,
        staff_id=staff_id,
        system_id=system_id,
        measure_index=measure_index,
        center_x=center_x,
        center_y=center_y,
        notehead_type=notehead_type,
        staff_position=str(getattr(staff, "position", "unknown")),
        clef=position.clef,
        letter=position.letter,
        octave=position.octave,
        pitch=position.pitch,
        diatonic_index=position.diatonic_index,
        staff_steps=position.staff_steps,
        offset_steps=position.offset_steps,
        residual_steps=position.residual_steps,
        confidence=position.confidence,
        ambiguous=position.ambiguous,
        ledger_lines=position.ledger_lines,
    )


def map_noteheads(
    noteheads: Iterable[Notehead],
    page: PageGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[NotePitch]:
    """Map an explicit notehead sequence to pitches using ``page`` staves."""
    staff_map = {
        int(staff.staff_id): staff for staff in page.iter_staves()
    }
    pitches: list[NotePitch] = []
    for notehead in noteheads:
        try:
            staff_id = int(notehead.staff_id)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "notehead must expose a positive integer staff_id"
            ) from exc
        staff = staff_map.get(staff_id)
        if staff is None:
            raise ValueError(
                f"notehead {getattr(notehead, 'notehead_id', '?')} refers to "
                f"staff {staff_id}, which is not present in the page geometry"
            )
        pitches.append(pitch_for_notehead(notehead, staff, config=config))
    return pitches


def map_page_pitches(
    page: PageGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[NotePitch]:
    """Map every notehead attached to every staff in ``page`` to a pitch.

    ``detect_noteheads`` stores each accepted head in both the flat result and
    ``StaffGeometry.noteheads``, so this is the normal Phase 04 -> Phase 05
    hand-off. Output order follows staff order and each staff's notehead order.
    """
    pitches: list[NotePitch] = []
    for staff in page.iter_staves():
        for notehead in staff.noteheads:
            pitches.append(
                pitch_for_notehead(notehead, staff, config=config)
            )
    return pitches


def pitch_table(pitches: Iterable[NotePitch]) -> list[dict[str, Any]]:
    """Return JSON-ready pitch rows."""
    return [pitch.to_dict() for pitch in pitches]


def pitch_summary(pitches: Iterable[NotePitch]) -> dict[str, Any]:
    """Return aggregate counters used by the demo and reports."""
    rows = list(pitches)
    by_clef: dict[str, int] = {}
    by_letter: dict[str, int] = {}
    octaves: list[int] = []
    for pitch in rows:
        by_clef[pitch.clef] = by_clef.get(pitch.clef, 0) + 1
        by_letter[pitch.letter] = by_letter.get(pitch.letter, 0) + 1
        octaves.append(pitch.octave)

    return {
        "count": len(rows),
        "ambiguous": sum(pitch.ambiguous for pitch in rows),
        "ledger_notes": sum(pitch.ledger_lines > 0 for pitch in rows),
        "by_clef": dict(sorted(by_clef.items())),
        "by_letter": dict(sorted(by_letter.items())),
        "octave_min": min(octaves) if octaves else None,
        "octave_max": max(octaves) if octaves else None,
        "mean_confidence": (
            round(sum(pitch.confidence for pitch in rows) / len(rows), 3)
            if rows
            else 0.0
        ),
    }
