"""Data models for detected page geometry.

These objects are plain dataclasses so they can be inspected in tests,
drawn by the visualizer and exported to JSON without extra dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class HorizontalLine:
    """A horizontal ink segment, used for staff and ledger lines."""

    y: float
    x_start: int
    x_end: int
    thickness: int = 1
    is_ledger: bool = False

    @property
    def width(self) -> int:
        """Length of the segment in pixels."""
        return self.x_end - self.x_start + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "y": round(float(self.y), 2),
            "x_start": int(self.x_start),
            "x_end": int(self.x_end),
            "width": int(self.width),
            "thickness": int(self.thickness),
            "is_ledger": bool(self.is_ledger),
        }


@dataclass
class Measure:
    """A measure delimited by two vertical boundaries."""

    index: int
    x_start: float
    x_end: float

    @property
    def width(self) -> float:
        return self.x_end - self.x_start

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "x_start": round(float(self.x_start), 2),
            "x_end": round(float(self.x_end), 2),
        }


@dataclass
class Notehead:
    """One detected notehead in page coordinates (Phase 04).

    ``bbox`` uses the project-wide inclusive convention
    ``(left, top, right, bottom)``, so
    ``width = right - left + 1`` and ``height = bottom - top + 1``.
    """

    notehead_id: int
    staff_id: int
    system_id: int
    measure_index: int | None
    center_x: float
    center_y: float
    bbox: tuple[int, int, int, int]
    notehead_type: str  # "filled" | "hollow"
    confidence: float
    source: str  # "component" | "contour" | "template" | "fused"
    evidence: dict[str, float] = field(default_factory=dict)

    @property
    def width(self) -> int:
        return int(self.bbox[2] - self.bbox[0] + 1)

    @property
    def height(self) -> int:
        return int(self.bbox[3] - self.bbox[1] + 1)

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
            "bbox": [int(v) for v in self.bbox],
            "width": int(self.width),
            "height": int(self.height),
            "notehead_type": self.notehead_type,
            "confidence": round(float(self.confidence), 3),
            "source": self.source,
            "evidence": {
                key: round(float(value), 3)
                for key, value in self.evidence.items()
            },
        }


PITCH_STATUSES = (
    "identified",
    "unresolved",
    "unsupported_clef",
    "invalid_geometry",
)


@dataclass
class PitchResult:
    """One notehead's pitch identification outcome (Phase 05).

    ``status`` is always one of :data:`PITCH_STATUSES`. Pitch fields are
    ``None`` unless the status is ``"identified"``: an unresolved or
    unsupported candidate keeps its measured centre and vertical error so the
    decision can be reviewed, but no pitch is invented for it.

    ``step`` is the diatonic letter (``"C"``), ``step_index`` the integer
    half-space position above the staff's bottom line, and ``midi`` the MIDI
    note number of the sounding pitch. Phase 05 leaves ``pitch``/``midi``
    natural and every accidental field ``None``. Phase 06 adds the traceable
    split between ``explicit_accidental`` (the glyph beside this note) and
    ``effective_accidental`` (the measure state), while ``natural_pitch`` and
    ``natural_midi`` preserve the Phase 05 baseline.
    """

    notehead_id: int
    staff_id: int
    system_id: int
    status: str
    step_index: int | None = None
    step: str | None = None
    octave: int | None = None
    pitch: str | None = None
    midi: int | None = None
    accidental: str | None = None
    explicit_accidental: str | None = None
    effective_accidental: str | None = None
    accidental_status: str | None = None
    accidental_confidence: float | None = None
    natural_pitch: str | None = None
    natural_midi: int | None = None
    confidence: float | None = None
    vertical_error: float | None = None
    normalized_error: float | None = None
    clef: str | None = None
    center_x: float | None = None
    center_y: float | None = None
    measure_index: int | None = None
    notehead_type: str | None = None
    ledger_lines: int = 0
    status_detail: str | None = None

    @property
    def identified(self) -> bool:
        """Whether this result carries an assigned pitch."""
        return self.status == "identified"

    def to_dict(self) -> dict[str, Any]:
        return {
            "notehead_id": int(self.notehead_id),
            "staff_id": int(self.staff_id),
            "system_id": int(self.system_id),
            "status": self.status,
            "step_index": (
                int(self.step_index) if self.step_index is not None else None
            ),
            "step": self.step,
            "octave": int(self.octave) if self.octave is not None else None,
            "pitch": self.pitch,
            "midi": int(self.midi) if self.midi is not None else None,
            "accidental": self.accidental,
            "explicit_accidental": self.explicit_accidental,
            "effective_accidental": self.effective_accidental,
            "accidental_status": self.accidental_status,
            "accidental_confidence": (
                round(float(self.accidental_confidence), 3)
                if self.accidental_confidence is not None
                else None
            ),
            "natural_pitch": self.natural_pitch,
            "natural_midi": (
                int(self.natural_midi) if self.natural_midi is not None else None
            ),
            "confidence": (
                round(float(self.confidence), 3)
                if self.confidence is not None
                else None
            ),
            "vertical_error": (
                round(float(self.vertical_error), 2)
                if self.vertical_error is not None
                else None
            ),
            "normalized_error": (
                round(float(self.normalized_error), 3)
                if self.normalized_error is not None
                else None
            ),
            "clef": self.clef,
            "center_x": (
                round(float(self.center_x), 2)
                if self.center_x is not None
                else None
            ),
            "center_y": (
                round(float(self.center_y), 2)
                if self.center_y is not None
                else None
            ),
            "measure_index": (
                int(self.measure_index)
                if self.measure_index is not None
                else None
            ),
            "notehead_type": self.notehead_type,
            "ledger_lines": int(self.ledger_lines),
            "status_detail": self.status_detail,
        }


@dataclass
class StaffGeometry:
    """One detected staff (five lines) and its page context."""

    staff_id: int
    system_id: int
    position: str  # "upper", "lower" or "single"
    staff_space: float
    line_y: list[float]
    bbox: tuple[int, int, int, int]  # left, top, right, bottom
    measures: list[Measure] = field(default_factory=list)
    ledger_lines: list[HorizontalLine] = field(default_factory=list)
    # Filled in by Phase 03.
    clef: str | None = None
    clef_confidence: float = 0.0
    clef_source: str = "unknown"
    clef_conflict: bool = False
    # Filled in by Phase 04.
    noteheads: list[Notehead] = field(default_factory=list)

    @property
    def top(self) -> float:
        return float(self.line_y[0])

    @property
    def bottom(self) -> float:
        return float(self.line_y[-1])

    @property
    def left(self) -> int:
        return int(self.bbox[0])

    @property
    def right(self) -> int:
        return int(self.bbox[2])

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def to_dict(self) -> dict[str, Any]:
        return {
            "staff_id": self.staff_id,
            "system_id": self.system_id,
            "position": self.position,
            "staff_space": round(float(self.staff_space), 2),
            "line_y": [round(float(y), 2) for y in self.line_y],
            "bbox": [int(v) for v in self.bbox],
            "measures": [m.to_dict() for m in self.measures],
            "ledger_lines": [line.to_dict() for line in self.ledger_lines],
            "clef": self.clef,
            "clef_confidence": round(float(self.clef_confidence), 3),
            "clef_source": self.clef_source,
            "clef_conflict": bool(self.clef_conflict),
            "noteheads": [head.to_dict() for head in self.noteheads],
        }


@dataclass
class SystemGeometry:
    """A system: the staves played together (normally Treble + Bass)."""

    system_id: int
    staves: list[StaffGeometry] = field(default_factory=list)
    barline_x: list[float] = field(default_factory=list)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        left = min(staff.left for staff in self.staves)
        top = int(round(min(staff.top for staff in self.staves)))
        right = max(staff.right for staff in self.staves)
        bottom = int(round(max(staff.bottom for staff in self.staves)))
        return left, top, right, bottom

    @property
    def upper(self) -> StaffGeometry | None:
        for staff in self.staves:
            if staff.position == "upper":
                return staff
        return self.staves[0] if self.staves else None

    @property
    def lower(self) -> StaffGeometry | None:
        for staff in self.staves:
            if staff.position == "lower":
                return staff
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_id": self.system_id,
            "bbox": [int(v) for v in self.bbox],
            "barline_x": [round(float(x), 2) for x in self.barline_x],
            "staves": [staff.to_dict() for staff in self.staves],
        }


@dataclass
class PageGeometry:
    """Full-page geometry returned by Phase 02."""

    width: int
    height: int
    staff_space: float
    systems: list[SystemGeometry] = field(default_factory=list)

    def iter_staves(self) -> Iterator[StaffGeometry]:
        for system in self.systems:
            yield from system.staves

    @property
    def staff_count(self) -> int:
        return sum(len(system.staves) for system in self.systems)

    @property
    def line_count(self) -> int:
        return sum(len(staff.line_y) for staff in self.iter_staves())

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "staff_space": round(float(self.staff_space), 2),
            "system_count": len(self.systems),
            "staff_count": self.staff_count,
            "line_count": self.line_count,
            "systems": [system.to_dict() for system in self.systems],
        }

    def summary(self) -> str:
        parts = [
            f"page {self.width}x{self.height}",
            f"u={self.staff_space:.2f}px",
            f"systems={len(self.systems)}",
            f"staves={self.staff_count}",
            f"lines={self.line_count}",
        ]
        for system in self.systems:
            positions = "+".join(staff.position for staff in system.staves)
            measures = len(system.staves[0].measures) if system.staves else 0
            parts.append(
                f"  S{system.system_id}: {positions}, "
                f"measures={measures}, barlines={len(system.barline_x)}"
            )
        return "\n".join(parts)
