"""Manual pitch validation and independent evaluation for Phase 05.

The detector's pitch assignments are *mechanically generated*.  This module
stores a small, deliberately chosen validation set whose ``expected_pitch``
fields are filled in by a human who reads the original score.  Nothing here
derives an expected pitch from a prediction: the builder copies predictions
and coordinates, leaves ``expected_pitch``/``is_correct`` blank, and the
evaluator refuses to report metrics until every blank has been reviewed.

The file format is documented in ``tests/ground_truth/README.md``.

Evaluation is intentionally independent of the detector at metric time: once
a file is complete, metrics are computed from the stored prediction and the
stored expected pitch.  The CLI still re-runs the pipeline to check that the
stored predictions agree with the current code (stale-file guard).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.models import PITCH_STATUSES, PitchResult

SCHEMA_VERSION = 1
VALIDATION_STATUSES = frozenset({"pending_manual_validation", "draft", "complete"})
DEFAULT_COORDINATE_SYSTEM = (
    "page pixels; origin top-left; x increases right; y increases down; "
    "coordinates are notehead centres"
)
DEFAULT_SELECTION_POLICY = (
    "per staff: first and last candidate by x, the candidate with the most "
    "ledger lines, the highest and lowest identified candidate, and one "
    "candidate from the densest 50-px window; every non-identified candidate "
    "is also included"
)

ERROR_CATEGORIES = (
    "correct",
    "unresolved_prediction",
    "pitch_class_error",
    "octave_error",
    "pitch_class_and_octave_error",
)

_PITCH_RE = re.compile(r"^([A-Ga-g])(-?\d+)$")
_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


# ---------------------------------------------------------------------------
# Pitch strings
# ---------------------------------------------------------------------------

def parse_pitch(value: Any, name: str = "pitch") -> tuple[str, int]:
    """Parse a natural pitch string such as ``C4`` or ``Bb``-free ``A#``.

    Only naturals are accepted, matching the Phase 05 scope.  The resulting
    MIDI number must be inside 0–127, so ``C-2`` and ``B9`` are rejected.
    """
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a pitch string such as 'C4'")
    match = _PITCH_RE.match(value.strip())
    if match is None:
        raise ValueError(
            f"{name} must be one natural letter A–G followed by an octave "
            f"(for example 'C4'), got {value!r}"
        )
    letter = match.group(1).upper()
    octave = int(match.group(2))
    midi = midi_for_pitch(letter, octave, name)
    if not 0 <= midi <= 127:
        raise ValueError(
            f"{name} {value!r} is outside the MIDI range 0–127 "
            f"(MIDI {midi})"
        )
    return letter, octave


def midi_for_pitch(step: str, octave: int, name: str = "pitch") -> int:
    if step not in _SEMITONES:
        raise ValueError(f"{name} must use a natural letter A–G, got {step!r}")
    return 12 * (int(octave) + 1) + _SEMITONES[step]


def normalize_pitch(value: str, name: str = "pitch") -> str:
    """Return the canonical upper-case spelling of a validated pitch."""
    letter, octave = parse_pitch(value, name)
    return f"{letter}{octave}"


# ---------------------------------------------------------------------------
# Validation file
# ---------------------------------------------------------------------------

@dataclass
class PitchValidationEntry:
    """One reviewable candidate, in original-page coordinates."""

    notehead_id: int
    staff_id: int
    system_id: int
    center_x: float
    center_y: float
    predicted_pitch: str | None
    predicted_status: str
    clef: str | None
    staff_line_y: list[float]
    staff_space: float
    predicted_midi: int | None = None
    ledger_lines: int = 0
    selection_reason: str = ""
    expected_pitch: str | None = None
    is_correct: bool | None = None
    comment: str = ""

    @property
    def reviewed(self) -> bool:
        return self.expected_pitch is not None

    @property
    def unresolved(self) -> bool:
        return self.predicted_pitch is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "notehead_id": int(self.notehead_id),
            "staff_id": int(self.staff_id),
            "system_id": int(self.system_id),
            "center_x": round(float(self.center_x), 2),
            "center_y": round(float(self.center_y), 2),
            "predicted_pitch": self.predicted_pitch,
            "predicted_midi": self.predicted_midi,
            "predicted_status": self.predicted_status,
            "clef": self.clef,
            "staff_space": round(float(self.staff_space), 2),
            "staff_line_y": [round(float(value), 2) for value in self.staff_line_y],
            "ledger_lines": int(self.ledger_lines),
            "selection_reason": self.selection_reason,
            "expected_pitch": self.expected_pitch,
            "is_correct": self.is_correct,
            "comment": self.comment,
        }

    @classmethod
    def from_dict(cls, payload: Any, index: int) -> "PitchValidationEntry":
        if not isinstance(payload, dict):
            raise ValueError(f"entry[{index}] must be a JSON object")
        required = (
            "notehead_id",
            "staff_id",
            "system_id",
            "center_x",
            "center_y",
            "predicted_pitch",
            "predicted_status",
            "clef",
            "staff_line_y",
            "staff_space",
        )
        for key in required:
            if key not in payload:
                raise ValueError(f"entry[{index}] is missing required key {key!r}")

        predicted_status = payload["predicted_status"]
        if predicted_status not in PITCH_STATUSES:
            raise ValueError(
                f"entry[{index}].predicted_status must be one of "
                + ", ".join(PITCH_STATUSES)
            )

        predicted_pitch = payload["predicted_pitch"]
        if predicted_pitch is not None:
            predicted_pitch = normalize_pitch(
                predicted_pitch, f"entry[{index}].predicted_pitch"
            )
        if predicted_status == "identified" and predicted_pitch is None:
            raise ValueError(
                f"entry[{index}] has status 'identified' but no predicted_pitch"
            )
        if predicted_status != "identified" and predicted_pitch is not None:
            raise ValueError(
                f"entry[{index}] has status {predicted_status!r} but also a "
                f"predicted_pitch; non-identified rows must stay blank"
            )

        expected_pitch = payload.get("expected_pitch")
        if expected_pitch is not None:
            expected_pitch = normalize_pitch(
                expected_pitch, f"entry[{index}].expected_pitch"
            )

        raw_correct = payload.get("is_correct")
        if raw_correct is not None and not isinstance(raw_correct, bool):
            raise ValueError(f"entry[{index}].is_correct must be true/false/null")
        if raw_correct is not None and expected_pitch is None:
            raise ValueError(
                f"entry[{index}].is_correct is set but expected_pitch is blank"
            )
        if raw_correct is not None:
            computed = expected_pitch == predicted_pitch
            if raw_correct != computed:
                raise ValueError(
                    f"entry[{index}].is_correct is {raw_correct} but "
                    f"expected {expected_pitch!r} vs predicted "
                    f"{predicted_pitch!r} gives {computed}"
                )

        comment = payload.get("comment", "")
        if not isinstance(comment, str):
            raise ValueError(f"entry[{index}].comment must be a string")

        raw_lines = payload["staff_line_y"]
        if not isinstance(raw_lines, list) or len(raw_lines) < 2:
            raise ValueError(
                f"entry[{index}].staff_line_y must list at least two lines"
            )
        line_y = [
            _as_float(value, f"entry[{index}].staff_line_y[]")
            for value in raw_lines
        ]
        if any(b <= a for a, b in zip(line_y, line_y[1:])):
            raise ValueError(
                f"entry[{index}].staff_line_y must be strictly increasing"
            )

        staff_space = _as_float(
            payload["staff_space"], f"entry[{index}].staff_space"
        )
        if staff_space <= 0:
            raise ValueError(f"entry[{index}].staff_space must be positive")

        predicted_midi = payload.get("predicted_midi")
        if predicted_midi is not None:
            predicted_midi = _as_int(
                predicted_midi, f"entry[{index}].predicted_midi", minimum=0
            )
            if predicted_midi > 127:
                raise ValueError(
                    f"entry[{index}].predicted_midi must be at most 127"
                )
            if predicted_pitch is not None:
                letter, octave = parse_pitch(
                    predicted_pitch, f"entry[{index}].predicted_pitch"
                )
                if midi_for_pitch(letter, octave) != predicted_midi:
                    raise ValueError(
                        f"entry[{index}].predicted_midi does not match "
                        f"predicted_pitch {predicted_pitch}"
                    )

        reason = payload.get("selection_reason", "")
        if not isinstance(reason, str):
            raise ValueError(f"entry[{index}].selection_reason must be a string")

        return cls(
            notehead_id=_as_int(
                payload["notehead_id"], f"entry[{index}].notehead_id", minimum=1
            ),
            staff_id=_as_int(
                payload["staff_id"], f"entry[{index}].staff_id", minimum=1
            ),
            system_id=_as_int(
                payload["system_id"], f"entry[{index}].system_id", minimum=1
            ),
            center_x=_as_float(payload["center_x"], f"entry[{index}].center_x"),
            center_y=_as_float(payload["center_y"], f"entry[{index}].center_y"),
            predicted_pitch=predicted_pitch,
            predicted_status=predicted_status,
            clef=_optional_clef(payload["clef"], index),
            staff_line_y=line_y,
            staff_space=staff_space,
            predicted_midi=predicted_midi,
            ledger_lines=_as_int(
                payload.get("ledger_lines", 0),
                f"entry[{index}].ledger_lines",
                minimum=0,
            ),
            selection_reason=reason,
            expected_pitch=expected_pitch,
            is_correct=raw_correct,
            comment=comment,
        )


@dataclass
class PitchValidationSet:
    """A manual pitch-validation file and its metadata."""

    image: str = ""
    image_width: int | None = None
    image_height: int | None = None
    entries: list[PitchValidationEntry] = field(default_factory=list)
    scope_staves: tuple[int, ...] = ()
    status: str = "pending_manual_validation"
    selection_policy: str = DEFAULT_SELECTION_POLICY
    annotator: str | None = None
    annotated_at: str | None = None
    schema_version: int = SCHEMA_VERSION
    coordinate_system: str = DEFAULT_COORDINATE_SYSTEM

    @property
    def is_ready_for_evaluation(self) -> bool:
        return (
            self.status == "complete"
            and bool(self.entries)
            and all(entry.reviewed for entry in self.entries)
        )

    @property
    def reviewed_count(self) -> int:
        return sum(entry.reviewed for entry in self.entries)

    @property
    def unreviewed_entries(self) -> list[PitchValidationEntry]:
        return [entry for entry in self.entries if not entry.reviewed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "status": self.status,
            "image": self.image,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "coordinate_system": self.coordinate_system,
            "scope_staves": [int(value) for value in self.scope_staves],
            "selection_policy": self.selection_policy,
            "annotator": self.annotator,
            "annotated_at": self.annotated_at,
            "entry_count": len(self.entries),
            "reviewed_count": self.reviewed_count,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def from_dict(cls, payload: Any) -> "PitchValidationSet":
        if not isinstance(payload, dict):
            raise ValueError("pitch validation file must be a JSON object")
        for key in ("schema_version", "status", "entries"):
            if key not in payload:
                raise ValueError(f"{key} is required")

        schema_version = _as_int(
            payload["schema_version"], "schema_version", minimum=1
        )
        if schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema_version {schema_version}; "
                f"expected {SCHEMA_VERSION}"
            )
        status = payload["status"]
        if status not in VALIDATION_STATUSES:
            raise ValueError(
                "status must be one of "
                + ", ".join(sorted(VALIDATION_STATUSES))
            )
        image = payload.get("image", "")
        if not isinstance(image, str):
            raise ValueError("image must be a string path")
        image_width = _optional_positive_int(
            payload.get("image_width"), "image_width"
        )
        image_height = _optional_positive_int(
            payload.get("image_height"), "image_height"
        )

        raw_scope = payload.get("scope_staves", [])
        if not isinstance(raw_scope, list):
            raise ValueError("scope_staves must be a list of staff ids")
        scope = tuple(
            sorted(
                {
                    _as_int(value, "scope_staves[]", minimum=1)
                    for value in raw_scope
                }
            )
        )

        raw_entries = payload["entries"]
        if not isinstance(raw_entries, list):
            raise ValueError("entries must be a list")
        entries: list[PitchValidationEntry] = []
        seen_ids: set[int] = set()
        staff_system: dict[int, int] = {}
        for index, raw_entry in enumerate(raw_entries):
            entry = PitchValidationEntry.from_dict(raw_entry, index)
            if entry.notehead_id in seen_ids:
                raise ValueError(
                    f"entry[{index}] duplicates notehead_id "
                    f"{entry.notehead_id}"
                )
            seen_ids.add(entry.notehead_id)
            previous = staff_system.setdefault(entry.staff_id, entry.system_id)
            if previous != entry.system_id:
                raise ValueError(
                    f"entry[{index}] staff {entry.staff_id} appears in both "
                    f"system {previous} and system {entry.system_id}"
                )
            if scope and entry.staff_id not in scope:
                raise ValueError(
                    f"entry[{index}] staff {entry.staff_id} is outside "
                    f"scope_staves {list(scope)}"
                )
            if image_width is not None and not 0 <= entry.center_x < image_width:
                raise ValueError(
                    f"entry[{index}].center_x {entry.center_x} is outside "
                    f"0..{image_width - 1}"
                )
            if (
                image_height is not None
                and not 0 <= entry.center_y < image_height
            ):
                raise ValueError(
                    f"entry[{index}].center_y {entry.center_y} is outside "
                    f"0..{image_height - 1}"
                )
            entries.append(entry)

        declared = payload.get("entry_count")
        if declared is not None and _as_int(
            declared, "entry_count", minimum=0
        ) != len(entries):
            raise ValueError(
                f"entry_count {declared} does not match {len(entries)} entries"
            )
        declared_reviewed = payload.get("reviewed_count")
        if declared_reviewed is not None:
            reviewed = sum(entry.reviewed for entry in entries)
            if _as_int(
                declared_reviewed, "reviewed_count", minimum=0
            ) != reviewed:
                raise ValueError(
                    f"reviewed_count {declared_reviewed} does not match "
                    f"{reviewed} reviewed entries"
                )

        for key in ("selection_policy", "coordinate_system", "image"):
            value = payload.get(key)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
        annotator = payload.get("annotator")
        if annotator is not None and not isinstance(annotator, str):
            raise ValueError("annotator must be a string or null")
        annotated_at = payload.get("annotated_at")
        if annotated_at is not None and not isinstance(annotated_at, str):
            raise ValueError("annotated_at must be a string or null")

        return cls(
            image=image,
            image_width=image_width,
            image_height=image_height,
            entries=entries,
            scope_staves=scope,
            status=status,
            selection_policy=payload.get(
                "selection_policy", DEFAULT_SELECTION_POLICY
            ),
            annotator=annotator,
            annotated_at=annotated_at,
            schema_version=schema_version,
            coordinate_system=payload.get(
                "coordinate_system", DEFAULT_COORDINATE_SYSTEM
            ),
        )


def load_pitch_validation(path: str | Path) -> PitchValidationSet:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"pitch validation file not found: {source}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid pitch validation JSON in {source}: {exc}") from exc
    return PitchValidationSet.from_dict(payload)


# ---------------------------------------------------------------------------
# Deterministic validation-set selection
# ---------------------------------------------------------------------------

def _dense_window(results: Sequence[PitchResult], width: float = 50.0):
    """Return the identified candidate nearest the start of the densest window."""
    ordered = sorted(results, key=lambda row: float(row.center_x or 0.0))
    best = None
    for row in ordered:
        x = float(row.center_x or 0.0)
        members = [other for other in ordered
                   if x <= float(other.center_x or 0.0) < x + width]
        key = (-len(members), x)
        if best is None or key < best[0]:
            best = (key, members)
    if best is None:
        return []
    return best[1]


def build_validation_set(
    pitch_results: Iterable[PitchResult],
    staves: Iterable[Any],
    *,
    image: str = "",
    image_width: int | None = None,
    image_height: int | None = None,
    per_staff: int = 6,
) -> PitchValidationSet:
    """Choose deterministic, representative candidates for manual review.

    Predictions are copied verbatim; ``expected_pitch`` and ``is_correct`` are
    left blank, so the resulting file can never be mistaken for ground truth.
    Selection covers both clefs, the highest/lowest notes, ledger notes and a
    dense passage for every staff, and includes every non-identified row.
    """
    rows = list(pitch_results)
    staff_map = {int(staff.staff_id): staff for staff in staves}
    by_staff: dict[int, list[PitchResult]] = {}
    for row in rows:
        if row.center_x is None or row.center_y is None:
            continue
        if row.staff_id not in staff_map:
            raise ValueError(
                f"pitch result {row.notehead_id} refers to unknown staff "
                f"{row.staff_id}"
            )
        by_staff.setdefault(int(row.staff_id), []).append(row)

    chosen: dict[int, tuple[PitchResult, str]] = {}

    def choose(row: PitchResult, reason: str) -> None:
        chosen.setdefault(int(row.notehead_id), (row, reason))

    for staff_id in sorted(by_staff):
        members = sorted(
            by_staff[staff_id],
            key=lambda row: (float(row.center_x), float(row.center_y)),
        )
        identified = [row for row in members if row.identified]
        picks: list[tuple[PitchResult, str]] = []
        if members:
            picks.append((members[0], "first_note"))
            if len(members) > 1:
                picks.append((members[-1], "last_note"))
        if identified:
            ledger = max(identified, key=lambda row: int(row.ledger_lines))
            picks.append((ledger, "ledger_note"))
            highest = max(
                identified, key=lambda row: int(row.step_index or 0)
            )
            lowest = min(
                identified, key=lambda row: int(row.step_index or 0)
            )
            picks.append((highest, "highest_note"))
            if lowest.notehead_id != highest.notehead_id:
                picks.append((lowest, "lowest_note"))
        dense = [
            row for row in _dense_window(members)
            if row.identified
        ]
        if dense:
            # Prefer an unused member, otherwise the pick above would be
            # deduplicated and the dense passage would go unrepresented.
            already = {int(row.notehead_id) for row, _ in picks}
            dense_pick = next(
                (row for row in dense if int(row.notehead_id) not in already),
                dense[len(dense) // 2],
            )
            picks.append((dense_pick, "dense_passage"))

        unique: list[tuple[PitchResult, str]] = []
        seen: set[int] = set()
        for row, reason in picks:
            if int(row.notehead_id) in seen:
                continue
            seen.add(int(row.notehead_id))
            unique.append((row, reason))
        for row, reason in unique[: max(1, per_staff)]:
            choose(row, reason)

    for row in rows:
        if not row.identified:
            choose(row, "unresolved_candidate")

    entries: list[PitchValidationEntry] = []
    for notehead_id in sorted(chosen):
        row, reason = chosen[notehead_id]
        staff = staff_map[int(row.staff_id)]
        entries.append(
            PitchValidationEntry(
                notehead_id=int(row.notehead_id),
                staff_id=int(row.staff_id),
                system_id=int(row.system_id),
                center_x=float(row.center_x),
                center_y=float(row.center_y),
                predicted_pitch=row.pitch,
                predicted_status=row.status,
                predicted_midi=row.midi,
                clef=row.clef,
                staff_line_y=[float(value) for value in staff.line_y],
                staff_space=float(staff.staff_space),
                ledger_lines=int(row.ledger_lines),
                selection_reason=reason,
            )
        )

    return PitchValidationSet(
        image=image,
        image_width=image_width,
        image_height=image_height,
        entries=entries,
        scope_staves=tuple(sorted(by_staff)),
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@dataclass
class PitchEvaluationRow:
    notehead_id: int
    staff_id: int
    clef: str | None
    predicted_pitch: str | None
    expected_pitch: str
    category: str

    @property
    def correct(self) -> bool:
        return self.category == "correct"

    @property
    def unresolved(self) -> bool:
        return self.category == "unresolved_prediction"

    def to_dict(self) -> dict[str, Any]:
        return {
            "notehead_id": int(self.notehead_id),
            "staff_id": int(self.staff_id),
            "clef": self.clef,
            "predicted_pitch": self.predicted_pitch,
            "expected_pitch": self.expected_pitch,
            "correct": self.correct,
            "unresolved": self.unresolved,
            "category": self.category,
        }


@dataclass
class PitchEvaluation:
    rows: list[PitchEvaluationRow]
    by_clef: dict[str, dict[str, int]] = field(default_factory=dict)
    by_staff: dict[str, dict[str, int]] = field(default_factory=dict)
    categories: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.rows)

    @property
    def correct(self) -> int:
        return sum(row.correct for row in self.rows)

    @property
    def unresolved(self) -> int:
        return sum(row.unresolved for row in self.rows)

    @property
    def incorrect(self) -> int:
        return self.total - self.correct - self.unresolved

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_reviewed": self.total,
            "correct": self.correct,
            "incorrect": self.incorrect,
            "unresolved": self.unresolved,
            "exact_accuracy": round(self.accuracy, 4),
            "by_clef": self.by_clef,
            "by_staff": self.by_staff,
            "error_categories": self.categories,
            "rows": [row.to_dict() for row in self.rows],
        }


def categorize_error(
    predicted_pitch: str | None, expected_pitch: str
) -> str:
    """Classify a reviewed pair, without consulting the detector."""
    expected = normalize_pitch(expected_pitch, "expected_pitch")
    if predicted_pitch is None:
        return "unresolved_prediction"
    predicted = normalize_pitch(predicted_pitch, "predicted_pitch")
    if predicted == expected:
        return "correct"
    predicted_letter, predicted_octave = parse_pitch(predicted)
    expected_letter, expected_octave = parse_pitch(expected)
    if predicted_letter == expected_letter:
        return "octave_error"
    if predicted_octave == expected_octave:
        return "pitch_class_error"
    return "pitch_class_and_octave_error"


def _group_counts(rows: Iterable[PitchEvaluationRow]) -> dict[str, int]:
    rows = list(rows)
    return {
        "reviewed": len(rows),
        "correct": sum(row.correct for row in rows),
        "incorrect": sum(
            not row.correct and not row.unresolved for row in rows
        ),
        "unresolved": sum(row.unresolved for row in rows),
    }


def evaluate_pitch_validation(
    entries: Sequence[PitchValidationEntry],
) -> PitchEvaluation:
    """Compare stored predictions with filled-in expected pitches.

    Every entry must be reviewed; unresolved predictions count as not correct
    in ``exact_accuracy`` but are reported separately from wrong pitches.
    """
    if not entries:
        raise ValueError("cannot evaluate an empty validation set")
    missing = [entry.notehead_id for entry in entries if not entry.reviewed]
    if missing:
        raise ValueError(
            "every entry needs an expected_pitch before evaluation; "
            f"unreviewed notehead ids: {missing}"
        )

    rows = [
        PitchEvaluationRow(
            notehead_id=entry.notehead_id,
            staff_id=entry.staff_id,
            clef=entry.clef,
            predicted_pitch=entry.predicted_pitch,
            expected_pitch=entry.expected_pitch or "",
            category=categorize_error(
                entry.predicted_pitch, entry.expected_pitch or ""
            ),
        )
        for entry in entries
    ]

    clefs: dict[str, list[PitchEvaluationRow]] = {}
    staffs: dict[str, list[PitchEvaluationRow]] = {}
    for row in rows:
        clefs.setdefault(row.clef or "unknown", []).append(row)
        staffs.setdefault(str(row.staff_id), []).append(row)

    categories = {name: 0 for name in ERROR_CATEGORIES}
    for row in rows:
        categories[row.category] += 1

    return PitchEvaluation(
        rows=rows,
        by_clef={key: _group_counts(value) for key, value in sorted(clefs.items())},
        by_staff={
            key: _group_counts(value)
            for key, value in sorted(staffs.items(), key=lambda item: int(item[0]))
        },
        categories=categories,
    )


def verify_stored_predictions(
    entries: Sequence[PitchValidationEntry],
    pitch_results: Iterable[PitchResult],
    *,
    tolerance_px: float = 1.0,
) -> None:
    """Check that a validation file still matches the current predictions.

    Protection against reviewing an old file: every entry must still name a
    detected candidate on the same staff and within ``tolerance_px`` of the
    stored centre, and the stored prediction must equal the current one.
    """
    by_id = {int(row.notehead_id): row for row in pitch_results}
    for entry in entries:
        current = by_id.get(entry.notehead_id)
        if current is None:
            raise ValueError(
                f"notehead {entry.notehead_id} in the validation file is no "
                f"longer detected; rebuild the validation set"
            )
        if int(current.staff_id) != entry.staff_id:
            raise ValueError(
                f"notehead {entry.notehead_id} moved from staff "
                f"{entry.staff_id} to {current.staff_id}"
            )
        if current.center_x is None or current.center_y is None:
            raise ValueError(
                f"notehead {entry.notehead_id} has no centre in the current run"
            )
        distance = math.hypot(
            float(current.center_x) - entry.center_x,
            float(current.center_y) - entry.center_y,
        )
        if distance > tolerance_px:
            raise ValueError(
                f"notehead {entry.notehead_id} centre moved by "
                f"{distance:.2f} px (tolerance {tolerance_px:.1f}); rebuild "
                f"the validation set"
            )
        if current.pitch != entry.predicted_pitch:
            raise ValueError(
                f"notehead {entry.notehead_id} prediction changed from "
                f"{entry.predicted_pitch!r} to {current.pitch!r}; rebuild "
                f"the validation set"
            )
        if current.status != entry.predicted_status:
            raise ValueError(
                f"notehead {entry.notehead_id} status changed from "
                f"{entry.predicted_status!r} to {current.status!r}; rebuild "
                f"the validation set"
            )


def format_pitch_evaluation(evaluation: PitchEvaluation) -> str:
    """Render a readable report; no values are invented here."""
    lines = [
        "Pitch validation report (Phase 05)",
        "Human-reviewed natural pitches only; no accidentals.",
        "",
        f"reviewed candidates: {evaluation.total}",
        f"correct: {evaluation.correct}",
        f"incorrect: {evaluation.incorrect}",
        f"unresolved predictions: {evaluation.unresolved}",
        f"exact pitch accuracy: {evaluation.accuracy:.3f}",
        "",
        "By clef:",
    ]
    for clef, counts in evaluation.by_clef.items():
        accuracy = counts["correct"] / counts["reviewed"]
        lines.append(
            f"  {clef}: reviewed={counts['reviewed']} "
            f"correct={counts['correct']} incorrect={counts['incorrect']} "
            f"unresolved={counts['unresolved']} accuracy={accuracy:.3f}"
        )
    lines.append("")
    lines.append("By staff:")
    for staff, counts in evaluation.by_staff.items():
        accuracy = counts["correct"] / counts["reviewed"]
        lines.append(
            f"  staff {staff}: reviewed={counts['reviewed']} "
            f"correct={counts['correct']} incorrect={counts['incorrect']} "
            f"unresolved={counts['unresolved']} accuracy={accuracy:.3f}"
        )
    lines.append("")
    lines.append("Error categories:")
    for name in ERROR_CATEGORIES:
        lines.append(f"  {name}: {evaluation.categories.get(name, 0)}")

    problems = [
        row for row in evaluation.rows if not row.correct
    ]
    if problems:
        lines.extend(["", "Not correct:"])
        for row in problems:
            lines.append(
                f"  id={row.notehead_id} staff={row.staff_id} "
                f"clef={row.clef or '-'} predicted={row.predicted_pitch or '-'} "
                f"expected={row.expected_pitch} category={row.category}"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Small validators
# ---------------------------------------------------------------------------

def _as_int(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an integer")
    number = int(value)
    if number != value:
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return number


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _as_int(value, name, minimum=1)


def _optional_clef(value: Any, index: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"entry[{index}].clef must be a string or null")
    return value
