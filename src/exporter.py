"""Stable JSON export for the Phase 08 annotation result.

Stage: ``(page geometry, noteheads, pitch results, optional accidental and
annotation results) -> UTF-8 JSON document``.

The exporter is a serializer, not a detector. It never re-detects noteheads,
re-computes pitches, applies accidental state or re-runs label placement. Every
value is read from the existing Phase 01-07 models, so exporting cannot change
the musical result.

One output note is produced per physical ``notehead_id``. A notehead, pitch
result, accidental association or annotation placement that references the
same ID is merged into one record; no record is dropped because another phase
lacks data for it. Unresolved pitches are preserved with ``null`` pitch fields
rather than being omitted or guessed.

Example::

    from src.exporter import export_annotation_result

    export_annotation_result(
        page,
        noteheads,
        sounding_results,
        detection,
        placements,
        "output/notes.json",
        source="samples/score.png",
        overwrite=True,
    )

The schema is documented in ``PROJECT_CONTEXT.md`` §3.27 and §5.40. There is
no timestamp field because the project has no established export-timestamp
policy; callers that need one should record it outside this document.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:  # package import (tests, pipeline)
    from .accidental_detector import (
        AccidentalAssociation,
        AccidentalDetectionResult,
        accidental_summary,
    )
    from .annotator import AnnotationPlacement, annotation_summary
    from .models import (
        PITCH_STATUSES,
        Notehead,
        PageGeometry,
        PitchResult,
        StaffGeometry,
        SystemGeometry,
    )
    from .pitch_detector import pitch_result_summary
except ImportError:  # pragma: no cover - direct script execution
    from accidental_detector import (  # type: ignore
        AccidentalAssociation,
        AccidentalDetectionResult,
        accidental_summary,
    )
    from annotator import AnnotationPlacement, annotation_summary  # type: ignore
    from models import (  # type: ignore
        PITCH_STATUSES,
        Notehead,
        PageGeometry,
        PitchResult,
        StaffGeometry,
        SystemGeometry,
    )
    from pitch_detector import pitch_result_summary  # type: ignore

__all__ = [
    "JSON_SCHEMA_VERSION",
    "AnnotationExport",
    "build_annotation_document",
    "export_annotation_json",
    "export_annotation_result",
]

JSON_SCHEMA_VERSION = 1

_COORDINATE_NOTE = (
    "original-page pixels, top-left origin, x right, y down"
)
_NOTEHEAD_BBOX_NOTE = "inclusive (left, top, right, bottom)"
_ANNOTATION_BBOX_NOTE = "half-open (left, top, right, bottom)"


@dataclass(frozen=True)
class AnnotationExport:
    """The complete model set for one page export.

    ``None`` means "this phase's output was not supplied"; an empty sequence
    means "supplied and empty". The distinction is kept in the summary, where
    counts are ``null`` for unavailable stages instead of a fabricated zero.
    """

    page: PageGeometry
    noteheads: Sequence[Notehead] | None = None
    pitch_results: Sequence[PitchResult] | None = None
    accidental_results: (
        AccidentalDetectionResult | Sequence[AccidentalAssociation] | None
    ) = None
    annotation_placements: Sequence[AnnotationPlacement] | None = None
    source: str | Path | None = None


# ---------------------------------------------------------------------------
# Small validation helpers
# ---------------------------------------------------------------------------

def _json_safe(value: Any, path: str = "document") -> Any:
    """Return a JSON-safe copy of ``value``.

    NumPy scalars become Python scalars. NumPy arrays are rejected rather than
    dumped: an image or a whole-pixel mask has no place in this schema, and
    silently turning it into thousands of numbers would hide that mistake.
    Non-finite floats are rejected because they are not valid strict JSON.
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} is not a finite JSON number")
        return float(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item(), path)
    if isinstance(value, np.ndarray):
        raise TypeError(
            f"{path} is a NumPy array; arrays and images cannot be exported"
        )
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} has a non-string key {key!r}")
            result[key] = _json_safe(item, f"{path}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [
            _json_safe(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(
        f"{path} has unsupported type {type(value).__name__}; "
        "only JSON scalar/list/mapping values are accepted"
    )


def _row_dict(row: Any, description: str) -> dict[str, Any]:
    try:
        payload = row.to_dict()
    except AttributeError as exc:
        raise TypeError(
            f"{description} must expose to_dict(); got {type(row).__name__}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise TypeError(f"{description}.to_dict() did not return a mapping")
    return dict(payload)


def _positive_int(value: Any, description: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} must be an integer") from exc
    if number < 1:
        raise ValueError(f"{description} must be a positive integer")
    return number


def _finite(value: Any, description: str, *, positive: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{description} must be a finite number")
    if positive and number <= 0.0:
        raise ValueError(f"{description} must be positive")
    return number


def _page_parts(
    page: PageGeometry,
) -> tuple[list[SystemGeometry], list[StaffGeometry]]:
    if not isinstance(page, PageGeometry):
        raise TypeError(
            "data.page must be a PageGeometry; "
            f"got {type(page).__name__}"
        )
    _positive_int(page.width, "page width")
    _positive_int(page.height, "page height")
    _finite(page.staff_space, "page staff_space", positive=True)
    try:
        systems = list(page.systems)
    except TypeError as exc:
        raise TypeError("page.systems must be an iterable") from exc

    seen_systems: set[int] = set()
    staves: list[StaffGeometry] = []
    for system in systems:
        system_id = _positive_int(
            getattr(system, "system_id", None), "system_id"
        )
        if system_id in seen_systems:
            raise ValueError(f"system_id {system_id} appears twice")
        seen_systems.add(system_id)
        try:
            system_staves = list(system.staves)
        except (AttributeError, TypeError) as exc:
            raise TypeError(
                f"system {system_id} must expose a staves iterable"
            ) from exc
        staves.extend(system_staves)

    seen_staves: set[int] = set()
    for staff in staves:
        staff_id = _positive_int(getattr(staff, "staff_id", None), "staff_id")
        if staff_id in seen_staves:
            raise ValueError(f"staff_id {staff_id} appears twice")
        seen_staves.add(staff_id)
        system_id = _positive_int(
            getattr(staff, "system_id", None),
            f"staff {staff_id} system_id",
        )
        if system_id not in seen_systems:
            raise ValueError(
                f"staff {staff_id} references unknown system {system_id}"
            )
        _finite(
            getattr(staff, "staff_space", None),
            f"staff {staff_id} staff_space",
            positive=True,
        )
        bbox = getattr(staff, "bbox", None)
        if bbox is None or len(bbox) != 4:
            raise ValueError(f"staff {staff_id} bbox must have four values")
    return systems, staves


def _row_map(
    rows: Iterable[Any] | None,
    description: str,
) -> dict[int, dict[str, Any]] | None:
    if rows is None:
        return None
    try:
        iterator = iter(rows)
    except TypeError as exc:
        raise TypeError(f"{description} must be an iterable") from exc
    result: dict[int, dict[str, Any]] = {}
    for row in iterator:
        payload = _row_dict(row, description)
        notehead_id = _positive_int(
            payload.get("notehead_id"), f"{description} notehead_id"
        )
        if notehead_id in result:
            raise ValueError(
                f"duplicate notehead_id {notehead_id} in {description}"
            )
        result[notehead_id] = payload
    return result


def _notehead_map(
    staves: Sequence[StaffGeometry],
    noteheads: Iterable[Notehead] | None,
) -> dict[int, dict[str, Any]]:
    if noteheads is None:
        rows: list[Notehead] = []
        for staff in staves:
            try:
                rows.extend(getattr(staff, "noteheads", []) or [])
            except TypeError as exc:
                raise TypeError(
                    f"staff {staff.staff_id} noteheads must be an iterable"
                ) from exc
        source_rows: Iterable[Notehead] = rows
    else:
        source_rows = noteheads
    result = _row_map(source_rows, "noteheads")
    return result or {}


def _accidental_parts(
    accidental_results: (
        AccidentalDetectionResult | Sequence[AccidentalAssociation] | None
    ),
    sounding: Iterable[PitchResult] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if accidental_results is None:
        return None, None

    if isinstance(accidental_results, AccidentalDetectionResult):
        detection = accidental_results
    else:
        if isinstance(accidental_results, AccidentalAssociation):
            rows = [accidental_results]
        else:
            try:
                rows = list(accidental_results)
            except TypeError as exc:
                raise TypeError(
                    "accidental_results must be an AccidentalDetectionResult "
                    "or an iterable of AccidentalAssociation"
                ) from exc
        for row in rows:
            if not isinstance(row, AccidentalAssociation):
                raise TypeError(
                    "accidental association entries must be "
                    "AccidentalAssociation instances"
                )
        detection = AccidentalDetectionResult(glyphs=[], associations=rows)

    payload = detection.to_dict()
    # Canonical order makes the file independent of the order in which the
    # caller supplied model rows. The content is still the model's own
    # ``to_dict()`` output.
    payload["glyphs"] = sorted(
        payload.get("glyphs", []),
        key=lambda glyph: (
            int(glyph.get("staff_id", 0)),
            tuple(glyph.get("bbox") or (0, 0, 0, 0)),
        ),
    )
    payload["associations"] = sorted(
        payload.get("associations", []),
        key=lambda association: int(association.get("notehead_id", 0)),
    )
    summary = accidental_summary(detection, sounding)
    return payload, summary


def _system_measure_count(system: SystemGeometry) -> int:
    try:
        return max(
            (len(staff.measures) for staff in system.staves),
            default=0,
        )
    except TypeError:
        return 0


def _sounding_pitch(
    pitch: Mapping[str, Any] | None,
    explicit_accidental: str | None,
) -> str | None:
    """Return the supplied sounding spelling only when it is trustworthy.

    ``PitchResult.pitch`` is the sounding string after
    ``apply_accidental_state``. If Phase 06 state was not applied but an
    explicit sharp/flat association exists, the sounding spelling cannot be
    produced without re-running Phase 06, so the exporter reports ``None``
    instead of guessing or applying the accidental twice.
    """
    if pitch is None or pitch.get("status") != "identified":
        return None
    state_applied = any(
        pitch.get(field) is not None
        for field in (
            "accidental_status",
            "effective_accidental",
            "natural_pitch",
            "natural_midi",
        )
    )
    if state_applied:
        return pitch.get("pitch")
    if explicit_accidental in (None, "", "natural", "\u266e"):
        return pitch.get("pitch")
    return None


def _note_rows(
    staves: Sequence[StaffGeometry],
    noteheads: Iterable[Notehead] | None,
    pitch_results: Iterable[PitchResult] | None,
    accidental_results: (
        AccidentalDetectionResult | Sequence[AccidentalAssociation] | None
    ),
    annotation_placements: Iterable[AnnotationPlacement] | None,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    notehead_map = _notehead_map(staves, noteheads)
    pitch_map = _row_map(pitch_results, "pitch_results")
    placement_map = _row_map(annotation_placements, "annotation_placements")

    accidental_payload, accidental_counts = _accidental_parts(
        accidental_results, pitch_results
    )
    association_map: dict[int, dict[str, Any]] = {}
    if accidental_payload is not None:
        for association in accidental_payload.get("associations", []):
            notehead_id = int(association["notehead_id"])
            if notehead_id in association_map:
                raise ValueError(
                    f"duplicate notehead_id {notehead_id} in "
                    "accidental associations"
                )
            association_map[notehead_id] = association

    note_ids = (
        set(notehead_map)
        | set(pitch_map or {})
        | set(placement_map or {})
    )

    rows: list[dict[str, Any]] = []
    for notehead_id in sorted(note_ids):
        head = notehead_map.get(notehead_id)
        pitch = (pitch_map or {}).get(notehead_id)
        placement = (placement_map or {}).get(notehead_id)
        association = association_map.get(notehead_id)

        if pitch is not None:
            status = pitch.get("status")
            if status is not None and status not in PITCH_STATUSES:
                raise ValueError(
                    f"pitch result {notehead_id} has unknown status {status!r}"
                )

        explicit = pitch.get("explicit_accidental") if pitch else None
        if explicit is None and association is not None:
            if association.get("status") == "associated":
                explicit = association.get("explicit_accidental")

        row: dict[str, Any] = {
            "notehead_id": int(notehead_id),
            "staff_id": (
                head.get("staff_id")
                if head is not None
                else (pitch.get("staff_id") if pitch is not None else None)
            ),
            "system_id": (
                head.get("system_id")
                if head is not None
                else (pitch.get("system_id") if pitch is not None else None)
            ),
            "measure_index": (
                head.get("measure_index")
                if head is not None
                else (pitch.get("measure_index") if pitch is not None else None)
            ),
            "center_x": (
                head.get("center_x")
                if head is not None
                else (pitch.get("center_x") if pitch is not None else None)
            ),
            "center_y": (
                head.get("center_y")
                if head is not None
                else (pitch.get("center_y") if pitch is not None else None)
            ),
            "bbox": (
                head.get("bbox") if head is not None else [None, None, None, None]
            ),
            "width": head.get("width") if head is not None else None,
            "height": head.get("height") if head is not None else None,
            "notehead_type": (
                head.get("notehead_type")
                if head is not None
                else (pitch.get("notehead_type") if pitch is not None else None)
            ),
            "confidence": head.get("confidence") if head is not None else None,
            "source": head.get("source") if head is not None else None,
            "evidence": head.get("evidence") if head is not None else None,
            "pitch_status": pitch.get("status") if pitch is not None else None,
            "step_index": (
                pitch.get("step_index") if pitch is not None else None
            ),
            "letter": pitch.get("step") if pitch is not None else None,
            "octave": pitch.get("octave") if pitch is not None else None,
            "pitch": pitch.get("pitch") if pitch is not None else None,
            "midi": pitch.get("midi") if pitch is not None else None,
            "accidental": (
                pitch.get("accidental") if pitch is not None else None
            ),
            "explicit_accidental": explicit,
            "effective_accidental": (
                pitch.get("effective_accidental")
                if pitch is not None
                else None
            ),
            "accidental_status": (
                pitch.get("accidental_status") if pitch is not None else None
            ),
            "accidental_confidence": (
                pitch.get("accidental_confidence")
                if pitch is not None
                else None
            ),
            "natural_pitch": (
                pitch.get("natural_pitch") if pitch is not None else None
            ),
            "natural_midi": (
                pitch.get("natural_midi") if pitch is not None else None
            ),
            "pitch_confidence": (
                pitch.get("confidence") if pitch is not None else None
            ),
            "vertical_error": (
                pitch.get("vertical_error") if pitch is not None else None
            ),
            "normalized_error": (
                pitch.get("normalized_error") if pitch is not None else None
            ),
            "clef": pitch.get("clef") if pitch is not None else None,
            "ledger_lines": (
                pitch.get("ledger_lines") if pitch is not None else None
            ),
            "status_detail": (
                pitch.get("status_detail") if pitch is not None else None
            ),
            "sounding_pitch": _sounding_pitch(pitch, explicit),
            "annotation": placement,
        }

        if placement is not None:
            status = placement.get("status")
            if status is not None and status not in (
                "placed",
                "displaced",
                "least_obstructive",
            ):
                raise ValueError(
                    f"annotation {notehead_id} has unknown status {status!r}"
                )
        rows.append(row)

    # Musical reading order is deterministic and does not depend on the order
    # in which the caller passed the phase outputs.
    rows.sort(
        key=lambda row: (
            float("inf") if row["system_id"] is None else float(row["system_id"]),
            float("inf") if row["staff_id"] is None else float(row["staff_id"]),
            (
                float("inf")
                if row["measure_index"] is None
                else float(row["measure_index"])
            ),
            (
                float("inf")
                if row["center_x"] is None
                else float(row["center_x"])
            ),
            (
                float("inf")
                if row["center_y"] is None
                else float(row["center_y"])
            ),
            int(row["notehead_id"]),
        )
    )
    return rows, accidental_payload, accidental_counts


# ---------------------------------------------------------------------------
# Document builder
# ---------------------------------------------------------------------------

def build_annotation_document(
    data: AnnotationExport | PageGeometry,
) -> dict[str, Any]:
    """Return the complete Phase 08 JSON document for one page.

    ``data`` is either a :class:`PageGeometry` (page-only export) or an
    :class:`AnnotationExport` carrying the Phase 04-07 outputs. The returned
    mapping contains only built-in Python/JSON values and is ready for
    :func:`json.dumps`.
    """
    if isinstance(data, PageGeometry):
        export = AnnotationExport(page=data)
    elif isinstance(data, AnnotationExport):
        export = data
    else:
        raise TypeError(
            "data must be a PageGeometry or AnnotationExport; "
            f"got {type(data).__name__}"
        )

    page = export.page
    systems, staves = _page_parts(page)

    # Materialize every optional phase output exactly once. A caller may pass
    # generators, and the same sequence is needed for both the note merge and
    # the summary counters.
    try:
        noteheads = (
            None if export.noteheads is None else list(export.noteheads)
        )
        pitch_results = (
            None
            if export.pitch_results is None
            else list(export.pitch_results)
        )
        annotation_placements = (
            None
            if export.annotation_placements is None
            else list(export.annotation_placements)
        )
    except TypeError as exc:
        raise TypeError(
            "noteheads, pitch_results and annotation_placements must be "
            "iterables or None"
        ) from exc
    accidental_results = export.accidental_results
    if accidental_results is not None and not isinstance(
        accidental_results, (AccidentalDetectionResult, AccidentalAssociation)
    ):
        try:
            accidental_results = list(accidental_results)
        except TypeError as exc:
            raise TypeError(
                "accidental_results must be an AccidentalDetectionResult, "
                "an AccidentalAssociation or an iterable of associations"
            ) from exc

    note_rows, accidental_payload, accidental_counts = _note_rows(
        staves,
        noteheads,
        pitch_results,
        accidental_results,
        annotation_placements,
    )

    system_rows: list[dict[str, Any]] = []
    for system in sorted(systems, key=lambda item: int(item.system_id)):
        staff_ids = sorted(int(staff.staff_id) for staff in system.staves)
        try:
            bbox = [int(value) for value in system.bbox]
        except ValueError:
            bbox = None
        system_rows.append(
            {
                "system_id": int(system.system_id),
                "bbox": bbox,
                "barline_x": [
                    round(float(value), 2) for value in system.barline_x
                ],
                "staff_ids": staff_ids,
                "staff_count": len(staff_ids),
                "measure_count": _system_measure_count(system),
            }
        )

    staff_rows: list[dict[str, Any]] = []
    for staff in sorted(
        staves, key=lambda item: (int(item.system_id), int(item.staff_id))
    ):
        row = _row_dict(staff, "staff")
        # The physical noteheads are exported once, in ``notes``. Repeating
        # them under every staff would duplicate the same records.
        row.pop("noteheads", None)
        row["measure_count"] = len(staff.measures)
        row["line_count"] = len(staff.line_y)
        staff_rows.append(row)

    pitch_summary = (
        None if pitch_results is None else pitch_result_summary(pitch_results)
    )
    annotation_counts = (
        None
        if annotation_placements is None
        else annotation_summary(annotation_placements)
    )
    type_counts = Counter(
        str(row["notehead_type"])
        for row in note_rows
        if row["notehead_type"] is not None
    )
    notehead_types = {"filled": 0, "hollow": 0}
    for name, count in type_counts.items():
        notehead_types[name] = count

    metadata = {
        "schema_version": JSON_SCHEMA_VERSION,
        "generator": "piano-note-detector/src/exporter.py",
        "source": str(export.source) if export.source is not None else None,
        "image": {
            "width": int(page.width),
            "height": int(page.height),
        },
        "staff_space": round(float(page.staff_space), 2),
        "coordinate_system": _COORDINATE_NOTE,
        "notehead_bbox_convention": _NOTEHEAD_BBOX_NOTE,
        "annotation_bbox_convention": _ANNOTATION_BBOX_NOTE,
    }

    summary = {
        "systems": len(systems),
        "staves": len(staves),
        "measures": sum(_system_measure_count(system) for system in systems),
        "noteheads": len(note_rows),
        "notehead_types": notehead_types,
        "identified_pitches": (
            pitch_summary["identified"] if pitch_summary is not None else None
        ),
        "unresolved_pitches": (
            pitch_summary["unresolved"] if pitch_summary is not None else None
        ),
        "pitch_status_counts": (
            pitch_summary["by_status"] if pitch_summary is not None else None
        ),
        "accidental_detection": accidental_counts,
        "annotations": annotation_counts,
    }

    document = {
        "metadata": metadata,
        "summary": summary,
        "systems": system_rows,
        "staves": staff_rows,
        "notes": note_rows,
        "accidentals": accidental_payload,
    }
    return _json_safe(document)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def _structured_document(data: Mapping[str, Any]) -> dict[str, Any]:
    required = ("metadata", "summary", "systems", "staves", "notes")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(
            "structured annotation document is missing: "
            + ", ".join(missing)
        )
    if not isinstance(data["metadata"], Mapping):
        raise TypeError("document.metadata must be a mapping")
    if not isinstance(data["summary"], Mapping):
        raise TypeError("document.summary must be a mapping")
    for key in ("systems", "staves", "notes"):
        if not isinstance(data[key], (list, tuple)):
            raise TypeError(f"document.{key} must be a list")
    schema_version = data["metadata"].get("schema_version")
    if schema_version != JSON_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {schema_version!r}; "
            f"expected {JSON_SCHEMA_VERSION}"
        )
    safe = _json_safe(data)
    return dict(safe)


def _write_document(
    document: Mapping[str, Any],
    output_path: str | Path,
    *,
    overwrite: bool,
) -> Path:
    try:
        path = Path(output_path)
    except TypeError as exc:
        raise TypeError("output_path must be a path-like value") from exc
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")
    if path.exists() and path.is_dir():
        raise IsADirectoryError(f"output path is a directory: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"annotation JSON already exists: {path}; "
            "pass overwrite=True to replace it"
        )

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(
            f"cannot create output directory for annotation JSON: "
            f"{path.parent}"
        ) from exc

    try:
        text = (
            json.dumps(
                document,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"annotation document is not serializable as JSON: {exc}"
        ) from exc

    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    except OSError as exc:
        raise OSError(f"cannot write annotation JSON: {path}") from exc
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
    return path


def export_annotation_json(
    data: AnnotationExport | PageGeometry | Mapping[str, Any],
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a validated annotation document as UTF-8 JSON.

    ``data`` may be an :class:`AnnotationExport`, a :class:`PageGeometry`, or
    an already-structured document mapping with the Phase 08 top-level keys
    (``metadata``, ``summary``, ``systems``, ``staves``, ``notes`` and
    optionally ``accidentals``).

    The file is written atomically in the output directory, uses
    ``ensure_ascii=False`` (so ``♯``/``♭``/``♮`` stay readable), is indented
    by two spaces and ends with a newline. Existing files are never replaced
    unless ``overwrite=True`` is passed explicitly.
    """
    if isinstance(data, Mapping):
        document = _structured_document(data)
    elif isinstance(data, (AnnotationExport, PageGeometry)):
        document = build_annotation_document(data)
    else:
        raise TypeError(
            "data must be an AnnotationExport, PageGeometry or structured "
            f"mapping; got {type(data).__name__}"
        )
    return _write_document(document, output_path, overwrite=overwrite)


def export_annotation_result(
    page: PageGeometry,
    noteheads: Iterable[Notehead] | None,
    pitch_results: Iterable[PitchResult] | None,
    accidental_results: (
        AccidentalDetectionResult | Sequence[AccidentalAssociation] | None
    ) = None,
    annotation_placements: Iterable[AnnotationPlacement] | None = None,
    output_path: str | Path = "output/notes.json",
    *,
    source: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Convenience wrapper around :func:`export_annotation_json`.

    This mirrors the Phase 04-07 output order used by the demo and tests. It
    does not run any detector; pass the results that already exist.
    """
    return export_annotation_json(
        AnnotationExport(
            page=page,
            noteheads=noteheads,
            pitch_results=pitch_results,
            accidental_results=accidental_results,
            annotation_placements=annotation_placements,
            source=source,
        ),
        output_path,
        overwrite=overwrite,
    )


# ---------------------------------------------------------------------------
# Demo: export the real sample through Phases 01-07.
# ---------------------------------------------------------------------------

def _sample_demo() -> int:  # pragma: no cover - exercised manually
    from .accidental_detector import apply_accidental_state, detect_accidentals
    from .annotator import plan_annotations
    from .clef_detector import detect_clefs
    from .image_processor import preprocess_image
    from .notehead_detector import detect_noteheads_debug
    from .pitch_detector import identify_pitches
    from .staff_detector import detect_staff_geometry

    root = Path(__file__).resolve().parents[1]
    source = root / "samples" / "score.png"
    preprocessed = preprocess_image(str(source))
    binary = preprocessed["binary"]

    page = detect_clefs(binary, detect_staff_geometry(binary))
    notehead_result = detect_noteheads_debug(binary, page)
    pitch_results = identify_pitches(notehead_result.noteheads, page.iter_staves())
    detection = detect_accidentals(
        binary, notehead_result.noteheads, list(page.iter_staves())
    )
    sounding = apply_accidental_state(pitch_results, detection.associations)
    placements = plan_annotations(
        preprocessed["original"],
        sounding,
        detection,
        staff_geometries=page,
        noteheads=notehead_result.noteheads,
    )
    source_label = source.relative_to(root).as_posix()

    output_path = export_annotation_result(
        page,
        notehead_result.noteheads,
        sounding,
        detection,
        placements,
        root / "output" / "notes.json",
        source=source_label,
        overwrite=True,
    )

    document = build_annotation_document(
        AnnotationExport(
            page=page,
            noteheads=notehead_result.noteheads,
            pitch_results=sounding,
            accidental_results=detection,
            annotation_placements=placements,
            source=source_label,
        )
    )
    summary = document["summary"]
    print(f"Source: {source}")
    print(f"Systems: {summary['systems']}, staves: {summary['staves']}")
    print(
        f"Measures: {summary['measures']}, notes: {summary['noteheads']}, "
        f"identified: {summary['identified_pitches']}, "
        f"unresolved: {summary['unresolved_pitches']}"
    )
    print(f"JSON: {output_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_sample_demo())
