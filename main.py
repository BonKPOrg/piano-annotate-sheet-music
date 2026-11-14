"""Demo pipeline: preprocessing, staff geometry, clefs, noteheads and pitches.

Runs the completed phases on ``samples/score.png`` and reports the detected
structure in the terminal. Detection logic lives entirely in ``src/``; this
module only orchestrates the existing entry points and formats their output.

Usage::

    python main.py

Outputs:

- ``output/binary.png``            binarized page (inverted for viewing)
- ``output/debug/staff_geometry.png``
- ``output/debug/clefs.png``
- ``output/debug/notehead_*.png``  seven Phase 04 debug images
- ``output/debug/pitches.png``     pitch labels + statuses (Phase 05)
- ``output/debug/pitches.json``    per-note pitch table + summary (Phase 05)
- ``output/debug/pitches_report.txt`` readable pitch report (Phase 05)
- ``output/clean/notehead_clean_*.png`` page/staff/system clean overlays
- one Matplotlib figure with the preprocessing and detection overlays
"""

from __future__ import annotations

from collections import Counter

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.clef_detector import (
    detect_clefs,
    draw_clefs,
    save_clef_visualization,
)
from src.image_processor import preprocess_image, save_binary_image
from src.models import PageGeometry
from src.notehead_detector import (
    NoteheadDetectionResult,
    detect_noteheads_debug,
    notehead_table,
    save_notehead_clean_set,
    save_notehead_debug,
)
from src.pitch_detector import (
    draw_pitch_labels,
    identify_pitches,
    pitch_result_summary,
    pitch_result_table,
    save_pitch_report,
    save_pitch_visualization,
)
from src.models import PitchResult
from src.staff_detector import (
    detect_staff_geometry,
    draw_staff_geometry,
    save_staff_geometry,
)

IMAGE_PATH = "samples/score.png"
BINARY_PATH = "output/binary.png"
STAFF_DEBUG_PATH = "output/debug/staff_geometry.png"
CLEF_DEBUG_PATH = "output/debug/clefs.png"
PITCH_DEBUG_PATH = "output/debug/pitches.png"
PITCH_REPORT_JSON = "output/debug/pitches.json"
PITCH_REPORT_TEXT = "output/debug/pitches_report.txt"
NOTEHEAD_DEBUG_DIR = "output/debug"
NOTEHEAD_CLEAN_DIR = "output/clean"


def _to_rgb(image: np.ndarray) -> np.ndarray:
    """Return an image suitable for Matplotlib without copying twice."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def print_page_summary(page: PageGeometry) -> None:
    """Print one block describing the whole page."""
    staves = list(page.iter_staves())
    line_count = sum(len(staff.line_y) for staff in staves)

    print(f"Page: {page.width}x{page.height} px, staff spacing u={page.staff_space:.2f} px")
    print(f"Systems: {len(page.systems)}, staves: {len(staves)}, staff lines: {line_count}")
    print()


def print_staff_details(page: PageGeometry) -> None:
    """Print index, line coordinates and clef metadata for every staff."""
    for staff in page.iter_staves():
        lines = ", ".join(f"{y:.1f}" for y in staff.line_y)
        confidence = (
            f"{staff.clef_confidence:.3f}"
            if staff.clef_confidence > 0.0
            else "n/a"
        )

        print(f"Staff {staff.staff_id} (system {staff.system_id}, {staff.position})")
        print(f"  line y: {lines}")
        print(f"  clef: {staff.clef or 'unresolved'}")
        print(f"  source: {staff.clef_source}")
        print(f"  conflict: {'yes' if staff.clef_conflict else 'no'}")
        print(f"  confidence: {confidence}")
        print()


def print_clef_summary(page: PageGeometry) -> None:
    """Print aggregate clef counts so regressions are obvious."""
    staves = list(page.iter_staves())
    counts = {"treble": 0, "bass": 0}
    for staff in staves:
        if staff.clef in counts:
            counts[staff.clef] += 1

    prior = sum(staff.clef_source == "prior" for staff in staves)
    unresolved = sum(staff.clef_source == "unresolved" for staff in staves)
    conflicts = sum(staff.clef_conflict for staff in staves)

    print(
        f"Clefs: {counts['treble']} treble, {counts['bass']} bass, "
        f"{prior} prior, {unresolved} unresolved, {conflicts} conflicts"
    )


def print_notehead_summary(
    page: PageGeometry,
    result: NoteheadDetectionResult,
) -> None:
    """Print per-staff filled/hollow counts plus coordinate/confidence samples."""
    noteheads = result.noteheads
    filled = sum(head.notehead_type == "filled" for head in noteheads)
    hollow = len(noteheads) - filled

    print(
        f"Noteheads: {len(noteheads)} "
        f"({filled} filled, {hollow} hollow)"
    )
    for staff in page.iter_staves():
        staff_filled = sum(
            head.notehead_type == "filled" for head in staff.noteheads
        )
        staff_hollow = len(staff.noteheads) - staff_filled
        print(
            f"  Staff {staff.staff_id}: {len(staff.noteheads)} heads "
            f"({staff_filled} filled, {staff_hollow} hollow)"
        )

    sources = Counter(head.source for head in noteheads)
    if sources:
        rendered = ", ".join(
            f"{name}={count}" for name, count in sorted(sources.items())
        )
        print(f"  sources: {rendered}")

    reasons = Counter(item.reason for item in result.rejected)
    if reasons:
        rendered = ", ".join(
            f"{name}={count}" for name, count in sorted(reasons.items())
        )
        print(f"  rejected: {rendered}")

    if noteheads:
        print("  samples:")
        for row in notehead_table(noteheads[:5]):
            evidence = row["evidence"]
            parts = ", ".join(
                f"{name}={evidence[name]:.2f}"
                for name in (
                    "template_score",
                    "component_score",
                    "contour_score",
                )
                if name in evidence
            )
            suffix = f" [{parts}]" if parts else ""
            print(
                f"    id={row['notehead_id']} staff={row['staff_id']} "
                f"measure={row['measure_index']} {row['notehead_type']} "
                f"at ({row['center_x']:.1f}, {row['center_y']:.1f}) "
                f"confidence={row['confidence']:.2f} "
                f"source={row['source']}{suffix}"
            )


def print_pitch_summary(results: list[PitchResult]) -> None:
    """Print status, clef/letter/octave and MIDI statistics."""
    summary = pitch_result_summary(results)
    print(
        f"Pitches: {summary['count']} candidates -> "
        f"{summary['identified']} identified, "
        f"{summary['unresolved']} unresolved, "
        f"{summary['unsupported_clef']} unsupported clef, "
        f"{summary['invalid_geometry']} invalid geometry"
    )
    if not results:
        return

    clefs = ", ".join(
        f"{name}={count}" for name, count in summary["by_clef"].items()
    )
    letters = ", ".join(
        f"{name}={count}" for name, count in summary["by_letter"].items()
    )
    print(f"  clefs: {clefs}")
    print(f"  letters: {letters}")
    print(
        f"  octaves: {summary['octave_min']}..{summary['octave_max']}, "
        f"MIDI: {summary['midi_min']}..{summary['midi_max']}, "
        f"{summary['ledger_notes']} ledger-line notes, "
        f"mean localisation confidence {summary['mean_confidence']:.3f}"
    )
    print(
        "  Pitches are natural letters only (no accidentals or key "
        "signatures; Phase 06)."
    )
    print("  samples:")
    for row in pitch_result_table(results[:10]):
        pitch = row["pitch"] or "-"
        print(
            f"    id={row['notehead_id']} staff={row['staff_id']} "
            f"system={row['system_id']} {pitch} midi={row['midi']} "
            f"status={row['status']} clef={row['clef']} at "
            f"({row['center_x']:.1f}, {row['center_y']:.1f}) "
            f"ledger={row['ledger_lines']}"
        )


def save_debug_visualizations(
    staff_drawing: np.ndarray,
    clef_drawing: np.ndarray,
) -> tuple[str, str]:
    """Save the staff-line and clef overlays; return their paths."""
    staff_path = save_staff_geometry(staff_drawing, STAFF_DEBUG_PATH)
    clef_path = save_clef_visualization(clef_drawing, CLEF_DEBUG_PATH)
    return str(staff_path), str(clef_path)


def show_results(
    original: np.ndarray,
    grayscale: np.ndarray,
    binary: np.ndarray,
    staff_drawing: np.ndarray,
    clef_drawing: np.ndarray,
    pitch_drawing: np.ndarray,
) -> None:
    """Show preprocessing and detection overlays in one figure."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))

    panels = [
        (axes[0, 0], _to_rgb(original), "Original", None),
        (axes[0, 1], grayscale, "Grayscale", "gray"),
        (axes[0, 2], binary, "Binary (Inverted)", "gray"),
        (axes[1, 0], _to_rgb(staff_drawing), "Staff Geometry", None),
        (axes[1, 1], _to_rgb(clef_drawing), "Clef Detection", None),
        (axes[1, 2], _to_rgb(pitch_drawing), "Pitches (Phase 05)", None),
    ]

    for axis, image, title, cmap in panels:
        axis.imshow(image, cmap=cmap)
        axis.set_title(title)
        axis.axis("off")

    plt.tight_layout()
    plt.show()


def main() -> int:
    result = preprocess_image(IMAGE_PATH)

    original = result["original"]
    grayscale = result["grayscale"]
    binary = result["binary"]

    save_binary_image(binary, BINARY_PATH)

    page = detect_staff_geometry(binary)
    detect_clefs(binary, page)
    notehead_result = detect_noteheads_debug(binary, page)
    pitch_results = identify_pitches(
        notehead_result.noteheads, page.iter_staves()
    )

    print(f"Loaded: {IMAGE_PATH}")
    print(f"Binary saved: {BINARY_PATH}")
    print()

    print_page_summary(page)
    print_staff_details(page)
    print_clef_summary(page)
    print_notehead_summary(page, notehead_result)
    print_pitch_summary(pitch_results)

    staff_drawing = draw_staff_geometry(original, page)
    clef_drawing = draw_clefs(original, page, binary=binary)
    pitch_drawing = draw_pitch_labels(
        original, notehead_result.noteheads, pitch_results
    )
    pitch_path = save_pitch_visualization(pitch_drawing, PITCH_DEBUG_PATH)
    pitch_reports = save_pitch_report(
        pitch_results, PITCH_REPORT_JSON, PITCH_REPORT_TEXT
    )
    staff_path, clef_path = save_debug_visualizations(
        staff_drawing, clef_drawing
    )
    notehead_paths = save_notehead_debug(
        notehead_result,
        original,
        page,
        output_dir=NOTEHEAD_DEBUG_DIR,
    )
    clean_paths = save_notehead_clean_set(
        original,
        page,
        output_dir=NOTEHEAD_CLEAN_DIR,
    )
    print(f"Staff overlay: {staff_path}")
    print(f"Clef overlay: {clef_path}")
    print(f"Pitch overlay: {pitch_path}")
    print(f"Pitch report (JSON): {pitch_reports['json']}")
    print(f"Pitch report (text): {pitch_reports['text']}")
    print("Notehead debug images:")
    for name, path in notehead_paths.items():
        print(f"  {name}: {path}")
    print("Clean notehead images:")
    for name, path in clean_paths.items():
        print(f"  {name}: {path}")

    show_results(
        original,
        grayscale,
        binary,
        staff_drawing,
        clef_drawing,
        pitch_drawing,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
