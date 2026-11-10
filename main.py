"""Demo pipeline: preprocessing, staff geometry and clef identification.

Runs the completed phases on ``samples/score.png`` and reports the detected
structure in the terminal. Detection logic lives entirely in ``src/``; this
module only orchestrates the existing entry points and formats their output.

Usage::

    python main.py

Outputs:

- ``output/binary.png``            binarized page (inverted for viewing)
- ``output/debug/staff_geometry.png``
- ``output/debug/clefs.png``
- one Matplotlib figure with the preprocessing and detection overlays
"""

from __future__ import annotations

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
from src.staff_detector import (
    detect_staff_geometry,
    draw_staff_geometry,
    save_staff_geometry,
)

IMAGE_PATH = "samples/score.png"
BINARY_PATH = "output/binary.png"
STAFF_DEBUG_PATH = "output/debug/staff_geometry.png"
CLEF_DEBUG_PATH = "output/debug/clefs.png"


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
) -> None:
    """Show preprocessing and detection overlays in one figure."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 10))

    panels = [
        (axes[0, 0], _to_rgb(original), "Original", None),
        (axes[0, 1], grayscale, "Grayscale", "gray"),
        (axes[0, 2], binary, "Binary (Inverted)", "gray"),
        (axes[1, 0], _to_rgb(staff_drawing), "Staff Geometry", None),
        (axes[1, 1], _to_rgb(clef_drawing), "Clef Detection", None),
    ]

    for axis, image, title, cmap in panels:
        axis.imshow(image, cmap=cmap)
        axis.set_title(title)
        axis.axis("off")

    axes[1, 2].axis("off")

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

    print(f"Loaded: {IMAGE_PATH}")
    print(f"Binary saved: {BINARY_PATH}")
    print()

    print_page_summary(page)
    print_staff_details(page)
    print_clef_summary(page)

    staff_drawing = draw_staff_geometry(original, page)
    clef_drawing = draw_clefs(original, page, binary=binary)
    staff_path, clef_path = save_debug_visualizations(
        staff_drawing, clef_drawing
    )
    print(f"Staff overlay: {staff_path}")
    print(f"Clef overlay: {clef_path}")

    show_results(original, grayscale, binary, staff_drawing, clef_drawing)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
