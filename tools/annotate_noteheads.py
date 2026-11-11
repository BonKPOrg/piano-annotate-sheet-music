"""Manual notehead annotation helper for Phase 04 ground truth.

This tool never calls the notehead detector. It uses only the original image
and the Phase 02 staff/system geometry, so the annotations it stores are
independent of the predictions they will later be compared against.

Subcommands::

    python tools/annotate_noteheads.py init
    python tools/annotate_noteheads.py preview
    python tools/annotate_noteheads.py annotate

``init`` writes an empty pending template, ``preview`` writes enlarged
reference images, and ``annotate`` opens an interactive Matplotlib window.
The annotation format and matching rules are documented in
``tests/ground_truth/README.md``.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_CONFIG, DetectionConfig
from src.image_processor import load_image, preprocess_image
from src.models import PageGeometry, StaffGeometry, SystemGeometry
from src.notehead_evaluation import (
    DEFAULT_COORDINATE_SYSTEM,
    GroundTruthNote,
    GroundTruthSet,
    load_ground_truth,
)
from src.staff_detector import detect_staff_geometry

DEFAULT_IMAGE = PROJECT_ROOT / "samples" / "score.png"
DEFAULT_ANNOTATIONS = (
    PROJECT_ROOT / "tests" / "ground_truth" / "score_systems_1_2.json"
)
DEFAULT_PREVIEW_DIR = PROJECT_ROOT / "output" / "annotation"

_SCOPE_COLOURS = [
    (40, 170, 40),    # green
    (220, 120, 20),   # blue
    (0, 140, 255),    # orange
    (180, 40, 180),   # purple
]
_REFERENCE_COLOUR = (160, 160, 160)


# ---------------------------------------------------------------------------
# Geometry helpers (Phase 02 only; no notehead detector)
# ---------------------------------------------------------------------------

def load_page(image_path: str | Path) -> tuple[np.ndarray, PageGeometry]:
    """Load the original BGR image and its Phase 02 page geometry."""
    source = Path(image_path)
    image = load_image(str(source))
    binary = preprocess_image(str(source))["binary"]
    page = detect_staff_geometry(binary)
    return image, page


def scoped_staves(
    page: PageGeometry, scope_systems: tuple[int, ...] | list[int]
) -> list[StaffGeometry]:
    """Return the staves belonging to the requested systems."""
    scope = {int(value) for value in scope_systems}
    staves = [
        staff
        for system in page.systems
        if system.system_id in scope
        for staff in system.staves
    ]
    if not staves:
        raise ValueError(
            f"scope_systems {sorted(scope)} match no system in this page; "
            f"available systems: {[s.system_id for s in page.systems]}"
        )
    missing = sorted(scope - {system.system_id for system in page.systems})
    if missing:
        raise ValueError(
            f"scope_systems contains unknown system ids {missing}; "
            f"available systems: {[s.system_id for s in page.systems]}"
        )
    return sorted(staves, key=lambda staff: staff.staff_id)


def _body_distance(y: float, staff: StaffGeometry) -> float:
    if float(staff.top) <= y <= float(staff.bottom):
        return 0.0
    return min(abs(y - float(staff.top)), abs(y - float(staff.bottom)))


def _lattice_error(y: float, staff: StaffGeometry) -> float:
    step = float(staff.staff_space) / 2.0
    if step <= 0.0:
        return float("inf")
    index = round((y - float(staff.top)) / step)
    return abs(float(y) - (float(staff.top) + index * step))


def assign_staff(
    y: float,
    staves: list[StaffGeometry],
    config: DetectionConfig = DEFAULT_CONFIG,
) -> StaffGeometry:
    """Assign a click to a staff using only geometric gates.

    This mirrors the detector's ownership rule (nearest staff body, then
    lattice error, then staff id) without reading any prediction. If the click
    falls outside every gate, the nearest staff body is used so ledger notes can
    still be annotated; the user can delete and re-add a misplaced note.
    """
    best_staff: StaffGeometry | None = None
    best_key: tuple[float, float, int] | None = None
    for staff in staves:
        staff_u = float(staff.staff_space)
        distance = _body_distance(float(y), staff)
        lattice = _lattice_error(float(y), staff)
        if distance > config.notehead_max_band_distance_u * staff_u:
            continue
        if lattice > config.notehead_lattice_tolerance_u * staff_u:
            continue
        key = (distance, lattice, int(staff.staff_id))
        if best_key is None or key < best_key:
            best_key = key
            best_staff = staff
    if best_staff is not None:
        return best_staff
    return min(
        staves,
        key=lambda staff: (_body_distance(float(y), staff), staff.staff_id),
    )


# ---------------------------------------------------------------------------
# Reference rendering
# ---------------------------------------------------------------------------

def _dashed_line(
    canvas: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    colour: tuple[int, int, int],
    dash: int = 4,
    gap: int = 3,
    thickness: int = 1,
) -> None:
    x1, y1 = start
    x2, y2 = end
    length = max(abs(x2 - x1), abs(y2 - y1))
    if length == 0:
        return
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    position = 0.0
    while position < length:
        segment_end = min(position + dash, length)
        p1 = (int(round(x1 + dx * position)), int(round(y1 + dy * position)))
        p2 = (int(round(x1 + dx * segment_end)), int(round(y1 + dy * segment_end)))
        cv2.line(canvas, p1, p2, colour, thickness, cv2.LINE_AA)
        position += dash + gap


def _draw_dashed_rect(
    canvas: np.ndarray,
    box: tuple[int, int, int, int],
    colour: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    left, top, right, bottom = box
    _dashed_line(canvas, (left, top), (right, top), colour, thickness=thickness)
    _dashed_line(canvas, (left, bottom), (right, bottom), colour, thickness=thickness)
    _dashed_line(canvas, (left, top), (left, bottom), colour, thickness=thickness)
    _dashed_line(canvas, (right, top), (right, bottom), colour, thickness=thickness)


def _scope_colour(scope_systems: list[int], system_id: int):
    if system_id not in scope_systems:
        return _REFERENCE_COLOUR
    index = scope_systems.index(system_id) % len(_SCOPE_COLOURS)
    return _SCOPE_COLOURS[index]


def draw_reference(
    image: np.ndarray,
    page: PageGeometry,
    scope_systems: list[int],
) -> np.ndarray:
    """Draw Phase 02 system/staff boundaries on a copy of the original."""
    canvas = image.copy()
    for system in page.systems:
        in_scope = system.system_id in scope_systems
        colour = _scope_colour(scope_systems, system.system_id)
        thickness = 2 if in_scope else 1
        left, top, right, bottom = system.bbox
        cv2.rectangle(canvas, (left, top), (right, bottom), colour, thickness)
        label = f"S{system.system_id}" + ("" if in_scope else " (out of scope)")
        cv2.putText(
            canvas,
            label,
            (max(2, left + 3), max(12, top - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45 if in_scope else 0.35,
            colour,
            1,
            cv2.LINE_AA,
        )
        for staff in system.staves:
            staff_u = float(staff.staff_space)
            cv2.rectangle(
                canvas,
                (staff.left, int(round(staff.top))),
                (staff.right, int(round(staff.bottom))),
                colour,
                1,
            )
            for line_y in staff.line_y:
                cv2.line(
                    canvas,
                    (staff.left, int(round(line_y))),
                    (staff.right, int(round(line_y))),
                    colour,
                    1,
                    cv2.LINE_AA,
                )
            band_box = (
                staff.left,
                int(round(staff.top - DEFAULT_CONFIG.notehead_band_margin_u * staff_u)),
                staff.right,
                int(round(staff.bottom + DEFAULT_CONFIG.notehead_band_margin_u * staff_u)),
            )
            _draw_dashed_rect(canvas, band_box, colour, 1)
            cv2.putText(
                canvas,
                f"staff {staff.staff_id} ({staff.position})",
                (staff.left + 3, int(round(staff.bottom)) + 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                colour,
                1,
                cv2.LINE_AA,
            )
    cv2.putText(
        canvas,
        "Phase 02 reference: system boxes, staff lines and +/-4u bands; "
        "coordinates are original-page pixels",
        (5, canvas.shape[0] - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _crop_system(
    image: np.ndarray,
    system: SystemGeometry,
    scale: int,
    grid_px: int = 20,
) -> np.ndarray:
    left, top, right, bottom = system.bbox
    staff_u = max(float(staff.staff_space) for staff in system.staves)
    margin = int(round(max(8.0, 3.0 * staff_u)))
    x1 = max(0, left - margin)
    y1 = max(0, top - margin * 2)
    x2 = min(image.shape[1] - 1, right + margin)
    y2 = min(image.shape[0] - 1, bottom + margin)
    crop = image[y1:y2 + 1, x1:x2 + 1].copy()
    enlarged = cv2.resize(
        crop,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )

    # Pixel grid with coordinates, drawn after scaling to stay thin.
    overlay = enlarged.copy()
    for local_x in range(0, crop.shape[1], grid_px):
        gx = local_x * scale
        cv2.line(overlay, (gx, 0), (gx, enlarged.shape[0] - 1), (215, 215, 215), 1)
        if local_x % (grid_px * 2) == 0:
            cv2.putText(
                overlay,
                str(x1 + local_x),
                (gx + 1, 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (110, 110, 110),
                1,
                cv2.LINE_AA,
            )
    for local_y in range(0, crop.shape[0], grid_px):
        gy = local_y * scale
        cv2.line(overlay, (0, gy), (enlarged.shape[1] - 1, gy), (215, 215, 215), 1)
        if local_y % (grid_px * 2) == 0:
            cv2.putText(
                overlay,
                str(y1 + local_y),
                (1, max(11, gy - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (110, 110, 110),
                1,
                cv2.LINE_AA,
            )
    enlarged = cv2.addWeighted(overlay, 0.55, enlarged, 0.45, 0.0)

    colour = _scope_colour([system.system_id], system.system_id)
    for staff in system.staves:
        for line_y in staff.line_y:
            py = int(round((line_y - y1) * scale))
            cv2.line(
                enlarged,
                (0, py),
                (enlarged.shape[1] - 1, py),
                colour,
                1,
                cv2.LINE_AA,
            )
        band_top = int(round(
            (staff.top - DEFAULT_CONFIG.notehead_band_margin_u * staff.staff_space - y1)
            * scale
        ))
        band_bottom = int(round(
            (staff.bottom + DEFAULT_CONFIG.notehead_band_margin_u * staff.staff_space - y1)
            * scale
        ))
        _draw_dashed_line_horizontal(enlarged, band_top, colour)
        _draw_dashed_line_horizontal(enlarged, band_bottom, colour)
        cv2.putText(
            enlarged,
            f"S{system.system_id} staff {staff.staff_id} ({staff.position})",
            (5, max(14, band_top - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            colour,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        enlarged,
        f"System {system.system_id} enlarged {scale}x; grid = original-page pixels",
        (5, enlarged.shape[0] - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    return enlarged


def _draw_dashed_line_horizontal(
    canvas: np.ndarray,
    y: int,
    colour: tuple[int, int, int],
) -> None:
    if not 0 <= y < canvas.shape[0]:
        return
    _dashed_line(canvas, (0, y), (canvas.shape[1] - 1, y), colour, 8, 5, 1)


def write_preview(
    image_path: str | Path,
    output_dir: str | Path,
    scope_systems: list[int],
    scale: int = 4,
) -> dict[str, Path]:
    """Write full-page and per-system reference images."""
    image, page = load_page(image_path)
    staves = scoped_staves(page, scope_systems)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    full = draw_reference(image, page, scope_systems)
    full_path = destination / "annotation_reference.png"
    cv2.imwrite(str(full_path), full)
    paths["full"] = full_path

    for system in page.systems:
        if system.system_id not in scope_systems:
            continue
        crop = _crop_system(image, system, scale=scale)
        system_path = destination / f"annotation_system_{system.system_id:02d}.png"
        cv2.imwrite(str(system_path), crop)
        paths[f"system_{system.system_id}"] = system_path

    lines = [
        "Manual notehead annotation reference",
        f"Image: {Path(image_path)}",
        f"Scope systems: {scope_systems}",
        f"Scoped staff IDs: {[staff.staff_id for staff in staves]}",
        "",
        "Workflow:",
        "  python tools/annotate_noteheads.py annotate",
        "  left click = add, right click = delete nearest, f/h = type,",
        "  u = undo, s = save draft, c = mark complete, 1/2 = focus system",
        "",
        "Reference coordinates are original-page pixels with the origin at",
        "the top-left. Annotation files must never be generated from",
        "detector predictions.",
    ]
    readme_path = destination / "README.txt"
    readme_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths["readme"] = readme_path
    return paths


# ---------------------------------------------------------------------------
# Interactive annotation
# ---------------------------------------------------------------------------

class _AnnotationSession:
    """Matplotlib session for click-based notehead annotation."""

    def __init__(
        self,
        image: np.ndarray,
        page: PageGeometry,
        annotations_path: Path,
        scope_systems: list[int],
        annotator: str | None = None,
        focus_system: int = 1,
        image_path: str | Path | None = None,
    ) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        self._plt = plt
        self._Rectangle = Rectangle
        self.image = image
        self.page = page
        self.path = Path(annotations_path)
        self.scope_systems = sorted(int(value) for value in scope_systems)
        self.staves = scoped_staves(page, self.scope_systems)
        self.annotator = annotator
        self.current_type = "filled"
        self.dirty = False
        self._closing = False

        self.gt = (
            load_ground_truth(self.path)
            if self.path.exists()
            else GroundTruthSet(
                image=str(image_path) if image_path is not None else "",
                image_width=int(image.shape[1]),
                image_height=int(image.shape[0]),
                notes=[],
                scope_systems=tuple(self.scope_systems),
                status="pending_manual_annotation",
                coordinate_system=DEFAULT_COORDINATE_SYSTEM,
            )
        )
        if self.gt.image_width is not None and self.gt.image_width != image.shape[1]:
            raise ValueError(
                f"annotation image_width {self.gt.image_width} does not "
                f"match the loaded image width {image.shape[1]}"
            )
        if self.gt.image_height is not None and self.gt.image_height != image.shape[0]:
            raise ValueError(
                f"annotation image_height {self.gt.image_height} does not "
                f"match the loaded image height {image.shape[0]}"
            )
        self.notes = list(self.gt.notes)

        self.fig, self.ax = plt.subplots(figsize=(13, 10))
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("close_event", self._on_close)
        self._draw_reference()
        self._annotation_artists = self._create_annotation_artists()
        self._refresh_annotations()
        self.focus_system(focus_system)

    # -- drawing ---------------------------------------------------------
    def _draw_reference(self) -> None:
        ax = self.ax
        ax.imshow(
            cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB),
            interpolation="nearest",
        )
        for system in self.page.systems:
            in_scope = system.system_id in self.scope_systems
            colour = self._matplotlib_colour(
                _scope_colour(self.scope_systems, system.system_id)
            )
            left, top, right, bottom = system.bbox
            ax.add_patch(
                self._Rectangle(
                    (left, top),
                    right - left,
                    bottom - top,
                    fill=False,
                    edgecolor=colour,
                    linewidth=1.4 if in_scope else 0.6,
                    alpha=0.9 if in_scope else 0.35,
                )
            )
            for staff in system.staves:
                staff_u = float(staff.staff_space)
                ax.hlines(
                    staff.line_y,
                    staff.left,
                    staff.right,
                    colors=colour,
                    linewidths=0.7,
                    alpha=0.75 if in_scope else 0.3,
                )
                ax.hlines(
                    [
                        staff.top - DEFAULT_CONFIG.notehead_band_margin_u * staff_u,
                        staff.bottom + DEFAULT_CONFIG.notehead_band_margin_u * staff_u,
                    ],
                    staff.left,
                    staff.right,
                    colors=colour,
                    linewidths=0.5,
                    linestyles="dashed",
                    alpha=0.55 if in_scope else 0.2,
                )
                if in_scope:
                    ax.text(
                        staff.left + 2,
                        staff.bottom + 7,
                        f"S{system.system_id} staff {staff.staff_id} "
                        f"({staff.position})",
                        fontsize=6,
                        color=colour,
                        alpha=0.9,
                    )
        ax.set_aspect("equal")
        ax.set_xlim(-10, self.image.shape[1] + 10)
        ax.set_ylim(self.image.shape[0] + 10, -10)

    def _create_annotation_artists(self):
        filled = self.ax.scatter(
            [], [], s=24, facecolors="none", edgecolors="#e00000",
            linewidths=0.8, marker="o", zorder=5,
        )
        hollow = self.ax.scatter(
            [], [], s=28, facecolors="none", edgecolors="#0060ff",
            linewidths=0.9, marker="o", zorder=6,
        )
        return {"filled": filled, "hollow": hollow}

    def _refresh_annotations(self) -> None:
        for note_type, artist in self._annotation_artists.items():
            points = [
                (note.center_x, note.center_y)
                for note in self.notes
                if note.notehead_type == note_type
            ]
            artist.set_offsets(
                np.array(points, dtype=float) if points else np.empty((0, 2))
            )
        self._update_title()
        self.fig.canvas.draw_idle()

    def _update_title(self) -> None:
        marker = " *" if self.dirty else ""
        self.ax.set_title(
            f"Manual notehead annotation | scope systems {self.scope_systems} | "
            f"type={self.current_type} | notes={len(self.notes)} | "
            f"status={self.gt.status}{marker}\n"
            "left click add | right click delete nearest | f/h type | u undo | "
            "s save draft | c complete | 0/1/2 focus | wheel zoom | arrows pan",
            fontsize=7.5,
        )

    @staticmethod
    def _matplotlib_colour(bgr: tuple[int, int, int]) -> tuple[float, float, float]:
        blue, green, red = bgr
        return red / 255.0, green / 255.0, blue / 255.0

    # -- view ------------------------------------------------------------
    def focus_system(self, system_id: int) -> None:
        if system_id == 0:
            self.ax.set_xlim(-10, self.image.shape[1] + 10)
            self.ax.set_ylim(self.image.shape[0] + 10, -10)
        else:
            candidates = [
                system for system in self.page.systems
                if system.system_id == system_id
            ]
            if not candidates:
                print(f"System {system_id} is not present on this page.")
                return
            left, top, right, bottom = candidates[0].bbox
            margin = max(18.0, 4.0 * max(
                float(staff.staff_space) for staff in candidates[0].staves
            ))
            self.ax.set_xlim(left - margin, right + margin)
            self.ax.set_ylim(bottom + margin, top - margin)
        self.fig.canvas.draw_idle()

    # -- events ----------------------------------------------------------
    def _on_click(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        if event.button == 1:
            self._add_note(float(event.xdata), float(event.ydata))
        elif event.button == 3:
            self._delete_nearest(float(event.xdata), float(event.ydata))

    def _on_scroll(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        factor = 0.8 if event.button == "up" else 1.25
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        cx, cy = float(event.xdata), float(event.ydata)
        self.ax.set_xlim(cx + (x0 - cx) * factor, cx + (x1 - cx) * factor)
        self.ax.set_ylim(cy + (y0 - cy) * factor, cy + (y1 - cy) * factor)
        self.fig.canvas.draw_idle()

    def _on_key(self, event) -> None:
        key = event.key or ""
        if key == "f":
            self.current_type = "filled"
        elif key == "h":
            self.current_type = "hollow"
        elif key in {"u", "ctrl+z"}:
            self._undo()
        elif key == "s":
            self.save(mark_complete=False)
        elif key == "c":
            self.save(mark_complete=True)
        elif key == "0":
            self.focus_system(0)
        elif key in {"1", "2"}:
            self.focus_system(int(key))
        elif key in {"+", "="}:
            self._zoom(0.8)
        elif key == "-":
            self._zoom(1.25)
        elif key == "left":
            self._pan(-0.08, 0.0)
        elif key == "right":
            self._pan(0.08, 0.0)
        elif key == "up":
            self._pan(0.0, -0.08)
        elif key == "down":
            self._pan(0.0, 0.08)
        elif key == "q":
            if self.dirty:
                self.save(mark_complete=False)
            self._closing = True
            self._plt.close(self.fig)
            return
        self._update_title()
        self.fig.canvas.draw_idle()

    def _zoom(self, factor: float) -> None:
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        self.ax.set_xlim(cx + (x0 - cx) * factor, cx + (x1 - cx) * factor)
        self.ax.set_ylim(cy + (y0 - cy) * factor, cy + (y1 - cy) * factor)

    def _pan(self, fraction_x: float, fraction_y: float) -> None:
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        shift_x = (x1 - x0) * fraction_x
        shift_y = (y1 - y0) * fraction_y
        self.ax.set_xlim(x0 + shift_x, x1 + shift_x)
        self.ax.set_ylim(y0 + shift_y, y1 + shift_y)

    # -- edits -----------------------------------------------------------
    def _add_note(self, x: float, y: float) -> None:
        staff = assign_staff(y, self.staves)
        x = round(x * 2.0) / 2.0
        y = round(y * 2.0) / 2.0
        for note in self.notes:
            if (
                note.staff_id == staff.staff_id
                and abs(note.center_x - x) <= 1.5
                and abs(note.center_y - y) <= 1.5
            ):
                print(
                    f"Already annotated at ({x:.1f}, {y:.1f}) on staff "
                    f"{staff.staff_id}; skipped."
                )
                return
        if not (0.0 <= x < self.image.shape[1] and 0.0 <= y < self.image.shape[0]):
            print("Click is outside the image; ignored.")
            return
        self.notes.append(
            GroundTruthNote(
                system_id=staff.system_id,
                staff_id=staff.staff_id,
                center_x=x,
                center_y=y,
                notehead_type=self.current_type,
            )
        )
        if self.gt.status == "complete":
            self.gt.status = "draft"
            print("Edited a completed set; status is now draft. Press c when done.")
        self.dirty = True
        self._refresh_annotations()

    def _delete_nearest(self, x: float, y: float) -> None:
        if not self.notes:
            return
        radius = max(6.0, 1.5 * float(self.page.staff_space))
        distances = [
            (float(np.hypot(note.center_x - x, note.center_y - y)), index)
            for index, note in enumerate(self.notes)
        ]
        distance, index = min(distances)
        if distance > radius:
            return
        removed = self.notes.pop(index)
        print(
            f"Deleted {removed.notehead_type} note at "
            f"({removed.center_x:.1f}, {removed.center_y:.1f}) on staff "
            f"{removed.staff_id}."
        )
        if self.gt.status == "complete":
            self.gt.status = "draft"
        self.dirty = True
        self._refresh_annotations()

    def _undo(self) -> None:
        if not self.notes:
            print("Nothing to undo.")
            return
        removed = self.notes.pop()
        print(
            f"Undo: removed {removed.notehead_type} note at "
            f"({removed.center_x:.1f}, {removed.center_y:.1f})."
        )
        if self.gt.status == "complete":
            self.gt.status = "draft"
        self.dirty = True
        self._refresh_annotations()

    # -- persistence -----------------------------------------------------
    def _sorted_notes(self) -> list[GroundTruthNote]:
        return sorted(
            self.notes,
            key=lambda note: (
                note.system_id,
                note.staff_id,
                note.center_x,
                note.center_y,
            ),
        )

    def save(self, mark_complete: bool) -> bool:
        notes = self._sorted_notes()
        if mark_complete:
            if not notes:
                print("Cannot mark complete: the annotation set is empty.")
                return False
            missing = [
                staff.staff_id
                for staff in self.staves
                if not any(note.staff_id == staff.staff_id for note in notes)
            ]
            if missing:
                print(
                    "Cannot mark complete: no annotation on scoped staff "
                    f"{missing}. Annotate both staves of every scoped system "
                    "or save a draft with s."
                )
                return False
            status = "complete"
        elif self.gt.status == "complete" and not self.dirty:
            status = "complete"
        elif notes:
            status = "draft"
        else:
            status = "pending_manual_annotation"

        self.gt.notes = notes
        self.gt.status = status
        if self.annotator:
            self.gt.annotator = self.annotator
        self.gt.annotated_at = datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
        self.gt.save(self.path)
        self.dirty = False
        print(
            f"Saved {len(notes)} annotations as {status}: {self.path} "
            f"({self._counts_text(notes)})"
        )
        self._update_title()
        self.fig.canvas.draw_idle()
        return True

    @staticmethod
    def _counts_text(notes: list[GroundTruthNote]) -> str:
        filled = sum(note.notehead_type == "filled" for note in notes)
        hollow = sum(note.notehead_type == "hollow" for note in notes)
        return f"{filled} filled, {hollow} hollow"

    def _on_close(self, _event) -> None:
        if self._closing:
            return
        if self.dirty:
            self.save(mark_complete=False)

    def run(self) -> None:
        self._plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _default_scope() -> list[int]:
    return [1, 2]


def _validate_scope(scope: list[int]) -> list[int]:
    cleaned = sorted({int(value) for value in scope})
    if not cleaned or any(value < 1 for value in cleaned):
        raise ValueError("scope systems must be positive integers")
    return cleaned


def command_init(args: argparse.Namespace) -> int:
    image_path = Path(args.image)
    destination = Path(args.annotations)
    scope = _validate_scope(args.scope)
    if destination.exists() and not args.force:
        raise FileExistsError(
            f"{destination} already exists; refusing to overwrite manual "
            "annotations. Pass --force only if you intend to discard them."
        )
    image, page = load_page(image_path)
    scoped_staves(page, scope)
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
    ground_truth = GroundTruthSet(
        image=str(image_path),
        image_width=int(image.shape[1]),
        image_height=int(image.shape[0]),
        notes=[],
        scope_systems=tuple(scope),
        status="pending_manual_annotation",
        coordinate_system=DEFAULT_COORDINATE_SYSTEM,
    )
    ground_truth.save(destination)
    print(f"Created pending annotation template: {destination}")
    print(f"Scope systems: {scope}; image: {image_path}")
    print("No annotations were created. Fill them manually before evaluation.")
    return 0


def command_preview(args: argparse.Namespace) -> int:
    scope = _validate_scope(args.scope)
    paths = write_preview(
        image_path=args.image,
        output_dir=args.output_dir,
        scope_systems=scope,
        scale=args.scale,
    )
    print("Reference images written:")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    return 0


def command_annotate(args: argparse.Namespace) -> int:
    image_path = Path(args.image)
    annotations_path = Path(args.annotations)
    scope = _validate_scope(args.scope)

    if not annotations_path.exists():
        image, page = load_page(image_path)
        scoped_staves(page, scope)
        annotations_path.parent.mkdir(parents=True, exist_ok=True)
        GroundTruthSet(
            image=str(image_path),
            image_width=int(image.shape[1]),
            image_height=int(image.shape[0]),
            notes=[],
            scope_systems=tuple(scope),
            status="pending_manual_annotation",
            coordinate_system=DEFAULT_COORDINATE_SYSTEM,
        ).save(annotations_path)
        print(f"No annotation file found; created pending template: "
              f"{annotations_path}")
    else:
        existing = load_ground_truth(annotations_path)
        if existing.scope_systems and tuple(scope) != existing.scope_systems:
            raise ValueError(
                f"scope argument {scope} disagrees with the annotation file "
                f"scope {list(existing.scope_systems)}; use the file's scope "
                "or start a new file."
            )
        scope = list(existing.scope_systems) or scope

    image, page = load_page(image_path)
    session = _AnnotationSession(
        image=image,
        page=page,
        annotations_path=annotations_path,
        scope_systems=scope,
        annotator=args.annotator,
        focus_system=args.focus_system,
        image_path=image_path,
    )
    print(
        "Annotation window opened. Left click adds, right click deletes, "
        "f/h selects type, s saves draft, c marks complete."
    )
    session.run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create, preview and edit manual notehead annotations without "
            "using detector predictions."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--image",
            default=str(DEFAULT_IMAGE),
            help=f"original score image (default: {DEFAULT_IMAGE})",
        )
        subparser.add_argument(
            "--annotations",
            default=str(DEFAULT_ANNOTATIONS),
            help=f"annotation JSON path (default: {DEFAULT_ANNOTATIONS})",
        )
        subparser.add_argument(
            "--scope",
            nargs="+",
            type=int,
            default=_default_scope(),
            help="staff-system IDs to annotate (default: 1 2)",
        )

    init_parser = subparsers.add_parser(
        "init", help="write an empty pending annotation template"
    )
    add_common(init_parser)
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing annotation file (destructive)",
    )
    init_parser.set_defaults(handler=command_init)

    preview_parser = subparsers.add_parser(
        "preview", help="write reference images with staff/system boundaries"
    )
    add_common(preview_parser)
    preview_parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_PREVIEW_DIR),
        help=f"reference image directory (default: {DEFAULT_PREVIEW_DIR})",
    )
    preview_parser.add_argument(
        "--scale",
        type=int,
        default=4,
        help="enlargement factor for per-system images (default: 4)",
    )
    preview_parser.set_defaults(handler=command_preview)

    annotate_parser = subparsers.add_parser(
        "annotate", help="open the interactive annotation window"
    )
    add_common(annotate_parser)
    annotate_parser.add_argument(
        "--annotator",
        default=None,
        help="optional human identifier stored in the JSON",
    )
    annotate_parser.add_argument(
        "--focus-system",
        type=int,
        default=1,
        help="initial system view; 0 fits the whole page (default: 1)",
    )
    annotate_parser.set_defaults(handler=command_annotate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
