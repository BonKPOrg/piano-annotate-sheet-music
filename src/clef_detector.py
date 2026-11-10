"""Clef identification (Phase 03).

Stage: ``(binary image, PageGeometry) -> PageGeometry`` with clef metadata.

Pipeline per staff:

1. Take a narrow region at the staff start (the clef sits before the time
   signature and after the brace).
2. Remove the five staff-line rows (measured by row ink coverage) and
   reconnect the glyph with a small vertical closing.
3. Extract connected components and keep glyph-sized ones.
4. Select the leftmost candidate that starts inside the clef zone.
5. Normalize the glyph to a fixed canvas and compare it with a G-clef and
   an F-clef template using normalized cross-correlation.
6. Accept the best match only when it beats the runner-up by a margin;
   otherwise fall back to the piano prior and flag the staff.

The piano prior (upper = treble, lower = bass) is never trusted over a
confident template match: a mismatch sets ``StaffGeometry.clef_conflict``.

Run the demo with::

    python -m src.clef_detector samples/score.png output/debug/clefs.png
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

try:  # package import (tests, pipeline)
    from .config import DEFAULT_CONFIG, DetectionConfig
    from .models import PageGeometry, StaffGeometry
except ImportError:  # pragma: no cover - direct script execution
    from config import DEFAULT_CONFIG, DetectionConfig  # type: ignore
    from models import PageGeometry, StaffGeometry  # type: ignore

__all__ = [
    "ClefCandidate",
    "ClefDecision",
    "clef_search_region",
    "extract_clef_region",
    "remove_staff_lines",
    "find_clef_candidates",
    "select_clef_candidate",
    "attach_clef_dots",
    "normalize_glyph",
    "match_clef_template",
    "classify_clef",
    "load_clef_templates",
    "detect_clefs",
    "clef_table",
    "draw_clefs",
    "save_clef_visualization",
]

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_TEMPLATE_FILES = {
    "treble": "clef_treble.png",
    "bass": "clef_bass.png",
}

_CLEF_COLOURS = {
    "treble": (0, 160, 0),
    "bass": (255, 0, 0),
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ClefCandidate:
    """A connected component that could be a clef.

    Coordinates are relative to the search region, not the page.
    """

    x: int
    y: int
    width: int
    height: int
    area: int
    glyph: np.ndarray  # binary mask crop, ink = 255
    label: int = 0  # connected-component label inside the cleaned region

    @property
    def x_end(self) -> int:
        return self.x + self.width - 1

    @property
    def y_end(self) -> int:
        return self.y + self.height - 1


@dataclass
class ClefDecision:
    """Result of classifying one candidate glyph."""

    clef: str | None
    confidence: float
    source: str  # "template", "prior" or "unresolved"
    conflict: bool = False
    scores: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_binary(binary: np.ndarray) -> None:
    if not isinstance(binary, np.ndarray):
        raise TypeError("binary image must be a numpy array")
    if binary.size == 0:
        raise ValueError("binary image is empty")
    if binary.ndim != 2:
        raise ValueError(
            f"binary image must be single-channel, got shape {binary.shape}"
        )


# ---------------------------------------------------------------------------
# 03.1 Search region and staff-line removal
# ---------------------------------------------------------------------------

def clef_search_region(
    staff: StaffGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> tuple[int, int, int, int]:
    """Return the clef search box ``(x1, y1, x2, y2)`` for one staff.

    The box may extend past the image; :func:`extract_clef_region` clips it.
    """
    u = staff.staff_space
    x1 = staff.left
    x2 = int(round(staff.left + config.clef_search_width_u * u))
    y1 = int(round(staff.top - config.clef_vertical_margin_u * u))
    y2 = int(round(staff.bottom + config.clef_vertical_margin_u * u))
    return x1, y1, x2, y2


def extract_clef_region(
    binary: np.ndarray,
    staff: StaffGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop the clef search region.

    Returns:
        ``(region, (x_offset, y_offset))`` so region coordinates can be
        mapped back to page coordinates.
    """
    _validate_binary(binary)
    height, width = binary.shape
    x1, y1, x2, y2 = clef_search_region(staff, config)

    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"clef search region for staff {staff.staff_id} is empty"
        )

    return binary[y1:y2, x1:x2].copy(), (x1, y1)


def remove_staff_lines(
    region: np.ndarray,
    line_y: list[float],
    region_top: int,
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Erase staff-line rows and reconnect the glyph they cut.

    A row is treated as a staff line when it is both close to a known staff
    line (``clef_line_band_u``) and covered by ink over most of the region
    (``clef_line_coverage``). The vertical closing then bridges the 1-3 px
    gaps that line removal leaves inside a clef stroke.
    """
    if region.size == 0:
        raise ValueError("region is empty")
    if staff_space <= 0:
        raise ValueError("staff_space must be positive")

    cleaned = region.copy()
    coverage = (cleaned > 0).mean(axis=1)
    rows = np.arange(cleaned.shape[0], dtype=float) + float(region_top)

    near_line = np.zeros(cleaned.shape[0], dtype=bool)
    if line_y:
        reference = np.asarray(line_y, dtype=float)
        distance = np.min(np.abs(rows[:, None] - reference[None, :]), axis=1)
        near_line = distance <= config.clef_line_band_u * staff_space

    line_rows = np.flatnonzero((coverage >= config.clef_line_coverage) & near_line)
    cleaned[line_rows, :] = 0

    # Thicker staff lines remove a 2-3 px band; the closing kernel must be
    # able to bridge that gap, so it scales with the staff space.
    kernel_height = max(
        config.clef_close_kernel,
        int(round(0.3 * staff_space)) | 1,
    )
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, kernel_height)
    )
    return cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)


# ---------------------------------------------------------------------------
# 03.2 Candidate extraction
# ---------------------------------------------------------------------------

def find_clef_candidates(
    region: np.ndarray,
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> list[ClefCandidate]:
    """Return glyph-sized connected components, ordered left to right."""
    if region.size == 0:
        raise ValueError("region is empty")
    if staff_space <= 0:
        raise ValueError("staff_space must be positive")
    if region.ndim != 2:
        raise ValueError(
            f"region must be single-channel, got shape {region.shape}"
        )

    u = staff_space
    min_width = config.clef_min_width_u * u
    max_width = config.clef_max_width_u * u
    min_height = config.clef_min_height_u * u
    max_height = config.clef_max_height_u * u

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        region, connectivity=8
    )

    candidates: list[ClefCandidate] = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if not (min_width <= w <= max_width):
            continue
        if not (min_height <= h <= max_height):
            continue

        glyph = np.where(
            labels[y:y + h, x:x + w] == index, 255, 0
        ).astype(np.uint8)
        candidates.append(
            ClefCandidate(
                x=int(x),
                y=int(y),
                width=int(w),
                height=int(h),
                area=int(area),
                glyph=glyph,
                label=index,
            )
        )

    return sorted(candidates, key=lambda candidate: (candidate.x, -candidate.height))


def select_clef_candidate(
    candidates: list[ClefCandidate],
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> ClefCandidate | None:
    """Pick the leftmost candidate that starts inside the clef zone.

    The start limit rejects the time signature further to the right. The
    brace is already rejected by the width filter.
    """
    if not candidates:
        return None

    limit = config.clef_max_start_u * staff_space
    eligible = [candidate for candidate in candidates if candidate.x <= limit]
    if not eligible:
        return None

    return min(eligible, key=lambda candidate: (candidate.x, -candidate.height))


def attach_clef_dots(
    region: np.ndarray,
    candidate: ClefCandidate,
    staff_space: float,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> ClefCandidate:
    """Join small blobs immediately right of the glyph (F-clef dots).

    At low resolution the two dots of the bass clef may be separate
    components. Including them makes the bass candidate comparable to the
    template, which also contains the dots.
    """
    if candidate.label <= 0:
        return candidate

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        region, connectivity=8
    )
    if candidate.label >= count:
        return candidate

    max_area = config.clef_dot_max_area_u2 * staff_space ** 2
    max_size = config.clef_dot_max_size_u * staff_space
    max_gap = config.clef_dot_max_gap_u * staff_space
    band = config.clef_dot_band_u * staff_space

    blobs: list[tuple[int, int, int, int, int, int]] = []
    for index in range(1, count):
        if index == candidate.label:
            continue
        x, y, w, h, area = stats[index]
        if area > max_area or w > max_size or h > max_size:
            continue
        if x < candidate.x_end:
            continue
        if x - candidate.x_end > max_gap:
            continue
        if y + h <= candidate.y - band or y >= candidate.y_end + band:
            continue
        blobs.append((int(index), int(x), int(y), int(w), int(h), int(area)))

    # The F clef has exactly two dots: vertically separated by about one
    # staff space and horizontally aligned. Requiring the pair avoids
    # grabbing fragments of a time signature further to the right.
    best_pair: tuple[float, int, int] | None = None
    for first in range(len(blobs)):
        for second in range(first + 1, len(blobs)):
            _, ax, ay, aw, ah, aarea = blobs[first]
            _, bx, by, bw, bh, barea = blobs[second]

            separation = abs((ay + ah / 2.0) - (by + bh / 2.0))
            if not (
                config.clef_dot_min_separation_u * staff_space
                <= separation
                <= config.clef_dot_max_separation_u * staff_space
            ):
                continue

            alignment = abs((ax + aw / 2.0) - (bx + bw / 2.0))
            if alignment > config.clef_dot_align_u * staff_space:
                continue

            if max(aarea, barea) > 2 * min(aarea, barea):
                continue

            distance_from_one_u = abs(separation - staff_space)
            if best_pair is None or distance_from_one_u < best_pair[0]:
                best_pair = (
                    distance_from_one_u,
                    blobs[first][0],
                    blobs[second][0],
                )

    if best_pair is None:
        return candidate

    mask = labels == candidate.label
    mask = mask | (labels == best_pair[1]) | (labels == best_pair[2])

    ys, xs = np.nonzero(mask)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    glyph = np.where(mask[y1:y2, x1:x2], 255, 0).astype(np.uint8)

    return ClefCandidate(
        x=x1,
        y=y1,
        width=x2 - x1,
        height=y2 - y1,
        area=int((glyph > 0).sum()),
        glyph=glyph,
        label=candidate.label,
    )


# ---------------------------------------------------------------------------
# 03.3 Glyph normalization and template matching
# ---------------------------------------------------------------------------

def normalize_glyph(
    glyph: np.ndarray,
    size: int | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Crop a glyph to its ink box and center it on a square canvas.

    The longer side is scaled to ``size - 8`` pixels; the aspect ratio is
    preserved so a tall G clef is not stretched into a square F clef.
    """
    if glyph.ndim != 2:
        raise ValueError(f"glyph must be single-channel, got {glyph.shape}")
    if size is None:
        size = config.clef_template_size
    if size < 8:
        raise ValueError("size must be at least 8 pixels")

    ys, xs = np.nonzero(glyph)
    if xs.size == 0:
        raise ValueError("glyph contains no ink")

    crop = glyph[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = crop.shape
    long_side = max(height, width)
    scale = (size - 8) / float(long_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = cv2.resize(
        crop, (new_width, new_height), interpolation=cv2.INTER_AREA
    )
    resized = np.where(resized >= 128, 255, 0).astype(np.uint8)

    canvas = np.zeros((size, size), dtype=np.uint8)
    x0 = (size - new_width) // 2
    y0 = (size - new_height) // 2
    canvas[y0:y0 + new_height, x0:x0 + new_width] = resized
    return canvas


def match_clef_template(glyph: np.ndarray, template: np.ndarray) -> float:
    """Normalized cross-correlation between two equally sized glyphs."""
    if glyph.shape != template.shape:
        raise ValueError(
            f"glyph {glyph.shape} and template {template.shape} differ in size"
        )

    a = glyph.astype(np.float32)
    b = template.astype(np.float32)
    if float(a.std()) < 1e-6 or float(b.std()) < 1e-6:
        return 0.0

    response = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)
    return float(response[0, 0])


def load_clef_templates(
    directory: str | Path | None = None,
    size: int | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> dict[str, np.ndarray]:
    """Load and normalize the G-clef and F-clef templates."""
    folder = Path(directory) if directory is not None else _TEMPLATE_DIR
    if size is None:
        size = config.clef_template_size

    templates: dict[str, np.ndarray] = {}
    for name, filename in _TEMPLATE_FILES.items():
        path = folder / filename
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"cannot load clef template: {path}")
        templates[name] = normalize_glyph(image, size=size)

    return templates


# ---------------------------------------------------------------------------
# 03.4 Classification
# ---------------------------------------------------------------------------

def _prior_clef(position: str) -> str | None:
    """Standard piano layout used only as a fallback."""
    if position == "upper":
        return "treble"
    if position == "lower":
        return "bass"
    return None


def classify_clef(
    candidate: ClefCandidate,
    staff: StaffGeometry,
    templates: dict[str, np.ndarray],
    config: DetectionConfig = DEFAULT_CONFIG,
) -> ClefDecision:
    """Classify one candidate glyph, with prior fallback.

    The template result is accepted only when the best score reaches
    ``clef_min_score`` *and* leads the runner-up by ``clef_min_margin``.
    """
    glyph = normalize_glyph(
        candidate.glyph, size=config.clef_template_size, config=config
    )
    scores = {
        name: match_clef_template(glyph, template)
        for name, template in templates.items()
    }

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_name, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = best_score - second_score

    height_u = candidate.height / staff.staff_space
    shape_ok = (
        best_name == "treble" and height_u >= config.clef_treble_min_height_u
    ) or (
        best_name == "bass" and height_u <= config.clef_bass_max_height_u
    )

    prior = _prior_clef(staff.position)

    if (
        best_score >= config.clef_min_score
        and margin >= config.clef_min_margin
        and shape_ok
    ):
        conflict = prior is not None and best_name != prior
        if conflict:
            warnings.warn(
                f"Staff {staff.staff_id} ({staff.position}) matched "
                f"'{best_name}' but the piano prior is '{prior}'; "
                "keeping the template result",
                RuntimeWarning,
                stacklevel=3,
            )
        return ClefDecision(
            clef=best_name,
            confidence=best_score,
            source="template",
            conflict=conflict,
            scores=scores,
        )

    if prior is None:
        warnings.warn(
            f"Staff {staff.staff_id} ({staff.position}): clef is ambiguous "
            f"(best={best_name} {best_score:.2f}, margin={margin:.2f}, "
            f"height={height_u:.1f}u) and no piano prior applies",
            RuntimeWarning,
            stacklevel=3,
        )
        return ClefDecision(
            clef=None,
            confidence=0.0,
            source="unresolved",
            scores=scores,
        )

    warnings.warn(
        f"Staff {staff.staff_id} ({staff.position}): clef is ambiguous "
        f"(best={best_name} {best_score:.2f}, margin={margin:.2f}, "
        f"height={height_u:.1f}u); falling back to piano prior '{prior}'",
        RuntimeWarning,
        stacklevel=3,
    )
    return ClefDecision(
        clef=prior,
        confidence=config.clef_prior_confidence,
        source="prior",
        scores=scores,
    )


# ---------------------------------------------------------------------------
# 03.5 Public pipeline entry point
# ---------------------------------------------------------------------------

def detect_clefs(
    binary: np.ndarray,
    page: PageGeometry,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> PageGeometry:
    """Detect the clef of every staff in ``page`` and attach the metadata.

    Args:
        binary: Single-channel binary image, foreground = 255.
        page: Result of :func:`src.staff_detector.detect_staff_geometry`.
        config: Detection thresholds.

    Returns:
        The same ``page`` object, with ``clef``, ``clef_confidence``,
        ``clef_source`` and ``clef_conflict`` filled in for every staff.
    """
    _validate_binary(binary)
    if not page.systems:
        return page

    templates = load_clef_templates(size=config.clef_template_size, config=config)

    for staff in page.iter_staves():
        region, origin = extract_clef_region(binary, staff, config)
        cleaned = remove_staff_lines(
            region,
            staff.line_y,
            region_top=origin[1],
            staff_space=staff.staff_space,
            config=config,
        )
        candidates = find_clef_candidates(cleaned, staff.staff_space, config)
        candidate = select_clef_candidate(candidates, staff.staff_space, config)
        if candidate is not None:
            candidate = attach_clef_dots(
                cleaned, candidate, staff.staff_space, config
            )

        if candidate is None:
            prior = _prior_clef(staff.position)
            if prior is None:
                warnings.warn(
                    f"Staff {staff.staff_id} ({staff.position}): no clef "
                    "candidate found and no piano prior applies",
                    RuntimeWarning,
                    stacklevel=2,
                )
                decision = ClefDecision(None, 0.0, "unresolved")
            else:
                warnings.warn(
                    f"Staff {staff.staff_id} ({staff.position}): no clef "
                    f"candidate found; falling back to piano prior '{prior}'",
                    RuntimeWarning,
                    stacklevel=2,
                )
                decision = ClefDecision(
                    prior, config.clef_prior_confidence, "prior"
                )
        else:
            decision = classify_clef(candidate, staff, templates, config)

        staff.clef = decision.clef
        staff.clef_confidence = decision.confidence
        staff.clef_source = decision.source
        staff.clef_conflict = decision.conflict

    return page


def clef_table(page: PageGeometry) -> list[dict]:
    """Return one compact record per staff, e.g. for a demo or JSON export."""
    return [
        {
            "staff_id": staff.staff_id,
            "system_id": staff.system_id,
            "position": staff.position,
            "clef": staff.clef,
            "confidence": round(float(staff.clef_confidence), 3),
            "source": staff.clef_source,
            "conflict": bool(staff.clef_conflict),
        }
        for staff in page.iter_staves()
    ]


# ---------------------------------------------------------------------------
# 03.6 Visualization
# ---------------------------------------------------------------------------

def draw_clefs(
    image: np.ndarray,
    page: PageGeometry,
    binary: np.ndarray | None = None,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Draw search regions, chosen candidates and clef labels.

    When ``binary`` is supplied, the candidate box is re-derived so the
    visualization matches what the detector saw.
    """
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3:
        canvas = image.copy()
    else:
        raise ValueError("image must be grayscale or BGR")

    font = cv2.FONT_HERSHEY_SIMPLEX
    u = page.staff_space
    thickness = max(1, int(round(u / 8.0)))
    scale = max(0.35, u / 22.0)

    for staff in page.iter_staves():
        x1, y1, x2, y2 = clef_search_region(staff, config)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 180, 180), 1)

        colour = _CLEF_COLOURS.get(staff.clef, (0, 0, 255))
        if staff.clef_source == "prior":
            colour = (0, 140, 255)
        if staff.clef_conflict:
            colour = (0, 0, 255)

        if binary is not None:
            try:
                region, origin = extract_clef_region(binary, staff, config)
                cleaned = remove_staff_lines(
                    region,
                    staff.line_y,
                    region_top=origin[1],
                    staff_space=staff.staff_space,
                    config=config,
                )
                candidates = find_clef_candidates(
                    cleaned, staff.staff_space, config
                )
                chosen = select_clef_candidate(
                    candidates, staff.staff_space, config
                )
                if chosen is not None:
                    chosen = attach_clef_dots(
                        cleaned, chosen, staff.staff_space, config
                    )
            except ValueError:
                chosen = None

            if chosen is not None:
                cv2.rectangle(
                    canvas,
                    (origin[0] + chosen.x, origin[1] + chosen.y),
                    (origin[0] + chosen.x_end, origin[1] + chosen.y_end),
                    colour,
                    thickness,
                )

        label = (staff.clef or "?")[:1].upper()
        text = f"{label} {staff.clef_confidence:.2f}"
        if staff.clef_source == "prior":
            text += " prior"
        if staff.clef_conflict:
            text += " !"

        text_x = max(0, x1)
        text_y = max(10, y1 - 3)
        cv2.putText(
            canvas,
            text,
            (text_x, text_y),
            font,
            scale,
            colour,
            thickness,
            cv2.LINE_AA,
        )

    return canvas


def save_clef_visualization(
    image: np.ndarray,
    output_path: str | Path,
) -> Path:
    """Save a visualization, creating parent directories as needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Cannot save image: {path}")

    return path


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _main(argv: list[str]) -> int:
    try:
        from .image_processor import preprocess_image
        from .staff_detector import detect_staff_geometry
    except ImportError:  # pragma: no cover
        from image_processor import preprocess_image  # type: ignore
        from staff_detector import detect_staff_geometry  # type: ignore

    image_path = argv[1] if len(argv) > 1 else "samples/score.png"
    output_path = (
        argv[2] if len(argv) > 2 else "output/debug/clefs.png"
    )

    result = preprocess_image(image_path)
    page = detect_staff_geometry(result["binary"])
    detect_clefs(result["binary"], page)

    for row in clef_table(page):
        print(row)

    drawing = draw_clefs(result["original"], page, binary=result["binary"])
    saved = save_clef_visualization(drawing, output_path)
    print(f"\nSaved: {saved}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main(sys.argv))
