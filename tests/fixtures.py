"""Synthetic sheet music fixtures used by the tests.

The fixture draws staves, barlines, optional stems, ledger lines and clefs
at a controlled staff spacing, so tests can assert exact geometry instead of
depending on the low-resolution sample scan.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "src" / "templates"

# Glyph heights used by the synthetic clefs, measured from the real sample.
_CLEF_HEIGHT_U = {"treble": 7.0, "bass": 3.0}
_CLEF_TOP_OFFSET_U = {"treble": -1.6, "bass": 0.5}


def load_clef_template(clef: str) -> np.ndarray:
    """Load a clef template as an ink mask (foreground = 255)."""
    path = TEMPLATE_DIR / f"clef_{clef}.png"
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"cannot load clef template: {path}")
    return image


def draw_clef(
    image: np.ndarray,
    clef: str,
    x: int,
    staff_top: float,
    staff_space: float,
) -> None:
    """Paste a resized clef template onto a white synthetic page."""
    if clef not in _CLEF_HEIGHT_U:
        raise ValueError(f"unsupported clef: {clef}")

    glyph = load_clef_template(clef)
    height, width = glyph.shape
    target_height = int(round(_CLEF_HEIGHT_U[clef] * staff_space))
    target_width = max(1, int(round(width * target_height / height)))

    top = int(round(staff_top + _CLEF_TOP_OFFSET_U[clef] * staff_space))
    left = int(round(x))

    if top < 0 or left < 0:
        raise ValueError("clef does not fit inside the image")
    if top + target_height > image.shape[0] or left + target_width > image.shape[1]:
        raise ValueError("clef does not fit inside the image")

    resized = cv2.resize(
        glyph, (target_width, target_height), interpolation=cv2.INTER_AREA
    )
    ink = 255 - resized  # black glyph on white paper
    patch = image[top:top + target_height, left:left + target_width]
    image[top:top + target_height, left:left + target_width] = np.minimum(
        patch, ink
    )



def make_blank_image(width: int = 400, height: int = 300) -> np.ndarray:
    """Return a white grayscale image."""
    return np.full((height, width), 255, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Phase 04: independent notehead fixtures
# ---------------------------------------------------------------------------

def notehead_bbox(
    x: float,
    y: float,
    staff_space: float = 16.0,
    angle: float = -20.0,
) -> tuple[int, int, int, int]:
    """Analytic inclusive bbox of the drawn ellipse (head only, no stem)."""
    import math

    u = float(staff_space)
    a = max(2, int(round(0.68 * u)))
    b = max(1, int(round(0.50 * u)))
    theta = math.radians(angle)
    half_w = math.sqrt((a * math.cos(theta)) ** 2 + (b * math.sin(theta)) ** 2)
    half_h = math.sqrt((a * math.sin(theta)) ** 2 + (b * math.cos(theta)) ** 2)
    cx = int(round(x))
    cy = int(round(y))
    return (
        int(math.floor(cx - half_w)),
        int(math.floor(cy - half_h)),
        int(math.ceil(cx + half_w)),
        int(math.ceil(cy + half_h)),
    )


def draw_notehead(
    image: np.ndarray,
    x: float,
    y: float,
    kind: str = "filled",
    staff_space: float = 16.0,
    stem: bool = False,
    beam: bool = False,
    ledger: bool = False,
    angle: float = -20.0,
) -> tuple[int, int, int, int]:
    """Draw a notehead with geometric primitives (never a detector template).

    Args:
        image: White-background grayscale page (ink = 0).
        x, y: Head centre in page coordinates.
        kind: ``"filled"`` (quarter/eighth) or ``"hollow"`` (half/whole).
        staff_space: Staff spacing ``u``.
        stem: Draw an up-stem from the right edge of the head.
        beam: Draw a short horizontal beam at the stem top.
        ledger: Draw a ledger line through the head.
        angle: Ellipse rotation; real noteheads are slightly slanted.

    Returns:
        The inclusive bbox of the head ellipse (the stem is not included).
    """
    if kind not in {"filled", "hollow"}:
        raise ValueError(f"unsupported notehead kind: {kind}")

    u = float(staff_space)
    centre = (int(round(x)), int(round(y)))
    axes = (max(2, int(round(0.68 * u))), max(1, int(round(0.50 * u))))

    if ledger:
        half = max(2, int(round(1.6 * u)))
        thickness = max(1, int(round(0.10 * u)))
        cv2.line(
            image,
            (centre[0] - half, centre[1]),
            (centre[0] + half, centre[1]),
            0,
            thickness,
            cv2.LINE_8,
        )

    if kind == "filled":
        cv2.ellipse(image, centre, axes, angle, 0, 360, 0, -1, cv2.LINE_8)
    else:
        cv2.ellipse(image, centre, axes, angle, 0, 360, 0, -1, cv2.LINE_8)
        ring = max(1, int(round(0.18 * u)))
        inner = (max(1, axes[0] - ring), max(1, axes[1] - ring))
        cv2.ellipse(image, centre, inner, angle, 0, 360, 255, -1, cv2.LINE_8)

    if stem or beam:
        stem_x = int(round(x + 0.55 * u))
        stem_top = int(round(y - 3.2 * u))
        thickness = max(1, int(round(0.12 * u)))
        cv2.line(image, (stem_x, centre[1]), (stem_x, stem_top), 0, thickness)

        if beam:
            beam_end = int(round(stem_x + 2.2 * u))
            beam_thickness = max(1, int(round(0.28 * u)))
            cv2.line(
                image,
                (stem_x, stem_top),
                (beam_end, stem_top),
                0,
                beam_thickness,
            )

    return notehead_bbox(x, y, staff_space=u, angle=angle)


def draw_quarter_rest(image: np.ndarray, x: float, y: float, staff_space: float) -> None:
    """Draw a quarter-rest-like zigzag, roughly 2u tall."""
    u = float(staff_space)
    points = np.array(
        [
            [x - 0.25 * u, y - 1.0 * u],
            [x + 0.30 * u, y - 0.35 * u],
            [x - 0.10 * u, y + 0.10 * u],
            [x + 0.28 * u, y + 0.75 * u],
            [x - 0.25 * u, y + 1.05 * u],
        ],
        dtype=np.int32,
    )
    cv2.polylines(image, [points], False, 0, max(1, int(round(0.35 * u))))


def draw_rest(
    image: np.ndarray,
    x: float,
    y: float,
    staff_space: float,
    kind: str = "half",
) -> None:
    """Draw a half or whole rest (a filled rectangle)."""
    u = float(staff_space)
    width = max(3, int(round(1.2 * u)))
    height = max(2, int(round(0.45 * u)))
    x0 = int(round(x - width / 2))
    if kind == "half":
        y0 = int(round(y))
    elif kind == "whole":
        y0 = int(round(y - height))
    elif kind == "quarter":
        draw_quarter_rest(image, x, y, staff_space)
        return
    else:
        raise ValueError(f"unsupported rest kind: {kind}")
    cv2.rectangle(image, (x0, y0), (x0 + width, y0 + height), 0, -1)


def draw_augmentation_dot(
    image: np.ndarray, x: float, y: float, staff_space: float
) -> None:
    """Draw an augmentation dot in a space."""
    radius = max(1, int(round(0.16 * staff_space)))
    cv2.circle(image, (int(round(x)), int(round(y))), radius, 0, -1)


def draw_accidental(
    image: np.ndarray, x: float, y: float, staff_space: float, kind: str = "sharp"
) -> None:
    """Draw a sharp, flat or natural glyph at ``(x, y)``."""
    u = float(staff_space)
    thickness = max(1, int(round(0.14 * u)))
    if kind == "sharp":
        half_h = int(round(0.85 * u))
        dx = int(round(0.30 * u))
        for offset in (-dx, dx):
            cv2.line(
                image,
                (int(x) + offset, int(y) - half_h),
                (int(x) + offset, int(y) + half_h),
                0,
                thickness,
            )
        for offset in (-int(round(0.35 * u)), int(round(0.30 * u))):
            cv2.line(
                image,
                (int(x) - dx, int(y) + offset),
                (int(x) + dx, int(y) + offset),
                0,
                thickness,
            )
    elif kind == "flat":
        cv2.line(
            image,
            (int(x), int(y) - int(0.8 * u)),
            (int(x), int(y) + int(0.4 * u)),
            0,
            thickness,
        )
        cv2.ellipse(
            image,
            (int(x) + int(0.18 * u), int(y) + int(0.4 * u)),
            (int(0.22 * u), int(0.28 * u)),
            0,
            0,
            360,
            0,
            max(1, thickness),
        )
    elif kind == "natural":
        dx = int(round(0.22 * u))
        half_h = int(round(0.8 * u))
        for offset in (-dx, dx):
            cv2.line(
                image,
                (int(x) + offset, int(y) - half_h),
                (int(x) + offset, int(y) + half_h),
                0,
                thickness,
            )
        for offset in (-int(round(0.25 * u)), int(round(0.25 * u))):
            cv2.line(
                image,
                (int(x) - dx, int(y) + offset),
                (int(x) + dx, int(y) + offset),
                0,
                thickness,
            )
    else:
        raise ValueError(f"unsupported accidental: {kind}")


# ---------------------------------------------------------------------------
# Notation text and numerals (Fix 4)
# ---------------------------------------------------------------------------

def _paste_glyph(
    image: np.ndarray, glyph: np.ndarray, x: float, y: float
) -> tuple[int, int, int, int]:
    """Paste glyph ink so its bounding box is centred on ``(x, y)``."""
    ys, xs = np.where(glyph < 200)
    if xs.size == 0:
        raise ValueError("empty glyph")
    ink = glyph[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = ink.shape
    left = int(round(x - (width - 1) / 2.0))
    top = int(round(y - (height - 1) / 2.0))
    if top < 0 or left < 0:
        raise ValueError("glyph does not fit inside the image")
    if top + height > image.shape[0] or left + width > image.shape[1]:
        raise ValueError("glyph does not fit inside the image")
    patch = image[top:top + height, left:left + width]
    image[top:top + height, left:left + width] = np.minimum(patch, ink)
    return (left, top, left + width - 1, top + height - 1)


def draw_glyph(
    image: np.ndarray,
    char: str,
    x: float,
    y: float,
    staff_space: float = 16.0,
    height_u: float = 1.9,
) -> tuple[int, int, int, int]:
    """Draw one text glyph centred on ``(x, y)``; return its page bbox."""
    u = float(staff_space)
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(0.14 * u)))
    # Calibrate the font scale from its own metrics so the drawn ink really
    # is ``height_u`` staff spaces tall regardless of the OpenCV build.
    (_unit_width, unit_height), _baseline = cv2.getTextSize(
        char, font, 1.0, thickness
    )
    scale = height_u * u / float(max(1, unit_height))
    (text_width, text_height), _baseline = cv2.getTextSize(
        char, font, scale, thickness
    )
    pad = max(2, int(round(0.4 * u)))
    canvas = np.full((text_height + 2 * pad, text_width + 2 * pad), 255, np.uint8)
    cv2.putText(
        canvas, char, (pad, pad + text_height), font, scale, 0, thickness, cv2.LINE_AA
    )
    return _paste_glyph(image, canvas, x, y)


def draw_time_signature(
    image: np.ndarray,
    x: float,
    staff_top: float,
    staff_space: float = 16.0,
    upper: str = "4",
    lower: str = "4",
) -> list[tuple[int, int, int, int]]:
    """Draw the two stacked numerals of a time signature."""
    u = float(staff_space)
    return [
        draw_glyph(image, upper, x, staff_top + 1.0 * u, u),
        draw_glyph(image, lower, x, staff_top + 3.0 * u, u),
    ]


def draw_tempo_marking(
    image: np.ndarray,
    x: float,
    y: float,
    staff_space: float = 16.0,
    glyphs: str = "J=75",
    advance_u: float = 0.95,
) -> list[tuple[int, int, int, int]]:
    """Draw a horizontal tempo/metronome text run centred on ``y``."""
    u = float(staff_space)
    boxes: list[tuple[int, int, int, int]] = []
    for index, char in enumerate(glyphs):
        boxes.append(
            draw_glyph(image, char, x + index * advance_u * u, y, u, height_u=1.6)
        )
    return boxes


def make_notehead_score(
    staff_space: int = 16,
    systems: int = 1,
    notes: list[dict] | None = None,
    clefs: tuple[str | None, str | None] | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Draw a grand staff with independently drawn noteheads.

    Returns:
        ``(image, ground_truth)`` where every ground-truth record contains
        ``x``, ``y``, ``type`` (``"filled"``/``"hollow"``), ``staff``
        (``"upper"``/``"lower"``), ``system`` (1-based) and the optional
        ``stem`` / ``beam`` / ``ledger`` flags used when drawing.

    Notes are placed after the clef/time-signature zone so the detector's
    clef exclusion cannot hide a legitimate fixture. If ``notes`` is None a
    small mixed set is drawn.
    """
    u = float(staff_space)
    measure_width = 9.0 * u
    x_left = 40
    system_height = 2.0 * 4.0 * u + 6.5 * u

    image = make_score_image(
        systems=systems,
        staff_space=staff_space,
        measures=4,
        margin_left=x_left,
        margin_top=50,
        clefs=clefs,
    )

    staff_tops: list[tuple[int, float, float]] = []
    for system_index in range(systems):
        top = 50.0 + system_index * (system_height + 11.0 * u)
        staff_tops.append((system_index + 1, top, top + 4.0 * u + 6.5 * u))

    if notes is None:
        notes = [
            {"x_u": 6.5, "y_u": 2.0, "type": "filled", "staff": "upper"},
            {"x_u": 10.5, "y_u": 1.5, "type": "filled", "staff": "upper"},
            {"x_u": 12.0, "y_u": 3.0, "type": "hollow", "staff": "upper"},
            {"x_u": 8.0, "y_u": 2.5, "type": "hollow", "staff": "lower"},
        ]

    ground_truth: list[dict] = []
    for index, note in enumerate(notes):
        staff = note.get("staff", "upper")
        system_index = int(note.get("system", 1)) - 1
        if not 0 <= system_index < len(staff_tops):
            raise ValueError(f"note references missing system {system_index + 1}")
        _system_id, upper_top, lower_top = staff_tops[system_index]
        staff_top = upper_top if staff == "upper" else lower_top

        x = float(x_left) + float(note.get("x_u", 6.5 + index * 2.0)) * u
        y = staff_top + float(note.get("y_u", 2.0)) * u
        kind = note.get("type", "filled")
        stem = bool(note.get("stem", False))
        beam = bool(note.get("beam", False))
        ledger = bool(note.get("ledger", False))
        angle = float(note.get("angle", -20.0))

        draw_notehead(
            image,
            x,
            y,
            kind=kind,
            staff_space=u,
            stem=stem,
            beam=beam,
            ledger=ledger,
            angle=angle,
        )
        ground_truth.append(
            {
                "x": x,
                "y": y,
                "type": kind,
                "staff": staff,
                "system": system_index + 1,
                "stem": stem,
                "beam": beam,
                "ledger": ledger,
            }
        )

    return image, ground_truth


def make_accidental_score(
    staff_space: int = 16,
    systems: int = 1,
) -> tuple[np.ndarray, dict]:
    """Draw an independent score with explicit, inherited and reset accidentals.

    Every expected label below is hand-authored from the staff lattice, not
    produced by the detector or ``pitch_mapper``. The fixture uses the same
    primitive notehead and accidental drawing as the Phase 04 fixtures, but a
    different renderer from the font templates used at runtime.

    Returns:
        ``(image, metadata)``. ``metadata`` has ``staff_space``, ``staves``
        (five line ys per upper/lower staff), ``notes`` (exact centre and
        expected natural/explicit/effective/sounding pitch) and ``decorations``
        (dots/rests that must not be read as accidentals).
    """
    u = float(staff_space)
    x_left = 40
    margin_top = 50
    measures = 5
    measure_width_u = 12.0
    image = make_score_image(
        systems=systems,
        staff_space=staff_space,
        measures=measures,
        margin_left=x_left,
        margin_top=margin_top,
        measure_width_u=measure_width_u,
        clefs=("treble", "bass"),
    )

    # (x_u, y_u, staff, explicit, natural, effective, measure, spacing_u)
    events = [
        # Upper staff, measure 1: explicit sharp, tight inheritance, natural.
        (7.0, 3.5, "upper", "sharp", "F4", "sharp", 1, 1.1),
        (9.0, 3.5, "upper", None, "F4", "sharp", 1, None),
        (11.8, 3.5, "upper", "natural", "F4", "natural", 1, 1.1),
        # Lower staff, same letter F but an independent staff: no alteration.
        (7.5, 1.0, "lower", None, "F3", None, 1, None),
        # Upper staff, measure 2: flat then inheritance, then another letter.
        (15.0, 2.5, "upper", "flat", "A4", "flat", 2, 1.1),
        (17.0, 2.5, "upper", None, "A4", "flat", 2, None),
        (21.5, 3.0, "upper", None, "G4", None, 2, None),
        # Lower staff, measure 3: tight sharp pair and an unaffected letter.
        (26.5, 3.0, "lower", "sharp", "B2", "sharp", 3, 1.2),
        (28.5, 3.0, "lower", None, "B2", "sharp", 3, None),
        (32.5, 2.5, "lower", None, "C3", None, 3, None),
        # Lower staff, measure 4: a flat followed by unrelated E notes, then
        # measure 5 resets the state.
        (38.5, 2.5, "lower", "flat", "C3", "flat", 4, 1.2),
        (41.5, 1.5, "lower", None, "E3", None, 4, None),
        (45.0, 1.5, "lower", "sharp", "E3", "sharp", 4, 1.2),
        (49.0, 1.5, "lower", None, "E3", None, 5, None),
    ]

    system_height = 2.0 * 4.0 * u + 6.5 * u
    system_gap = 11.0 * u
    staves: list[dict] = []
    notes: list[dict] = []
    decorations: list[dict] = []

    for system_index in range(systems):
        top = margin_top + system_index * (system_height + system_gap)
        staff_tops = {
            "upper": top,
            "lower": top + 4.0 * u + 6.5 * u,
        }
        for name, staff_top in staff_tops.items():
            staves.append(
                {
                    "system": system_index + 1,
                    "staff": name,
                    "clef": "treble" if name == "upper" else "bass",
                    "line_y": [staff_top + index * u for index in range(5)],
                }
            )

        for x_u, y_u, staff_name, explicit, natural, effective, measure, spacing_u in events:
            staff_top = staff_tops[staff_name]
            x = x_left + x_u * u
            y = staff_top + y_u * u
            bbox = draw_notehead(image, x, y, kind="filled", staff_space=u)
            if explicit is not None:
                offset = (spacing_u if spacing_u is not None else 1.1) * u
                draw_accidental(image, x - offset, y, u, kind=explicit)
            if effective in (None, "natural"):
                sounding = natural
            else:
                symbol = "#" if effective == "sharp" else "b"
                sounding = f"{natural[0]}{symbol}{natural[1:]}"
            notes.append(
                {
                    "system": system_index + 1,
                    "staff": staff_name,
                    "clef": "treble" if staff_name == "upper" else "bass",
                    "measure_index": measure,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "bbox": list(bbox),
                    "natural_pitch": natural,
                    "explicit_accidental": explicit,
                    "effective_accidental": effective,
                    "sounding_pitch": sounding,
                }
            )

        # A dot and a rest near (but not left of) a lower-staff note. Neither
        # is a legitimate accidental candidate.
        dot_x = x_left + 55.0 * u
        dot_y = staff_tops["lower"] + 3.0 * u
        draw_augmentation_dot(image, dot_x, dot_y, u)
        decorations.append({"kind": "dot", "x": dot_x, "y": dot_y})
        rest_x = x_left + 57.0 * u
        rest_y = staff_tops["lower"] + 2.5 * u
        draw_rest(image, rest_x, rest_y, u, kind="quarter")
        decorations.append({"kind": "rest", "x": rest_x, "y": rest_y})

    return image, {
        "staff_space": u,
        "staff_count": len(staves),
        "staves": staves,
        "notes": notes,
        "decorations": decorations,
        "measures": measures,
        "systems": systems,
    }


def make_score_image(
    systems: int = 1,
    staff_space: int = 16,
    measures: int = 4,
    margin_left: int = 40,
    margin_right: int = 40,
    margin_top: int = 50,
    margin_bottom: int = 40,
    line_thickness: int = 2,
    pair_gap_u: float = 6.5,
    system_gap_u: float = 11.0,
    measure_width_u: float = 9.0,
    add_stem: bool = False,
    add_ledger: bool = False,
    clefs: tuple[str | None, str | None] | None = None,
) -> np.ndarray:
    """Draw a synthetic grand-staff page.

    Layout uses the same proportions as the real sample:
    4u staff height, 6.5u between the two staves, 11u between systems.

    Args:
        clefs: Optional ``(upper, lower)`` clef types drawn at the start of
            every system. Use ``None`` for a missing clef.
    """
    u = float(staff_space)
    staff_height = 4.0 * u
    measure_width = measure_width_u * u
    staff_length = measures * measure_width

    x_left = int(round(margin_left))
    x_right = int(round(margin_left + staff_length))
    width = int(round(x_right + margin_right))

    system_height = 2.0 * staff_height + pair_gap_u * u
    height = int(
        round(
            margin_top
            + systems * system_height
            + max(0, systems - 1) * system_gap_u * u
            + margin_bottom
        )
    )

    image = make_blank_image(width=width, height=height)

    for system_index in range(systems):
        system_top = margin_top + system_index * (system_height + system_gap_u * u)

        staff_tops = [
            system_top,
            system_top + staff_height + pair_gap_u * u,
        ]

        for staff_top in staff_tops:
            for line_index in range(5):
                y = int(round(staff_top + line_index * u))
                cv2.line(image, (x_left, y), (x_right, y), 0, line_thickness)

        grand_bottom = int(round(staff_tops[1] + staff_height))
        for measure_index in range(measures + 1):
            x = int(round(x_left + measure_index * measure_width))
            cv2.line(
                image,
                (x, int(round(system_top))),
                (x, grand_bottom),
                0,
                line_thickness,
            )

        if add_stem:
            stem_x = int(round(x_left + measure_width / 2.0))
            stem_top = int(round(system_top + 1.5 * u))
            stem_bottom = int(round(stem_top + 3.5 * u))
            cv2.line(image, (stem_x, stem_top), (stem_x, stem_bottom), 0, 2)

        if add_ledger:
            ledger_y = int(round(system_top - u))
            ledger_centre = int(round(x_left + 1.5 * measure_width))
            half = int(round(1.25 * u))
            cv2.line(
                image,
                (ledger_centre - half, ledger_y),
                (ledger_centre + half, ledger_y),
                0,
                line_thickness,
            )

        if clefs is not None:
            clef_x = int(round(x_left + 1.5 * u))
            for staff_top, clef in zip(staff_tops, clefs):
                if clef is None:
                    continue
                draw_clef(image, clef, clef_x, staff_top, u)

    return image
