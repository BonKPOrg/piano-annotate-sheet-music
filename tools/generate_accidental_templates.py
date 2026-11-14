"""Generate accidental templates for Phase 06 (offline utility).

This script renders the sharp (U+266F), flat (U+266D) and natural (U+266E)
symbols from a Unicode-capable font and stores them as binary PNG templates in
``src/templates/``.

It is intentionally kept outside ``src/``: the runtime detector only loads the
generated PNGs, so the pipeline never depends on a system font.

Usage::

    python tools/generate_accidental_templates.py
    python tools/generate_accidental_templates.py --font C:/Windows/Fonts/seguisym.ttf

The saved PNGs use the project convention ``ink = 255`` on a black background,
matching the in-memory binary images used by the detectors. Each template is
trimmed to its ink bounding box and scaled so its longest side is
``--size`` pixels; the runtime normalizer preserves aspect ratio.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "src" / "templates"
DEFAULT_FONT = Path("C:/Windows/Fonts/seguisym.ttf")

# Basic Latin / General Punctuation codepoints for the three accidentals.
ACCIDENTAL_CODEPOINTS = {
    "sharp": "\u266f",    # MUSIC SHARP SIGN
    "flat": "\u266d",     # MUSIC FLAT SIGN
    "natural": "\u266e",  # MUSIC NATURAL SIGN
}

# A private-use code point that normal text fonts do not define. If a font
# renders this identically to an accidental, the glyph is missing and the font
# draws a placeholder box instead.
_MISSING_GLYPH = "\ue0ff"


def render_glyph(
    font: ImageFont.FreeTypeFont,
    character: str,
    render_size: int = 256,
) -> np.ndarray:
    """Render one character and return its trimmed ink mask (uint8, 0/255)."""
    canvas_size = render_size * 2
    image = Image.new("L", (canvas_size, canvas_size), 255)
    ImageDraw.Draw(image).text(
        (render_size // 2, render_size // 2), character, font=font, fill=0
    )

    ink = 255 - np.array(image, dtype=np.uint8)
    ys, xs = np.where(ink > 0)
    if xs.size == 0:
        raise ValueError(f"glyph {character!r} rendered empty")

    return ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def font_supports(font: ImageFont.FreeTypeFont, character: str) -> bool:
    """Return True when the font has a real glyph for ``character``."""
    glyph = render_glyph(font, character)
    missing = render_glyph(font, _MISSING_GLYPH)
    if glyph.shape != missing.shape:
        return True
    return not np.array_equal(glyph, missing)


def resize_longest_side(glyph: np.ndarray, target: int = 128) -> np.ndarray:
    """Scale a glyph so its longest side equals ``target`` pixels."""
    height, width = glyph.shape
    scale = target / float(max(height, width))
    new_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    return cv2.resize(glyph, new_size, interpolation=cv2.INTER_AREA)


def render_geometric_accidental(kind: str, unit: int = 80) -> np.ndarray:
    """Draw a clean geometric sharp/flat/natural as an ink mask.

    Font glyphs and low-resolution scans differ in stroke weight and fill.
    A second geometric variant per symbol keeps the classifier usable on
    both without making the runtime depend on a font. The drawn shapes use
    the conventional printed form (two verticals and two crossbars for a
    sharp/natural, a stem and bowl for a flat).
    """
    if kind not in ACCIDENTAL_CODEPOINTS:
        raise ValueError(f"unsupported accidental: {kind}")
    u = float(unit)
    canvas = np.zeros((int(3.0 * u), int(2.4 * u)), dtype=np.uint8)
    cx = canvas.shape[1] // 2
    cy = canvas.shape[0] // 2
    thickness = max(2, int(round(0.14 * u)))

    if kind == "sharp":
        dx = int(round(0.30 * u))
        half_h = int(round(0.85 * u))
        for offset in (-dx, dx):
            cv2.line(canvas, (cx + offset, cy - half_h),
                     (cx + offset, cy + half_h), 255, thickness)
        for offset in (-int(round(0.35 * u)), int(round(0.30 * u))):
            cv2.line(canvas, (cx - dx, cy + offset),
                     (cx + dx, cy + offset), 255, thickness)
    elif kind == "flat":
        cv2.line(canvas, (cx, cy - int(0.8 * u)),
                 (cx, cy + int(0.4 * u)), 255, thickness)
        cv2.ellipse(
            canvas,
            (cx + int(0.18 * u), cy + int(0.4 * u)),
            (int(0.26 * u), int(0.30 * u)),
            0, 0, 360, 255, -1,
        )
    else:
        dx = int(round(0.22 * u))
        half_h = int(round(0.8 * u))
        for offset in (-dx, dx):
            cv2.line(canvas, (cx + offset, cy - half_h),
                     (cx + offset, cy + half_h), 255, thickness)
        for offset in (-int(round(0.25 * u)), int(round(0.25 * u))):
            cv2.line(canvas, (cx - dx, cy + offset),
                     (cx + dx, cy + offset), 255, thickness)

    ys, xs = np.where(canvas > 0)
    return canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def generate_templates(
    font_path: Path = DEFAULT_FONT,
    out_dir: Path = DEFAULT_OUT_DIR,
    template_size: int = 128,
) -> list[Path]:
    """Render a font and a geometric template for every accidental."""
    if not Path(font_path).is_file():
        raise FileNotFoundError(f"font not found: {font_path}")

    font = ImageFont.truetype(str(font_path), size=template_size * 2)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for name, character in ACCIDENTAL_CODEPOINTS.items():
        if not font_supports(font, character):
            raise ValueError(
                f"font {font_path} has no glyph for {name} "
                f"({character!r}); use a music notation font such as Bravura"
            )

        variants = {
            "": resize_longest_side(
                render_glyph(font, character), target=template_size
            ),
            "_geometric": resize_longest_side(
                render_geometric_accidental(name), target=template_size
            ),
        }
        for suffix, glyph in variants.items():
            path = out_dir / f"accidental_{name}{suffix}.png"
            if not cv2.imwrite(str(path), glyph):
                raise IOError(f"cannot write template: {path}")
            print(f"{name + suffix:16s} {glyph.shape[1]}x{glyph.shape[0]} px -> {path}")
            written.append(path)

    return written


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--size", type=int, default=128)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    generate_templates(
        font_path=args.font,
        out_dir=args.out_dir,
        template_size=args.size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
