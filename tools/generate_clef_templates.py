"""Generate clef templates for Phase 03 (offline utility).

This script renders the G clef (U+1D11E) and the F clef (U+1D122) from a
Unicode music-capable font and stores them as binary PNG templates in
``src/templates/``.

It is intentionally kept outside ``src/``: the runtime detector only loads
the generated PNGs, so the pipeline never depends on a system font.

Usage::

    python tools/generate_clef_templates.py
    python tools/generate_clef_templates.py --font C:/Windows/Fonts/seguisym.ttf

The saved PNGs use the project convention ``ink = 255`` on a black
background, matching the in-memory binary images used by the detectors.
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

# Unicode Musical Symbols block.
CLEF_CODEPOINTS = {
    "treble": "\U0001D11E",  # MUSICAL SYMBOL G CLEF
    "bass": "\U0001D122",    # MUSICAL SYMBOL F CLEF
}

# A private-use code point that normal text fonts do not define. If a font
# renders this identically to a clef, the clef is missing and the font draws
# a placeholder box instead.
_MISSING_GLYPH = "\ue0ff"


def render_glyph(
    font: ImageFont.FreeTypeFont,
    character: str,
    render_size: int = 320,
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


def generate_templates(
    font_path: Path = DEFAULT_FONT,
    out_dir: Path = DEFAULT_OUT_DIR,
    template_size: int = 128,
) -> list[Path]:
    """Render every clef template and save it as a PNG.

    Returns:
        Paths of the written template files.
    """
    if not Path(font_path).is_file():
        raise FileNotFoundError(f"font not found: {font_path}")

    font = ImageFont.truetype(str(font_path), size=template_size * 2)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for name, character in CLEF_CODEPOINTS.items():
        if not font_supports(font, character):
            raise ValueError(
                f"font {font_path} has no glyph for {name} clef "
                f"({character!r}); use a music notation font such as Bravura"
            )

        glyph = resize_longest_side(
            render_glyph(font, character), target=template_size
        )
        path = out_dir / f"clef_{name}.png"
        if not cv2.imwrite(str(path), glyph):
            raise IOError(f"cannot write template: {path}")

        print(f"{name:6s} {glyph.shape[1]}x{glyph.shape[0]} px -> {path}")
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
