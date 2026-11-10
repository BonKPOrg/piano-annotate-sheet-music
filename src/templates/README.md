# Clef templates (Phase 03)

`clef_treble.png` and `clef_bass.png` are binary glyph templates used by
`src/clef_detector.py` for normalized cross-correlation.

## Properties

| File | Unicode | Size | Ink |
| --- | --- | --- | --- |
| `clef_treble.png` | U+1D11E MUSICAL SYMBOL G CLEF | 58 x 128 px | 255 on black |
| `clef_bass.png` | U+1D122 MUSICAL SYMBOL F CLEF (includes the two dots) | 120 x 128 px | 255 on black |

The PNGs follow the project's internal convention: **foreground (ink) = 255**,
background = 0. They are scaled to a canonical size at load time.

## How they were generated

They are **not** cropped from `samples/score.png`; they are rendered from an
independent font so the real-sample test is not self-referential.

```powershell
.venv\Scripts\python.exe tools\generate_clef_templates.py
```

Default font: `C:/Windows/Fonts/seguisym.ttf` (Segoe UI Symbol). The generator
refuses to write a template when the font lacks the glyph (it compares the
render against a private-use placeholder), and suggests using a music notation
font such as Bravura instead.

Visual check: the rendered shapes match the conventional printed G clef
(spiral with a tail below the staff) and F clef (curl with two dots to the
right) used in `samples/score.png`.

## Runtime dependency

None on fonts. `clef_detector.load_clef_templates()` only reads these PNGs, so
the shipped templates are the single source of truth at runtime.
