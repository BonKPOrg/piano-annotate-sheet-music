# Piano Sheet Music Note Detection & Annotation

A traditional computer-vision pipeline that finds noteheads in digital piano
sheet music, estimates their pitches and accidentals, writes the note names on
the score, and exports the detected notes as JSON.

> **Accuracy notice:** this is a computer-vision engineering project, not a
> verified music transcription service. Pitch and accidental accuracy on real
> sheet music has not been established by human review. Do not treat the output
> as a guaranteed transcription.

![Bundled sample score](samples/score.png)

## Contents

- [Project overview](#project-overview)
- [Features](#features)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Python API](#python-api)
- [Outputs](#outputs)
- [Example artifacts](#example-artifacts)
- [Tests](#tests)
- [Dependency strategy](#dependency-strategy)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)

## Project overview

### Purpose

Reading piano music requires mapping each notehead's vertical position to a
pitch using the clef of its staff. This project automates the mechanical part:

1. Find the staves, systems and measures.
2. Identify the treble or bass clef on each staff.
3. Find filled and hollow noteheads.
4. Map notehead positions to natural pitches and octaves.
5. Detect explicit sharps, flats and naturals and apply measure-scoped state.
6. Draw a note label near each identified notehead.
7. Export the structured result to JSON.

The repository also contains CLIs for an end-to-end run, manual notehead and
pitch review, template generation, and evaluation against human annotations.

### What the application detects

- Piano grand-staff pages with one or more systems per page.
- Treble and bass clefs.
- Filled and hollow noteheads, including ledger-line notes.
- Individual noteheads inside chords (without grouping them into chord objects).
- Natural pitch letter and octave.
- Explicit `♯`, `♭` and `♮` glyphs, their association with a notehead, and
  measure-scoped accidental state.
- Barlines and measure boundaries.

It does **not** recognize key signatures, time signatures, rhythm, note
duration, rests, ties or slurs. See [Limitations](#limitations).

### Traditional computer-vision approach

There is no machine-learning model. The implementation uses:

- grayscale conversion and inverse binarization;
- morphology and connected components;
- horizontal/vertical projection profiles and run lengths;
- normalized cross-correlation (NCC) template matching;
- geometric rules expressed in multiples of the staff space `u`;
- deterministic collision-aware text placement with Pillow.

Working in `u` rather than raw pixels keeps thresholds meaningful across
resolutions.

### Supported input characteristics

- A **digital**, reasonably sharp raster image of standard five-line piano
  sheet music.
- A white/light background with dark musical symbols.
- A piano grand staff, typically treble plus bass, with one or more systems on
  the page.
- Expected image formats are PNG, JPEG, TIFF and BMP (the formats named by the
  user-facing error message). The sample is a PNG.
- The bundled sample is small: **717 × 861 px** with staff spacing
  **u = 6 px**. Higher-resolution input is strongly preferred; glyph matching
  at `u = 6` is close to the practical limit.
- Handwritten or photographed music, multiple pages, and non-grand-staff
  layouts are outside the supported scope.

## Features

| Feature | Status |
| --- | --- |
| Image loading and fixed/Otsu binarization | Implemented |
| Staff line, system and measure detection | Implemented |
| Ledger-line detection | Implemented |
| Treble/bass clef detection with template matching | Implemented |
| Filled and hollow notehead detection | Implemented |
| Natural pitch and octave identification | Implemented |
| Explicit sharp/flat/natural detection | Implemented |
| Measure-scoped accidental state | Implemented |
| Collision-aware note labels | Implemented |
| Annotated PNG export | Implemented |
| Stable JSON export (schema version 1) | Implemented |
| Python API | `src.annotate_sheet_music()` |
| CLI | `main.py` |
| Per-phase debug artifacts | Implemented with `--debug` |
| Human notehead annotation/evaluation tools | Implemented under `tools/` |
| Pitch review workflow | Implemented, but the validation set is unreviewed |
| Key/time signatures, rhythm, rests, ties, slurs | Not supported |

## How it works

The top-level pipeline is:

1. **Preprocess** — load the image, convert to grayscale, binarize with an
   inverse fixed threshold by default.
2. **Page geometry** — detect staff lines, group them into staves/systems, find
   barlines, ledger lines and measures.
3. **Clefs** — locate and classify the treble/bass clef on each staff.
4. **Noteheads** — build a staff band, suppress lines/stems/beams, generate
   component/contour/template proposals, fuse and filter them, then assign each
   surviving head to one staff and measure.
5. **Pitches** — map each notehead centre to the nearest line/space for its
   clef and produce a natural pitch and MIDI number.
6. **Accidentals** — search left of each notehead, classify candidate glyphs,
   associate glyphs with heads, and apply measure-scoped state to produce the
   sounding pitch.
7. **Annotation** — plan a collision-aware label position for every identified
   notehead and draw the labels with Pillow.
8. **Export** — save the annotated PNG and a deterministic UTF-8 JSON document.

```mermaid
flowchart TD
    A[Input score image] --> B[preprocess_image]
    B --> C[detect_staff_geometry]
    C --> D[detect_clefs]
    D --> E[detect_noteheads]
    E --> F[identify_pitches]
    F --> G[detect_accidentals]
    G --> H[apply_accidental_state]
    H --> I[plan_and_annotate]
    I --> J[save_annotated_image]
    H --> K[export_annotation_result]
    J --> L[annotated_score.png]
    K --> M[notes.json]

    C -. debug=True .-> N[debug artifacts]
    D -. debug=True .-> N
    E -. debug=True .-> N
    F -. debug=True .-> N
    H -. debug=True .-> N
```

The modules are orchestrated by `src/pipeline.py`; the individual phases do not
call each other behind the pipeline's back.

## Architecture

| Module | Responsibility |
| --- | --- |
| `main.py` | CLI argument parsing, one call to `annotate_sheet_music()`, summary output, user-facing errors. |
| `src/pipeline.py` | End-to-end orchestration; validates inputs/outputs and returns `PipelineResult`. |
| `src/config.py` | Frozen `DetectionConfig` with `u`-relative thresholds and `DEFAULT_CONFIG`. |
| `src/models.py` | Geometry, notehead and pitch dataclasses shared across phases. |
| `src/image_processor.py` | Image loading, grayscale conversion and binarization. |
| `src/staff_detector.py` | Staff lines, systems, barlines, measures and ledger lines. |
| `src/clef_detector.py` | Clef candidate extraction and treble/bass classification. |
| `src/notehead_preprocessor.py` | Staff-band extraction, line/stem/beam suppression and ink restoration. |
| `src/notehead_detector.py` | Multi-channel notehead proposals, fusion, filtering, NMS and ownership. |
| `src/pitch_mapper.py` | Vertical position → diatonic letter/octave. |
| `src/pitch_detector.py` | Status-aware pitch API, MIDI numbers and pitch overlays. |
| `src/accidental_detector.py` | Accidental glyphs, notehead association and measure-scoped state. |
| `src/annotator.py` | Label planning, collision avoidance and Pillow rendering. |
| `src/exporter.py` | Stable schema-versioned JSON export. |
| `src/*_evaluation.py` | Independent notehead/pitch ground-truth evaluation helpers. |
| `tools/` | Manual annotation, pitch review, evaluation runners and template generators. |
| `tests/` | Synthetic and real-sample regression tests, fixtures and ground truth. |

## Requirements

- Python **3.12.x** (verified with Python 3.12.7).
- Git (for cloning).
- The direct dependencies in `requirements.txt`.
- A TrueType font is recommended for labels. The annotator prefers DejaVu Sans,
  which ships with Matplotlib, and falls back to other system fonts.

The project is run from the repository root. It is not currently packaged for
installation with `pip install .`; installing `requirements.txt` and running
`main.py` or importing `src` from the repository root is the supported setup.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/SBPhungNguyen1/piano-annotate-sheet-music.git
cd piano-annotate-sheet-music
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

If PowerShell blocks activation, allow it only for the current terminal
session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the tests

```bash
python -m pytest
```

Expected result for this revision: **676 collected, 675 passed, 1 xfailed,
0 failed**. The single xfail is a documented limitation involving overlapping
chord seconds. The test count and result are recorded in `PHASE11_REPORT.md`.

## Usage

### CLI syntax

The CLI is implemented in `main.py` and accepts:

```text
python main.py [image] [-o OUTPUT] [--debug] [--overwrite] [--font FONT]
               [--leader-lines] [--threshold 0-255] [--otsu]
```

| Argument | Meaning |
| --- | --- |
| `image` | Input image. Default: `samples/score.png`. |
| `-o`, `--output` | Output **directory** for `annotated_score.png` and `notes.json`. Default: `output`. |
| `--debug` | Write intermediate artifacts under `<output>/debug`. |
| `--overwrite` | Replace existing pipeline outputs. Without it, existing outputs cause an error. |
| `--font PATH` | Optional TrueType font for note labels. |
| `--leader-lines` | Draw leader lines from displaced labels to their noteheads. |
| `--threshold 0-255` | Override the fixed inverse binarization threshold (default `200`). |
| `--otsu` | Use Otsu binarization instead of the fixed threshold. |
| `-h`, `--help` | Show the CLI help. |

There are no other CLI flags. The full `DetectionConfig` is available through
the Python API.

### Normal execution

```bash
python main.py samples/score.png --output output --overwrite
```

`--overwrite` makes the example repeatable when `output/annotated_score.png` or
`output/notes.json` already exists. Omit it when writing to a new directory.

### Default input and output

```bash
python main.py
```

This reads `samples/score.png` and writes to `output/`. It will fail rather
than overwrite an existing export unless `--overwrite` is added.

### Debug execution

```bash
python main.py samples/score.png --output output/debug-run --debug --overwrite
```

Debug mode writes the 16 intermediate artifacts listed in
[Debug artifacts](#debug-artifacts). It is intended for inspection; it is
slower and produces many files.

### Custom output path

```bash
python main.py path/to/score.png --output output/my-score --overwrite
```

The output path is a directory, not a filename. The directory is created if it
does not exist.

### Binarization options

```bash
python main.py samples/score.png --output output/threshold-210 --threshold 210 --overwrite
python main.py samples/score.png --output output/otsu --otsu --overwrite
```

The fixed threshold is the default because it preserves the faint staff lines
in the bundled low-contrast sample. Otsu is available but may discard those
lines at this resolution.

### Label options

```bash
# On Windows, quote a path containing spaces or backslashes:
python main.py samples/score.png --output output/custom-font --font "C:\Windows\Fonts\arial.ttf" --overwrite

# Connect displaced labels to their heads:
python main.py samples/score.png --output output/leaders --leader-lines --overwrite
```

### Help

```bash
python main.py --help
```

### Exit status

- `0` — pipeline completed and artifacts were written.
- `1` — a user-facing error such as a missing file, unreadable image, blank
  page, invalid configuration, existing output, or write failure.

Errors are printed to stderr with an `error:` prefix and without a traceback.

## Python API

The public function is defined in `src/pipeline.py`:

```python
def annotate_sheet_music(
    image_path: str | Path,
    output_path: str | Path | None = None,
    config: DetectionConfig | None = None,
    *,
    debug: bool = False,
    font_path: str | Path | None = None,
    leader_lines: bool | None = None,
    overwrite: bool = False,
) -> PipelineResult:
    ...
```

### Minimal working example

Run this from the repository root after installing the dependencies:

```python
from src import annotate_sheet_music

result = annotate_sheet_music(
    "samples/score.png",
    "output/python-api-example",
    overwrite=True,
)

print(result.summary)
print("Annotated PNG:", result.annotated_image_path)
print("JSON:", result.json_path)
```

`result.summary` is a dictionary of counts and output paths. Important
`PipelineResult` attributes include:

- `page` — detected systems, staves, measures and noteheads;
- `noteheads` — Phase 04 noteheads in reading order;
- `pitch_results` — sounding pitch results after accidental state;
- `accidental_results` — detected glyphs and notehead associations;
- `annotation_placements` — label positions and statuses;
- `annotated_image_path`, `json_path` — written artifacts;
- `debug_paths` — artifact map, populated only when `debug=True`.

### Passing a configuration

```python
from dataclasses import replace

from src import annotate_sheet_music
from src.config import DEFAULT_CONFIG

config = replace(DEFAULT_CONFIG, threshold=210, use_otsu=False)

result = annotate_sheet_music(
    "samples/score.png",
    "output/python-config-example",
    config,
    overwrite=True,
)
```

`DetectionConfig` is frozen, so `dataclasses.replace()` is the supported way to
derive a modified configuration. All geometric thresholds are documented in
`src/config.py`.

### Common exceptions

| Exception | Cause |
| --- | --- |
| `FileNotFoundError` | Input image or requested font does not exist. |
| `IsADirectoryError` / `NotADirectoryError` | Input or output path is the wrong kind. |
| `ValueError` | Image cannot be decoded, configuration is invalid, or an output would overwrite the input. |
| `TypeError` | `config`, `debug` or `leader_lines` has the wrong type. |
| `PipelineError` | No staff geometry or systems were detected. |
| `FileExistsError` | Outputs exist and `overwrite=False`. |
| `OSError` | An image or JSON artifact cannot be written. |

## Outputs

A normal run creates two files in the output directory:

```text
<output>/
├── annotated_score.png
└── notes.json
```

### Annotated PNG

`annotated_score.png` is the original page with labels drawn near identified
noteheads. Labels use anti-aliased Pillow text with a white halo. Placement is
deterministic and avoids label-label and notehead collisions where possible.
Unresolved pitches receive no label. Leader lines are optional and off by
default.The image keeps the input page dimensions. For the bundled sample, the verified output is **717 × 861 RGB**, **81,053 bytes** for the current standard run.

### JSON export

`notes.json` is a UTF-8 JSON document with `metadata.schema_version = 1`.
The current schema has six top-level sections:

| Section | Contents |
| --- | --- |
| `metadata` | Schema version, generator, source path, image size, page staff space and coordinate conventions. |
| `summary` | System/staff/measure/notehead counts, pitch status counts, accidental counts and annotation counts. |
| `systems` | System IDs, bounding boxes, barlines and member staff IDs. |
| `staves` | Staff IDs, system/position, staff space, line coordinates, measures, clefs and ledger lines. |
| `notes` | One record per physical notehead, sorted by `notehead_id`. |
| `accidentals` | Detected glyph candidates and per-notehead associations. |

Useful fields on each `notes` record include:

| Field | Meaning |
| --- | --- |
| `notehead_id`, `staff_id`, `system_id`, `measure_index` | Stable identifiers and ownership. |
| `center_x`, `center_y`, `bbox` | Original-page coordinates; notehead boxes are inclusive. |
| `notehead_type` | `filled` or `hollow`. |
| `pitch_status` | `identified`, `unresolved`, `unsupported_clef` or `invalid_geometry`. |
| `letter`, `octave`, `pitch`, `midi` | Pitch and MIDI data when identified. |
| `natural_pitch`, `natural_midi` | Pitch before accidental state. |
| `explicit_accidental`, `effective_accidental` | Written and applied accidental, when present. |
| `sounding_pitch` | Final sounding spelling supplied by the pipeline. |
| `annotation` | Label text, position, bounding box and placement status, or `null`. |

Unresolved notes keep the notehead record but use `null` for pitch, MIDI and
annotation fields. The exporter does not invent a pitch. Coordinates refer to
the original page, with a top-left origin and x increasing right / y
increasing down. Annotation boxes are half-open; notehead boxes are inclusive.

The exporter does not include a timestamp, so it does not promise byte-for-byte
identity across all future runs, although the current sample run is
deterministic.

### Debug artifacts

With `--debug`, 16 non-empty artifacts are written under `<output>/debug/`:

| Artifact | Purpose |
| --- | --- |
| `binary.png` | Inverted binarized page for viewing. |
| `staff_geometry.png` | Detected staves, systems, barlines and measures. |
| `clefs.png` | Clef search regions and decisions. |
| `notehead_band.png` | Staff-band preprocessing view. |
| `notehead_line_mask.png` | Staff/ledger line mask. |
| `notehead_suppressed.png` | Band after line/stem/beam suppression. |
| `notehead_restored.png` | Restored notehead ink. |
| `notehead_candidates.png` | Fused candidates before final filtering. |
| `notehead_rejected.png` | Rejected candidates and reasons. |
| `notehead_detected.png` | Final notehead overlay. |
| `pitches.png` | Natural pitch labels and statuses. |
| `sounding_pitches.png` | Sounding pitch labels after accidental state. |
| `pitches.json` | Natural pitch report. |
| `pitches_report.txt` | Human-readable pitch report. |
| `accidentals.png` | Accidental glyph and association overlay. |
| `annotations.json` | Label placement table. |

## Example artifacts

The following tracked input is included:

- [`samples/score.png`](samples/score.png) — 717 × 861 sample piano score.

After running:

```bash
python main.py samples/score.png --output output --overwrite
```

the local (Git-ignored) artifacts are:

- `output/annotated_score.png` — annotated 717 × 861 PNG.
- `output/notes.json` — schema-version-1 JSON export.

For the current build on the bundled sample, verification found:

| Measurement | Value |
| --- | --- |
| Systems | 5 |
| Staves | 10 |
| Measures | 24 |
| Noteheads | 316 (294 filled, 22 hollow) |
| Identified pitches | 309 |
| Unresolved pitches | 7 |
| Accidental glyph candidates | 26 |
| Annotation labels | 309 |
| JSON note records | 316 |
| Annotated PNG size | 81,053 bytes |
| JSON size | 809,120 bytes |

These are **structural detection counts**, not an accuracy score. Human
verification of pitch accuracy is still pending.

## Tests

Run the full suite from the repository root:

```bash
python -m pytest
```

Useful variants:

```bash
# More readable per-test output without the configured quiet flag:
python -m pytest -o addopts= -v

# Only the end-to-end pipeline tests:
python -m pytest tests/test_pipeline.py
```

The suite covers preprocessing, page geometry, clefs, noteheads, pitch mapping,
accidental detection/state, annotation placement, JSON export, the public API,
the CLI, and end-to-end regression cases. The bundled real image is used in
structural/regression tests; this does not establish musical accuracy.

The single expected xfail is in `tests/test_notehead_detector.py` and documents
the strict same-x, overlapping `0.5u` chord-second case. Do not convert it to a
passing assertion without changing the detector behavior and documenting the
result.

## Dependency strategy

`requirements.txt` pins the **five direct dependencies** to versions verified
in the project environment:

| Package | Pinned version | Role |
| --- | --- | --- |
| `opencv-python` | `5.0.0.93` | Image I/O, morphology, contours, template matching. |
| `numpy` | `2.5.4` | Array operations throughout the pipeline. |
| `matplotlib` | `3.11.2` | DejaVu Sans font discovery and the interactive notehead annotation tool. |
| `Pillow` | `13.0.0` | Anti-aliased text labels and annotated-image saving. |
| `pytest` | `9.2.0` | Development/test runner. |

Transitive packages (for example, OpenCV/Matplotlib build dependencies) are
**not** pinned individually. Pip resolves them from the direct pins. This keeps
the requirement set small and avoids hard-coding platform-specific transitives.
No lockfile is used because the project is an application repository with a
small direct dependency surface, and the exact environment is documented here
and in `PHASE11_REPORT.md`.

The project is verified with Python **3.12.7** on Windows. Other Python
versions and platforms are not certified by this revision.

## Limitations

### Accuracy

- **Real-image pitch accuracy has not been established by human verification.**
- The pitch validation set contains **58 entries, 0 reviewed**. The evaluation
  tool refuses to produce metrics until review is complete.
- **Accidental accuracy on real sheet music has not been established.** It is
  verified only with the independent synthetic fixture, not a human-labelled
  real score.
- Notehead detection has human ground truth for systems 1–2 and systems 3–5,
  but those results do not validate pitch or accidental classification.
- There is no human readability or label-accuracy score for the annotated
  image.
- No 100% musical-accuracy claim is made anywhere in this project.

### Input and recognition

- The bundled sample has staff spacing **u = 6 px**, which is very small.
  Higher-resolution images are preferred, and recognition below this scale is
  not supported reliably.
- The input must be a digital score image, not handwritten notation or a
  perspective-distorted photograph.
- Only piano grand-staff layouts with standard five-line staves are supported.
- Key signatures are unsupported.
- Time signatures are unsupported.
- Rhythm and note duration are unsupported.
- Rests, ties, slurs and other articulation/phrasing marks are unsupported.
- Mid-system clef changes are unsupported.
- Chords are reported as individual noteheads; no chord grouping is produced.
- Same-x overlapping chord seconds separated by `0.5u` can still merge. This is
  the documented expected xfail.
- Seven notes on the bundled sample remain unresolved because their centres are
  too far from a valid lattice position at `u = 6`.
- Seven labels on the bundled sample are marked `least_obstructive`; labels can
  still overlap staff lines, beams or ledger lines even with the halo.
- Dense passages may displace labels far from their noteheads; leader lines are
  optional and off by default.
- Multi-page scores, batch processing and a progress display are not provided.

### Output and reliability

- If JSON export fails after the annotated PNG is written, the PNG is not rolled
  back.
- PNG writing is not atomic.
- There is no inter-process output lock; concurrent writers to the same output
  directory are unsafe.
- Debug runs can leave stale files in a reused debug directory.
- The CLI exposes only threshold/Otsu binarization and label options, not every
  `DetectionConfig` field.
- The pipeline is synchronous and has no streaming or cancellation support.

## Troubleshooting

### `output already exists ... pass overwrite=True`

The pipeline refuses to replace an existing export silently. Re-run with:

```bash
python main.py samples/score.png --output output --overwrite
```

### `no staff lines were detected`

Check that the image is a sharp, correctly oriented page with dark staff lines
on a light background. For low-contrast scans, try a fixed threshold other than
the default:

```bash
python main.py path/to/score.png --output output/threshold --threshold 210 --overwrite
```

Otsu is available with `--otsu`, but it may discard faint lines.

### `annotation font does not exist`

Pass an existing TrueType font path with `--font`, or omit the option and let the
annotator choose DejaVu Sans or another available font.

### PowerShell refuses to activate `.venv`

Use a process-scoped execution-policy override for the current terminal, then
activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Tests or CLI cannot import `src`

Run the commands from the repository root. This project is not installed as a
package, and `pytest.ini` adds the root to `pythonpath`.
