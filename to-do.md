# Piano Note Detector — TODO

> **Project:** Piano Sheet Music Note Detection & Annotation
> **Language:** Python
> **Core Library:** OpenCV, NumPy, Pillow
> **Testing:** pytest
> **Approach:** Traditional Computer Vision
> **Current Status:** Phases 01–11 implemented, tested and documented. Phase 12 is planned only (`PHASE12_PLAN.md`); no implementation, human review, or new accuracy claim. `src.annotate_sheet_music()` and the `main.py` CLI run Phases 01–08 in one call, writing `annotated_score.png` and `notes.json`. Phase 11 added `README.md`, pinned the five direct dependencies and verified installation, tests, CLI and artifacts in a fresh requirements-only environment. Real-image notehead metrics are measured on systems 1–2 and 3–5; Phase 06 detects explicit `#`/`b`/`♮` and applies measure-scoped state on an independent fixture; Phase 07 renders note labels on the real sample (309 labels); Phase 08 exports a stable UTF-8 JSON document. Real pitch and accidental accuracy are still not claimed.
> **Last revised:** 2026-11-14 — Phase 11 (documentation and finalization): README and Mermaid architecture; dependency pins (`opencv-python==5.0.0.93`, `numpy==2.5.4`, `matplotlib==3.11.2`, `Pillow==13.0.0`, `pytest==9.2.0`); clean-environment install with no broken requirements; full suite **676 collected, 675 passed, 1 xfailed**; CLI PNG/JSON byte-identical to baseline; input unchanged; 16 debug artifacts; no musical accuracy claim.

---

## 1. Project Overview

### 1.1. Objective

Build a Python function named `annotate_sheet_music()` that accepts a digital piano sheet music image containing both Treble Clef and Bass Clef, detects individual musical notes, identifies their pitches, and annotates note names above each notehead.

### 1.2. Input

- Piano grand staff sheet music (Treble + Bass Clef).
- White background with dark musical symbols.
- Standard five-line musical staves.
- A page may contain **one or more systems** (a system = one Treble staff + one Bass staff, braced together).
- The image is expected to be reasonably sharp. If staff spacing `u` is below 8 px, glyph recognition becomes unreliable (see 5. Risk R1).

### 1.3. Output

1. Annotated sheet music image.
2. List of detected notes, each with:
   - Note letter (A–G).
   - Accidental (#, b, natural).
   - Octave.
   - Clef.
   - Notehead center coordinates.
   - System, staff and measure index.
   - Confidence.
3. JSON export of the same results.

### 1.4. Scope

**Included:**

- Treble and Bass Clef identification.
- Staff line detection.
- System grouping (N systems per page).
- Barline detection and measure segmentation.
- Notehead detection (filled and hollow).
- Pitch and octave identification.
- Ledger-line note support.
- Explicit accidental detection (#, b, natural).
- Measure-scoped accidental state.
- Note annotation.
- Image and JSON export.

**Not included in the initial version:**

- Key signature recognition.
- Time signature recognition.
- Automatic chord recognition (individual noteheads of a chord are still reported).
- Rhythm and duration recognition.
- Rest, tie and slur recognition.
- Audio generation / playback.
- Web or mobile application.
- Handwritten or photographed sheet music.
- Machine learning.

### 1.5. Measured Facts About `samples/score.png`

These numbers drive every threshold in the plan. Everything below is in pixels except where noted.

| Property | Value |
| --- | --- |
| Image size | 717 × 861 |
| Staff space `u` (line-to-line distance) | **6 px** |
| Staff line thickness | 1 px |
| Staff height | 4u = 24 px |
| Systems on page | **5** |
| Staves on page | **10** |
| Staff lines on page | **50** |
| Treble→Bass gap inside a system | 39 px = 6.5u |
| System→System gap | 66 px = 11u |
| Approx. notehead size | 8 × 6 px (≈1.3u × 1.0u) |
| Key signature | none (C major / A minor) |
| Explicit accidentals | At least one inline sharp observed (system-2 bass staff); no exhaustive inventory |
| Content present | chords, half/whole notes, beamed 8ths, 16ths, rests, ledger lines, augmentation dots, text, system numbers, brace |
| Image quality | soft / compressed; staff lines fade from gray (~190) to black |

**Binarization finding (verified, closed):**

- Otsu picks threshold **131** on this image, so gray staff lines (~190) are classified as background. Only **32 of 50** lines survive.
- A fixed inverse threshold at **200** recovers **50 of 50** lines.
- Upscaling 3× before thresholding **hurts** line detection (47/50, thickened/merged rows). Do geometry at native resolution.
- **Status:** `binarize_image()` now defaults to the fixed inverse threshold **200**, and Phase 02's integration test confirms 50/50 lines on `samples/score.png`. Otsu remains available but is not the default. The binarization choice itself is closed; Phase 01's remaining open items are minor (missing unit tests in 01.7, intermediate-result validation/debug hooks, and documenting the inverted saved PNG).

**Grouping rule derived from the data:**

- gap ≈ 1u → next line of the same staff
- 2u < gap < 9u → second staff of the same system
- gap ≥ 9u → next system

---

## 2. Technical Decisions

These decisions replace or sharpen the original plan. Phases below assume them.

### D1. Work in staff-space units

Every geometric threshold is expressed as a multiple of `u`, never as a raw pixel count. `u` is measured per staff (median line gap). This keeps the pipeline resolution-independent.

### D2. Binarization

- **Verified default:** fixed inverse threshold at `200` (`THRESH_BINARY_INV`), configurable; retains 50/50 lines on `samples/score.png`.
- **Otsu is optional, not default/primary:** available via `use_otsu=True`; it keeps only 32/50 lines on the sample. If enabled, require the "all 5 lines per staff detected" check to pass.
- Validate binarization by line detection, not by eye.
- Optionally apply light denoising only if it does not erase 1 px lines.

### D3. Staff, system and measure geometry

- Horizontal lines: morphological opening with a `1 × 0.25·W` kernel, then connected components filtered by width.
- Ledger lines: same extraction, but short runs (< 8u); they are excluded from the staff model and kept separately for pitch support.
- Systems: group lines by the gap rule in 1.5. Validate exactly 5 lines per staff and 2 staves per system.
- Barlines: vertical opening with a `1 × 3u` kernel, height ≥ 4u, width < 1u. Exclude the brace at the left margin.
- Measures are numbered per system between barlines. This is a **hard dependency** for accidental scope in Phase 06.

### D4. Notehead detection — Hybrid Detection (official approach)

**Decision:** use **Hybrid Detection**, fusing three complementary channels. No single OpenCV technique survives filled heads, hollow heads, line intersections, stems and chords at `u = 6 px`. The detailed baseline is §04.0.

1. **Connected Components** — staff-line and stem/beam suppression is performed first as a separate operation. A small ellipse opening is then only an **initial cleanup** that trims residual thin strokes; it does not reliably remove every staff line, stem or beam. Connected components / contours supply exact boxes and centroids. Primary source for **filled** heads; fragile for hollow rings cut by a line.
2. **Contours + Hierarchy** — `RETR_CCOMP`/`RETR_TREE` exposes a child hole, which is the cheapest reliable test that a glyph is a ring rather than a filled blob. `fitEllipse`, extent, solidity and a line-aware fill ratio validate shape. Primary source for **hollow** heads; contours are corrupted when stems/beams/lines touch, so this channel needs the suppression stage and is not trusted alone.
3. **Template Matching** — multi-scale NCC (`TM_CCOEFF_NORMED`) with independent filled/hollow templates disagrees less when the head is glued to a stem, beam or line. It supplies a calibrated score and class hypothesis, but at ~8 × 6 px the response is noisy, so it is **evidence, not the sole detector**.

- **Fusion and source:** merge proposals from all three channels; keep `template_score`, `component_score` and `contour_score` independently (omit a key when that channel made no proposal; never zero-fill). `source` is `"component"`, `"contour"`, `"template"` or `"fused"`; contour-only detections are valid. Derive a combined confidence without overwriting channel evidence.
- **Duplicate rule (anisotropic NMS):** suppress two proposals only when `|dx| ≤ 0.45u` **and** `|dy| ≤ 0.35u`. This **supersedes** the earlier generic `0.8u` radius, which would delete chord seconds.
- **Chords:** chord seconds are ≈ `0.5u` apart vertically and must remain separate; never deduplicate by `x` alone. Chord thirds (`1u`) and larger intervals are always kept.
- **Validation:** component geometry (width 1.1–1.8u filled / up to 2.2u whole, height 0.8–1.2u, fill ratio), diatonic-lattice compatibility, and ellipse fit.
- **Exclude by region and size:** dots, rests, accidentals, clefs, barline fragments, title/system-number text.

### D5. Clef and accidental recognition

- Template matching on glyphs cropped to a normalized height. Templates live in `src/templates/`.
- Sanity prior for piano scores: upper staff = Treble, lower staff = Bass. Use the prior only as a tie-breaker, and flag conflicts instead of silently accepting them.
- Accidentals are only searched in a window left of the notehead: ≤ 2.5u horizontally, same vertical band as the note.

### D6. Annotation and fonts

- `cv2.putText` cannot render `♯ ♭ ♮`. Use **Pillow** (`PIL.ImageDraw`) with DejaVuSans, which contains U+266F, U+266D, U+266E.
- Draw a white halo/background behind each label so the music stays readable.
- Font size scales with `u`; labels are clamped inside image bounds.

### D7. Modules and configuration

```
src/
  __init__.py
  config.py              # DetectionConfig dataclass, all thresholds in u
  models.py              # StaffGeometry, Measure, Notehead, DetectedNote
  image_processor.py     # Phase 01 (exists)
  staff_detector.py      # Phase 02 (lines, systems, barlines, measures)
  clef_detector.py       # Phase 03
  notehead_preprocessor.py # Phase 04 (band, line/stem masks, restoration)
  notehead_detector.py   # Phase 04 (candidates, fusion, NMS, association)
  pitch_mapper.py        # Phase 05
  accidental_detector.py # Phase 06
  annotator.py           # Phase 07
  exporter.py            # Phase 08
  pipeline.py            # Phase 09 (public annotate_sheet_music)
  templates/             # clef / notehead / accidental PNGs
tests/
  conftest.py
  fixtures.py            # synthetic score generator (see D8)
  test_*.py
```

### D8. Testing strategy

The real sample is useful as a smoke test, but it is low-resolution, has only isolated inline accidentals and no key signature, and its exact note count is tedious to label. Therefore:

- Build a **synthetic score generator** in `tests/fixtures.py` that draws staves at a controlled `u` (16 px), places noteheads at exact known y positions, and can add clefs, barlines, stems, beamed groups, accidentals and ledger lines.
- Unit tests use synthetic fixtures with exact expected values.
- The real sample is used for integration/smoke tests with structural assertions (10 staves, 5 systems, `u` ≈ 6, accidental inventory not exhausted).
- Obtain or create a second real fixture containing explicit `#`, `b` and `♮` before Phase 06.

### D9. Pitch model

Use a diatonic index instead of ad-hoc letter tables:

- `C0 = 0, D0 = 1, ... B0 = 6, C1 = 7, ...`
- Reference lines: Treble bottom line `E4 = 30`; Bass bottom line `G2 = 18`.
- `steps = round((y_bottom_line - y_note_center) / (u / 2))`
- `index = reference_index + steps`; `letter = "CDEFGAB"[index % 7]`, `octave = index // 7`.
- Flag a note when the fractional part of the step is > 0.3, i.e. the center is not close to a line/space.

**Implementation:** `src/pitch_mapper.py` (Phase 05) for the lattice math, plus `src/pitch_detector.py` (see 05.6) for statuses, MIDI and the overlay. It uses `staff.line_y[-1]` and `staff.staff_space`, resolves the clef only from `staff.clef`/an explicit argument, and returns `NotePitch`/`PitchResult` records with letter, octave, pitch string, confidence, error and ledger count.

### D10. Error handling

- Invalid path / unreadable image → `FileNotFoundError` / `ValueError` with the path.
- No staves found → `ValueError("No staff lines detected")`.
- Staff without a confident clef → fall back to the piano prior and mark `clef_confident=False`.
- Never silently return an empty annotation on a readable score.

---

## 3. Development Roadmap

## Phase 00 — Project Initialization

### 00.1. Environment Setup

- [x] Install Python 3.
- [x] Create project directory.
- [x] Create Python virtual environment.
- [x] Activate virtual environment.
- [x] Install dependencies.
- [x] Create `requirements.txt`.
- [x] Initialize Git repository.
- [x] Create `.gitignore` (`.venv/`, `__pycache__/`, `output/`).

### 00.2. Project Structure

- [x] Create `samples/` directory.
- [x] Create `output/` directory.
- [x] Create `src/` directory.
- [x] Create `tests/` directory.
- [x] Create `src/__init__.py`.
- [x] Create `main.py`.
- [ ] Create `src/templates/` directory.
- [ ] Create module skeleton from D7.

### 00.3. Dependencies

- [x] Install OpenCV.
- [x] Install NumPy.
- [x] Install Matplotlib.
- [x] Install Pillow. *(present transitively via Matplotlib — add explicitly)*
- [x] Install pytest.
- [x] Pin versions in `requirements.txt` (`pytest` and `Pillow` included; five direct packages pinned).

**Acceptance Criteria:**

- [x] Python environment works.
- [x] All dependencies import successfully.
- [x] Project can execute `python main.py`.

---

## Phase 01 — Image Preprocessing

**Objective:** Load the input image and produce a binary image in which **both musical symbols and staff lines** are preserved.

### 01.1. Image Loading

- [x] Implement `load_image()`.
- [x] Read image using OpenCV.
- [x] Validate image path.
- [x] Handle invalid or unsupported images.
- [x] Return image in BGR format.

### 01.2. Grayscale Conversion

- [x] Implement `to_grayscale()`.
- [x] Convert BGR image into grayscale.
- [x] Verify output dimensions.
- [x] Verify pixel values range from 0 to 255.

### 01.3. Binary Thresholding

**Verified default:** `binarize_image()` uses a **fixed inverse threshold of `200`** (`use_otsu=False`). This default retains **50/50** staff lines on `samples/score.png`. Otsu remains an optional alternative via `use_otsu=True`; it is **not** the default because it selects `131` on this sample and keeps only **32/50** lines.

- [x] Implement `binarize_image()`.
- [x] Support Otsu thresholding as an optional path.
- [x] Use inverse binary threshold.
- [x] Ensure foreground pixels are white (255).
- [x] Ensure background pixels are black (0).
- [x] Use a configurable fixed inverse threshold as the verified default (`200`).
- [x] Verify all 50 staff lines survive on `samples/score.png` with the default threshold.
- [x] Keep Otsu as an optional alternative, not the default/primary approach.

### 01.4. Preprocessing Pipeline

- [x] Implement `preprocess_image()`.
- [x] Combine image loading, grayscale conversion and thresholding.
- [x] Return original image, grayscale image and binary image.
- [ ] Add automated validation of intermediate results (shape, dtype, value range).
- [ ] Add per-stage debug artifact saving to `output/debug/` (not implemented).

### 01.5. Save Intermediate Images

- [x] Implement `save_binary_image()`.
- [x] Create output directory automatically.
- [x] Save the binary image to `output/binary.png`.
- [x] Handle image export errors.
- [ ] Document in code/README that the saved file is inverted for viewing (`255 - binary`).

### 01.6. Visualization

- [x] Display original image.
- [x] Display grayscale image.
- [x] Display binary image.
- [x] Compare the three processing stages using Matplotlib.

### 01.7. Testing

- [ ] Test image loading.
- [ ] Test invalid image paths.
- [ ] Test grayscale conversion.
- [ ] Test binary image dimensions.
- [ ] Test binary pixel values.
- [ ] Test image export.
- [x] Test that binarization retains all 50 staff lines on the sample.
- [x] Shared synthetic score fixture with known geometry exists in `tests/fixtures.py` (used by later phases; it is not itself a Phase 01 unit test).

**Acceptance Criteria (verified items checked only):**

- [x] Input image loads successfully.
- [x] Grayscale image is generated correctly.
- [x] Binary image separates musical symbols from the background.
- [x] No unnecessary morphological operations destroy musical symbols.
- [x] The binary output can be saved (`output/binary.png`) and the original/grayscale/binary stages can be displayed and inspected via Matplotlib.
- [x] Staff lines are not lost during binarization (50/50 with the default threshold 200).
- [ ] Per-stage debug artifacts are written to `output/debug/` (open in 01.4).
- [ ] The inverted-for-viewing save convention is documented (open in 01.5).
- [ ] Phase 01 unit tests cover loading, invalid paths, grayscale, dimensions, pixel values and export (open in 01.7).

**Status:** implementation is done for the verified default path, but Phase 01 is **not fully closed**; the unchecked items above remain open. Do not mark them complete without tests or code evidence.

**Expected Output:** `output/binary.png` (current); `output/debug/` remains an open deliverable.

---

## Phase 02 — Staff, System and Measure Geometry

**Objective:** Recover the full page structure: 50 staff lines → 10 staves → 5 systems → measures, plus a measured `u` per staff.

### 02.1. Horizontal Line Detection

- [x] Apply morphological opening with a `1 × 0.25·W` horizontal kernel.
- [x] Extract connected components and keep components wider than 0.3·W.
- [x] Merge collinear components (y within 1.5 px, small horizontal gaps).
- [x] Sort lines top to bottom.
- [x] Detect short horizontal runs separately as ledger lines.
- [x] Preserve ledger lines on their nearest staff for Phase 05.

### 02.2. Staff and System Grouping

- [x] Measure `u` from the smallest recurring line gap, refined by the median.
- [x] Group with the D3 rule: ≈1u same staff, 2u–9u paired staff, ≥9u new system.
- [x] Repair a missing line from the expected 5-line lattice.
- [x] Trim accidental extra lines with the most evenly spaced 5-line window.
- [x] Warn on a system that contains fewer than two staves.
- [x] Store system and staff IDs.

### 02.3. Barline and Measure Segmentation

- [x] Detect barlines by column coverage over the full system (≥ 0.85).
- [x] Exclude the brace and margins.
- [x] Fall back to cross-staff agreement when the system-wide pass fails.
- [x] Merge double and repeat barlines within 2.5u.
- [x] Split each system into measures and number them left to right.
- [x] Clamp the right boundary when a courtesy time signature extends past the final barline.
- [x] Store measure boundaries per staff.

### 02.4. Geometry Model

- [x] Implement `StaffGeometry` (staff_id, system_id, position, staff_space, line_y[], bbox, measures[], ledger_lines[]).
- [x] Implement `Measure` (index, x_start, x_end).
- [x] Implement `SystemGeometry` and `PageGeometry`.
- [x] Serialize geometry (`to_dict`, `summary`) for debugging and JSON.

### 02.5. Visualization

- [x] Draw detected lines on the original image.
- [x] Color each system differently.
- [x] Draw barlines, ledger lines and measure numbers.
- [x] Save `output/debug/staff_geometry.png`.

### 02.6. Testing

- [x] Synthetic single-system fixture.
- [x] Synthetic three-system fixture.
- [x] Real sample: exactly 50 lines, 10 staves, 5 systems.
- [x] Real sample: `u` ≈ 6 px for every staff.
- [x] Missing-line robustness (erase one line in the fixture).
- [x] Barline count and measure ranges on the sample.
- [x] Real sample: measure counts match the printed numbers `[3, 6, 5, 5, 5]`.
- [x] Vertical stem is not reported as a barline.
- [x] Ledger line is not treated as a staff line.
- [x] Blank image raises `ValueError`.
- [x] Geometry is JSON-serializable.
- [x] Visualization is drawn and saved.

**Acceptance Criteria:**

- [x] 50/50 lines detected on `samples/score.png`.
- [x] 10 staves grouped into 5 systems, 2 staves each.
- [x] Consistent `u` per staff (no line spilling across systems).
- [x] Barlines and measures detected for every system.
- [x] Ledger lines are not treated as staff lines.

**Implementation:**

- `src/config.py` — `DetectionConfig` with all thresholds in units of `u`.
- `src/models.py` — `PageGeometry`, `SystemGeometry`, `StaffGeometry`, `Measure`, `HorizontalLine`.
- `src/staff_detector.py` — detection, grouping, barlines, measures, visualization.
- `tests/fixtures.py` — synthetic grand-staff generator.
- `tests/test_staff_detector.py` — 16 tests.

**Demo:** `python -m src.staff_detector`

**Expected Output:** `output/debug/staff_geometry.png`

---

## Phase 03 — Clef Identification

**Objective:** Identify which staff is Treble and which is Bass, per system.

### 03.1. Clef Region Extraction

- [x] Define the start region of each staff (staff left edge to first barline).
- [x] Exclude the brace, system number and time signature.
- [x] Extract candidate glyphs and normalize to a fixed height.
- [x] Keep the largest glyph nearest the staff start as the clef candidate.

### 03.2. Clef Identification

- [x] Build G-clef and F-clef templates at the measured `u`.
- [x] Template-match with normalized cross-correlation.
- [x] Accept above a confidence threshold; otherwise fall back to the piano prior.
- [x] Upper staff → Treble, lower staff → Bass; log conflicts.
- [x] Store `clef`, `clef_confidence`, `clef_source` per staff.

### 03.3. Testing

- [x] Synthetic Treble Clef.
- [x] Synthetic Bass Clef.
- [x] Real sample: all 5 upper staves = Treble, all 5 lower staves = Bass.
- [x] Deliberately swapped fixture must raise a conflict flag.
- [x] Staff-to-clef association.

**Acceptance Criteria:**

- [x] Every staff has a clef with confidence and source.
- [x] The sample assigns 5 Treble and 5 Bass correctly.
- [x] Unrecognized clefs do not crash the pipeline.

**Implementation:**

- `src/clef_detector.py` — region extraction, staff-line removal, candidate
  filtering, glyph normalization, NCC template matching, prior fallback,
  conflict flagging, visualization.
- `src/templates/clef_treble.png`, `clef_bass.png` — independent glyph
  templates rendered from Segoe UI Symbol (not cropped from the sample).
- `tools/generate_clef_templates.py` — offline template generator.
- `src/config.py` — `clef_*` thresholds (all in units of `u`).
- `src/models.py` — `StaffGeometry.clef_conflict`.
- `tests/fixtures.py` — `draw_clef()` and `make_score_image(clefs=...)`.
- `tests/test_clef_detector.py` — 21 tests.

**Demo:** `python -m src.clef_detector`

**Expected Output:** `output/debug/clefs.png` plus one record per staff.

**Verified on `samples/score.png`:** 10/10 staves assigned by template
matching (`clef_source="template"`, no conflicts). Confidence 0.265–0.416.
`clef_min_score=0.25` and `clef_min_margin=0.10` are provisional: the lowest
bass score (staff 10, 0.265) is close to the score floor, while the class
margin (≈0.12) remains decisive.

**Design notes:**

- The roadmap originally said “build templates at the measured `u`”. Templates
  are instead canonical-size and every candidate glyph is normalized to a
  64×64 canvas, which makes matching resolution-independent without
  regenerating templates per image.
- Staff-line removal is data-driven: rows near a known `line_y` whose ink
  covers ≥ 55% of the region are erased, then a `u`-scaled vertical closing
  reconnects the glyph.
- The two F-clef dots are attached only when they form a vertically aligned
  pair separated by about one staff space (avoids time-signature fragments).
- A shape plausibility check rejects confident matches whose height is wrong
  for the class (G clef ≈ 6–7u, F clef ≈ 3u).
- The piano prior is used only when template evidence fails; a template result
  that contradicts the prior is kept and marked with `clef_conflict=True`.

---

## Phase 04 — Notehead Detection

**Objective:** Detect filled and hollow noteheads, including chords and ledger-line notes, without confusing stems, beams, rests, dots, clefs or text.

**Implementation status:** **Implemented, audited, tested, equipped with an independent ground-truth workflow and measured on the real image** (2026-11-12), following the approved Hybrid Detection baseline. The modules, templates, configuration, tests, annotation tool and evaluator exist, and the demo pipeline runs Phases 01→05. Two complete systems of `samples/score.png` are human-annotated (116 notes, staff IDs 1–4) and evaluated; Fix 1 (04.10) recovered all seven staff-1 missed heads, Fix 2 (04.11) removed seven beam FPs, and Fix 3 (04.12) recovered all three hollow ledger-chord misses and the two type errors, and Fix 4 (04.13) removed the tempo/time-signature numeral false positives, and Fix 5 (04.14) removed the beam-bar false positives. Remaining open items: reliable separation of *overlapping same-`x`* chord seconds (`0.5u`), which can still merge when their ink touches (tracked by a strict `xfail`), and residual beam-wedge/text false positives. See 04.6 for the verified detector evidence, 04.8 for the Step 6 workflow, 04.9 for the error analysis, and 04.10–04.14 for the fixes.

### 04.0. Implementation Plan (approved baseline)

#### 04.0.1. Decision: hybrid detector, not a single algorithm

No single OpenCV technique handles filled heads, hollow heads, line intersections, stems and chords at `u = 6 px`. The recommended design fuses three weak but complementary signals:

1. **Filled-notehead channel** — staff-line and stem/beam suppression runs first as separate operations (horizontal and vertical morphology restricted to known rows/columns). A small ellipse opening (`ellipse ≈ 3×2 px` at `u = 6`) is used **only as an initial cleanup** to trim residual thin strokes before connected components / contours provide exact boxes. It does **not** reliably remove all staff lines, stems or beams.
2. **Hollow-notehead channel** — staff lines are suppressed, gaps are bridged with a row-limited vertical closing (only across erased line rows), and contours with a child hole (plus a line-aware ring fill ratio) identify rings. A blanket close is avoided because it would fill the hole at `u = 6`.
3. **Template channel** — NCC with independent filled/hollow templates over the `0.9u`, `1.0u`, `1.1u` scales supplies robustness when the head is cut by a line or glued to a stem/beam.

Candidates from all channels are merged, scored, filtered and de-duplicated. This is the official **Hybrid Detection** approach recorded in D4: Connected Components, Contours + Hierarchy, and Template Matching are complementary channels, and none of them is trusted alone. The earlier pure-NCC-as-primary assumption is too fragile at 8 × 6 px.

#### 04.0.2. Algorithm evaluation summary

| Approach | Filled | Hollow | Lines / stems / beams | Chords | Cost | Role |
| --- | --- | --- | --- | --- | --- | --- |
| Connected components after line removal | Strong | Fragile (ring may split) | Needs line and stem suppression; stems make tall components | Stems/beams merge; filters must cope | O(P) | Filled primary + box source |
| Contours + hierarchy + `fitEllipse` | Strong | Strong (child hole) | Contour is corrupted when attached; ellipse fit noisy | Chord contours may touch | O(P) | Hollow primary + shape validation |
| Morphology (open/close/top-hat) | Strong | Weak (thin ring erased) | Best tool for line/stem/beam suppression | Neutral | O(P·K) | Preprocessing, not classification |
| Template matching (NCC) | Strong | Strong | Tolerates stems/beams; lines bias the score | One peak per head; NMS must allow 0.5u vertical stacks | O(P·t) per scale | Evidence channel + confidence |
| Hough / ellipse shape detection | Medium | Medium | Needs clean contours | Poor at 6 px | O(P) | Not primary; `fitEllipse` validation only |
| Projection profiles | — | — | Great for line/stem/barline localization | Cannot separate stacked heads | O(P) | Auxiliary masks and region limits |

**Rejected as primary:** pure CC/contour filtering (stems and beams destroy aspect ratios), pure Hough (no robust ellipse Hough in OpenCV; tiny heads), machine learning (out of scope).

#### 04.0.3. Module architecture

```
src/
├── notehead_preprocessor.py   # band extraction, line/stem masks, restoration
├── notehead_detector.py       # candidates, fusion, NMS, association, viz, demo
├── models.py                  # + Notehead dataclass, StaffGeometry.noteheads
├── config.py                  # + notehead_* thresholds (u-relative)
└── templates/
    ├── notehead_filled.png
    └── notehead_hollow.png
tools/
└── generate_notehead_templates.py
tests/
├── fixtures.py                # + draw_notehead, make_notehead_score
├── test_notehead_detector.py
└── test_notehead_preprocessor.py
```

Reused unchanged: `image_processor.py`, `staff_detector.py`, `clef_detector.py`. `models.py` and `config.py` receive **additive** changes only.

Templates: render U+1D158 (black notehead) and U+1D157 (void notehead) from Segoe UI Symbol. Both glyphs were verified present (59 × 60 px masks at 256 pt) and look like conventional rotated noteheads. Same provenance rules as the clef templates: generated offline, stored as ink = 255 PNGs, no runtime font dependency, independent of `samples/score.png`.

#### 04.0.4. Contracts and data model

```python
@dataclass
class Notehead:
    notehead_id: int
    staff_id: int
    system_id: int
    measure_index: int | None
    center_x: float
    center_y: float
    bbox: tuple[int, int, int, int]   # (left, top, right, bottom), inclusive, page coords
    notehead_type: str                 # "filled" | "hollow"
    confidence: float
    source: str                        # "component" | "contour" | "template" | "fused"
    evidence: dict[str, float] = field(default_factory=dict)
```

**Bounding-box convention:** `bbox = (left, top, right, bottom)` uses **page** coordinates, all inclusive. Therefore `width = right - left + 1`, `height = bottom - top + 1`, and the centre is `((left + right) / 2, (top + bottom) / 2)`. This matches the inclusive convention of `HorizontalLine.width` and avoids the off-by-one ambiguity between OpenCV `boundingRect` (`x + w`) and inclusive corners.

- `StaffGeometry` gains `noteheads: list[Notehead]`; `to_dict()` includes them.
- Public API: `detect_noteheads(binary, page, config=DEFAULT_CONFIG) -> list[Notehead]`.
- Contract: reads `binary` plus `StaffGeometry` (`line_y`, `staff_space`, `measures`, `ledger_lines`, `clef`); fills `staff.noteheads`; returns the flat list sorted by `(staff_id, measure_index, x, y)`.
- The input `binary` is never modified; all suppression happens on staff-band copies. A test must assert the array is byte-identical before and after.
- `evidence` keeps the channels independent: include `template_score`, `component_score`, `contour_score` when that channel made a proposal, and **omit** a key when it did not (never use `0.0` as a placeholder). Derived diagnostics (`fill_ratio`, `lattice_error`, `band_distance`) are stored separately from channel scores. Fusion must never overwrite one channel's score with another's.
- `source` semantics: `"component"` = only the connected-components channel supported the head; `"contour"` = only the contour/hierarchy channel supported it (valid, especially for hollow heads); `"template"` = only NCC; `"fused"` = two or more independent channels supported it. Contour-only detections must not be relabelled as template/fused. `source` never encodes staff assignment or notehead type.
- Ownership: every accepted physical head has exactly one owning `staff_id`. `staff.noteheads` and the returned flat list are two views of the same objects, never duplicate copies.
- `notehead_table(list[Notehead]) -> list[dict]` for the demo/JSON.
- Preprocessor API: `extract_staff_band`, `build_line_mask`, `build_stem_mask`, `remove_lines_from_band`, `restore_notehead_ink`, `save_preprocessing_debug`.
- Visualisation API: `draw_noteheads(image, page, rejected=None, show_rejected=False)`, `save_notehead_visualization`.

#### 04.0.5. Detection pipeline

1. **Staff band** — crop `binary` from `top - 4u` to `bottom + 4u`, full staff width. Carry `(x_offset, y_offset)` so all results are page coordinates.
2. **Units** — convert every threshold from `u`; keep native resolution. No whole-page resampling.
3. **Line suppression (copy only)** — horizontal opening with a `1 × 2u` kernel yields staff/ledger/beam strokes; intersect with rows near known `line_y`, plus ledger rows when the Phase 02 heuristic provides them. Subtract on the copy only. Bridge the erased rows only, with a vertical closing of ~`0.35u` (not a blanket close, which would fill hollow heads). Ledger rows are **heuristic support**: they may sharpen the mask, but they are never a mandatory filter and a missed ledger must not drop a note.
4. **Stem/beam suppression (separate operation)** — `1 × 2u` vertical opening isolates stems and barlines; subtract from the working copy. Long horizontal beams are covered by the horizontal mask. Short/curved flags and residual attachments may survive; they are not assumed to be removed.
5. **Filled candidates** — ellipse opening (~`0.5u × 0.35u`) used **only as initial cleanup** after the separate line/stem suppression in steps 3–4. It trims residual thin strokes but does not guarantee removal of every stem, beam or line fragment; surviving attachments must be handled by shape filtering and the independent template channel. Then CC/contour stats with bbox `0.6–2.6u × 0.45–1.6u`, area `0.25–3.0u²`, fill ratio ≥ 0.55.
6. **Hollow candidates** — contour hierarchy on the line-suppressed copy: outer contour `0.8–2.6u × 0.6–1.7u`, inner hole area ≥ `0.08u²`, ring fill ratio `0.18–0.55`. A line-aware fill ratio excludes rows within `±0.2u` of a staff line so a bisected ring is still measurable.
7. **Template proposals** — NCC (`TM_CCOEFF_NORMED`, fallback comparison with `TM_CCORR_NORMED`) at three scales, peaks extracted with local maxima; provisional score ≥ 0.40. Keep the best scale and class per peak.
8. **Fusion and classification** — merge proposals within `0.45u` × `0.35u`; choose `filled`/`hollow` from hole evidence and template class; confidence = weighted combination of template score and shape plausibility, with per-channel evidence retained.
9. **False-positive filters** — size/aspect, ellipse fit, centre-on-lattice (`distance to k·u/2 ≤ 0.3u`), exclusion of the clef/time-signature zone (`x < staff.left + 5u`), barline columns (`±0.35u`), title/text (`outside the band`), dots (`area < 0.25u²`), rest-like shapes (`height > 1.6u` or `width/height > 2.2`), and ledger-line-only strokes (thin and long). A candidate must not be mostly inside another accepted head.
10. **NMS and chord policy** — suppress only near-identical centres (`|dx| ≤ 0.45u` **and** `|dy| ≤ 0.35u`). Never suppress by x alone: chord seconds differ by `0.5u` vertically.
11. **Association and ownership** — both tests are **hard gates**, not alternatives: (a) the centre must lie in `[staff.top - 4u, staff.bottom + 4u]`, **and** (b) it must be lattice-compatible (`|y - (top + k·u/2)| ≤ 0.3u`). Because the ±4u margins overlap, several staves can pass both gates. Resolve ownership deterministically on the **fused** candidate (not per band): among passing staves, minimise the tuple `(d_body, lattice_error, staff_id)`, where `d_body = 0` inside `[staff.top, staff.bottom]` and otherwise the vertical gap to that extent, `lattice_error` is the distance to the nearest half-space, and `staff_id` is the final tie-break. Maintain one global ownership map keyed by the fused head so each physical head is written to exactly one staff; remove it from all other candidate sets. Reject a head that fails either gate instead of forcing it onto the nearest staff. `measure_index` from `x_start ≤ x < x_end`; sort left→right, low→high.
12. **Debug output** — save the intermediate preprocessing images (`notehead_band.png`, `notehead_line_mask.png`, `notehead_suppressed.png`, `notehead_restored.png`) and the three result images; see 04.0.7.

**Staff-line removal risk (explicit):** a 1 px line through a 6 px head removes ~17% of its height and splits it. Mitigations: subtract only near known lines, close vertically, keep the original for line-aware fill measurements, and keep the independent template channel. A note must never be rejected solely because line removal fragmented it.

#### 04.0.6. Testing plan

Fixtures (independent of the detector templates):

- `draw_notehead(image, x, y, kind, staff_space, stem=False, beam=False, ledger=False)` using `cv2.ellipse` (filled) and two ellipses (hollow). Parametric shapes avoid a self-referential template test.
- `make_notehead_score()` places heads at exact line/space coordinates and returns the ground-truth centres.

Unit tests (~24–28):

| Area | Cases |
| --- | --- |
| Preprocessing | band clipping/origin; line mask suppresses 1 px lines but keeps a filled head; stem mask does not erase the head; closing reconnects a bisected head; ellipse opening is treated as cleanup only, not as the stem/beam suppressor |
| Filled detection | on a line; in a space; with a stem; with a beam; on a ledger line |
| Hollow detection | half note; whole note; hollow head crossed by a line |
| Chords | stacked thirds (`1u`) and seconds (`0.5u`) all reported separately |
| False positives | quarter/eighth/whole rest, augmentation dot, accidental, clef, barline, system-number text → zero detections |
| Deduplication | two overlapping proposals → one head; two chord heads 0.5u apart → two heads |
| Source/evidence | contour-only hollow head → `source="contour"`; template-only → `"template"`; multi-channel → `"fused"`; absent channel keys are omitted, not zero-filled |
| Association | upper/lower staff, measure index, sort order, JSON; candidate in overlapping ±4u bands assigned to exactly one staff by `(d_body, lattice_error, staff_id)`; no duplicate insertion |
| Robustness | `u = 12/16/24`; empty page; no candidates; invalid input |
| Real sample | structural assertions: all 10 staves processed, every head has a valid staff/measure, no duplicates, plausible count per system |

Integration: run Phases 01→04 end to end. Manual ground truth for **two complete systems** of `samples/score.png` (centres + type) before tuning thresholds; report precision/recall/F1. This is required because `u = 6 px` is below the preferred 8 px.

Acceptance metrics: synthetic recall ≥ 95%, zero false positives on the negative fixtures; real-sample two-system review ≥ 90% recall and ≤ 10% false positives, with every error classified (missed hollow, merged chord, rest FP, etc.).

#### 04.0.7. Debug images

| Image | Content |
| --- | --- |
| `output/debug/notehead_band.png` | Original binary staff band, before any suppression (per staff or montage); proves the input region |
| `output/debug/notehead_line_mask.png` | Staff/ledger/beam rows selected for removal, over the band |
| `output/debug/notehead_suppressed.png` | Band after line and stem subtraction, before repair |
| `output/debug/notehead_restored.png` | Band after row-limited bridging/restoration of head pixels that overlapped lines |
| `output/debug/notehead_candidates.png` | Every raw proposal before filtering/NMS, colour-coded by channel (filled CC, hollow contour, template), with score and thin bbox |
| `output/debug/notehead_detected.png` | Accepted heads: bbox, centre dot, staff/measure id, type and confidence; staff bands outlined faintly |
| `output/debug/notehead_rejected.png` | Rejected proposals with a reason tag (`size`, `aspect`, `lattice`, `region`, `low_score`, `duplicate`, `rest_like`) |

The four preprocessing images are written from staff-band copies only; the saved page image is never the mutated working buffer.

A clean output set is also written under `output/clean/`: `notehead_clean_page.png`, `notehead_clean_staff_01..10.png` and `notehead_clean_system_01..05.png`. These contain bounding boxes and centres only, with no text labels or staff bands. Filled heads use solid boxes, hollow heads dashed boxes. `render_noteheads(..., staff_id=...)` / `(..., system_id=...)` produces a selectable view; `draw_noteheads()` remains the detailed diagnostic view.

#### 04.0.8. Known limitations and expected failures

- At `u = 6 px` a head is 8 × 6 px; ±1 px centre error equals ±0.33 pitch steps (`u/2 = 3 px`). Phase 05 must round with a confidence flag and preferably use a moment-based sub-pixel centre.
- Filled vs hollow can be confused when a staff line bisects the ring or when closing fills the hole. The type is reported with confidence; the centre remains usable.
- Chord seconds (`0.5u` apart) can merge into one component at low resolution; anisotropic NMS plus template peaks are the mitigation, but some merges are expected and must be reported.
- Whole/half rests and augmentation dots are the most likely false positives; they are covered by size/aspect/fill negatives.
- Accidentals touching a head can enlarge the bbox; Phase 06 will associate them. Phase 04 must not silently absorb them.
- Ledger-line notes near the band margin may be clipped; `4u` margins cover two ledger lines. Phase 02 `ledger_lines` is heuristic (119 noisy segments on the sample), so Phase 04 may use it to sharpen masks but must never require it.
- Stems, beams and slurs that touch a head may bias confidence; the confidence value is diagnostic, not a guarantee.
- Residual real-sample false positives are documented rather than hidden: beam edges around staff 7 `(349–362, 591/595)` and staff 8 `(81/84/87, 665)`, `(131/135/138, 669)`, `(153/156/159, 665)`, plus one false hollow at `(218,727)` where the template window straddles a stem/flag fragment and the upper-right edge of a filled head.
- Clef-glyph rejection depends on Phase 03 having labelled the staves (`main.py` runs `detect_clefs` first). Without that call, bass-clef ink is accepted as noteheads; the tested production order is required and is covered by a test.
- Template font mismatch lowers absolute NCC scores, exactly as with clefs; thresholds are provisional and calibrated on synthetic + two-system ground truth.
- The ±4u staff bands overlap; a note near the midpoint between staves can pass both gates. Ownership is deterministic `(d_body, lattice_error, staff_id)`, so it is assigned once, but a genuine cross-staff/ledger note may still be owned by the nearer staff and should be flagged rather than duplicated.
- The ellipse opening is cleanup only. Residual stems, beams, flags or line fragments can survive and inflate a candidate; shape filters and the template channel must cope, and no candidate is accepted on morphology alone.
- Cross-staff voices, grace notes, percussion notation, and noteheads in text/tablature are out of scope.

#### 04.0.9. Definition of Done

- [x] `notehead_preprocessor.py` and `notehead_detector.py` exist with the contracts above; Phase 01–03 logic untouched.
- [x] Config contains only `u`-relative `notehead_*` thresholds; models contain `Notehead` and `StaffGeometry.noteheads`.
- [x] `detect_noteheads()` attaches noteheads to staves, returns a sorted flat list, and survives JSON serialisation.
- [x] `main.py` runs Phases 01→04, prints per-staff note counts/types, and writes the three result PNGs plus the four preprocessing PNGs.
- [x] Clean page/staff/system overlays are written under `output/clean/` without labels or staff bands; detailed mode is preserved.
- [x] All 37 Phase 01–03 tests still pass; ≥ 25 new tests pass (152 Phase 04 tests after Fixes 1–3: 26 preprocessor + 89 detector + 37 independent evaluation; full suite 264 total, 263 passed, 1 xfailed known limitation).
- [ ] Synthetic recall ≥ 95%; zero false positives on the negative fixtures; chord seconds separated. — Recall and negatives are verified (14/14, 0 FP), but *overlapping* chord seconds can still merge; see 04.6.
- [x] Two-system manual ground truth documents precision/recall; every failure is categorised. — Done: 116 human notes (staff IDs 1–4), detection P 0.975 / R 1.000 / F1 0.987 after Fix 5, and every pre-fix error categorised in 04.9. Only the two annotated systems are covered.
- [x] Independent annotation format, annotation tool, evaluator and evaluator tests exist; real evaluation is blocked only on human annotations (04.8).
- [x] `to-do.md` and `PROJECT_CONTEXT.md` updated for Phase 04; Phase 05 was subsequently implemented in 05.5.

### 04.1. Image Preparation

- [x] Extract each staff band (`top - 4u` to `bottom + 4u`) from the original binary; never mutate the original array.
- [x] Build the staff-line mask on a **copy** using horizontal morphology restricted to known `line_y` rows.
- [x] Build the stem/beam/barline mask on a copy using vertical morphology.
- [x] Restore pixels where a line crosses a notehead (avoid cutting noteheads in half); bridge only the erased rows.
- [ ] Mask out title, system numbers, tempo text and the brace region. — Text outside the band is excluded by construction; there is no explicit in-band system-number/brace mask yet.
- [x] Build independent filled and hollow notehead templates at the measured `u`.
- [x] Save intermediate debug images: `notehead_band.png` (original band), `notehead_line_mask.png`, `notehead_suppressed.png`, `notehead_restored.png`.
- [x] Keep the original binary image unchanged for reference and for line-aware fill measurement.

### 04.2. Notehead Detection

- [x] Connected-components channel after line/stem suppression (filled heads, bbox source).
- [x] Contour + hierarchy channel with child-hole test and line-aware ring fill (hollow heads).
- [x] Multi-scale template matching (filled + hollow) as an independent evidence channel.
- [x] Fuse channels; retain `template_score`, `component_score` and `contour_score` independently (omit a key when that channel did not propose; never zero-fill).
- [x] Support contour-only detections with `source="contour"`; `source` is one of `"component"`, `"contour"`, `"template"`, `"fused"`.
- [x] Anisotropic duplicate suppression: `|dx| ≤ 0.45u` **and** `|dy| ≤ 0.35u` (supersedes the old `0.8u` radius).
- [x] Validate candidates with component geometry and fill ratio.
- [ ] Detect chord noteheads stacked at seconds (`0.5u`, must stay separate) and thirds (`1u`). — Thirds and separated seconds are detected; overlapping/touching seconds can merge into one component (documented limitation in 04.6).
- [x] Detect whole notes (wider, no stem).
- [x] Filter false positives by size/shape/position: dots, rests, accidentals, clefs, barlines, text. — Rests, dots, text, clefs (after Phase 03), stem-only, beam-only and empty-staff fixtures are covered; accidentals still rely on shape/region gates.
- [x] Treat ledger-line detections as heuristic support only — never a mandatory filter.
- [x] Store per-notehead confidence and per-channel evidence.

### 04.3. Notehead Coordinates

- [x] Compute center x and y; bbox convention = `(left, top, right, bottom)` inclusive, page coordinates.
- [x] Associate each notehead using **both** staff-band proximity (`top - 4u` … `bottom + 4u`) **and** lattice compatibility (`|y - (top + k·u/2)| ≤ 0.3u`); both are hard gates, so reject if either fails.
- [x] Resolve overlapping bands deterministically by `(d_body, lattice_error, staff_id)` and record exactly one owning `staff_id`.
- [x] Maintain a global ownership map keyed by the fused head; write each physical notehead to one staff only (no duplicate in `staff.noteheads` or the flat list).
- [x] Assign `measure_index` from `x_start ≤ x < x_end`.
- [x] Sort noteheads left to right within each measure, low to high within a chord.
- [x] De-duplicate across overlapping staff bands by the anisotropic rule, not by a `0.5u` radius; a second containment pass (`0.60u × 0.70u`, containment `≥0.40`) removes drifted template duplicates while independently evidenced chord seconds are exempted before the containment rejection.

### 04.4. Visualization

- [x] Draw bounding boxes around detected noteheads.
- [x] Draw center points, staff/measure id, type and confidence (detailed mode).
- [x] Draw rejected proposals with a reason tag.
- [x] Print coordinates for a sample of detections.
- [x] Add a clean mode: boxes and centres only, no text, solid filled vs dashed hollow, selectable `staff_id`/`system_id`.
- [x] Save `output/debug/notehead_candidates.png`, `output/debug/notehead_detected.png`, `output/debug/notehead_rejected.png`.
- [x] Save `output/clean/notehead_clean_page.png` plus per-staff and per-system clean PNGs.

### 04.5. Testing

- [x] Filled noteheads (synthetic).
- [x] Hollow / whole noteheads (synthetic).
- [x] Notes on staff lines.
- [x] Notes in staff spaces.
- [x] Notes with ledger lines.
- [ ] Chords (stacked seconds and thirds). — Thirds, displaced seconds and distinct 0.5u proposals pass; same-`x` touching seconds can merge (strict `xfail`, see 04.6).
- [x] Beamed groups and stemmed notes.
- [x] False-positive fixtures: rests, dots, accidentals, clef, text. — Rests, dots, clef (after Phase 03), text, stem-only, beam-only and empty staves have dedicated fixtures; accidentals still rely on shape/region gates.
- [x] Original binary is byte-identical before and after detection (copy-only guarantee).
- [x] Audit regression tests: padded contour ring, template-margin classification, stem-fragment rejection, containment duplicate suppression, clean style, staff/system selection and clean-set outputs.
- [x] Step 5 regression tests: stacked-third stem-width fix (fails when reverted to `0.8u`) and containment chord-exemption ordering (fails when the exemption follows the containment rejection).
- [x] Real sample: recall and false-positive review per system. — Systems 1–2 (staff IDs 1–4, 116 notes) and systems 3–5 (staff IDs 5–10, 171 notes) are audited against human annotation. Systems 3–5 errors are classified in `ERROR_ANALYSIS_SYSTEMS_3_5.md`; beam/stem FPs, staff ownership and dot artifacts remain open.

**Acceptance Criteria:**

- [x] ≥ 95% notehead recall on synthetic fixtures. — Verified 14/14 on the controlled two-system evaluation.
- [x] No stem, beam, rest, dot, clef or text region reported as a notehead. — Verified on synthetic fixtures, including clef glyphs after Phase 03 has labelled them; accidental negatives remain shape-gated only.
- [ ] Chord noteheads reported individually (seconds at `0.5u` are not merged). — Partial: NMS preserves distinct and displaced proposals, and thirds/1u stacks are fixed; same-`x` touching ink can still merge (strict `xfail`).
- [x] Every notehead associated with the correct staff.
- [x] Original binary image is never modified.

### 04.6. Implementation Evidence (2026-11-11)

Files added or extended: `src/notehead_preprocessor.py`, `src/notehead_detector.py`, `tools/generate_notehead_templates.py`, `src/templates/notehead_filled.png`, `src/templates/notehead_hollow.png`, `tests/test_notehead_preprocessor.py` (21 tests), `tests/test_notehead_detector.py` (69 tests, 23 added in Step 5). Additive changes only in `src/models.py`, `src/config.py` and `main.py`.

- **Test suite at Step 5:** `python -m pytest` → **127 collected, 126 passed, 1 xfailed** (37 Phase 01–03 + 90 Phase 04; the xfail is the documented same-`x` 0.5u chord limitation). After Step 6 the suite is 164 collected / 163 passed / 1 xfailed; see 04.8.
- **Controlled evaluation:** 14 notes across 2 systems and both staves (filled, hollow, stemmed, beamed, ledger) → TP=14, FP=0, FN=0, precision=1.000, recall=1.000, F1=1.000. This is a synthetic fixture check, not real-sample accuracy.
- **Real sample:** 398 noteheads (387 filled, 11 hollow) across 10 staves; sources `component=1, fused=300, template=97`; rejected `beam=22, duplicate=76, fill=57, fragment=16, ink=2, orientation=13`. These are **detection counts, not accuracy metrics**.
- **Debug output:** all seven `output/debug/notehead_*.png` files are regenerated by `main.py`.
- **Clean output:** `output/clean/notehead_clean_page.png`, `notehead_clean_staff_01..10.png`, `notehead_clean_system_01..05.png`.
- **Lattice gate caveat:** with an exact `0.5u` lattice the maximum possible distance to the nearest node is `0.25u`, so the default `0.3u` tolerance cannot reject an on-lattice-looking position. The gate is still applied and is proven by a test using a stricter `0.10u` tolerance.
- **Chord-second limitation:** when two same-`x` heads a second apart overlap in ink, connected components merge them and the row-projection splitter only succeeds when a clear two-lobe valley exists. Distinct and engraver-displaced seconds are preserved by the two-pass NMS; the same-`x` case is tracked by `test_touching_same_x_chord_second_is_reported_as_two_heads` (`xfail(strict=True)`).
- **Step 5 test additions (23 items):** hollow line/space/stem/broken-contour detection; hollow ring accepted by the filled filters; fused chord-second preservation and template-duplicate suppression; displaced and same-`x` 0.5u seconds; stacked-third regression; clef/text/stem-only/beam-only/empty-staff negatives; measure boundaries and outside rejection; overlapping-band single ownership; exactly-one-staff ownership; deterministic sort; inclusive bbox; `to_dict` rounding/evidence omission; fusion filled precedence; `u = 6` filled heads; clipped top band.
- **Step 5 bugs fixed:** (1) stacked thirds were lost because the stem mask erased the 0.81u-wide vertical run formed by two heads joined by staff lines; measured real stems are ≤0.33u, so `notehead_stem_max_width_u` went `0.8 → 0.5` (real sample unchanged at 398). (2) the pass-2 chord exemption was unreachable after the containment rejection; it now runs first and requires independent evidence on both candidates (real sample unchanged, all high-`dy` suppressions are template-only duplicates).

### 04.7. Audit Findings and Fixes (2026-11-11)

The detector was audited stage by stage on `samples/score.png` (not assumed correct because it ran). Only defects confirmed by high-zoom crops and measurements were changed.

**Confirmed root causes and fixes:**

1. **All size-valid hollow contours failed.** Ring fill was measured on the raw contour bbox, which contains almost only stroke; 14/14 size-valid rings failed the `≤0.62` bound. Fixed by measuring a 1-px-padded bbox and setting `notehead_hollow_ring_max_fill = 0.55`. Contour proposals went from 0 to 3.
2. **Fusion forced `filled` whenever a component existed.** A hollow template could score higher on a ring whose hole was filled by staff-line removal. Fixed by class precedence: contour → hollow; if both template class scores exist, the higher wins; otherwise the lone class or a filled component wins. Bbox selection remains independent.
3. **Template-only stem/flag fragments survived.** Fixed with a fragment gate: tall (`>2.0u`) low-fill (`<0.35`) components and narrow (`<0.75u`), at-least-head-high (`>1.0u`), low-fill (`<0.30`) components are rejected.
4. **Drifted template duplicates survived NMS.** Fixed with a second containment pass (`0.60u × 0.70u`, containment `≥0.40`) that keeps distinct chord boxes and iterates in pass-1 channel-richness order. Step 5 moved the chord exemption before the containment rejection and required independent evidence on both candidates; otherwise a fused/fused chord second could be hidden by overlapping boxes.
5. **Detailed visualization was too cluttered to audit.** Added `render_noteheads` and `save_notehead_clean_set`; `draw_noteheads` remains the detailed mode.

**Before/after (real sample):** proposals `1906 → 1909`; fused `584 → 584`; filter accepted `480 → 474` (rejected `104 → 110`); NMS accepted `442 → 398` (duplicate rejects `38 → 76`); association `442 → 398`. Final hollows `13 → 11`; visual review changed from 7 genuine + 6 false to 10 genuine + 1 false.

**Per-staff final counts:** S1 31 (31F/0H), S2 19 (19/0), S3 27 (26/1), S4 61 (60/1), S5 23 (21/2), S6 70 (69/1), S7 39 (36/3), S8 51 (50/1), S9 30 (28/2), S10 47 (47/0).

**Bass hollow status:** the earlier "all five bass staves zero" finding was wrong. Genuine hollow heads exist on bass staves 4 `(240,311)`, 6 `(263,463)` and 8 `(621.5,634)`. Bass staves 2 and 10 contain none in this image; no threshold was lowered to force them. This was decided from high-zoom crops.

**Residual limitations (documented, not hidden):** one false hollow at `(218,727)` on staff 9 (a template window straddling a stem/flag fragment and the upper-right edge of a filled head); beam-line false positives around staff 7 `(349–362, 591/595)` and staff 8 `(81/84/87, 665)`, `(131/135/138, 669)`, `(153/156/159, 665)`. No beam-specific or context-specific gate was added without validation.

**Ground truth (at the time of this audit):** manual two-system centre/type ground truth had not yet been produced; real precision, recall and F1 were unmeasured. It was subsequently completed and evaluated; see 04.9–04.12. The historical 398 count was not an accuracy claim.

**Expected Output:** `output/debug/notehead_detected.png` (detailed) and `output/clean/notehead_clean_page.png` (clean)

### 04.8. Real-Image Ground-Truth Workflow (Step 6, 2026-11-11)

**Goal:** make manual real-image validation reproducible without changing detection logic and without generating ground truth from predictions.

**Files added:**

- `src/notehead_evaluation.py` — annotation schema, loader, one-to-one matching and metrics. It does not import the detector; predictions only need `center_x`, `center_y`, `staff_id`, `notehead_type`.
- `tests/ground_truth/README.md` — annotation format, coordinate rules, workflow and matching policy.
- `tests/ground_truth/score_systems_1_2.json` — created as an empty `pending_manual_annotation` template, then completed **by hand** (`status="complete"`, 116 notes: 110 filled, 6 hollow, staff IDs 1–4). No note was generated from detector output.
- `tools/annotate_noteheads.py` — `init`, `preview` and interactive `annotate`.
- `tools/evaluate_noteheads.py` — guarded real-image evaluator/report writer.
- `tests/test_notehead_evaluation.py` — 37 independent evaluator tests.

**Annotation format:** `schema_version=1`; `status` is `pending_manual_annotation`, `draft` or `complete`; metadata includes image path/dimensions, coordinate convention, `scope_systems`, optional annotator/timestamp. Each note has `system_id`, `staff_id`, `center_x`, `center_y`, `notehead_type` (`filled`/`hollow`) and optional `comment`. Coordinates are notehead centres in original-page pixels (top-left origin, y down). The loader rejects malformed documents, unknown types/statuses, unsupported schema versions, out-of-scope systems, duplicate locations on one staff, one staff assigned to two systems, and centres outside declared image bounds.

**Annotation workflow:**

```powershell
.venv\Scripts\python.exe tools\annotate_noteheads.py init
.venv\Scripts\python.exe tools\annotate_noteheads.py preview
.venv\Scripts\python.exe tools\annotate_noteheads.py annotate
```

`preview` writes `output/annotation/annotation_reference.png` plus 4× `annotation_system_01.png`/`annotation_system_02.png` with staff/system boundaries and a pixel grid. The interactive window shows the original image with Phase 02 overlays only: left click adds, right click deletes nearest, `f`/`h` selects type, `u` undoes, wheel zooms, arrows pan, `0`/`1`/`2` focus, `s` saves a draft, `c` marks complete, `q` saves and closes. Staff assignment uses the detector's geometric rule (band, half-space lattice, `staff_id`) computed from Phase 02 geometry, never from detector output. `c` refuses a partial set unless every scoped staff has at least one note; closing autosaves a draft.

**Evaluator:** one-to-one matching by centre distance, same `staff_id` only. Default tolerance **3.5 px** (configurable). Candidate pairs are sorted by `(distance, gt_index, prediction_index)` and consumed greedily, so the closest available pair wins and neither side is reused. Matching ignores type. `tools/evaluate_noteheads.py` prints PENDING (exit code 2) for a non-complete/empty file and does not run detection; on a complete file it runs `preprocess_image → detect_staff_geometry → detect_clefs → detect_noteheads`, filters predictions to `scope_systems`, validates staff/system IDs and writes JSON, text and overlay reports.

**Metrics:** detection TP = any location match; FP = unmatched prediction; FN = unmatched annotation. Classification TP = same-type match only, so a type mismatch adds FP and FN and is listed separately. Filled/hollow blocks use same-type matches as TP, predictions of that type for the FP denominator and annotations of that type for the FN denominator. Zero denominators return `0.0`. Reports include matched pairs/distances, mean/max distance, type errors, FP locations and missed GT locations.

**Test result:** 164 collected, 163 passed, 1 xfailed (pre-existing same-`x` 0.5u limitation), 0 failed/skipped/errors. The 37 new tests cover exact/within/outside tolerance, inclusive boundary, configurable tolerance, duplicate predictions, multiple possible matches, one-to-one reuse, deterministic ties, different staff IDs, type mismatch, per-type metrics, empty GT/predictions, zero-denominator edge cases, prediction/`Notehead` contracts, JSON round-trip/readiness and malformed annotation documents. The annotation GUI was smoke-tested headlessly through its edit/save/complete-guard methods; no desktop session is claimed. The complete-file CLI path was smoke-tested on a temporary independent synthetic fixture (4/4, P/R/F1=1.000) to verify JSON/text/overlay writing; this is not real accuracy.

**Real evaluation status:** **completed for systems 1–2** (04.9/04.10). `tests/ground_truth/score_systems_1_2.json` is a human-completed `status="complete"` set of 116 notes, so the evaluator ran and wrote metrics, text and overlay under `output/evaluation/`. No threshold was tuned against the annotation set at any point.

**Step 6 execution check (2026-11-11, later superseded):** at the time of the check the file was still an empty pending template (0 notes, no scoped staff annotated) and `output/evaluation/` did not exist. It was subsequently annotated by a human and evaluated; see 04.9.

### 04.9. Real-Image Error Analysis (2026-11-11)

**Input:** the human annotation set (116 notes: 110 filled, 6 hollow; staff IDs 1–4) and the detector run on `samples/score.png`. No detection source, threshold or annotation was changed during the analysis.

**Pre-fix baseline:** 138 predictions in scope (136 filled, 2 hollow) → detection TP 106 / FP 32 / FN 10 (P 0.768, R 0.914, F1 0.835), classification F1 0.819, filled F1 0.837, hollow F1 0.250, mean matched centre distance 1.28 px.

**Findings** (full report: `output/evaluation/score_systems_1_2_error_analysis.md`; evidence crops in `output/evaluation/crops/`): every error was reproduced with pixel instrumentation of `prepare_staff_band`, the three masks, the candidate channels and per-row ink coverage.

| Cause | Errors | Evidence |
| --- | --- | --- |
| **C1** line-mask row erasure in dense beamed rows | 7 FN (6 total, 1 partial) on staff 1 | rows 119–123 hit 35–45 % coverage against the 30 % gate, so rows 119–124 were masked full width; restored ink in the six GT windows was **0 px** (originals 47–55 px) |
| **C2** hollow chord on ledger lines at x ≈ 240 | 3 FN + 2 type errors | ledger-line erasure plus hole-closing on restoration; two of three rings merge into one blob whose centre crosses the staff-3/4 midpoint |
| **C3** slanted beam wedges | 25 of 32 FP | curved wedge components (aspect 1.57–2.40, fill 0.55–0.75, w 7–12) fail the `aspect ≥ 2.4` / `fill ≤ 0.70` / `width ≥ 1.5u` beam-mask gates |
| text/numeral FP | 4 FP | tempo "7" plus the two time-signature "2" digits, repeated |
| single ambiguity | 1 FP | `(130.0, 317.0)` — flagged for human review, not classified automatically |

**Classification of each error:** confirmed detector error (the large majority), plus one case listed as ambiguous/needing human review. No error was attributed to a ground-truth omission without visual evidence.

**Recommended order (adopted):** fix C1 first (04.10), then re-derive beam gates, add a text/time-signature region guard, make the hollow hole test ledger-aware, and get a human ruling on the ambiguous FP.

### 04.10. Fix 1 — Preserve Notehead Ink During Staff-Line Removal (2026-11-11)

**Scope:** only the C1 preprocessing defect. No detector source, threshold, beam-rejection, text filtering, hollow-classification or evaluation change; no ground truth change; Phase 05 not started.

**Root cause:** `build_line_mask` repaired rows near a known `line_y` with `mask[neighbour, :] = 255`. Whenever a row's ink coverage reached 30 %, the whole row was erased across the band — including the notehead pixels that made up most of that ink.

**Fix:** the row repair is now gated per pixel by horizontal run length. New helper `_horizontal_run_lengths(band > 0)` returns the length of each pixel's horizontal ink run (computed once per band, lazily). A row is masked only where its run is `≥ notehead_line_kernel_u · u` (12 px at `u = 6`) — the same length scale used to detect a line. Measured on staff 1: real line rows keep **0** pixels unmasked, while the six previously erased heads retain 35–39 of their original ~50 px, and rows 119/120/123 keep only their compact notehead/stem ink instead of the full 651-px width. `build_stem_mask`, `build_beam_mask`, `restore_notehead_ink` and the ledger block are unchanged, so stem/beam suppression and hollow-ring handling keep their own paths.

**Files changed:** `src/notehead_preprocessor.py` (`_horizontal_run_lengths`, run-gated repair in `build_line_mask`, updated docstring/comment) and `tests/test_notehead_preprocessor.py` (5 new tests). Nothing else.

**New tests (independent drawn fixtures, not detector output):** filled head on a full-width line keeps its off-line ink; beamed heads in a 35–45 % coverage row survive while the beam is still masked; hollow ring crossed by a line keeps its arcs **and** stays hollow; blank-paper line columns are still cleared; on the synthetic fixture the lines are still removed and the page binary stays byte-identical (mutation of `restored`/`suppressed`/`line_mask` cannot reach it).

**Before / after on the frozen annotation set:**

| Metric | Before | After | Delta |
| --- | --- | --- | --- |
| Predictions in scope | 138 (136 filled, 2 hollow) | 151 (149 filled, 2 hollow) | +13 |
| Detection TP / FP / FN | 106 / 32 / 10 | 113 / 38 / 3 | +7 / +6 / −7 |
| Detection P / R / F1 | 0.768 / 0.914 / 0.835 | 0.748 / 0.974 / 0.846 | −0.020 / +0.060 / +0.011 |
| Classification F1 | 0.819 | 0.831 | +0.012 |
| Filled F1 (TP/FP/FN) | 0.837 (103/33/7) | 0.849 (110/39/0) | +0.012 |
| Hollow F1 (TP/FP/FN) | 0.250 (1/1/5) | 0.250 (1/1/5) | 0.000 |
| Mean matched distance | 1.28 px | 1.247 px | −0.03 px |

**Error delta:** all seven staff-1 filled misses are recovered (filled FN = 0) and **0** previous FPs disappear. The 6 new FPs are new detections, not shifts of recovered notes, and all six sit on the thick slanted 16th-note beams of staff 1 at `(199.0, 122.0)`, `(220.5, 124.5)`, `(233.0, 126.0)`, `(380.0, 122.0)`, `(401.5, 124.5)`, `(413.0, 126.0)` — confirmed by 10× crops. They are C3 (beam rejection), which this task explicitly leaves to a separate fix.

**Remaining after Fix 1:** 3 hollow ledger-line FN, 2 type errors, 38 FP (beam wedges plus the text/numeral cases), and one FP awaiting a human ruling. Hollow F1 is unchanged because C2 was out of scope.

**Test result:** `python -m pytest` → **244 collected, 243 passed, 1 xfailed** at the time of Fix 1 (the pre-existing same-`x` 0.5u chord limitation); `tests/test_notehead_preprocessor.py` now has 26 tests. After Fix 2 the suite is 253 collected / 252 passed / 1 xfailed.

### 04.11. Fix 2 — Reduce Beam-Related False Positives (2026-11-11)

**Scope:** the six beam FPs that appeared in the evaluated scope after Fix 1, plus the pre-existing beam FPs below staff 4. Fix 1 preprocessing, hollow classification, ledger handling, text/time-signature filtering, existing thresholds and the annotation file were not touched; Phase 05 not started.

**Root cause:** stem suppression cuts slanted 16th-note beams into short bars that are head-sized at `u = 6`. Two of the six (component `3.0u × 0.83u`, aspect 3.6) sat just under the old beam gate (`comp_width_u > 2.8` **and** `comp_aspect > 4.0`) and were accepted; the other four are 7×5 px pieces with no distinguishing shape.

**Fix:** new local gate in `filter_candidates`, reason `beam_fragment`, before the fill/confidence gates. Reject when the restored component under the candidate window is a thin stroke several head widths long:

```
comp_width_u >= 2.0
and comp_width_u >= 1.5 * window_width_u
and comp_height_u <= 1.2
and comp_aspect >= 2.2
```

This is evidence about the candidate's own ink: a genuine head has a head-sized component (window ratio ≈ 1), a head sharing ink with a beam keeps a component taller than a stroke, and a chord pair stays below the aspect bound. No rule reads "near a beam".

**Selectivity check (before behaviour change):** of 411 accepted detections, no matched head had ratio ≥ 1.5 with aspect ≥ 2.2 and `comp_height_u ≤ 1.2`; the widest matched head was ratio 1.60 at aspect 1.14. The gate fires only on thin elongated bars.

**Before / after (frozen annotation set, 3.5 px):**

| Metric | Fix 1 | Fix 2 | Delta |
| --- | --- | --- | --- |
| Predictions in scope | 151 (149F/2H) | 144 (142F/2H) | −7 |
| Detection TP / FP / FN | 113 / 38 / 3 | 113 / **31** / 3 | 0 / −7 / 0 |
| Detection P / R / F1 | 0.748 / 0.974 / 0.846 | **0.785 / 0.974 / 0.869** | +0.037 / 0 / +0.023 |
| Classification F1 | 0.831 | **0.854** | +0.023 |
| Filled F1 (TP/FP/FN) | 0.849 (110/39/0) | **0.873 (110/32/0)** | +0.024 |
| Hollow F1 | 0.250 | 0.250 | 0 |
| Mean matched distance | 1.247 px | 1.247 px | 0 |

**The six listed FPs:** four eliminated — `(220.5, 124.5)`, `(233.0, 126.0)`, `(401.5, 124.5)`, `(413.0, 126.0)`. Two remain as documented known FPs — `(199.0, 122.0)` and `(380.0, 122.0)`: their component is exactly head-sized (`1.167u × 0.833u`, aspect 1.4), so no conservative local shape test separates them from a real head at `u = 6`. Per instruction they are documented rather than force-fixed.

**No regression:** all seven Fix 1 recoveries (GT[0], GT[3], GT[5], GT[12], GT[15], GT[17], GT[18]) are still matched; FP removals included three below-staff-4 slanted-beam detections `(88.0, 355.0)`, `(92.0, 354.0)`, `(575.0, 354.0)`; the 3 hollow ledger misses and 2 type errors are unchanged. Page-wide detections 411 → 386 (375 filled, 11 hollow); `beam_fragment` rejects 33.

**Tests:** 9 new in `tests/test_notehead_detector.py` (69 → 78): filled head on a horizontal beam, on a slanted beam, head touching stem and beam at once, two heads joined by one beam, chord seconds under the new gate, beam wedge negative, bar-fragment negative, filter-level fragment/head pair at identical ink scale, and a `u = 6` beamed row on a staff line (Fix 1 + Fix 2 together). Full suite 253 collected / 252 passed / 1 xfailed.

**Debug image:** `output/evaluation/fix2_beam_fragment_rejections.png` (red = `beam_fragment` rejections, green = current detections, systems 1–2).

**Remaining FP groups at Fix 2:** 23 slanted wedges below staff 4 (component aspect 1.67, `comp_height_u = 1.0`; too close to a head to reject safely), the 2 undecided staff-1 stubs, 2 numeral FPs (tempo "7", time-signature "2"), the hollow-cluster FP `(240.0, 311.0)` and the undecided `(130.0, 317.0)`. Beam-related work is at its safe limit; the next gains needed the text/numeral region guard and the ledger-aware hollow test. Fix 3 (04.12) resolved the hollow cluster and the two hollow type errors; the remaining FP groups are recorded there. Fix 4 (04.13) later removed the text/numeral FPs named in this paragraph, and Fix 5 (04.14) removed the beam FPs.

### 04.12. Fix 3 — Ledger-Aware Hollow-Notehead Detection (2026-11-12)

**Scope:** the three missed hollow heads and two hollow type errors on the staff-3/staff-4 ledger chord at `x ≈ 240` (C2), plus the wrong-side ownership of GT[61]. Fix 1 preprocessing, Fix 2 beam rejection, filled-head behaviour, chord seconds, existing detection thresholds, the annotation file and Phase 05 were not changed; Phase 06 was not started.

**Root cause:** GT[61] `(240.0, 308.5)` is the top ring of a cross-staff hollow chord; GT[89] `(241.0, 315.0)` and GT[90] `(241.0, 322.0)` sit below it. The ledger line shared by the three rings cuts each hole in two. Three defects combined:

1. `_line_aware_fill` excluded staff rows but **not ledger rows**, so a ledger crossing a ring inflated its measured fill.
2. The legacy hollow channel read only the suppressed/restored band. Line erasure plus row-limited closing destroyed the hole; two rings merged into one blob and the surviving outer contour of the top head spread down into the next head. Its bbox centre became `(240.5, 309.5)`, on the staff-3/staff-4 ownership boundary.
3. Ownership used the exact tuple `(d_body, lattice_error, staff_id)`. The integer bbox centre put the candidate 20 px below staff 3 but 19 px above staff 4, so a 1-px quantisation difference won ownership for staff 4 even though both staves had the same lattice error.

**Fix:** a hole-seeded hollow proposal source (fed into the contour channel) plus a near-tie ownership rule.

- `hole_proposals` reads the **unsuppressed** staff band and treats an enclosed background region as the primary hollow evidence. A filled head has no such hole.
- Hole fragments separated **only by known staff/ledger rows** are merged into one hole when their union is at most `1.8u` wide. The merged centroid keeps the box centred on the head instead of drifting to one fragment.
- Every staff line and every ledger line on the page is excluded from ring-fill, interior and wall measurements. `contour_proposals` now also receives `ledger_y` for its line-aware fill.
- Wall search skips only rows within `1.0 px` of a line, so a ring stroke next to a line may be a wall while the line stroke itself may not. The chosen top/bottom walls must also be short strokes (`box_wall_run <= 1.5u`), which rejects a gap bounded by thick staff lines.
- A candidate must have a head-sized box, `≥3` inked ring sides, an open interior and enough short wall ink. A line crossing the head box uses the existing higher split fill cap (`0.85`) because line-row exclusion biases ring fill upward.
- When fusion has both a hole-measured proposal and a legacy outer contour for the same hollow head, it prefers the hole-measured bbox. This prevents the top ring's box from spilling into the next chord head.
- Ownership now takes all staves that pass the band and lattice gates. A candidate within `notehead_owner_tie_u = 0.20u` of the nearest body distance is treated as tied; the tie is resolved by lattice error, then lower `staff_id`. This is pixel-quantisation tolerance, not a global ownership-threshold change.

**Files changed:** `src/notehead_detector.py` (`hole_proposals`, `_merge_split_holes`, `_cluster_hole_proposals`, ledger-aware contour fill, hole-based fusion bbox preference, near-tie ownership, clef-zone limit reuse), `src/notehead_preprocessor.py` (`_horizontal_run_lengths` renamed to public `horizontal_run_lengths` for the wall-length test), `src/config.py` (13 new `notehead_hollow_*`/`notehead_owner_tie_u` fields), `tests/test_notehead_detector.py` (11 new tests). No ground-truth file was modified.

**New tests (78 → 89 detector tests):** hollow with no line; crossed by one ledger; crossed by a staff line; partially interrupted hole; attached stem; every head of a three-note hollow chord; filled head with a small internal gap rejected; extra ledger lines near a hollow rejected; split hole merged into one centred head; narrow clef/numeral loop does not use the split fill cap; and the real-image GT[61]/GT[89]/GT[90] regression on staff 3/4.

**Before / after (frozen annotation set, 3.5 px):**

| Metric | Fix 2 | Fix 3 | Delta |
| --- | --- | --- | --- |
| Predictions in scope | 144 (142F/2H) | 146 (139F/7H) | +2 |
| Detection TP / FP / FN | 113 / 31 / 3 | **116 / 30 / 0** | +3 / −1 / −3 |
| Detection P / R / F1 | 0.785 / 0.974 / 0.869 | **0.795 / 1.000 / 0.885** | +0.010 / +0.026 / +0.016 |
| Classification F1 | 0.854 | **0.885** | +0.031 |
| Type errors | 2 | **0** | −2 |
| Filled F1 (TP/FP/FN) | 0.873 (110/32/0) | **0.884 (110/29/0)** | +0.011 |
| Hollow F1 (TP/FP/FN) | 0.250 (1/1/5) | **0.923 (6/1/0)** | +0.673 |
| Mean matched distance | 1.247 px | 1.222 px | −0.025 px |

**Recovery and no regression:** GT[61] is matched on **staff 3** as hollow at `(240.5, 309.5)` (d = 1.12 px); GT[89] and GT[90] are matched on **staff 4** as hollow. All 110 filled GT notes remain matched, so filled TP stays 110 and filled FN stays 0. The two former type errors became correct hollow matches. Page-wide detections changed `386 → 388` (375F/11H → 367F/21H): the three recovered scoped heads and their reclassification account for the measured gain; the additional page-wide hollow classifications lie outside the annotated systems and are not human-validated.

**Remaining limitations:** 30 FP remain in scope — 29 filled and one hollow at `(131.0, 316.0)`. The filled group is still dominated by slanted beam wedges below staff 4, the two staff-1 beam stubs, and two numeral/text FPs. The hole channel raises page-wide hollow detections from 11 to 21; only the 7 hollows in systems 1–2 were evaluated (6/6 GT plus the one FP). Systems 3–5 still need annotation before their hollow classification can be claimed. The same-`x` `0.5u` chord-second limitation remains the single strict `xfail`. (These Phase 04 changes were uncommitted at that delivery.)

**Evidence:** `output/evaluation/score_systems_1_2_report.txt`, `score_systems_1_2_metrics.json`, `score_systems_1_2_overlay.png` and the Fix 3 crops `crops/fix3_chord_x241.png`, `gt_staff3_240_309.png`, `fix3_chord_context.png`.

**Test result:** `python -m pytest` → **264 collected, 263 passed, 1 xfailed** (the pre-existing same-`x` 0.5u chord limitation). Phase 04 now has 152 tests: 26 preprocessor + 89 detector + 37 independent evaluation.

### 04.13. Fix 4 — Tempo/Time-Signature Numeral Guard (2026-11-12)

**Scope:** the numeral false positives that remained after Fix 3 — the tempo digit on staff 1 and the two time-signature `2` digits on staves 3 and 4 — plus the page-wide time signature on staff 6, which is outside the annotated systems. Fix 1–3 behaviour, all pre-existing thresholds, hollow/filled classification, ledger handling and Phase 05 were left unchanged; slanted beam wedges were explicitly out of scope.

**Root cause:** no notation-text exclusion existed. Tempo digits sit in the 4u band margin above the top staff, where the band clip ends the digit's component at the band top. Time-signature numerals are stacked, so the component under a candidate is narrow (0.83–1.5u) but 2.33–3.67u tall — inside the head-size shape windows. A digit and a head are too similar in isolation for a global shape gate, and rejecting everything left of a staff would delete genuine measure-start notes.

**Fix:** two local, region-based guards, both reported as `reason="numeral"`.

1. `tempo_text_regions` reads only the band rows above the top line of an upper/single staff (up to `1.0u`). Small glyphs (`0.25–2.2u` tall, `≤2.5u` wide) that are **not** supported by a staff or ledger line are grouped into horizontal rows (`≥3` glyphs, `≤1.0u` gaps); a candidate whose bbox intersects such a row is notation text. Genuine high notes sit on a ledger line, so they are never grouped.
2. `time_signature_regions` reads only the first `3.0u` of each measure (for measure 1, after the clef when one is known). A column qualifies when **every** inter-line space has ink, strokes merge across `≤0.5u`, the column is `3 px…2.0u` wide, and its ink spans `≥3.2u` of the staff body. Inside such a column, a candidate is rejected only if its own component is `≥1.35u` tall and `≤1.6u` wide. Barlines and stems are too narrow to form a column; chords, beams, rests and accidentals never ink every space at one x.

**Selectivity:** before accepting the rule, regions were listed on the sample and **no genuine detected head fell inside one**. Synthetic chord fixtures — same-`x` third, displaced second and three-note stack at a measure start — produce no column at all. An earlier draft that needed ink in only three spaces produced a false column over a genuine staff-4 chord at `x ≈ 497`; that draft was discarded, so the guard is not a measure-start or left-margin exclusion.

**Files changed:** `src/notehead_detector.py` (`_line_spans`, `_glyph_groups`, `tempo_text_regions`, `_measure_start_x`, `_space_row_bands`, `time_signature_regions`, `_bbox_intersects`, `reject_numeral_candidates`; wired after `filter_candidates` inside `_run_detection`), `src/config.py` (13 new `notehead_tempo_*` / `notehead_numeral_*` fields), `tests/fixtures.py` (`draw_glyph`, `draw_time_signature`, `draw_tempo_marking`), `tests/test_notehead_detector.py` (8 new tests). No ground-truth file was modified.

**Before / after (frozen annotation set, 3.5 px):**

| Metric | Fix 3 | Fix 4 | Delta |
| --- | --- | --- | --- |
| Predictions in scope | 146 (139F/7H) | 143 (136F/7H) | −3 |
| Detection TP / FP / FN | 116 / 30 / 0 | **116 / 27 / 0** | 0 / −3 / 0 |
| Detection P / R / F1 | 0.795 / 1.000 / 0.885 | **0.811 / 1.000 / 0.896** | +0.016 / 0 / +0.011 |
| Classification F1 | 0.885 | **0.896** | +0.011 |
| Type errors | 0 | **0** | 0 |
| Filled F1 (TP/FP/FN) | 0.884 (110/29/0) | **0.894 (110/26/0)** | +0.010 |
| Hollow F1 (TP/FP/FN) | 0.923 (6/1/0) | **0.923 (6/1/0)** | 0 |
| Mean matched distance | 1.222 px | 1.222 px | 0 |

**Removed exactly:** `(92.0, 90.5)` tempo `7` on staff 1, `(617.0, 275.0)` time-signature `2` on staff 3, `(618.0, 338.0)` time-signature `2` on staff 4, and `(66.0, 492.0)` (`4/4`) on staff 6, which was only in the page-wide count. The run reports `numeral=4` rejections and page-wide detections fell `388 → 384` (367F/21H → 363F/21H).

**No regression:** all 116 annotated notes are still matched, so detection FN stays 0 and filled TP stays 110. GT[61] remains the staff-3 hollow head at `(240.5, 309.5)`; GT[89]/GT[90] remain staff-4 hollow heads. The two undecided staff-1 stubs, the staff-2 and staff-3 fragments and all 22 slanted beam wedges below staff 4 are unaffected.

**Remaining limitations:** 27 FP in scope — 26 filled and one hollow at `(131.0, 316.0)`. 22 are slanted beam wedges below staff 4, 2 are the staff-1 stubs `(199.0, 122.0)` / `(380.0, 122.0)`, and 3 are beam/elbow fragments on staves 2–4. They need a beam-aware change, not a numeral rule, and were deliberately left in place. Systems 3–5 are still unannotated, page-wide hollow classification outside systems 1–2 is unvalidated, and the same-`x` `0.5u` chord-second limitation remains the single strict `xfail`.

**New tests (89 → 97 detector tests):** tempo digits rejected; stacked time-signature numerals rejected; a genuine head after a time signature; a genuine head below a tempo marking; a ledger note under notation text; a same-`x` stacked chord at a measure start; a displaced chord second at a measure start; a hollow head at a measure start.

**Evidence:** `output/evaluation/score_systems_1_2_report.txt`, `score_systems_1_2_metrics.json`, `score_systems_1_2_overlay.png`; numeral crops `output/evaluation/fix4_dbg_tempo_raw.png`, `output/evaluation/fix4_dbg_end_system2_raw.png`.

**Test result:** `python -m pytest` → **272 collected, 271 passed, 1 xfailed** (the pre-existing same-`x` 0.5u chord limitation). Phase 04 had 160 tests at Fix 4: 26 preprocessor + 97 detector + 37 independent evaluation.

### 04.14. Fix 5 — Beam-Bar False-Positive Reduction (2026-11-12)

**Scope:** detector-side beam-ink rejection only — the 22 slanted wedges below staff 4, the three other filled beam/elbow fragments on staves 2–4, and the same beam-ink class across the page. Fix 1–4 behaviour, every pre-existing threshold, hollow/filled classification and Phase 05 were unchanged. The two staff-1 stubs and the hollow false positive were out of scope.

**Diagnosis:** the Fix 2 gate requires `comp_width_u >= 2.0` plus a window ratio of 1.5, so short beam bars slipped through. On the frozen set, all 22 wedges have a restored component 1.67–2.0u wide and 0.83–1.17u tall, while no matched head exceeded 1.50u. The ink through a wedge's own middle rows is a continuous stroke of 1.67–2.0u; every matched head measured at most 1.33u. Bars split by stem suppression keep a sparse component (density 0.43) with short runs. The staff-2 fragment is a 0.5u × 2.33u column; the staff-3 false positive is a 1.33u × 0.5u flat bar.

**Fix:** three local branches in `filter_candidates`.

1. **Beam bar** (`beam_fragment`): component ≤1.25u tall, ≥1.55u wide, and either its middle-row run ≥1.5u or its density ≤0.6.
2. **Flat bar** (`beam_fragment`): component ≥1.2u wide, ≤0.6u tall, aspect ≥1.8.
3. **Narrow column** (`fragment`): component ≤0.65u wide and ≥1.6u tall.

`_middle_run_u` reads the restored band (so suppressed stems do not count), and runs are measured per pixel, so a bar extending beyond the candidate window is still seen whole. A genuine head keeps a head-wide, dense component where a beam crosses its window, so touching a beam never triggers the gate.

**Selectivity:** across the 116 matched notes the widest component was 1.50u, the longest middle-row run 1.33u and the narrowest component 0.83u; the branches fire on zero matched heads.

**Files changed:** `src/notehead_detector.py` (`_middle_run_u`, three filter branches), `src/config.py` (9 new `notehead_beam_bar_*` / `notehead_flat_bar_*` / `notehead_narrow_column_*` fields), `tests/test_notehead_detector.py` (9 new tests). No fixture or evaluation change; no ground-truth file modified.

**Before / after (frozen annotation set, 3.5 px):**

| Metric | Fix 4 | Fix 5 | Delta |
| --- | --- | --- | --- |
| Predictions in scope | 143 (136F/7H) | 119 (112F/7H) | −24 |
| Detection TP / FP / FN | 116 / 27 / 0 | **116 / 3 / 0** | 0 / −24 / 0 |
| Detection P / R / F1 | 0.811 / 1.000 / 0.896 | **0.975 / 1.000 / 0.987** | +0.164 / 0 / +0.091 |
| Classification F1 | 0.896 | **0.987** | +0.091 |
| Type errors | 0 | **0** | 0 |
| Filled F1 (TP/FP/FN) | 0.894 (110/26/0) | **0.991 (110/2/0)** | +0.097 |
| Hollow F1 (TP/FP/FN) | 0.923 (6/1/0) | **0.923 (6/1/0)** | 0 |
| Mean matched distance | 1.222 px | 1.222 px | 0 |

**Page-wide effect:** detections `384 → 311` (363F/21H → 290F/21H). Exactly 73 filled candidates were removed and none added: staff 2: 1, staff 3: 1, staff 4: 22, staff 6: 15, staff 7: 5, staff 8: 14, staff 9: 3, staff 10: 12. Seven zoomed crops on staves 6–10 were inspected and all are beam ink (slanted or flat bars) with the neighbouring genuine heads still detected. All 116 annotated notes remain matched, so the removal is beam false positives, not lost notes; staves 5–10 remain unannotated, so that page-wide statement rests on geometry plus the visual check.

**Remaining limitations:** 3 FP in scope — the staff-1 stubs `(199.0, 122.0)` / `(380.0, 122.0)`, which are exactly head-sized (1.17u × 0.83u, density 0.83) and carry the same stem-mask evidence as a genuine head, and the hollow `(131.0, 316.0)` documented in Fix 3. Systems 3–5 are still unannotated, page-wide hollow classification outside systems 1–2 is unvalidated, and the same-`x` `0.5u` chord-second case remains the single strict `xfail`.

**New tests (97 → 106 detector tests):** slanted beam bar rejected; sparse bar split by suppression rejected; heads at four positions along one beam kept; hollow head under a beam kept; chord on one beam kept; bar on a ledger line rejected; wide head merged with beam ink kept; wide shallow bar rejected while a head survives; narrow stem column rejected.

**Evidence:** `output/evaluation/score_systems_1_2_report.txt`, `score_systems_1_2_metrics.json`, `score_systems_1_2_overlay.png`; visual checks `output/evaluation/fix5_drop_st6_209_515.png`, `fix5_drop_st7_352_595.png`, `fix5_drop_st9_zoom.png`, `fix5_drop_st10.png`.

**Test result:** `python -m pytest` → **281 collected, 280 passed, 1 xfailed** (the pre-existing same-`x` 0.5u chord limitation). Phase 04 now has 169 tests: 26 preprocessor + 106 detector + 37 independent evaluation.

### 04.15. Ground-Truth Coverage for Systems 3–5 (annotated 2026-11-13)

**Status: complete.** The human annotation exists; the preparation materials are kept for reference.

- **Annotation:** `tests/ground_truth/score_systems_3_5.json`, `status: complete`, scope `[3, 4, 5]`, 171 notes (158 filled, 13 hollow), staff IDs 5–10. First evaluation: 192 predictions, TP/FP/FN 167/25/4, P 0.870, R 0.977, F1 0.920; 0 type errors.
- **Materials:** `output/annotation/systems_3_5/` (8× staff crops, `manifest.json`, previews, `HOWTO.txt`, separated `candidates/` labelled NOT GROUND TRUTH). `tools/make_annotation_crops.py` regenerates them.
- **Error analysis:** `ERROR_ANALYSIS_SYSTEMS_3_5.md`; 22 beam/stem FPs, 2 dot artifacts, 2 ownership halves (one head), 3 line-mask FN (FN-02/03/04).
- **Next open items:** beam/stem FPs only (dot/notch filtering fixed in 04.18; ownership in 04.17; line-mask in 04.16).

### 04.16. Fix 1 — Pixel-Level Line Mask (2026-11-13)

**Status: complete.** Line-mask overpaint fixed; beam/stem, ownership and dot fixes not started.

- **Root cause:** `build_line_mask()` filled the whole bbox of each selected horizontal opened component. On staff 9 the 651 × 4 component (`x` 33–683, `y` 734–737) carried notehead ink in rows 734/735/737; filling the box erased it, yielding FN-02 `(263,734)` filled, FN-03 `(349.5,733.5)` hollow, FN-04 `(520,733.5)` filled.
- **Change:** the bbox now only selects the component; `mask[labels == index] = 255` paints the opened stroke pixels only. No dilation, no threshold change, `band` untouched, known-row/ledger repair unchanged.
- **Tests:** 9 new cases (bbox not filled, filled/hollow heads preserved, short marks untouched, staff spacings 6/10/16/20, immutability). Full suite: **290 collected, 289 passed, 1 xfailed**.
- **Results (systems 3–5):** 198 predictions, TP/FP/FN **170/28/1**, P 0.859, R 0.994, F1 0.921; filled 158/23/0 (F1 0.932); hollow 12/5/1 (F1 0.800). FN-02/03/04 recovered at 0.50/0.71/0.71 px; remaining FN is the staff 5/6 ownership case.
- **Results (systems 1–2):** TP/FP/FN **116/4/0**, P 0.967, R 1.000, F1 0.983; filled 110/3/0 (F1 0.987); hollow 6/1/0 (F1 0.923). No match lost.
- **Regression audit:** +5 FP on restored beam ink — `(651.0, 290.5)`; staff-9 `(80.5, 736.5)`/`(83.5, 739.5)` (one 8×4 wedge); `(157.0, 750.0)`/`(157.5, 756.0)` (one 8×10 beam) — minus one old FP `(159.0, 755.0)`. Net +4 FP, −3 FN; detection F1 0.987→0.983 (1–2), 0.920→0.921 (3–5). All new FPs are beam/slanted-stroke fragments, the open beam/stem category; no type errors, no lost matches.
- **Evidence:** `output/evaluation/score_systems_{1_2,3_5}_after_line_mask_fix_{report.txt,metrics.json,overlay.png}`, `output/evaluation/errors/systems_{1_2,3_5}_after_line_mask_fix/`, `output/evaluation/line_mask_fix_debug/staff_09_line_mask_before_after.png` and `staff_03_line_mask_before_after.png`.
- **Remaining:** beam/stem FPs, staff-ownership tie-break, dot artifacts. `tools/analyze_notehead_errors.py` now derives its output directory and overlay titles from `--name`.

### 04.17. Fix 6 — Ledger-Aware Staff Ownership (2026-11-13)

**Status: complete.** Ownership tie-break now uses staff-specific ledger evidence; no other filter changed.

- **Root cause:** for GT[34] `(263.5, 462.5)` (staff 6), both staves pass the band and lattice gates, both lattice errors are 1 px, and the old `(lattice_error, staff_id)` tie-break chose staff 5 — one FP on staff 5, one FN on staff 6. The head sits on staff 6's ledger `y = 463.5, x = 258–271`.
- **Rule:** gates unchanged; within the `0.20u` distance tie band, a staff with a ledger segment covering the centre x and `|Δy| <= 0.25u` wins; otherwise lattice error, then lower `staff_id`. Chord members (aligned within `0.35u` in x with a deeper head of that staff) skip ledger evidence so cross-staff chords keep their voice assignment (this protects GT[61] from being flipped by the same geometry).
- **Files:** `src/notehead_detector.py` (`_ledger_support`, `_chord_member_on_staff`, tie-break, `owner_ledger_support` diagnostic), `src/config.py` (`notehead_owner_ledger_tolerance_u = 0.25`), `tests/test_notehead_detector.py` (9 tests).
- **Tests:** **299 collected, 298 passed, 1 xfailed**.
- **Results (systems 3–5):** 198 predictions, TP/FP/FN **171/27/0**, P **0.864**, R **1.000**, F1 **0.927**; filled 158/23/0 (F1 0.932); hollow 13/4/0 (F1 0.867); 0 type errors; 1.04 px mean distance.
- **Results (systems 1–2):** unchanged — **116/4/0**, P 0.967, R 1.000, F1 0.983; filled 110/3/0 (0.987); hollow 6/1/0 (0.923).
- **Verification:** the only removed FP is `(263.5, 462.5)`; the only new match is GT[34] on staff 6 at 0.00 px. No lost matches, no new FP/FN in either scope.
- **Remaining:** 27 FP (23 filled, 4 hollow) on beam/stem and dot ink; the two dot/notch FPs are fixed in 04.18 (25 remain).

### 04.18. Fix 7 — Dot / Notch Artifact Gate (2026-11-13)

**Status: complete.** Two template-only hollow windows that straddle a neighbouring glyph are rejected; no other pipeline stage changed.

- **Root cause:** FP-02 `(464, 403)` and FP-22 `(218, 727)` are 7 x 5 px template windows whose centre is background; each holds the stem/flag of one note plus the ring edge of the head beside it, which the hollow template scores as a ring (0.399 / 0.382). They are not dots and not separate glyphs.
- **Rule:** reject when `channels == ("template",)`, kind `hollow`, the restored window holds more than one ink stroke, and the bbox overlaps another candidate's bbox in a different column (`|dx| >= 0.4u`). Two heads in different columns never overlap boxes, and same-column chord notes are exempt, so the window must straddle a neighbour. Reject reason: `artifact`.
- **Rejected alternatives:** enclosed-hole and elongation tests both removed genuine heads — GT[127] `(349.5, 733.5)` and the u=12 fixture head are real hollow rings split into arcs by the line mask.
- **Files:** `src/notehead_detector.py` (`_window_ink_components`, `_window_overlaps_another_head`, one gate), `tests/test_notehead_detector.py` (12 tests). No config change.
- **Tests:** **311 collected, 310 passed, 1 xfailed**.
- **Results (systems 3–5):** 196 predictions, TP/FP/FN **171/25/0**, P **0.872**, R **1.000**, F1 **0.932**; filled 158/23/0 (0.932); hollow 13/2/0 (0.929); 0 type errors; 1.04 px mean distance.
- **Results (systems 1–2):** unchanged — **116/4/0**, P 0.967, R 1.000, F1 0.983; filled 110/3/0 (0.987); hollow 6/1/0 (0.923).
- **Verification:** removed FP set is exactly the two targets; no lost matches, no new FP/FN; staff-6 ledger head intact; `(85, 735)` was rejected as a duplicate before, now rejected as `artifact` (never a prediction).
- **Remaining:** 25 FP (23 filled, 2 hollow), all beam/stem ink; beam/stem rejection not started.

---

## Phase 05 — Pitch Identification

**Objective:** Convert each notehead's y position into a letter + octave using the measured staff geometry.

### 05.1. Pitch Model

- [x] Implement the diatonic index model from D9.
- [x] Use each staff's own bottom-line y as reference.
- [x] Compute `steps` and `index` with ledger-line support.
- [x] Compute a confidence/margin from the fractional part.
- [x] Flag ambiguous positions (> 0.3 step from a line/space).
- [x] Emit an explicit status per candidate (`identified` / `unresolved` / `unsupported_clef` / `invalid_geometry`); unresolved rows keep the measured centre and error but carry no pitch.
- [x] Serialize the pitch fields through a `PitchResult.to_dict()` without changing `Notehead`.
- [x] Compute natural-note MIDI numbers and validate them against reference pitches.
- [x] Make the rejection tolerance configurable in staff-spacing units (`pitch_lattice_tolerance_u = 0.20`).

### 05.2. Clef Mapping

- [x] Treble bottom line = E4.
- [x] Treble spaces/lines: E4, F4, G4, A4, B4, C5, D5, E5, F5.
- [x] Bass bottom line = G2.
- [x] Bass spaces/lines: G2, A2, B2, C3, D3, E3, F3, G3, A3.
- [x] Verify both mappings against every line and space (synthetic exact geometry).
- [x] Support notes above and below the staff, including ledger lines.

### 05.3. Pitch Calculation

- [x] Calculate the distance from the notehead center to the bottom line.
- [x] Normalize by `u / 2` (one diatonic step).
- [x] Round to the nearest step (`floor(offset + 0.5)`; ties round upward and are flagged).
- [x] Map to letter and octave.
- [x] Handle small alignment errors and slightly thick lines (residual/confidence reporting).
- [x] Produce a natural pitch string such as `C4`; `F#4`-style strings await Phase 06 accidentals.

### 05.4. Testing

- [x] All five lines in Treble Clef (synthetic, exact y).
- [x] All four spaces in Treble Clef.
- [x] All five lines in Bass Clef.
- [x] All four spaces in Bass Clef.
- [x] Notes above and below both staves.
- [x] Ledger-line notes (one and two lines out).
- [x] Octave boundary cases (B→C).
- [x] MIDI reference values (`C4 = 60`, `C5 = 72`, `G2 = 43`) and out-of-range rejection.
- [x] Status coverage: sub-pixel error accepted, out-of-tolerance rejected, missing/unsupported clef, invalid geometry, malformed notehead.
- [x] Chords stay separate: two- and three-note chords, `0.5u` seconds, same-`x` heads on different staves.
- [x] Batch matching by `staff_id` with preserved order, unknown staves and duplicate ids.
- [x] Overlay behaviour: colour per status, grayscale input, chord label ranking, file output; input image unchanged.
- [x] Report behaviour: JSON summary/rows, unresolved rows keep `pitch: null` + reason, readable text table, empty-page case.
- [x] Real-pipeline contract checks (one result per head, owning clef, MIDI/pitch agreement, no accidentals, Phase 04 detections unchanged).
- [ ] Real sample: manual spot-check of at least 20 notes. — **Pending**: no verified pitch ground truth exists. The completed systems 1–2 file contains notehead centres and types only, not pitches. Do not infer pitch truth from detector output.

**Acceptance Criteria:**

- [x] Correct letters A–G on all synthetic positions.
- [x] Correct octave, including B/C boundaries.
- [x] Correct results for both clefs and ledger lines.
- [x] Ambiguous positions are flagged, not silently accepted.
- [ ] Real-image pitch accuracy verified against human annotations. — **Pending**: Phase 04 notehead ground truth now exists for two systems, but no human-verified notehead/pitch pairs have been produced, so pitch accuracy is still unmeasured.

### 05.5. Implementation (2026-11-11)

**Files added/modified:**

- `src/pitch_mapper.py` — `PitchPosition`, `NotePitch`, `classify_pitch`, `pitch_for_notehead`, `map_noteheads`, `map_page_pitches`, `pitch_table`, `pitch_summary`.
- `src/config.py` — `pitch_ambiguity_threshold_steps = 0.30`.
- `main.py` — runs `map_page_pitches(page)` after Phase 04 and prints pitch counts, clef/letter distributions, octave range and ten samples.
- `tests/test_pitch_mapper.py` — 75 tests.

**Algorithm:** bottom line reference (`treble E4 = 30`, `bass G2 = 18`); `offset = (bottom_y - center_y) / (u/2)`; `steps = floor(offset + 0.5)`; `index = reference + steps`; `letter = "CDEFGAB"[index % 7]`; `octave = index // 7`. Residual and confidence are reported; residual > 0.30 marks the note `ambiguous`. Ledger count is derived from the rounded position. The clef comes only from `staff.clef` (or an explicit `clef=` argument); missing/unsupported clefs raise instead of assuming upper=treble/lower=bass.

**Verified real-sample output (geometry only, not accuracy):** 311 pitches from 311 detected heads; 150 treble / 161 bass; 96 ambiguous; 94 ledger-line notes; octaves 2–6; mean confidence 0.615. These counts changed with the Phase 04 fixes and are not a pitch-accuracy measurement.

**Test result:** `tests/test_pitch_mapper.py` has 75 tests. The full suite is **281 collected, 280 passed, 1 xfailed** (pre-existing same-`x` 0.5u chord limitation), 0 failed/skipped/errors.

**Limitations:** no accidentals or key signatures (Phase 06); no duration/voice logic; pitch inherits Phase 04 false positives and misses; no real-image pitch accuracy claim.

### 05.6. Status-Aware Completion (2026-11-13)

**Files added/modified:**

- `src/pitch_detector.py` — `PitchResult` re-export, `STATUS_*` constants, `SEMITONES`, `midi_number`, `identify_pitch`, `identify_pitches`, `pitch_result_table`, `pitch_result_summary`, `draw_pitch_labels`, `save_pitch_visualization`, `save_pitch_report`.
- `main.py` also writes `output/debug/pitches.json` and `output/debug/pitches_report.txt`.
- `src/models.py` — `PITCH_STATUSES` and the `PitchResult` dataclass (`to_dict()`); `Notehead` is unchanged.
- `src/config.py` — `pitch_lattice_tolerance_u = 0.20`.
- `src/pitch_mapper.py` — additive public `ledger_line_count`; the lattice arithmetic remains only in `classify_pitch`.
- `main.py` — `identify_pitches` after Phase 04, status/MIDI console report and `output/debug/pitches.png`.
- `tests/test_pitch_detector.py` — 119 tests.

**Public API:** `identify_pitch(notehead, staff, config)` returns one `PitchResult`; `identify_pitches(noteheads, staves, config)` returns one result per notehead in input order, matched by `staff_id`. `midi_number(step, octave)` converts naturals. `pitch_result_table` / `pitch_result_summary` produce JSON-ready rows and counters. `draw_pitch_labels(image, noteheads, results, config)` returns a new BGR canvas (the input is not mutated) and `save_pitch_visualization(image, path)` writes it.

**Statuses:** `identified` carries `step_index`, letter, octave, pitch string, MIDI and a localisation confidence; `unresolved` carries the centre, `vertical_error` (px) and `normalized_error` (in `u`) but **no** pitch; `unsupported_clef` covers a missing clef or any clef outside treble/bass; `invalid_geometry` covers mismatched staff/system, fewer than two lines, non-increasing or non-finite lines and a non-positive staff space. Malformed notehead objects (missing ids/centre) raise, because that is a caller contract error rather than a detection outcome.

**Tolerance and confidence:** the nearest line/space is at most `0.25u` away, so the `0.30u` draft tolerance could never reject anything. `0.20u` was calibrated on the human annotations using the detected geometry: 110/116 systems 1–2 centres and 171/171 systems 3–5 centres fall within it; the six exceptions sit exactly at `0.25u`, halfway between two positions at `u = 6 px`, where no mapping is correct. Confidence is `1 - normalized_error / 0.25`, a residual-derived localisation quality, not a probability that the pitch is musically right. `pitch_ambiguity_threshold_steps = 0.30` still drives the legacy `NotePitch.ambiguous` flag.

**Chords:** nothing is merged by `x` or `y`; each notehead produces its own row, so a `0.5u` second yields adjacent `step_index` values with distinct ids. In the overlay, chord members are ranked top-to-bottom and staggered one text row higher so labels do not overlap.

**Verified real-sample output (geometry only, not accuracy):** 316 detected heads → **309 identified, 7 unresolved, 0 unsupported clef, 0 invalid geometry**; 147 on treble staves and 162 on bass staves; 90 ledger-line notes; octaves 2–6; MIDI 41–88; mean localisation confidence 0.646. The 7 unresolved rows are genuine off-lattice centres; the pitched output still contains the documented Phase 04 beam/stem false positives, and missed heads have no row at all.

**Artifacts:** console status/letter/octave/MIDI report plus ten sample rows; `output/debug/pitches.png` (identical image shown as the third Matplotlib panel); `output/debug/pitches.json` (summary + one row per candidate, unresolved rows with `pitch: null` and `status_detail`); and `output/debug/pitches_report.txt` (readable table plus the non-identified candidate list). The earlier `map_page_pitches` console block is replaced by this report; `map_page_pitches` itself is unchanged.

**Test result:** `tests/test_pitch_detector.py` has 119 tests (including JSON/text report contents and the empty-page case) and `tests/test_pitch_mapper.py` still has 75. After Phase 06 the full suite is **557 collected, 556 passed, 1 xfailed** (pre-existing same-`x` 0.5u chord limitation), 0 failed/skipped/errors.

**Limitations:** no pitch ground truth, so the 309 pitches are deterministic geometry outputs rather than an accuracy result; `unresolved` measures vertical localisation, not notehead validity; overlay labels crowd in dense passages at `u = 6`; mid-system clef changes and non-treble/bass clefs remain unsupported by design. Phase 06 was not part of this change; it is now implemented separately (see 06.6).


---

## Phase 06 — Accidental Detection and Measure Scope

**Objective:** Detect explicit `#`, `b`, `♮` immediately left of a notehead and apply them for the rest of the measure.

**Status: complete and tested.** `src/accidental_detector.py` implements candidate search, classification, association and measure-scoped state. It is called by the Phase 09 pipeline. Key signatures are deliberately not interpreted.

### 06.1. Fixture First

- [x] Obtain or generate a fixture that contains sharps, flats and naturals. `samples/score.png` has none. — `tests/fixtures.make_accidental_score()` renders an independent score with 6 explicit accidentals per system (3 sharp, 2 flat, 1 natural), 14 notes across 5 measures, optional 1 or 2 systems, plus a distant dot/rest decoration pair.
- [x] Add the fixture to `tests/` and reference it from the tests. — `tests/test_accidental_detector.py` runs the fixture through the full Phase 02→06 chain.
- [x] Document the expected accidentals per note in the fixture. — `make_accidental_score()` returns a `notes` metadata list with `natural_pitch`, `explicit_accidental`, `effective_accidental`, `sounding_pitch` and `measure_index`; tests assert every field for every note without consulting detector output.

### 06.2. Candidate Region Detection

- [x] Search left of each notehead: ≤ 2.5u horizontal, ± 1.5u vertical. — `accidental_search_region()` uses `accidental_search_left_u = 2.5`, `accidental_search_vertical_u = 1.5`, and a `0.35u` gap from the head centre.
- [x] Extract connected components in that window. — `extract_accidental_glyphs()` cleans the crop, runs 8-connected components, and applies width/height/area/fill gates.
- [x] Normalize candidate glyph height. — `normalize_accidental_glyph()` maps each candidate onto the shared 64×64 canvas while preserving aspect (`accidental_template_size = 64`).
- [x] Exclude dots, rests, noteheads, stems and barline fragments. — Staff-line rows are removed by row coverage; size/fill/aspect gates reject dots, rests, stems and fragments; per-component notehead overlap (`accidental_max_notehead_overlap = 0.50`) rejects Phase 04 notehead components without erasing a genuine accidental beside a tightly spaced head.

### 06.3. Accidental Classification

- [x] Build sharp, flat and natural templates at the measured `u`. — `load_accidental_templates()` loads two canonical banks per symbol (font rendering + geometric primitive) from `src/templates/accidental_{sharp,flat,natural}[_geometric].png`; both the template and candidate are normalized to 64×64, making matching scale-independent instead of rebuilding per `u`. `tools/generate_accidental_templates.py` regenerates the banks.
- [x] Classify with template matching above a confidence threshold. — Best NCC per symbol bank must reach `accidental_min_score = 0.45` and lead the runner-up by `accidental_min_margin = 0.08`; otherwise the glyph is `ambiguous` with `kind=None`.
- [x] Associate each accidental with the nearest eligible notehead to its right. — `detect_accidentals()` requires the same staff, a `0.45u…2.5u` horizontal gap, `≤1.5u` vertical offset, and a head whose left edge is not covered by the glyph (`accidental_head_overlap_tolerance_u = 0.15`).
- [x] Handle multiple notes close together. — Horizontal gap plus vertical tie-breaking (`accidental_chord_dx_u = 0.50`, `accidental_chord_dy_tie_u = 0.30`); true ties become `ambiguous` rather than a silent guess.
- [x] Handle multiple accidentals in the same measure. — Every glyph is associated independently; later notes of the same letter inherit through the measure state map.

### 06.4. Measure-Scoped State

- [x] Keep a state map keyed by `(staff_id, measure_id, letter)`. — Implemented as `(staff_id, measure_index, step)`; staff IDs are globally unique, so state cannot leak across systems.
- [x] Apply an accidental to **all octaves of that pitch class** in the same staff and measure (musical rule — the original "same pitch and octave" wording was incorrect). — `apply_accidental_state()` looks up by letter only, so `F#4` also makes a later `F#5` sharp.
- [x] A natural cancels a previous accidental. — A `natural` is stored as the active state; subsequent notes become natural (MIDI unchanged, no `#`/`b` in the pitch string).
- [x] Reset the state at every barline. — The measure index is part of the key; a new measure starts with an empty entry.
- [x] Do not interpret key signatures in this version. — Only glyphs found inside a head's local window are candidates; no staff-start key-signature scan exists.
- [x] Report both `explicit_accidental` and `effective_accidental`. — `PitchResult` also records `accidental_status` (`explicit`/`inherited`/`none`), `accidental_confidence`, `natural_pitch` and `natural_midi`.

### 06.5. Testing

- [x] Sharp, flat, natural on synthetic fixtures. — Independent primitive classification plus full-pipeline detection for all three symbols.
- [x] Accidental-to-note association with a gap and with tight spacing. — `1.6u` normal spacing and `1.1u` tight spacing; tighter values make the renderer itself unreliable.
- [x] Persistence to a later note of the same pitch class and octave. — Covered for sharp and flat.
- [x] Persistence across octaves of the same pitch class. — `F#4` → later `F#5` shares the state.
- [x] Natural cancels a previous sharp/flat. — Separate regressions for both directions.
- [x] Reset at a barline. — Same letter in the next measure stays natural.
- [x] No accidental in a region containing a dot or a rest. — Augmentation dot and quarter/eighth/half/whole rest fixtures produce no glyph; the accidental fixture's own dot/rest decorations are never classified.

**Acceptance Criteria:**

- [x] Explicit accidentals recognized with high confidence. — Synthetic fixture: 6/6 glyphs classified at `u = 16` (3 sharp, 2 flat, 1 natural), every symbol matched to its authored note.
- [x] Accidentals associated with the correct notes. — 14/14 fixture notes match `explicit_accidental`/`effective_accidental`/pitch/measure; 28/28 across two systems.
- [x] Pitch strings include the effective accidental. — `sounding_pitch()` yields ASCII `F#4`, `Bb3`, natural `C4`; MIDI shifts by ±1 semitone.
- [x] State resets at barlines and applies across octaves. — Dedicated reset, cross-octave, per-staff and per-system tests.

### 06.6. Implementation Evidence (2026-11-14)

**Module and API:** `src/accidental_detector.py` exports `accidental_search_region`, `clean_accidental_region`, `extract_accidental_glyphs`, `normalize_accidental_glyph`, `load_accidental_templates`, `classify_accidental_glyph`, `detect_accidentals`, `apply_accidental_state`, `sounding_pitch`, `accidental_table`, `accidental_summary`, `draw_accidental_matches` and `save_accidental_visualization`, plus the `AccidentalGlyph`, `AccidentalAssociation` and `AccidentalDetectionResult` dataclasses (all with `to_dict()`). Candidate kinds are `sharp`/`flat`/`natural`; association statuses are `associated`/`none`/`ambiguous`/`invalid_geometry`.

**Hardening changes made while writing the tests (Phase 04 thresholds and Phase 05 geometry unchanged):**

1. The search crop now ends at `head_box[0] - 2`, so the head's own first ink column cannot merge with a tightly spaced accidental.
2. Blanket notehead masking was replaced by per-component overlap rejection (`_is_notehead_component`), so a Phase 04 accidental-shaped false positive cannot erase the real glyph.
3. Association rejects a head whose bbox overlaps the glyph (`accidental_head_overlap_tolerance_u`), so a false-positive "notehead" on the accidental cannot steal it.
4. Edge-clipped search boxes are returned ordered and non-negative; a zero-width box yields no candidates instead of an OpenCV error.
5. State application registers explicit accidentals at the same `(staff, system, measure, x)` before resolving simultaneous chord members, so an accidental printed on a lower octave also reaches its octave-doubled partner.

**Supporting changes:** `src/config.py` gained `accidental_max_notehead_overlap = 0.50` and `accidental_head_overlap_tolerance_u = 0.15` (the other `accidental_*` settings already existed); `tests/fixtures.py` already contained `make_accidental_score`, `draw_accidental` and `make_notehead_score`.

**Tests:** `tests/test_accidental_detector.py` adds **74 tests** in four groups: candidate extraction/classification (templates, normalization, search geometry, clipping, shape gates, dot/rest negatives, ambiguous glyphs, `u = 6/12/16/24`, both clefs); association (nearest head, tight spacing, multiple symbols per measure, chord alignment, ambiguity, unrelated/other-staff heads, Phase 04 false-positive head); measure state (sharp/flat persistence, cross-octave, natural cancellation, barline reset, independent staves/systems, explicit vs inherited, MIDI ±1, chord octave duplicate, no input mutation, output order, MIDI range); and fixture/regression/smoke (14-note and 28-note hand-authored fixtures, decoration negatives, no-accidental fixture, summary/JSON, real-sample contract). Expected values are authored in the test/fixture, never derived from the detector.

**Verified results:**

- Full suite: **557 collected, 556 passed, 1 xfailed** (the pre-existing strict same-`x` 0.5u chord-second limitation); 10 runtime warnings, all from synthetic fixtures that intentionally omit a clef.
- One-system fixture: 14/14 expected notes matched; 6 glyphs (3 sharp, 2 flat, 1 natural); 6 explicit associations, 8 sounding pitch changes, 3 inherited notes. Phase 04 reports 15 heads because one accidental-shaped glyph is also a head; Phase 06 associates the real glyph correctly and leaves the extra head without an accidental.
- Two-system fixture: 28/28 notes matched; 12 glyphs; 12 explicit, 16 sounding changes, 6 inherited; no state leakage between systems.
- Real sample (`samples/score.png`): 316 heads, 26 glyph candidates, 4 classified (1 sharp, 3 flat), 22 ambiguous, 4 associated, 6 sounding changes, 2 inherited. **This is a smoke test only.** The sample has no authoritative accidental inventory, and 22/26 candidates are ambiguous, so no accidental precision/recall/accuracy is claimed. The suspected sharp near `x≈240, y≈305` is actually two stacked hollow chord noteheads.
- Debug images (gitignored): `output/debug/accidentals.png`, `output/debug/pitches_with_accidentals.png`, `output/debug/accidentals_fixture_two_systems.png`, `output/debug/pitches_accidentals_fixture_two_systems.png`, `output/debug/sample_system2_bass_zoom.png`.

**Limitations:** no key-signature interpretation; no chord-column accidental sharing beyond the explicit-symbol-before-resolution rule; notes whose `measure_index` is `None` receive only their own explicit symbol and never persist state; real-image accidental accuracy is unmeasured; classification at `u = 6` remains conservative (many `ambiguous` results); Phase 06 is now part of the end-to-end pipeline. Phase 05 pitch validation remains **0/58 reviewed** — Phase 06 does not change that status.

---

## Phase 07 — Note Annotation

**Objective:** Draw readable note names above each notehead without obscuring the score.

### 07.1. Annotation Preparation

- [x] Load the original image. (`annotate_notes` accepts the Phase 01 `original` array; the demo in `src/annotator.py` runs the full Phase 01→06 chain.)
- [x] Retrieve notehead centers and pitch data. (`PitchResult.center_x/center_y`, `staff_id`, `step`, `octave`, accidentals; optional `Notehead` boxes for collision clearance.)
- [x] Compute font size from `u` (default `annotation_font_size_u = 1.8`, i.e. 1.8 staff spaces).
- [x] Compute label positions above the notehead. (Centred above first, then deterministic alternatives.)

### 07.2. Text Rendering

- [x] Use Pillow + DejaVuSans for Unicode `♯ ♭ ♮`. (Font resolution checks real glyph support and falls back before raising.)
- [x] Draw the note name with octave (e.g. `C4`, `F♯4`, `B♭3`).
- [x] Draw a white halo or rounded background behind the text. (White stroke halo, default `0.15u`.)
- [x] Keep labels inside image bounds. (Every candidate is clamped with `annotation_edge_margin_u = 0.10`.)
- [x] Avoid overlapping labels (vertical stacking and small horizontal nudges). (Deterministic above/below/side/tier search; zero label-label overlap in the final real-sample run.)
- [x] Avoid covering the notehead, staff lines and barlines. (Score penalises notehead, staff-line, barline and ink overlap; 7 real labels are `least_obstructive` when no clean slot exists.)

### 07.3. Visualization

- [x] Align labels with notehead centers. (Initial slot is horizontally centred; offsets are recorded in `AnnotationPlacement`.)
- [x] Optionally draw a thin leader line when a label is displaced. (`leader_lines=True`; default off because a thin connector can resemble a stem.)
- [x] Support high-resolution images (scale font and offsets with `u`).
- [x] Save `output/annotated_score.png`. (`save_annotated_image` creates parent directories; demo writes the real sample.)

### 07.4. Testing

- [x] Basic annotation rendering.
- [x] Accidentals in labels.
- [x] Octave labels.
- [x] Overlapping labels in dense passages.
- [x] Labels near image edges.
- [x] Label text does not exceed the image bounds.

**Acceptance Criteria:**

- [x] Every identified note has a readable annotation. (Unresolved/unsupported results intentionally receive no invented label; 309/309 identified results were labelled.)
- [x] Each label is visually associated with its notehead. (Proximity plus recorded displacement; no human association study was run.)
- [x] Original musical symbols remain visible. (Halo keeps text legible; labels may sit over staff/beam ink but the score is never erased.)

### 07.5. Implementation Evidence (2026-11-14)

**Public API:** `src/annotator.py` exports `annotate_notes(image, pitch_results, accidental_results=None, config=DEFAULT_CONFIG, *, staff_geometries=None, staff_space=None, noteheads=None, font_path=None, leader_lines=None)`. It returns a new grayscale/BGR/BGRA array with the input's shape, dtype and channel count. Supporting API: `plan_annotations` (placement table without drawing), `format_pitch_label`, `annotation_table`, `annotation_summary`, `save_annotated_image`, `save_annotation_debug`.

**Contract:** `PitchResult` carries no `u`, so callers pass a `PageGeometry`, staff geometries or a page-wide `staff_space`. Missing geometry is a `ValueError` only when a label exists. The annotator never calls `identify_pitches` or `apply_accidental_state`; it formats the fields it is given, so accidentals are not applied twice. The effective Phase 06 accidental wins over the legacy `accidental` field, an ASCII symbol in `pitch`, and an associated explicit glyph. A written natural is omitted (`C4`, not `C♮4`). Unresolved, unsupported-clef and invalid-geometry results are skipped.

**Placement:** candidates are generated above the head (centred, then horizontal nudges), below, left/right, and in higher vertical tiers; all boxes are clamped inside the image. Deterministic order is top-to-bottom, then `x`, then `notehead_id`. The score prioritises (1) zero label-label overlap, (2) zero notehead overlap, (3) low ink coverage, (4) low staff/barline coverage, (5) small displacement. No clean candidate within the search limits yields `least_obstructive`. Statuses: `placed`, `displaced`, `least_obstructive`. Chord members keep one label each and are never merged.

**Rendering:** Pillow anti-aliased dark text with a white stroke halo; DejaVu Sans preferred, then other system fonts, then Pillow's default. An explicit missing `font_path` raises `FileNotFoundError`; no usable font raises `RuntimeError`. The input image is never mutated.

**Tests:** `tests/test_annotator.py` adds **56 tests**: basic rendering and input preservation (gray/BGR/BGRA, BGRA alpha), every accidental spelling and precedence (including no double application and an ambiguous Phase 06 association), all four image edges, adjacent notes, same-`x` chord seconds, an 8-note dense passage with determinism, four identical initial slots, unresolved/empty inputs, invalid images/geometry/duplicate ids, missing staff geometry, invalid `staff_space`, missing and unusable fonts, file/debug output, and a real-sample contract smoke test.

**Verified results at Phase 07 delivery:** full suite was **613 collected, 612 passed, 1 xfailed** (the xfail is the pre-existing same-`x` 0.5u chord limitation). `tests/test_annotator.py` alone: 56 passed; the current suite is 676 collected / 675 passed / 1 xfailed.

**Real sample:** `python -m src.annotator` produced 316 pitch candidates → **309 labels** (309 identified, 7 unresolved unlabelled): 71 `placed`, 231 `displaced`, 7 `least_obstructive`; 6 labels carry a `♯`/`♭`; no pair of final label boxes overlaps. Labels are 11 px DejaVu Sans with a 1 px halo at `u = 6`. Outputs: `output/annotated_score.png` and `output/debug/annotations.json`; 3× inspection crops are under `output/debug/annotated_zoom_*.png`.

**Limitations:** dense passages move many labels away from their heads and 7 labels cannot avoid all notehead ink; labels may cover staff/beam ink; no human readability or label-accuracy score; pitch/accidental errors from Phases 05–06 are displayed verbatim. Phase 08 later serialized this result; serialization does not change or validate it.

**Expected Output:** `output/annotated_score.png`

---

## Phase 08 — JSON Export

**Objective:** Export structured, versioned detection results.

### 08.1. Data Structure

- [x] Define the schema with `schema_version` (`1`).
- [x] Store source path, image size and `staff_space`.
- [x] Store system and staff identifiers.
- [x] Store measure index, clef, letter, accidental, octave, pitch string.
- [x] Store notehead coordinates and confidence.
- [x] Store `explicit_accidental` and `effective_accidental` separately.
- [x] Preserve unresolved notes with `null` pitch fields instead of omitting them.
- [x] Emit exactly one note record per physical notehead.
- [x] Store sounding pitch only when Phase 06 state was already applied; never apply an accidental twice.

Example:

```json
{
  "schema_version": "1.0",
  "source": "samples/score.png",
  "image": { "width": 717, "height": 861 },
  "staff_space": 6.0,
  "notes": [
    {
      "system": 1,
      "staff": "treble",
      "measure": 1,
      "clef": "treble",
      "x": 123.5,
      "y": 130.0,
      "letter": "C",
      "octave": 4,
      "explicit_accidental": "sharp",
      "effective_accidental": "sharp",
      "pitch": "C#4",
      "confidence": 0.92
    }
  ]
}
```

### 08.2. JSON Export

- [x] Serialize dataclasses to dicts (reuse existing model `to_dict()` methods).
- [x] Create the output directory automatically.
- [x] Save with UTF-8 encoding and a trailing newline.
- [x] Validate the structure after writing (schema version, required keys, model IDs, statuses, JSON-safe values).
- [x] Use deterministic key and record ordering; reordered inputs produce byte-identical output.
- [x] Refuse to overwrite an existing file unless `overwrite=True`; write atomically.
- [x] Reject NumPy arrays, non-finite floats and unsupported objects with clear exceptions.

### 08.3. Testing

- [x] Export a populated result.
- [x] Export an empty result (no notes but valid staves).
- [x] Export multiple systems, staves and measures.
- [x] Export multiple notes and accidentals (sharp, flat, natural).
- [x] Export filled and hollow noteheads.
- [x] Export identified and unresolved pitches.
- [x] Preserve explicit and effective accidental distinctions.
- [x] Export annotation placement statuses and labels.
- [x] Re-read the file and validate the schema.
- [x] Non-ASCII accidental names are preserved (`ensure_ascii=False`).
- [x] Verify deterministic output and no duplicated or omitted noteheads.
- [x] Handle invalid input, write failures and missing parent directories.
- [x] Ensure NumPy scalar values do not break serialization.
- [x] Verify existing model `to_dict()` output remains compatible.

### 08.4. Implementation Evidence (2026-11-14)

**Public API:** `src/exporter.py` exports `export_annotation_json(data, output_path, *, overwrite=False)`, `export_annotation_result(page, noteheads, pitch_results, accidental_results=None, annotation_placements=None, output_path="output/notes.json", *, source=None, overwrite=False)`, `build_annotation_document(data)` and the frozen input container `AnnotationExport`.

**Schema:** top-level keys are `metadata`, `summary`, `systems`, `staves`, `notes`, `accidentals`. Metadata records schema version `1`, generator, source, image size, `staff_space` and coordinate/bbox conventions. Summary records system/staff/measure/notehead counts, filled/hollow counts, identified/unresolved pitch counts, accidental counts and annotation placement counts (each phase summary is `null` when that phase's output was not supplied). Notes contain one merged record per notehead in musical reading order, including pitch status, letter, octave, pitch, MIDI, ledger count, explicit/effective accidentals, natural and sounding pitch, and nested annotation. Unresolved notes are retained with `null` pitch fields.

**Result:** `python -m src.exporter` writes `output/notes.json` (809,120 bytes): 5 systems, 10 staves, 24 measures, 316 note records (294 filled, 22 hollow), 309 identified / 7 unresolved, 26 accidental glyph candidates (4 classified, 22 ambiguous, 4 associated), 6 sounding changes, 2 inherited notes, and 309 annotation placements (71 `placed`, 231 `displaced`, 7 `least_obstructive`, 6 with accidentals). The file is UTF-8 with readable `♯`/`♭`/`♮`, ends with a newline, and round-trips through `json.loads`.

**Tests:** `tests/test_exporter.py` adds **25 tests** with independently authored expected values; at Phase 08 delivery the full suite was 638 collected / 637 passed / 1 xfailed (now 676 / 675 / 1). This proves serialization structure only. It is **not** a pitch, accidental or annotation accuracy measurement; all musical values are inherited from Phases 04–07.

**Expected Output:** `output/notes.json`

---

## Phase 09 — Main Function Integration

**Objective:** Expose one public function that runs the whole pipeline.

### 09.1. Function Design

- [x] Implement `annotate_sheet_music(image_path, output_path=None, config=None)`.
- [x] Accept `image_path` (required), `output_path` (optional directory), `config` (optional `DetectionConfig`).
- [x] Validate input arguments.
- [x] Raise meaningful exceptions (D10): `FileNotFoundError`, `ValueError`, `TypeError`, `PipelineError`, `FileExistsError`, `NotADirectoryError`, `OSError`.
- [x] Return structured `PipelineResult` (page, noteheads, sounding `PitchResult`s, accidental result, annotation placements) plus image/JSON paths and debug paths.
- [x] Provide a CLI in `main.py` (argparse) that calls the function.
- [x] Support optional annotation settings (`font_path`, `leader_lines`) and debug output.

### 09.2. Pipeline Integration

- [x] Load image.
- [x] Preprocess (robust binarization).
- [x] Detect staff/system/barline geometry.
- [x] Identify clefs.
- [x] Detect noteheads.
- [x] Identify pitches (Phase 05; natural letters/octaves only, no accidentals yet).
- [x] Detect accidentals and apply measure scope.
- [x] Annotate notes.
- [x] Export annotated image.
- [x] Export JSON results.
- [x] Save per-phase debug artifacts when enabled.

### 09.3. Integration Testing

- [x] Full pipeline on the real page (5 systems).
- [x] Full pipeline on a synthetic single-system image.
- [x] Full pipeline on the accidental fixture.
- [x] Invalid input path.
- [x] Valid image with no musical content.
- [x] Image with staves but no notes.
- [x] Output files exist and are non-empty.
- [x] JSON reload and consistency with returned models.
- [x] Debug output enabled and disabled.
- [x] Optional configuration and invalid configuration.
- [x] Pipeline failure propagation and overwrite protection.
- [x] CLI invocation and CLI user-error path without a traceback.
- [x] Input image unchanged; Phase 01–08 results unchanged when run directly.

**Acceptance Criteria:**

- [x] The complete pipeline runs through one function call.
- [x] Annotated image and JSON are exported successfully.
- [x] Structured results are returned.
- [x] Errors are handled with clear messages.

### 09.4. Implementation Evidence (2026-11-14)

**Public API:** `src/pipeline.py` defines `PipelineResult`, `PipelineError` and `annotate_sheet_music(image_path, output_path=None, config=None, *, debug=False, font_path=None, leader_lines=None, overwrite=False)`. `src/__init__.py` re-exports them. `output_path` is a directory because the pipeline writes `annotated_score.png`, `notes.json` and optional debug artifacts.

**Order:** `preprocess_image` → `detect_staff_geometry` → `detect_clefs` → `detect_noteheads`/`detect_noteheads_debug` → `identify_pitches` → `detect_accidentals` → `apply_accidental_state` → `plan_annotations` → `annotate_notes` → `save_annotated_image` → `export_annotation_result` → optional debug saves. No algorithm is duplicated.

**CLI:** `python main.py samples/score.png --output output` calls the API and prints counts and paths. Flags: `--debug`, `--overwrite`, `--font`, `--leader-lines`, `--threshold`, `--otsu`. User errors print `error: ...` and return 1 without a traceback.

**Debug artifacts:** binary, staff geometry, clefs, seven Phase 04 notehead images, natural pitches overlay/report, sounding pitches overlay, accidentals overlay and annotation placement JSON under `<output>/debug/`.

**Verified result:** `tests/test_pipeline.py` adds **22 tests**; full suite **660 collected, 659 passed, 1 xfailed** (67.86 s). Real sample: 5 systems, 10 staves, 316 noteheads, 309 identified / 7 unresolved, 26 accidental candidates, 309 labels; `output/annotated_score.png` and `output/notes.json` written. JSON reloads with 316 notes, 309 identified and 7 unresolved. This proves integration only; pitch/accidental accuracy remains unmeasured.

**Limitations:** no key signatures, rhythm or mid-system clef changes; no accuracy claim; CLI exposes only threshold/Otsu from the full `DetectionConfig`; failures do not roll back artifacts already written. No README was present at Phase 09 delivery; it now exists.

---

## Phase 10 — Quality Assurance & Optimization

### 10.1. Accuracy Evaluation (still blocked on human labels)

- [ ] Create ground truth for 2 systems of `samples/score.png` (notehead centers + pitches). — The notehead centre/type ground truth is complete and evaluated (116 notes; 04.9–04.12), but no human-verified pitch labels exist. This item cannot close until pitches are annotated independently of detector output.
- [ ] Create ground truth for the accidental fixture.
- [x] Compare notehead detections with ground truth. — Existing independent evaluator; systems 1–2 and 3–5 metrics.
- [x] Compute precision, recall and F1 for noteheads. — Existing measurements only; not redefined by Phase 10.
- [ ] Compute pitch accuracy (exact match). — Remains 0/58 reviewed; no accuracy claim.
- [ ] Compute accidental accuracy. — Fixture-only; no real-image inventory.
- [ ] Record results in `output/evaluation.md`. — Metrics remain in the existing `output/evaluation/` report files.

### 10.2. Performance

- [x] Measure end-to-end execution time. — Original run: CLI 22.03 s → 6.05 s; pipeline phases 17.64 s → 4.74 s. Resume recheck (three runs per tree, wall-clock around the real CLI): median 22.108 s → 5.424 s (75.5%), all outputs byte-identical; instrumented stage sum 20.003 s → 4.481 s and annotation 18.818 s → 3.250 s. The CLI remains above 5 s; no further optimization was justified after the duplicate-planning fix.
- [x] Profile template matching and morphology. — Stage timings and `cProfile`; notehead detection is ~1 s and is not the bottleneck.
- [ ] Reduce unnecessary image copies. — No measured copy bottleneck remained.
- [ ] Cache scaled templates instead of rebuilding them. — Not attempted; notehead detection is not dominant.
- [ ] Test resampled variants (0.75×, 1×, 1.5×). — Existing detector tests cover multiple `u` values, not these exact resampling factors.

### 10.3. Robustness

- [x] Different staff spacings. — Phase 10 pipeline tests at 12, 16 and 24 px; existing detector/evaluation tests at 6, 12, 16 and 24 px.
- [x] Different notehead sizes. — Covered by the existing multi-scale tests at multiple `u` values.
- [x] Dense beamed passages. — Existing Phase 04/07 synthetic regressions.
- [x] Chords. — Existing Phase 04/05/07 chord and overlap regressions.
- [ ] Faint or broken staff lines. — Threshold behavior is tested; no new broken-line fixture.
- [ ] A second score in a different key/layout. — Only `samples/score.png` is available.
- [ ] Improve false-positive filtering based on failures found. — Phase 10 found no new detector false-positive class; no algorithm changed.

### 10.4. Code Quality

- [ ] Add type hints everywhere. — Not a Phase 10 requirement; no wholesale typing pass was made.
- [x] Add docstrings to public functions. — New `plan_and_annotate()` is documented; existing public docstrings retained.
- [ ] Follow PEP 8. — No linter/formatter is configured; no style-only rewrite was made.
- [x] Keep one responsibility per module (D7). — Pipeline still orchestrates; optimization stayed inside annotator/pipeline.
- [ ] Remove duplicated geometry math (use `u` helpers). — Not attempted without a measured defect.
- [x] Add meaningful exception messages. — New debug-collision error is explicit; existing messages retained and tested.
- [x] Run the complete pytest suite. — 676 collected / 675 passed / 1 xfailed.

### 10.5. Phase 10 Acceptance Criteria (verified)

- [x] Baseline tests, wall time, artifact sizes and Git state recorded before changes.
- [x] Full suite passes except the documented strict xfail.
- [x] 16 deterministic regression/edge-case tests added.
- [x] No existing test removed, weakened or modified.
- [x] Correctness/reliability audit documented with confirmed bugs, risks and non-reproducible items.
- [x] Stage profiling and `cProfile` measurements documented.
- [x] Optimization has before/after measurements and byte-identical output proof. — Original stage/CLI measurements plus a resumed three-run median comparison.
- [x] Real end-to-end CLI succeeds. — Re-run with debug, errors, and JSON validation after resume.
- [x] Public API and CLI tested, including error behavior.
- [x] JSON reloads with the expected schema and record counts.
- [x] `PROJECT_CONTEXT.md`, `to-do.md` and `PHASE10_REPORT.md` updated.
- [x] Remaining accuracy and reliability limitations documented without new claims.

**Phase 10 status: COMPLETE.** Phase 11 is now also complete (see below).

---

## Phase 11 — Documentation & Finalization

### 11.1. Documentation

- [x] Write `README.md`.
- [x] Explain project objectives and the detection approach. — Includes the actual eight-stage pipeline and a Mermaid flowchart.
- [x] Document installation, dependencies and supported input quality. — PowerShell and Linux/macOS setup; five pinned direct dependencies; resolution and format limits.
- [x] Explain how to run the CLI and the API. — All argparse flags documented, with no invented options.
- [x] Document `annotate_sheet_music()` with a signature and example. — Signature copied from `src/pipeline.py`; example executed successfully.
- [x] Provide input/output examples. — Tracks `samples/score.png`; documents generated PNG, JSON and debug artifacts.
- [x] Document current limitations (no key signatures, no rhythm, sparse accidentals in the sample, minimum resolution). — Includes pending pitch/accidental accuracy, same-`x` chord limit, output atomicity and concurrency.

### 11.2. Final Deliverables

- [x] Source code. — Phases 01–10 unchanged; only `requirements.txt` changed outside documentation.
- [x] `requirements.txt` (pinned, includes pytest and Pillow).
- [x] `README.md`.
- [x] Test suite with synthetic fixtures. — 676 collected; 675 passed, 1 documented xfail.
- [x] Sample input images (including an accidental fixture). — `samples/score.png` is tracked; the accidental fixture is generated deterministically in memory by `tests/fixtures.py` rather than stored as a separate PNG.
- [x] Annotated output images. — Verified at `output/phase11_verify/annotated_score.png`; normal output path is Git-ignored.
- [x] JSON detection results. — Verified at `output/phase11_verify/notes.json`, schema version 1.
- [x] Evaluation report. — Existing `output/evaluation/` reports plus `PHASE11_REPORT.md`.

### 11.3. Final Verification

- [x] Clone/set up in a clean environment. — Fresh `output/phase11_clean_venv` created without touching `.venv`.
- [x] Install dependencies from `requirements.txt`. — `pip check` reported no broken requirements.
- [x] Run the complete test suite. — 676 collected, 675 passed, 1 xfailed in 69.28 s.
- [x] Run the main program on the sample. — CLI exited 0.
- [x] Verify the annotated image. — PIL verified and reloaded: 717 × 861 RGB, 81,053 bytes.
- [x] Verify the JSON output. — Loaded successfully: six top-level sections, schema 1, 316 unique notes, 309 identified, 7 unresolved with null pitch fields.
- [x] Verify the documentation. — README, `PROJECT_CONTEXT.md`, `to-do.md` and `PHASE11_REPORT.md` checked against actual CLI, API, dependency install and output.

**Final Acceptance Criteria:**

- [x] `annotate_sheet_music()` works on clean piano sheet music. — Verified on the bundled sample in the clean environment; this is a structural/execution check, not pitch accuracy.
- [x] Both clefs and multiple systems per page are supported. — 5 systems, 10 staves, 5 treble + 5 bass on the sample.
- [ ] Notes A–G and octaves are correct. — **Not verified:** pitch validation remains 0/58 reviewed. This legacy accuracy goal is not a Phase 11 documentation claim.
- [x] Explicit sharps, flats and naturals are supported. — Implemented and fixture-tested; real-image accidental accuracy remains unmeasured.
- [x] Note names are annotated above noteheads. — 309 labels; 7 unresolved candidates unlabelled.
- [x] Output image and JSON are written successfully. — Clean CLI wrote both; hashes match the established baseline.
- [x] Automated tests pass. — 675 passed, 1 expected xfail, 0 failures.

**Phase 11 status: COMPLETE (documentation, reproducibility and final verification).**
Musical pitch/accidental accuracy remains pending human validation and is not claimed.

---

## 4. Progress Tracker

| Phase | Description | Status |
| --- | --- | --- |
| 00 | Project Initialization | Done (Git repository exists; `README.md` present; five direct dependencies pinned; Phase 11 changes uncommitted) |
| 01 | Image Preprocessing | Implementation done (threshold 200 verified, 50/50 lines); 01.7 unit tests and minor debug/doc checkboxes pending |
| 02 | Staff, System & Measure Geometry | Done (16 tests passing) |
| 03 | Clef Identification | Done (21 tests; 5 treble / 5 bass on `samples/score.png`) |
| 04 | Notehead Detection | Implemented, audited, Step 5 tested, Step 6 workflow added and real-image metrics measured on systems 1–2 (169 Phase 04 tests, 316 page heads after Fixes 6–7; current full suite 676 collected / 675 passed / 1 xfailed known limitation; synthetic 14/14; real detection P 0.967 / R 1.000 / F1 0.983 on systems 1–2 and P 0.872 / R 1.000 / F1 0.932 on systems 3–5 after Fix 7; residual beam/stem FPs remain and page-wide hollow classification outside the annotated systems is unvalidated) |
| 05 | Pitch Identification | Implemented and tested (247 tests: 75 lattice + 119 status/API/overlay + 53 validation workflow; statuses, MIDI, chords and ledger notes; 316 candidates → 309 identified / 7 unresolved on the sample; current full suite 676 collected / 675 passed / 1 xfailed; real pitch accuracy pending at 0/58 reviewed, no manual GT) |
| 06 | Accidental Detection | Done (74 tests; explicit `#`/`b`/`♮`, association and measure-scoped state; 14/14 and 28/28 fixture notes matched; real sample smoke only — 4/26 candidates classified, no accuracy claim; called by the Phase 09 pipeline; key signatures excluded) |
| 07 | Note Annotation | Done (56 tests; Pillow labels with DejaVu Sans, effective-accidental formatting, per-staff `u` scaling, deterministic collision search, edge clamping, `placed`/`displaced`/`least_obstructive`, debug table, save helpers; real sample 309 labels — 71/231/7, 6 with accidentals, no label-label overlap; called by the Phase 09 pipeline; no human readability score) |
| 08 | JSON Export | Done (25 tests; schema version 1 with metadata/summary/systems/staves/notes/accidentals, one record per notehead, unresolved notes preserved, explicit vs effective accidentals, atomic UTF-8 writer, deterministic ordering, NumPy-safe validation; real sample 316 notes / 309 identified / 7 unresolved → `output/notes.json`; called by the Phase 09 pipeline; serialization is not an accuracy measurement) |
| 09 | Main Function Integration | Done (22 tests; public `annotate_sheet_music()` + `PipelineResult` in `src/pipeline.py`, argparse CLI, Phase 01→08 order, annotated image + JSON, optional debug/config/font/leader lines, overwrite and error handling; real sample 5 systems/10 staves/316 noteheads → 309 identified/7 unresolved; no accuracy claim) |
| 10 | Quality Assurance & Optimization | Done (16 edge-case tests; audit; debug input-overwrite fix; single-pass annotation; CLI 22.03 s → 6.05 s, resumed median 22.108 s → 5.424 s; byte-identical artifacts; 676/675/1 suite; no accuracy claim) |
| 11 | Documentation & Finalization | Done (README/Mermaid; five pinned direct dependencies; clean-environment install; 676/675/1 suite; CLI PNG/JSON byte-identical to baseline; 16 debug artifacts; docs and `PHASE11_REPORT.md` synchronized; no accuracy claim) |
| 12 | Manual Ground Truth & Accuracy Evaluation | Planned only (`PHASE12_PLAN.md`; pitch 0/58 reviewed; no accidental GT; no annotation readability score; no implementation) |

---

## 5. Known Risks

| ID | Risk | Impact | Mitigation |
| --- | --- | --- | --- |
| R1 | `u` = 6 px in the only sample; noteheads are 8×6 px | High | Get a higher-resolution render if possible; otherwise validate template matching at this scale and document `u ≥ 8` as preferred |
| R2 | Faint staff lines lost by thresholding | High | Fixed threshold 200 (verified 50/50 lines); assert line count before continuing |
| R3 | Chords and stems merge noteheads into one component | High | Hybrid CC/contour + template evidence; anisotropic NMS that keeps 0.5u vertical stacks |
| R4 | Accidentals barely represented in the sample | Medium | Synthetic fixture (1–2 systems) now covers `#`, `♭` and `♮`; real sample remains smoke-only with 22/26 ambiguous candidates and no authoritative inventory |
| R5 | Rests, dots, text, system numbers cause false positives | Medium | Region masks and size/shape filters |
| R6 | Blur/compression artifacts at 1 px line width | Medium | Prefer sharper input; light denoising only if lines survive |
| R7 | Clef shape variation across fonts | Low | Template + piano-position prior + confidence flag |
| R8 | Time-signature changes mid-page | Low | Not interpreted; barlines and measures are unaffected |

---

## 6. Current Notes

- `pytest` 9.2.0 is pinned in `requirements.txt`; `tests/` and `pytest.ini` exist.
- `Pillow` 13.0.0 is pinned directly in `requirements.txt`; it renders the Phase 07 labels because `cv2.putText` cannot draw `♯ ♭ ♮`.
- The project is a Git repository with a `.gitignore`; Phase 10 is committed as `2b28e70`, and the Phase 11 README, dependency pins and docs are uncommitted.
- The Phase 11 clean environment is `output/phase11_clean_venv` (Git-ignored); it was created from Python 3.12.7 and installed only the finalized `requirements.txt`. The user's existing `.venv` was not modified.
- `save_binary_image()` writes `255 - binary` for viewing, while the in-memory binary keeps foreground = 255.
- `preprocess_image()` now defaults to a fixed inverse threshold of 200. Otsu is still available but loses 18 of 50 staff lines on the sample.
- Phase 02 verified on the sample: 50 lines, 10 staves, 5 systems, `u` = 6 px, measures per system = `[3, 6, 5, 5, 5]` (24 total, matching the printed system numbers 1/4/10/15/20).
- `samples/score.png` contains 5 systems and 10 staves, not a single grand staff. Phases 02 and 03 now assume N systems.
- The sample has no key signature and only isolated inline accidentals. Phase 06 uses an independent synthetic fixture with `#`, `♭` and `♮`; the real sample is a smoke test (26 candidates, 4 classified, 22 ambiguous) with no accuracy claim.
- Phase 03 verified on the sample: 5 treble + 5 bass, all `clef_source="template"`, no conflicts, 21 tests. Phase 04 adds 169 tests (26 preprocessor + 106 detector + 37 evaluation); Phase 05 adds 247 pitch tests (75 lattice + 119 status/API/overlay + 53 validation); Phase 06 adds 74 accidental tests; Phase 07 adds 56 annotation tests; Phase 08 adds 25 exporter tests; Phase 09 adds 22 pipeline tests; Phase 10 adds 16 edge-case tests; suite total **676 collected (675 passed, 1 xfailed known limitation)**.
- Phase 06 state is keyed by `(staff_id, measure_index, letter)`; because staff IDs are globally unique, systems cannot leak state. Notes with no measure get only their own explicit accidental.
- Phases 06–09 are integrated. `python main.py samples/score.png --output output --overwrite` calls Phases 01→08 through `src.annotate_sheet_music()`, writes `output/annotated_score.png` and `output/notes.json`, and returns a `PipelineResult`; `--debug` additionally writes Phase 01–07 artifacts under `output/debug/`. Phase 07's standalone demo is still `python -m src.annotator`, and Phase 08's is `python -m src.exporter`; these are no longer required for end-to-end use.
- Step 6 adds an independent annotation/evaluation workflow. `tests/ground_truth/score_systems_1_2.json` was later completed by a human (116 notes, staff IDs 1–4) and evaluated: detection P 0.975 / R 1.000 / F1 0.987 after Fixes 1–5; `tools/evaluate_noteheads.py` still reports PENDING for an empty/draft file.
- Phase 05 maps 316 detected heads to 309 identified natural pitches (147 treble / 162 bass; 90 ledger-line positions) and reports 7 off-lattice positions as `unresolved` with no pitch. These are geometry outputs, not pitch-accuracy measurements; no manual pitch ground truth exists.
- The annotation GUI uses a desktop Matplotlib backend; it was smoke-tested headlessly, but a human annotation session has not been run.
- Annotation must use Pillow, because `cv2.putText` cannot render `♯ ♭ ♮`.

---

## 7. Future Enhancements (Out of Initial Scope)

- [ ] Key signature recognition.
- [ ] Time signature recognition.
- [ ] Chord symbol recognition.
- [ ] Rhythm and note duration recognition.
- [ ] Rest recognition.
- [ ] Tie and slur recognition.
- [ ] Support scanned sheet music.
- [ ] Support photographed sheet music.
- [ ] Improve recognition using Machine Learning / Deep Learning.
- [ ] Export to MusicXML.
- [ ] Convert detected sheet music into MIDI.
- [ ] Build a web interface.
- [ ] Build a mobile application.

---

## 8. Development Principles

1. Implement one small function at a time.
2. Understand the algorithm before implementing it.
3. Visualize intermediate image processing results.
4. Express every geometric threshold in units of staff space `u`.
5. Write a synthetic fixture before writing a detector.
6. Verify binarization by staff-line recovery, not by appearance.
7. Avoid introducing Machine Learning before evaluating traditional Computer Vision.
8. Keep each module responsible for one task.
9. Do not proceed to the next phase until the current acceptance criteria are met.
10. Keep the initial scope small and functional.

**Primary Goal:** Build a working and testable `annotate_sheet_music()` Python function before expanding the project into a larger music recognition system.

---

## Phase 12 — Manual Ground Truth & Accuracy Evaluation (PLANNED ONLY)

Status: **PLANNED, not implemented.** See `PHASE12_PLAN.md`.

- [ ] Complete human review of all 58 `pitch_validation.json` entries.
- [ ] Run `tools/evaluate_pitches.py` and record pitch metrics.
- [ ] Design and implement accidental validation tooling without changing detector behavior.
- [ ] Complete accidental ground truth for the chosen scope.
- [ ] Run accidental evaluation and record metrics.
- [ ] Design and implement annotation readability review tooling.
- [ ] Complete readability review for the chosen scope.
- [ ] Run readability evaluation and record metrics.
- [ ] Update `README.md`, `PROJECT_CONTEXT.md`, and `to-do.md` with verified metrics only.
- [ ] Write `PHASE12_REPORT.md`.
- [ ] Keep all 676 existing tests passing and add Phase 12 tests.
