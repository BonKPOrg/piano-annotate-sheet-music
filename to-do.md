# Piano Note Detector — TODO

> **Project:** Piano Sheet Music Note Detection & Annotation
> **Language:** Python
> **Core Library:** OpenCV, NumPy, Pillow
> **Testing:** pytest
> **Approach:** Traditional Computer Vision
> **Current Status:** Phase 03 complete; Phase 04 (notehead detection) planned, awaiting implementation approval
> **Last revised:** 2026-11-10 — Phase 04 plan added (no code written)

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
| Explicit accidentals | **none found** — cannot validate Phase 06 on this file |
| Content present | chords, half/whole notes, beamed 8ths, 16ths, rests, ledger lines, augmentation dots, text, system numbers, brace |
| Image quality | soft / compressed; staff lines fade from gray (~190) to black |

**Binarization finding (important):**

- Otsu picks threshold **131** on this image, so gray staff lines (~190) are classified as background. Only **32 of 50** lines survive.
- A fixed inverse threshold at **200** recovers **50 of 50** lines.
- Upscaling 3× before thresholding **hurts** line detection (47/50, thickened/merged rows). Do geometry at native resolution.
- Consequence: the current `binarize_image()` is **not yet correct** for this input. Phase 01 must be closed with a threshold that preserves staff lines.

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

- Default: fixed inverse threshold at 200 (`THRESH_BINARY_INV`), configurable.
- Keep Otsu as a fallback, but only if it passes the "all 5 lines per staff detected" check.
- Validate binarization by line detection, not by eye.
- Optionally apply light denoising only if it does not erase 1 px lines.

### D3. Staff, system and measure geometry

- Horizontal lines: morphological opening with a `1 × 0.25·W` kernel, then connected components filtered by width.
- Ledger lines: same extraction, but short runs (< 8u); they are excluded from the staff model and kept separately for pitch support.
- Systems: group lines by the gap rule in 1.5. Validate exactly 5 lines per staff and 2 staves per system.
- Barlines: vertical opening with a `1 × 3u` kernel, height ≥ 4u, width < 1u. Exclude the brace at the left margin.
- Measures are numbered per system between barlines. This is a **hard dependency** for accidental scope in Phase 06.

### D4. Notehead detection

Pure connected-component filtering is **not** sufficient here: stems, beams and chords merge into one component at 6 px spacing.

- Primary method: multi-scale **template matching** (normalized cross-correlation) with filled and hollow notehead templates built at the measured `u`.
- Non-maximum suppression with radius ≈ 0.8u.
- Secondary validation: local component geometry (width 1.1–1.8u filled / up to 2.2u whole, height 0.8–1.2u, fill ratio).
- Chords: multiple matches within one vertical stack are kept; do not deduplicate by x alone.
- Exclude by region and size: dots, rests, accidentals, clefs, barline fragments, title/system-number text.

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
  models.py              # StaffGeometry, Measure, NoteHead, DetectedNote
  image_processor.py     # Phase 01 (exists)
  staff_detector.py      # Phase 02 (lines, systems, barlines, measures)
  clef_detector.py       # Phase 03
  notehead_detector.py   # Phase 04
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

The real sample is useful as a smoke test, but it is low-resolution, has no accidentals, and its exact note count is tedious to label. Therefore:

- Build a **synthetic score generator** in `tests/fixtures.py` that draws staves at a controlled `u` (16 px), places noteheads at exact known y positions, and can add clefs, barlines, stems, beamed groups, accidentals and ledger lines.
- Unit tests use synthetic fixtures with exact expected values.
- The real sample is used for integration/smoke tests with structural assertions (10 staves, 5 systems, `u` ≈ 6, no accidental notes).
- Obtain or create a second real fixture containing explicit `#`, `b` and `♮` before Phase 06.

### D9. Pitch model

Use a diatonic index instead of ad-hoc letter tables:

- `C0 = 0, D0 = 1, ... B0 = 6, C1 = 7, ...`
- Reference lines: Treble bottom line `E4 = 30`; Bass bottom line `G2 = 18`.
- `steps = round((y_bottom_line - y_note_center) / (u / 2))`
- `index = reference_index + steps`; `letter = "CDEFGAB"[index % 7]`, `octave = index // 7`.
- Flag a note when the fractional part of the step is > 0.3, i.e. the center is not close to a line/space.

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
- [ ] Initialize Git repository.
- [ ] Create `.gitignore` (`.venv/`, `__pycache__/`, `output/`).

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
- [ ] Pin versions in `requirements.txt` (`pytest` added, version pins still missing).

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

- [x] Implement `binarize_image()`.
- [x] Apply Otsu thresholding.
- [x] Use inverse binary threshold.
- [x] Ensure foreground pixels are white (255).
- [x] Ensure background pixels are black (0).
- [x] Replace/augment Otsu with a configurable fixed threshold (default 200).
- [x] Verify all 50 staff lines survive on `samples/score.png`.
- [x] Keep Otsu only as a checked fallback.

### 01.4. Preprocessing Pipeline

- [x] Implement `preprocess_image()`.
- [x] Combine image loading, grayscale conversion and thresholding.
- [x] Return original image, grayscale image and binary image.
- [ ] Validate intermediate results.
- [ ] Add debug artifact saving to `output/debug/`.

### 01.5. Save Intermediate Images

- [x] Implement `save_binary_image()`.
- [x] Create output directory automatically.
- [x] Save binary image.
- [x] Handle image export errors.
- [ ] Document that the saved file is inverted for viewing (`255 - binary`).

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
- [x] Add a synthetic fixture with known foreground pixels (D8).

**Acceptance Criteria:**

- [x] Input image loads successfully.
- [x] Grayscale image is generated correctly.
- [x] Binary image separates musical symbols from the background.
- [x] No unnecessary morphological operations destroy musical symbols.
- [x] Intermediate images can be saved and inspected.
- [x] Staff lines are not lost during binarization (50/50 with threshold 200).

**Expected Output:** `output/binary.png`, `output/debug/`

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

**Implementation status:** **Planned only** (2026-11-10). No Phase 04 code exists yet. The plan below is the baseline for implementation; the checklists in 04.1–04.5 remain open.

### 04.0. Implementation Plan (approved baseline)

#### 04.0.1. Decision: hybrid detector, not a single algorithm

No single OpenCV technique handles filled heads, hollow heads, line intersections, stems and chords at `u = 6 px`. The recommended design fuses three weak but complementary signals:

1. **Filled-notehead channel** — a small morphological opening (`ellipse ≈ 3×2 px` at `u = 6`) removes 1 px staff lines, stems and beams while keeping the solid head, then connected components / contours provide exact boxes.
2. **Hollow-notehead channel** — staff lines are suppressed, gaps are bridged with a row-limited vertical closing (only across erased line rows), and contours with a child hole (plus a line-aware ring fill ratio) identify rings. A blanket close is avoided because it would fill the hole at `u = 6`.
3. **Template channel** — NCC with independent filled/hollow templates over the `0.9u`, `1.0u`, `1.1u` scales supplies robustness when the head is cut by a line or glued to a stem/beam.

Candidates from all channels are merged, scored, filtered and de-duplicated. Template matching remains important (as decided in D4) but is **not the sole primary detector**; the earlier pure-NCC assumption is too fragile at 8 × 6 px.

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
    bbox: tuple[int, int, int, int]   # left, top, right, bottom (page coords)
    notehead_type: str                 # "filled" | "hollow"
    confidence: float
    source: str                        # "template" | "component" | "fused"
    evidence: dict[str, float] = field(default_factory=dict)
```

- `StaffGeometry` gains `noteheads: list[Notehead]`; `to_dict()` includes them.
- Public API: `detect_noteheads(binary, page, config=DEFAULT_CONFIG) -> list[Notehead]`.
- Contract: reads `binary` plus `StaffGeometry` (`line_y`, `staff_space`, `measures`, `ledger_lines`, `clef`); fills `staff.noteheads`; returns the flat list sorted by `(staff_id, measure_index, x, y)`.
- The input `binary` is never modified; all suppression happens on staff-band copies.
- `notehead_table(list[Notehead]) -> list[dict]` for the demo/JSON.
- Preprocessor API: `extract_staff_band`, `build_line_mask`, `build_stem_mask`, `remove_lines_from_band`, `restore_notehead_ink`.
- Visualisation API: `draw_noteheads(image, page, rejected=None, show_rejected=False)`, `save_notehead_visualization`.

#### 04.0.5. Detection pipeline

1. **Staff band** — crop `binary` from `top - 4u` to `bottom + 4u`, full staff width. Carry `(x_offset, y_offset)` so all results are page coordinates.
2. **Units** — convert every threshold from `u`; keep native resolution. No whole-page resampling.
3. **Line suppression (copy only)** — horizontal opening with a `1 × 2u` kernel yields staff/ledger/beam strokes; intersect with rows near known `line_y` and detected ledgers; subtract. Bridge the erased rows only, with a vertical closing of ~`0.35u` (not a blanket close, which would fill hollow heads).
4. **Stem/beam suppression** — `1 × 2u` vertical opening isolates stems and barlines; subtract from the working copy. Beams are already in the horizontal mask.
5. **Filled candidates** — ellipse opening (~`0.5u × 0.35u`), CC/contour stats, bbox `0.6–2.6u × 0.45–1.6u`, area `0.25–3.0u²`, fill ratio ≥ 0.55.
6. **Hollow candidates** — contour hierarchy on the line-suppressed copy: outer contour `0.8–2.6u × 0.6–1.7u`, inner hole area ≥ `0.08u²`, ring fill ratio `0.18–0.55`. A line-aware fill ratio excludes rows within `±0.2u` of a staff line so a bisected ring is still measurable.
7. **Template proposals** — NCC (`TM_CCOEFF_NORMED`, fallback comparison with `TM_CCORR_NORMED`) at three scales, peaks extracted with local maxima; provisional score ≥ 0.40. Keep the best scale and class per peak.
8. **Fusion and classification** — merge proposals within `0.45u` × `0.35u`; choose `filled`/`hollow` from hole evidence and template class; confidence = weighted combination of template score and shape plausibility, with per-channel evidence retained.
9. **False-positive filters** — size/aspect, ellipse fit, centre-on-lattice (`distance to k·u/2 ≤ 0.3u`), exclusion of the clef/time-signature zone (`x < staff.left + 5u`), barline columns (`±0.35u`), title/text (`outside the band`), dots (`area < 0.25u²`), rest-like shapes (`height > 1.6u` or `width/height > 2.2`), and ledger-line-only strokes (thin and long). A candidate must not be mostly inside another accepted head.
10. **NMS and chord policy** — suppress only near-identical centres (`|dx| ≤ 0.45u` **and** `|dy| ≤ 0.35u`). Never suppress by x alone: chord seconds differ by `0.5u` vertically.
11. **Association** — process per staff, then de-duplicate globally (bands overlap). Assign to the staff whose `[top - 4u, bottom + 4u]` contains the centre and whose lattice fits best; `measure_index` from `x_start ≤ x < x_end`; sort left→right, low→high.
12. **Debug output** — see 04.0.7.

**Staff-line removal risk (explicit):** a 1 px line through a 6 px head removes ~17% of its height and splits it. Mitigations: subtract only near known lines, close vertically, keep the original for line-aware fill measurements, and keep the independent template channel. A note must never be rejected solely because line removal fragmented it.

#### 04.0.6. Testing plan

Fixtures (independent of the detector templates):

- `draw_notehead(image, x, y, kind, staff_space, stem=False, beam=False, ledger=False)` using `cv2.ellipse` (filled) and two ellipses (hollow). Parametric shapes avoid a self-referential template test.
- `make_notehead_score()` places heads at exact line/space coordinates and returns the ground-truth centres.

Unit tests (~24–28):

| Area | Cases |
| --- | --- |
| Preprocessing | band clipping/origin; line mask suppresses 1 px lines but keeps a filled head; stem mask does not erase the head; closing reconnects a bisected head |
| Filled detection | on a line; in a space; with a stem; with a beam; on a ledger line |
| Hollow detection | half note; whole note; hollow head crossed by a line |
| Chords | stacked thirds (`1u`) and seconds (`0.5u`) all reported separately |
| False positives | quarter/eighth/whole rest, augmentation dot, accidental, clef, barline, system-number text → zero detections |
| Deduplication | two overlapping proposals → one head; two chord heads 0.5u apart → two heads |
| Association | upper/lower staff, measure index, sort order, JSON |
| Robustness | `u = 12/16/24`; empty page; no candidates; invalid input |
| Real sample | structural assertions: all 10 staves processed, every head has a valid staff/measure, no duplicates, plausible count per system |

Integration: run Phases 01→04 end to end. Manual ground truth for **two complete systems** of `samples/score.png` (centres + type) before tuning thresholds; report precision/recall/F1. This is required because `u = 6 px` is below the preferred 8 px.

Acceptance metrics: synthetic recall ≥ 95%, zero false positives on the negative fixtures; real-sample two-system review ≥ 90% recall and ≤ 10% false positives, with every error classified (missed hollow, merged chord, rest FP, etc.).

#### 04.0.7. Debug images

| Image | Content |
| --- | --- |
| `output/debug/notehead_candidates.png` | Every raw proposal before filtering/NMS, colour-coded by channel (filled CC, hollow contour, template), with score and thin bbox |
| `output/debug/notehead_detected.png` | Accepted heads: bbox, centre dot, staff/measure id, type and confidence; staff bands outlined faintly |
| `output/debug/notehead_rejected.png` | Rejected proposals with a reason tag (`size`, `aspect`, `lattice`, `region`, `low_score`, `duplicate`, `rest_like`) |
| `output/debug/notehead_work.png` (optional) | Per-staff montage: original band, line mask, stem mask, line-suppressed copy |

#### 04.0.8. Known limitations and expected failures

- At `u = 6 px` a head is 8 × 6 px; ±1 px centre error equals ±0.33 pitch steps (`u/2 = 3 px`). Phase 05 must round with a confidence flag and preferably use a moment-based sub-pixel centre.
- Filled vs hollow can be confused when a staff line bisects the ring or when closing fills the hole. The type is reported with confidence; the centre remains usable.
- Chord seconds (`0.5u` apart) can merge into one component at low resolution; anisotropic NMS plus template peaks are the mitigation, but some merges are expected and must be reported.
- Whole/half rests and augmentation dots are the most likely false positives; they are covered by size/aspect/fill negatives.
- Accidentals touching a head can enlarge the bbox; Phase 06 will associate them. Phase 04 must not silently absorb them.
- Ledger-line notes near the band margin may be clipped; `4u` margins cover two ledger lines.
- Stems, beams and slurs that touch a head may bias confidence; the confidence value is diagnostic, not a guarantee.
- Template font mismatch lowers absolute NCC scores, exactly as with clefs; thresholds are provisional and calibrated on synthetic + two-system ground truth.
- Cross-staff voices, grace notes, percussion notation, and noteheads in text/tablature are out of scope.

#### 04.0.9. Definition of Done

- [ ] `notehead_preprocessor.py` and `notehead_detector.py` exist with the contracts above; Phase 01–03 logic untouched.
- [ ] Config contains only `u`-relative `notehead_*` thresholds; models contain `Notehead` and `StaffGeometry.noteheads`.
- [ ] `detect_noteheads()` attaches noteheads to staves, returns a sorted flat list, and survives JSON serialisation.
- [ ] `main.py` runs Phases 01→04, prints per-staff note counts/types, and writes the three debug PNGs.
- [ ] All 37 Phase 01–03 tests still pass; ≥ 25 new tests pass.
- [ ] Synthetic recall ≥ 95%; zero false positives on the negative fixtures; chord seconds separated.
- [ ] Two-system manual ground truth documents precision/recall; every failure is categorised.
- [ ] `to-do.md` and `PROJECT_CONTEXT.md` updated; Phase 05 not started.

### 04.1. Image Preparation

- [ ] Remove staff lines in a separate image using morphological opening.
- [ ] Restore pixels where a line crosses a notehead (avoid cutting noteheads in half).
- [ ] Mask out title, system numbers, tempo text and the brace region.
- [ ] Build filled and hollow notehead templates at the measured `u`.
- [ ] Keep the original binary image for reference.

### 04.2. Notehead Detection

- [ ] Template matching (filled + hollow) with normalized cross-correlation.
- [ ] Non-maximum suppression at radius ≈ 0.8u.
- [ ] Validate candidates with component geometry and fill ratio.
- [ ] Detect chord noteheads stacked at seconds (multiple matches at the same x).
- [ ] Detect whole notes (wider, no stem).
- [ ] Filter false positives by size/shape/position: dots, rests, accidentals, clefs, barlines, text.
- [ ] Store per-notehead confidence.

### 04.3. Notehead Coordinates

- [ ] Compute center x and y.
- [ ] Associate each notehead with the nearest system and staff.
- [ ] Sort noteheads left to right within each measure.
- [ ] Remove duplicates within 0.5u.

### 04.4. Visualization

- [ ] Draw bounding boxes around detected noteheads.
- [ ] Draw center points.
- [ ] Print coordinates for a sample of detections.
- [ ] Save `output/debug/detected_noteheads.png`.

### 04.5. Testing

- [ ] Filled noteheads (synthetic).
- [ ] Hollow / whole noteheads (synthetic).
- [ ] Notes on staff lines.
- [ ] Notes in staff spaces.
- [ ] Notes with ledger lines.
- [ ] Chords (stacked seconds and thirds).
- [ ] Beamed groups and stemmed notes.
- [ ] False-positive fixtures: rests, dots, accidentals, clef, text.
- [ ] Real sample: recall and false-positive review per system.

**Acceptance Criteria:**

- [ ] ≥ 95% notehead recall on synthetic fixtures.
- [ ] No stem, beam, rest, dot, clef or text region reported as a notehead.
- [ ] Chord noteheads reported individually.
- [ ] Every notehead associated with the correct staff.

**Expected Output:** `output/debug/detected_noteheads.png`

---

## Phase 05 — Pitch Identification

**Objective:** Convert each notehead's y position into a letter + octave using the measured staff geometry.

### 05.1. Pitch Model

- [ ] Implement the diatonic index model from D9.
- [ ] Use each staff's own bottom-line y as reference.
- [ ] Compute `steps` and `index` with ledger-line support.
- [ ] Compute a confidence/margin from the fractional part.
- [ ] Flag ambiguous positions (> 0.3 step from a line/space).

### 05.2. Clef Mapping

- [ ] Treble bottom line = E4.
- [ ] Treble spaces/lines: E4, F4, G4, A4, B4, C5, D5, E5, F5.
- [ ] Bass bottom line = G2.
- [ ] Bass spaces/lines: G2, A2, B2, C3, D3, E3, F3, G3, A3.
- [ ] Verify both mappings against every line and space.
- [ ] Support notes above and below the staff, including ledger lines.

### 05.3. Pitch Calculation

- [ ] Calculate the distance from the notehead center to the bottom line.
- [ ] Normalize by `u / 2` (one diatonic step).
- [ ] Round to the nearest step.
- [ ] Map to letter and octave.
- [ ] Handle small alignment errors and slightly thick lines.
- [ ] Produce a pitch string such as `C4`, `F#4`.

### 05.4. Testing

- [ ] All five lines in Treble Clef (synthetic, exact y).
- [ ] All four spaces in Treble Clef.
- [ ] All five lines in Bass Clef.
- [ ] All four spaces in Bass Clef.
- [ ] Notes above and below both staves.
- [ ] Ledger-line notes (one and two lines out).
- [ ] Octave boundary cases (B→C).
- [ ] Real sample: manual spot-check of at least 20 notes.

**Acceptance Criteria:**

- [ ] Correct letters A–G on all synthetic positions.
- [ ] Correct octave, including B/C boundaries.
- [ ] Correct results for both clefs and ledger lines.
- [ ] Ambiguous positions are flagged, not silently accepted.

---

## Phase 06 — Accidental Detection and Measure Scope

**Objective:** Detect explicit `#`, `b`, `♮` immediately left of a notehead and apply them for the rest of the measure.

### 06.1. Fixture First

- [ ] Obtain or generate a fixture that contains sharps, flats and naturals. `samples/score.png` has none.
- [ ] Add the fixture to `tests/` and reference it from the tests.
- [ ] Document the expected accidentals per note in the fixture.

### 06.2. Candidate Region Detection

- [ ] Search left of each notehead: ≤ 2.5u horizontal, ± 1.5u vertical.
- [ ] Extract connected components in that window.
- [ ] Normalize candidate glyph height.
- [ ] Exclude dots, rests, noteheads, stems and barline fragments.

### 06.3. Accidental Classification

- [ ] Build sharp, flat and natural templates at the measured `u`.
- [ ] Classify with template matching above a confidence threshold.
- [ ] Associate each accidental with the nearest eligible notehead to its right.
- [ ] Handle multiple notes close together.
- [ ] Handle multiple accidentals in the same measure.

### 06.4. Measure-Scoped State

- [ ] Keep a state map keyed by `(staff_id, measure_id, letter)`.
- [ ] Apply an accidental to **all octaves of that pitch class** in the same staff and measure (musical rule — the original "same pitch and octave" wording was incorrect).
- [ ] A natural cancels a previous accidental.
- [ ] Reset the state at every barline.
- [ ] Do not interpret key signatures in this version.
- [ ] Report both `explicit_accidental` and `effective_accidental`.

### 06.5. Testing

- [ ] Sharp, flat, natural on synthetic fixtures.
- [ ] Accidental-to-note association with a gap and with tight spacing.
- [ ] Persistence to a later note of the same pitch class and octave.
- [ ] Persistence across octaves of the same pitch class.
- [ ] Natural cancels a previous sharp/flat.
- [ ] Reset at a barline.
- [ ] No accidental in a region containing a dot or a rest.

**Acceptance Criteria:**

- [ ] Explicit accidentals recognized with high confidence.
- [ ] Accidentals associated with the correct notes.
- [ ] Pitch strings include the effective accidental.
- [ ] State resets at barlines and applies across octaves.

---

## Phase 07 — Note Annotation

**Objective:** Draw readable note names above each notehead without obscuring the score.

### 07.1. Annotation Preparation

- [ ] Load the original image.
- [ ] Retrieve notehead centers and pitch data.
- [ ] Compute font size from `u` (e.g. 1.6–2.0u).
- [ ] Compute label positions above the notehead.

### 07.2. Text Rendering

- [ ] Use Pillow + DejaVuSans for Unicode `♯ ♭ ♮`.
- [ ] Draw the note name with octave (e.g. `C4`, `F♯4`).
- [ ] Draw a white halo or rounded background behind the text.
- [ ] Keep labels inside image bounds.
- [ ] Avoid overlapping labels (vertical stacking and small horizontal nudges).
- [ ] Avoid covering the notehead, staff lines and barlines.

### 07.3. Visualization

- [ ] Align labels with notehead centers.
- [ ] Optionally draw a thin leader line when a label is displaced.
- [ ] Support high-resolution images (scale font and offsets with `u`).
- [ ] Save `output/annotated_score.png`.

### 07.4. Testing

- [ ] Basic annotation rendering.
- [ ] Accidentals in labels.
- [ ] Octave labels.
- [ ] Overlapping labels in dense passages.
- [ ] Labels near image edges.
- [ ] Label text does not exceed the image bounds.

**Acceptance Criteria:**

- [ ] Every detected note has a readable annotation.
- [ ] Each label is visually associated with its notehead.
- [ ] Original musical symbols remain visible.

**Expected Output:** `output/annotated_score.png`

---

## Phase 08 — JSON Export

**Objective:** Export structured, versioned detection results.

### 08.1. Data Structure

- [ ] Define the schema with `schema_version`.
- [ ] Store source path, image size and `staff_space`.
- [ ] Store system and staff identifiers.
- [ ] Store measure index, clef, letter, accidental, octave, pitch string.
- [ ] Store notehead coordinates and confidence.
- [ ] Store `explicit_accidental` and `effective_accidental` separately.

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

- [ ] Serialize dataclasses to dicts.
- [ ] Create the output directory automatically.
- [ ] Save with UTF-8 encoding and a trailing newline.
- [ ] Validate the structure after writing.

### 08.3. Testing

- [ ] Export a populated result.
- [ ] Export an empty result (no notes but valid staves).
- [ ] Export multiple notes and accidentals.
- [ ] Re-read the file and validate the schema.
- [ ] Non-ASCII accidental names are preserved.

**Expected Output:** `output/notes.json`

---

## Phase 09 — Main Function Integration

**Objective:** Expose one public function that runs the whole pipeline.

### 09.1. Function Design

- [ ] Implement `annotate_sheet_music(image_path, output_path=None, config=None)`.
- [ ] Accept `image_path` (required), `output_path` (optional), `config` (optional `DetectionConfig`).
- [ ] Validate input arguments.
- [ ] Raise meaningful exceptions (D10).
- [ ] Return structured results (list of `DetectedNote`) plus image/JSON paths.
- [ ] Provide a CLI in `main.py` (argparse) that calls the function.

### 09.2. Pipeline Integration

- [ ] Load image.
- [ ] Preprocess (robust binarization).
- [ ] Detect staff/system/barline geometry.
- [ ] Identify clefs.
- [ ] Detect noteheads.
- [ ] Identify pitches.
- [ ] Detect accidentals and apply measure scope.
- [ ] Annotate notes.
- [ ] Export annotated image.
- [ ] Export JSON results.
- [ ] Save per-phase debug artifacts when enabled.

### 09.3. Integration Testing

- [ ] Full pipeline on the real page (5 systems).
- [ ] Full pipeline on a synthetic single-system image.
- [ ] Full pipeline on the accidental fixture.
- [ ] Invalid input path.
- [ ] Valid image with no musical content.
- [ ] Image with staves but no notes.
- [ ] Output files exist and are non-empty.

**Acceptance Criteria:**

- [ ] The complete pipeline runs through one function call.
- [ ] Annotated image and JSON are exported successfully.
- [ ] Structured results are returned.
- [ ] Errors are handled with clear messages.

---

## Phase 10 — Quality Assurance & Optimization

### 10.1. Accuracy Evaluation

- [ ] Create ground truth for 2 systems of `samples/score.png` (notehead centers + pitches).
- [ ] Create ground truth for the accidental fixture.
- [ ] Compare notehead detections with ground truth.
- [ ] Compute precision, recall and F1 for noteheads.
- [ ] Compute pitch accuracy (exact match).
- [ ] Compute accidental accuracy.
- [ ] Record results in `output/evaluation.md`.

### 10.2. Performance

- [ ] Measure end-to-end execution time (target: < 5 s per page).
- [ ] Profile template matching and morphology.
- [ ] Reduce unnecessary image copies.
- [ ] Cache scaled templates instead of rebuilding them.
- [ ] Test resampled variants (0.75×, 1×, 1.5×).

### 10.3. Robustness

- [ ] Different staff spacings (u = 6, 10, 16 px).
- [ ] Different notehead sizes.
- [ ] Dense beamed passages.
- [ ] Chords.
- [ ] Faint or broken staff lines.
- [ ] A second score in a different key/layout.
- [ ] Improve false-positive filtering based on failures found.

### 10.4. Code Quality

- [ ] Add type hints everywhere.
- [ ] Add docstrings to public functions.
- [ ] Follow PEP 8.
- [ ] Keep one responsibility per module (D7).
- [ ] Remove duplicated geometry math (use `u` helpers).
- [ ] Add meaningful exception messages.
- [ ] Run the complete pytest suite.

---

## Phase 11 — Documentation & Finalization

### 11.1. Documentation

- [ ] Write `README.md`.
- [ ] Explain project objectives and the detection approach.
- [ ] Document installation, dependencies and supported input quality.
- [ ] Explain how to run the CLI and the API.
- [ ] Document `annotate_sheet_music()` with a signature and example.
- [ ] Provide input/output examples.
- [ ] Document current limitations (no key signatures, no rhythm, no accidentals in the sample, minimum resolution).

### 11.2. Final Deliverables

- [ ] Source code.
- [ ] `requirements.txt` (pinned, includes pytest and Pillow).
- [ ] `README.md`.
- [ ] Test suite with synthetic fixtures.
- [ ] Sample input images (including an accidental fixture).
- [ ] Annotated output images.
- [ ] JSON detection results.
- [ ] Evaluation report.

### 11.3. Final Verification

- [ ] Clone/set up in a clean environment.
- [ ] Install dependencies from `requirements.txt`.
- [ ] Run the complete test suite.
- [ ] Run the main program on the sample.
- [ ] Verify the annotated image.
- [ ] Verify the JSON output.
- [ ] Verify the documentation.

**Final Acceptance Criteria:**

- [ ] `annotate_sheet_music()` works on clean piano sheet music.
- [ ] Both clefs and multiple systems per page are supported.
- [ ] Notes A–G and octaves are correct.
- [ ] Explicit sharps, flats and naturals are supported.
- [ ] Note names are annotated above noteheads.
- [ ] Output image and JSON are written successfully.
- [ ] Automated tests pass.

---

## 4. Progress Tracker

| Phase | Description | Status |
| --- | --- | --- |
| 00 | Project Initialization | In progress (Git, pinned deps, templates pending) |
| 01 | Image Preprocessing | Implementation done; 01.7 unit tests pending |
| 02 | Staff, System & Measure Geometry | Done (16 tests passing) |
| 03 | Clef Identification | Not started |
| 04 | Notehead Detection | Planned (see 04.0) |
| 05 | Pitch Identification | Not started |
| 06 | Accidental Detection | Not started (blocked on fixture) |
| 07 | Note Annotation | Not started |
| 08 | JSON Export | Not started |
| 09 | Main Function Integration | Not started |
| 10 | Quality Assurance & Optimization | Not started |
| 11 | Documentation & Finalization | Not started |

---

## 5. Known Risks

| ID | Risk | Impact | Mitigation |
| --- | --- | --- | --- |
| R1 | `u` = 6 px in the only sample; noteheads are 8×6 px | High | Get a higher-resolution render if possible; otherwise validate template matching at this scale and document `u ≥ 8` as preferred |
| R2 | Faint staff lines lost by thresholding | High | Fixed threshold 200 (verified 50/50 lines); assert line count before continuing |
| R3 | Chords and stems merge noteheads into one component | High | Hybrid CC/contour + template evidence; anisotropic NMS that keeps 0.5u vertical stacks |
| R4 | No accidentals in the sample | Medium | Synthetic fixture plus a second real score |
| R5 | Rests, dots, text, system numbers cause false positives | Medium | Region masks and size/shape filters |
| R6 | Blur/compression artifacts at 1 px line width | Medium | Prefer sharper input; light denoising only if lines survive |
| R7 | Clef shape variation across fonts | Low | Template + piano-position prior + confidence flag |
| R8 | Time-signature changes mid-page | Low | Not interpreted; barlines and measures are unaffected |

---

## 6. Current Notes

- `pytest` 9.2 is installed and declared in `requirements.txt`; `tests/` and `pytest.ini` exist.
- `Pillow` 13 is available (via Matplotlib) and must be declared in `requirements.txt` when Phase 07 starts.
- The project is not a Git repository.
- `save_binary_image()` writes `255 - binary` for viewing, while the in-memory binary keeps foreground = 255.
- `preprocess_image()` now defaults to a fixed inverse threshold of 200. Otsu is still available but loses 18 of 50 staff lines on the sample.
- Phase 02 verified on the sample: 50 lines, 10 staves, 5 systems, `u` = 6 px, measures per system = `[3, 6, 5, 5, 5]` (24 total, matching the printed system numbers 1/4/10/15/20).
- `samples/score.png` contains 5 systems and 10 staves, not a single grand staff. Phases 02 and 03 now assume N systems.
- The sample has no explicit accidentals, so Phase 06 requires a new fixture before implementation.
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
