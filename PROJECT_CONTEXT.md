# PROJECT_CONTEXT.md

> **Purpose:** Primary handoff document for new AI coding sessions.
> **Last verified:** 2026-11-10, against the actual source files and a live pytest run.
> **Read this file first, then `to-do.md`, then the source code.**

## Quick Facts

| Item | Verified value |
| --- | --- |
| Project name | `piano-note-detector` (working directory: `annotate_sheet_music`) |
| Current phase | Phase 03 complete; Phase 04 (notehead detection) is next |
| Target public API | `annotate_sheet_music()` — **not implemented yet** |
| Test suite | 37 tests, all passing (`pytest 9.2.0`) |
| Sample input | `samples/score.png`, 717 × 861 BGR PNG |
| Staff spacing `u` | 6 px (measured on the sample) |
| Page structure | 5 systems, 10 staves, 50 staff lines, 24 measures |
| Clefs on the sample | 5 treble + 5 bass, all via template matching |
| Repository | Not a Git repository (no `.git`) |
| README | Does **not** exist |

---

## 1. Project Overview

### 1.1. Project Name

`piano-note-detector` — Piano Sheet Music Note Detection & Annotation.

### 1.2. Main Objective

Build a Python function `annotate_sheet_music()` that accepts a piano grand-staff sheet music image, detects individual noteheads, identifies their pitch and octave, and writes the note name above each notehead.

### 1.3. Problem Being Solved

Reading piano sheet music requires mapping each notehead's vertical position to a pitch, taking the clef into account. The project automates this with classical computer vision so that a score image can be turned into an annotated image and structured note data.

### 1.4. Input and Expected Output

**Input**

- Piano grand staff: Treble Clef (G clef) and Bass Clef (F clef).
- White background with dark musical symbols.
- Standard five-line staves.
- One or more systems per page (a system = Treble staff + Bass staff).
- Expected to be reasonably sharp. The only available sample is low resolution (`u` = 6 px).

**Output (target)**

1. Annotated image with note names above noteheads.
2. Structured note list: letter, accidental, octave, clef, notehead coordinates, system/staff/measure, confidence.
3. JSON export of the same results.

### 1.5. Technology Stack

| Component | Version (verified in `.venv`) |
| --- | --- |
| Python | 3.12.7 |
| OpenCV | 5.0.0 (`opencv-python`) |
| NumPy | 2.5.4 |
| Matplotlib | 3.11.2 |
| Pillow | 13.0.0 (installed via Matplotlib; **not declared** in `requirements.txt`) |
| pytest | 9.2.0 |

### 1.6. Development Approach

Traditional Computer Vision only. No machine learning. Morphology, connected components, column/row projections, template matching (planned for later phases), and geometric reasoning. All geometric thresholds are expressed in multiples of the staff space `u`.

---

## 2. Project Scope

### 2.1. Included in the Initial Version

- Treble Clef and Bass Clef identification.
- Staff line detection and N-system page grouping.
- Barline detection and measure segmentation.
- Notehead detection: filled and hollow.
- Pitch and octave identification.
- Ledger-line note support.
- Explicit accidentals: sharp (`#`), flat (`b`), natural (`♮`).
- Measure-scoped accidental state.
- Note names A–G annotated above noteheads.
- Image and JSON export.

### 2.2. Explicitly Excluded

- Key signature recognition.
- Time signature recognition.
- Automatic chord recognition (individual noteheads of a chord are still reported).
- Rhythm and note duration recognition.
- Rest, tie and slur recognition.
- Audio generation and playback.
- Web or mobile application.
- Handwritten or photographed sheet music.
- Machine learning.

**Important:** the scope above is the *target* scope. Only Phases 01–03 (preprocessing, page geometry, clef identification) are implemented today. Noteheads, pitch, accidentals, annotation, and JSON export do not exist yet.

---

## 3. Current Project Architecture

### 3.1. Directory Structure (actual)

```
annotate_sheet_music/
├── main.py                         # demo: preprocess + staff + clef pipeline
├── pytest.ini                      # pytest config
├── requirements.txt                # unpinned dependencies
├── to-do.md                        # roadmap and progress tracker
├── PROJECT_CONTEXT.md              # this document
├── samples/
│   └── score.png                   # 717x861 input sample
├── output/
│   ├── binary.png                  # saved binarization (inverted for viewing)
│   └── debug/
│       ├── staff_geometry.png      # Phase 02 overlay
│       └── clefs.png               # Phase 03 overlay
├── tools/
│   └── generate_clef_templates.py  # offline template generator (not runtime)
├── src/
│   ├── __init__.py                 # empty package marker
│   ├── config.py                   # DetectionConfig
│   ├── models.py                   # geometry dataclasses
│   ├── image_processor.py          # Phase 01
│   ├── staff_detector.py           # Phase 02
│   ├── clef_detector.py            # Phase 03
│   └── templates/
│       ├── README.md               # template provenance
│       ├── clef_treble.png         # G clef template
│       └── clef_bass.png           # F clef template (with dots)
└── tests/
    ├── __init__.py                 # empty package marker
    ├── fixtures.py                 # synthetic score + clef generator
    ├── test_staff_detector.py      # 16 Phase 02 tests
    └── test_clef_detector.py       # 21 Phase 03 tests
```

Not present, despite being referenced in `to-do.md`: `README.md`, `tests/conftest.py`, `notehead_detector.py`, `pitch_mapper.py`, `accidental_detector.py`, `annotator.py`, `exporter.py`, `pipeline.py`, `.gitignore`.

### 3.2. `src/image_processor.py` — Phase 01

**Responsibility:** Load an image, convert it to grayscale, binarize it, and save the binary result.

| Function | Signature | Input | Output | Notes |
| --- | --- | --- | --- | --- |
| `load_image` | `(image_path: str) -> np.ndarray` | Path | BGR image | Raises `FileNotFoundError` if `cv2.imread` returns `None` |
| `to_grayscale` | `(image: np.ndarray) -> np.ndarray` | BGR image | Grayscale image | `cv2.COLOR_BGR2GRAY` |
| `binarize_image` | `(gray, threshold: int = 200, use_otsu: bool = False) -> np.ndarray` | Grayscale | Binary, foreground = 255 | Default fixed inverse threshold; Otsu optional |
| `preprocess_image` | `(image_path, threshold=200, use_otsu=False) -> dict` | Path | `{"original", "grayscale", "binary"}` | No intermediate validation |
| `save_binary_image` | `(binary, output_path) -> None` | Binary, path | File on disk | Writes `255 - binary`; creates parent dirs; raises `IOError` on failure |

**Dependencies:** `cv2`, `numpy`, `pathlib.Path`. No dependency on other project modules.

### 3.3. `src/config.py` — Shared Configuration

**Responsibility:** One frozen dataclass holding every geometric threshold used by the detection pipeline.

- `DetectionConfig` (`@dataclass(frozen=True)`) with fields listed in Section 6.
- `DEFAULT_CONFIG = DetectionConfig()`.

**Dependencies:** `dataclasses` only.

**Caveat verified:** `DetectionConfig.threshold` and `DetectionConfig.use_otsu` are **not consumed anywhere**. `binarize_image()` and `preprocess_image()` define their own defaults. `staff_detector` never reads those two fields.

### 3.4. `src/models.py` — Geometry Data Models

**Responsibility:** Plain dataclasses for detected page geometry. No OpenCV dependency.

| Class | Fields | Notable API |
| --- | --- | --- |
| `HorizontalLine` | `y`, `x_start`, `x_end`, `thickness`, `is_ledger` | `width` property, `to_dict()` |
| `Measure` | `index`, `x_start`, `x_end` | `width` property, `to_dict()` |
| `StaffGeometry` | `staff_id`, `system_id`, `position` (`"upper"`/`"lower"`/`"single"`), `staff_space`, `line_y`, `bbox` (left, top, right, bottom), `measures`, `ledger_lines`, `clef`, `clef_confidence`, `clef_source`, `clef_conflict` | `top`, `bottom`, `left`, `right`, `height`, `to_dict()` |
| `SystemGeometry` | `system_id`, `staves`, `barline_x` | `bbox`, `upper`, `lower`, `to_dict()` |
| `PageGeometry` | `width`, `height`, `staff_space`, `systems` | `iter_staves()`, `staff_count`, `line_count`, `to_dict()`, `summary()` |

**Dependencies:** `dataclasses`, `typing`.

**Note:** `StaffGeometry.clef`, `clef_confidence`, `clef_source` and `clef_conflict` default to `None`, `0.0`, `"unknown"` and `False`. Phase 03 fills them in; `clef_source` records only the detection origin (`"template"`, `"prior"`, `"unresolved"`), never a conflict state.

### 3.5. `src/staff_detector.py` — Phase 02

**Responsibility:** Convert a binary image into a `PageGeometry`: horizontal staff lines, staves, systems, barlines, measures and ledger lines, plus an overlay visualization.

**Public functions**

| Function | Signature | Output |
| --- | --- | --- |
| `detect_horizontal_lines` | `(binary, config=DEFAULT_CONFIG) -> list[HorizontalLine]` | Long horizontal runs (staff lines only) |
| `estimate_staff_space` | `(lines) -> float` | Page-wide `u` in pixels |
| `detect_ledger_lines` | `(binary, staff_space, staff_line_ys, config=DEFAULT_CONFIG) -> list[HorizontalLine]` | Short horizontal segments outside the staff |
| `detect_barlines` | `(binary, system: SystemGeometry, config=DEFAULT_CONFIG) -> list[float]` | Barline x positions |
| `segment_measures` | `(barlines, left, right, staff_space, config=DEFAULT_CONFIG) -> list[Measure]` | Numbered measures |
| `detect_staff_geometry` | `(binary, config=DEFAULT_CONFIG) -> PageGeometry` | Full page geometry |
| `draw_staff_geometry` | `(image, page, config=DEFAULT_CONFIG) -> np.ndarray` | BGR overlay |
| `save_staff_geometry` | `(image, output_path) -> Path` | Saved PNG path |

**Internal helpers:** `_validate_binary`, `_merge_collinear`, `_StaffCandidate`, `_fill_missing_lines`, `_select_best_window`, `_cluster_into_staves`, `_pair_into_systems`, `_cluster_columns`, `_positions_from_coverage`, `_merge_positions`, `_attach_ledger_lines`, `_main`.

**Dependencies:** `cv2`, `numpy`, `src.config`, `src.models`. `src.image_processor` is imported lazily only by the `__main__` demo.

**Validation:** raises `TypeError` for non-arrays, `ValueError` for empty/non-2D input, and `ValueError("No staff lines detected")` when no lines are found. Warns (`RuntimeWarning`) when a system has only one staff.

### 3.6. `src/clef_detector.py` — Phase 03

**Responsibility:** Attach a clef (`"treble"` / `"bass"`) with confidence, source and conflict flag to every staff, using template matching plus a piano-prior fallback.

**Pipeline (per staff):** search region → remove staff-line rows → vertical closing → connected-component candidates → leftmost plausible glyph → attach F-clef dots if present as a pair → normalize to 64×64 → NCC against G/F templates → accept by score, margin and height plausibility.

**Public functions**

| Function | Signature | Output |
| --- | --- | --- |
| `clef_search_region` | `(staff, config) -> tuple[int,int,int,int]` | Unclipped `(x1, y1, x2, y2)` box |
| `extract_clef_region` | `(binary, staff, config) -> (region, origin)` | Clipped crop and its page offset |
| `remove_staff_lines` | `(region, line_y, region_top, staff_space, config) -> np.ndarray` | Line-free, vertically closed glyph image |
| `find_clef_candidates` | `(region, staff_space, config) -> list[ClefCandidate]` | Glyph-sized connected components |
| `select_clef_candidate` | `(candidates, staff_space, config) -> ClefCandidate \| None` | Leftmost candidate inside the clef zone |
| `attach_clef_dots` | `(region, candidate, staff_space, config) -> ClefCandidate` | Candidate with an aligned dot pair merged in |
| `normalize_glyph` | `(glyph, size=None, config) -> np.ndarray` | Centered square canvas, aspect preserved |
| `match_clef_template` | `(glyph, template) -> float` | `TM_CCOEFF_NORMED` score |
| `load_clef_templates` | `(directory=None, size=None, config) -> dict[str, np.ndarray]` | Normalized `{"treble", "bass"}` |
| `classify_clef` | `(candidate, staff, templates, config) -> ClefDecision` | Clef, confidence, source, conflict, scores |
| `detect_clefs` | `(binary, page, config) -> PageGeometry` | Same page, metadata filled in |
| `clef_table` | `(page) -> list[dict]` | Compact per-staff records |
| `draw_clefs` | `(image, page, binary=None, config) -> np.ndarray` | BGR overlay of regions, boxes and labels |
| `save_clef_visualization` | `(image, output_path) -> Path` | Saved PNG path |

**Data classes:** `ClefCandidate` (`x`, `y`, `width`, `height`, `area`, `glyph`, `label`) and `ClefDecision` (`clef`, `confidence`, `source`, `conflict`, `scores`).

**Dependencies:** `cv2`, `numpy`, `src.config`, `src.models`; PNG templates in `src/templates/`. The Phase 01/02 modules are imported only by the demo.

**Validation and warnings:** `_validate_binary` mirrors Phase 02. `RuntimeWarning` is emitted when a clef is ambiguous and the prior is used, when no candidate is found, and when a confident template result contradicts the piano prior (the result is kept and `clef_conflict=True`).

### 3.7. `main.py` — Demo Pipeline (Phases 01–03)

**Responsibility:** Run the completed phases end to end on `samples/score.png`: preprocess, detect staff geometry, detect clefs, print a per-staff report, save debug overlays, and show the preprocessing/detection panels with Matplotlib.

- Hard-coded input and output paths (`samples/score.png`, `output/binary.png`, `output/debug/staff_geometry.png`, `output/debug/clefs.png`).
- No CLI arguments.
- Calls `plt.show()`, so it blocks until the window is closed and requires a GUI backend. When run headless (e.g. `MPLBACKEND=Agg`) the report and PNGs are still produced.
- Reuses only public stage functions: `preprocess_image`, `save_binary_image`, `detect_staff_geometry`, `draw_staff_geometry`, `save_staff_geometry`, `detect_clefs`, `draw_clefs`, `save_clef_visualization`.
- Reporting helpers: `print_page_summary`, `print_staff_details`, `print_clef_summary`, `save_debug_visualizations`, `show_results`.
- Prints, per staff: staff/system index, position, five `line_y` coordinates, clef, `clef_source`, `clef_conflict`, and `clef_confidence`.
- Imports `cv2`, `matplotlib.pyplot`, `numpy`, `src.image_processor`, `src.staff_detector`, `src.clef_detector`, `src.models`.

### 3.8. `tests/fixtures.py`

**Responsibility:** Generate deterministic synthetic scores so tests can assert exact geometry and clef classification.

- `make_blank_image(width=400, height=300) -> np.ndarray` — white grayscale image.
- `make_score_image(...) -> np.ndarray` — grand-staff page with configurable `systems`, `staff_space` (default 16), `measures` (default 4), margins, line thickness, pair gap (6.5u), system gap (11u), measure width (9u), optional stem/ledger, and `clefs=(upper, lower)`.
- `load_clef_template(clef) -> np.ndarray` — read a shipped template (ink = 255).
- `draw_clef(image, clef, x, staff_top, staff_space)` — paste a resized template onto a synthetic page.

**Dependencies:** `cv2`, `numpy`, `pathlib.Path`, `src/templates/*.png`.

### 3.9. `tests/test_clef_detector.py`

21 tests covering region clipping, staff-line removal and reconnection, candidate filtering, dot attachment, normalization, template ranking, template/prior/unresolved decisions, swapped and missing clefs, JSON output, visualization and the real sample.

### 3.10. `pytest.ini`

```ini
[pytest]
pythonpath = .
testpaths = tests
addopts = -q
```

Ensures `src` and `tests` are importable and only `tests/` is collected.

---

## 4. Implementation Status

Last verified 2026-11-10. **Actual pytest result: 37 passed in 0.50 s.**

| Phase | Feature | Status | Implementation details | Remaining issues |
| --- | --- | --- | --- | --- |
| 00 | Environment and structure | Partial | Python 3.12.7 venv; `src/`, `tests/`, `samples/`, `output/`, `src/templates/`, `tools/`; deps installed; `requirements.txt` | No Git repo; no `.gitignore`; module skeleton incomplete; versions unpinned; Pillow not declared |
| 01 | Image loading | Done | `load_image()` with BGR output and `FileNotFoundError` | No unit test |
| 01 | Grayscale conversion | Done | `to_grayscale()` | No unit test |
| 01 | Binarization | Done | Fixed inverse threshold 200 by default; Otsu optional | Otsu loses 18/50 lines on the sample; no unit tests for values/dimensions |
| 01 | Preprocess pipeline | Done | Returns original/grayscale/binary dict | No intermediate validation; no debug artifact saving in this module |
| 01 | Binary image export | Done | `save_binary_image()` writes `255 - binary`, creates dirs | Inversion only documented in code |
| 01 | Visualization | Done | `main.py` 3-panel Matplotlib figure | Demo only, no reusable function |
| 01 | Tests | Partial | Line retention covered indirectly by Phase 02 sample test; synthetic fixture exists | Loading, invalid path, grayscale, pixel values, export, dimensions untested |
| 02 | Horizontal line detection | Done | Opening `1 × 0.25W`, CC width filter, collinear merge | Thresholds tuned on one sample |
| 02 | Staff space estimation | Done | Smallest recurring rounded gap, refined by median | Page-wide single `u`, not per staff |
| 02 | Staff and system grouping | Done | Gap ≤ 3.5u same staff; systems paired when gap < 9u; missing-line repair; 5-line window | Assumes two staves per system; only warns otherwise |
| 02 | Barlines | Done | Column coverage ≥ 0.85 over full system; fallback to cross-staff agreement | Relies on grand-staff barlines or both-staff agreement |
| 02 | Measures | Done | Boundaries from barlines; min width 1.5u; right-edge clamp 3u | Indices reset per system; no global measure numbering |
| 02 | Ledger lines | Done (heuristic) | Separate short-run pass; attached to nearest staff | 119 segments on the sample; no ground-truth validation |
| 02 | Geometry models | Done | `PageGeometry`, `SystemGeometry`, `StaffGeometry`, `Measure`, `HorizontalLine` | `clef*` fields were placeholders until Phase 03 |
| 02 | Visualization | Done | Color per system, barlines, ledger lines, measure numbers | Output: `output/debug/staff_geometry.png` |
| 02 | Tests | Done | 16 tests | No test for cross-staff fallback or single-staff warning |
| 03 | Clef region extraction | Done | `5u` start region, coverage-based line removal, vertical closing | Assumes clef within the first `4u` |
| 03 | Clef candidate filtering | Done | Width `0.6–4.5u`, height `2.2–9u`, leftmost start ≤ `4u` | Key signatures are not modeled; brace excluded by width |
| 03 | F-clef dot attachment | Done | Merges a vertically aligned dot pair separated by ~1u | Only when dots are separate components; merged dots need no action |
| 03 | Template matching | Done | Normalize to 64×64, NCC, score ≥ 0.25 and margin ≥ 0.10 | Absolute scores on the sample are 0.265–0.416; thresholds provisional |
| 03 | Prior fallback and conflict | Done | Prior only when evidence fails; `clef_conflict=True` on contradiction | A wrong prior fallback is indistinguishable from a correct one without templates |
| 03 | Debug visualization | Done | Search region, candidate box, label + confidence | `output/debug/clefs.png`; labels overlap in dense layouts |
| 03 | Tests | Done | 21 tests (37 total) | No fixture with a real non-Segoe clef font; no mid-system clef change |
| 04 | Notehead detection | Not started | — | Highest difficulty: `u` = 6 px, chords and stems merge |
| 05 | Pitch identification | Not started | D9 model documented in `to-do.md` | Depends on clef metadata |
| 06 | Accidental detection | Not started | — | Sample contains only a few accidentals (at least one sharp in the system-2 bass staff); no key signature. A dedicated fixture is still required |
| 07 | Note annotation | Not started | Pillow planned | `cv2.putText` cannot render ♯ ♭ ♮ |
| 08 | JSON export | Not started | `to_dict()` methods already exist | No exporter |
| 09 | Main integration | Not started | `annotate_sheet_music()` does not exist | No CLI |
| 10 | QA and optimization | Not started | — | No ground truth or metrics |
| 11 | Documentation | Not started | `PROJECT_CONTEXT.md` exists | No `README.md` |

---

## 5. Technical Decisions and Algorithms

### 5.1. Image Loading and Validation

- **Chosen:** `cv2.imread` in BGR, `None` check, raise `FileNotFoundError` with the path.
- **Why:** OpenCV is the pipeline's core library; failing early with a clear message avoids downstream `None` errors.
- **Trade-off:** Does not distinguish missing file from unreadable/corrupt file.

### 5.2. Grayscale Conversion

- **Chosen:** `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`.
- **Why:** Required before thresholding; standard luminance conversion preserves antialiased glyph edges.
- **Trade-off:** None significant for this scope.

### 5.3. Binarization: Fixed Threshold vs Otsu

- **Chosen:** Fixed inverse threshold at 200 by default; Otsu available via `use_otsu=True`.
- **Why:** Measured on `samples/score.png`, Otsu selects 131 and classifies faint gray staff lines (~190) as background, leaving only **32 of 50** lines. A fixed threshold at 200 recovers **50 of 50**.
- **Trade-off:** A fixed threshold is less adaptive than Otsu across images with different exposure. The threshold is a parameter, not yet wired through `DetectionConfig`.
- **Rejected:** 3× upscaling before thresholding — it reduced line detection to 47/50.

### 5.4. Foreground/Background Pixel Convention

- **Chosen:** In-memory binary uses `255 = ink/foreground`, `0 = background`.
- **Why:** Makes morphology and coverage measurements direct (`binary > 0`).
- **Trade-off:** `save_binary_image()` writes `255 - binary` so the saved PNG has a white background for human inspection. The in-memory and on-disk conventions differ; this is a common source of confusion.

### 5.5. Morphological Staff-Line Detection

- **Chosen:** `cv2.morphologyEx(..., MORPH_OPEN, kernel=(0.25·W, 1))`, then connected components wider than `0.30·W`, then collinear merge (y within 1.5 px, horizontal gap ≤ 0.01·W).
- **Why:** Staff lines are long horizontal runs; opening with a very wide kernel removes noteheads, stems, text and beams. Component width filtering removes remaining short symbols.
- **Trade-off:** Kernel width is relative to page width, so a page with very short staves or a crop may miss lines. Ledger lines are intentionally excluded by the width filter and detected separately.

### 5.6. Staff Space Estimation

- **Chosen:** Round all line gaps to integers, take the smallest gap value that occurs at least twice, then use the median of gaps within ±40% of that value.
- **Why:** Within-staff gaps are the most frequent small distance. Larger gaps (6.5u staff pair, 11u system break) are integer multiples and do not win the recurrence test.
- **Trade-off:** One page-wide `u`; a score with genuinely different staff sizes on the same page is not supported. Missing lines can bias the estimate.

### 5.7. Staff and System Grouping

- **Chosen:** Sequential clustering by gap:
  - gap ≤ 3.5u → same staff
  - gap ≥ 3.5u and < 9u → next staff (paired into a system)
  - gap ≥ 9u → new system
- **Missing-line repair:** insert lines where a gap is an integer multiple of `u`; trim extras by selecting the 5-line window with the lowest gap standard deviation.
- **Why:** Derived from the sample: intra-staff gap 1u, staff-pair gap 6.5u, system gap 11u. The 5-line lattice handles faded or broken lines.
- **Trade-off:** Two consecutive missing lines can be reconstructed in the wrong place. A system with 3 staves (e.g. organ) is not modeled; it will warn rather than fail.

### 5.8. Music Spacing Achieved on the Sample

- `u` = 6 px.
- Treble→Bass gap = 39 px = 6.5u.
- System→System gap = 66 px = 11u.
- Result: 50 lines → 10 staves → 5 systems.
- Measures per system: `[3, 6, 5, 5, 5]` = 24, matching the printed system numbers 1/4/10/15/20.

### 5.9. Barline Detection by Column Coverage

- **Chosen:** For each system, compute the fraction of foreground pixels in each column between the top and bottom staff lines. Columns with coverage ≥ 0.85 are barlines. Clusters of adjacent columns are merged; width must be ≤ 1.5u.
- **Fallback:** If fewer than two system-wide barlines are found, detect per staff and keep only x positions present on both staves (tolerance 1.5u).
- **Why:** A grand-staff barline inks nearly the full system height (≈14.5u), so coverage is close to 1.0. Stems are ≈3.5–4u and cannot cover the whole band. The fallback handles editions that draw separate barlines per staff.
- **Critical fix:** The fallback is **not merged** into the primary result. Piano hands often align stems vertically, which previously created false barlines and inflated measure counts from 6 to 8 on system 2.
- **Trade-off:** If a score uses separate per-staff barlines and the two hands happen to align stems, the fallback can still produce false positives.

### 5.10. Measure Segmentation

- **Chosen:** Build boundaries from the staff left edge, interior barlines and the right edge. Ignore boundaries closer than 1.5u to an edge or to the previous boundary. Number left to right starting at 1.
- **Right-edge clamp:** If the last barline is within 3u of the staff-line end, use it as the true right boundary.
- **Why:** The sample prints a courtesy time signature after the final barline, so the staff lines extend past the music. Without the clamp, system 2 gained an extra measure.
- **Trade-off:** A genuinely narrow final measure (<3u) would be merged into the previous one; not observed in practice.

### 5.11. Ledger-Line Detection (Heuristic)

- **Chosen:** Separate morphological pass with a `2u` horizontal kernel. Keep runs with width 1.8u–4.5u, thickness ≤ 0.35u, and distance ≥ 0.9u from any staff line. Attach to the nearest staff within 3.5u above/below.
- **Why:** Ledger lines are short, thin horizontal runs outside the staff; the staff-line pass excludes them by width.
- **Verified result:** 119 segments on the sample, mostly above staff lines where the melody has high notes.
- **Limitations:** Beams can satisfy the shape filters; no ground truth exists; the result is informational only and is **not yet consumed** by any later phase. Pitch mapping in D9 derives pitch from y-position and does not require this list.

### 5.12. Shared Geometry Configuration

- **Chosen:** A frozen `DetectionConfig` dataclass with a module-level `DEFAULT_CONFIG`; every public detection function accepts `config=...`.
- **Why:** Keeps thresholds inspectable and overridable in tests without globals.
- **Trade-off:** `threshold` and `use_otsu` are currently dead fields, duplicating the defaults inside `image_processor.py`.

### 5.13. Clef Templates and Scale Normalization

- **Chosen:** Two fixed PNG templates (`src/templates/clef_treble.png`, `clef_bass.png`) rendered from Segoe UI Symbol by `tools/generate_clef_templates.py`. Every candidate glyph and every template is normalized to a 64×64 canvas: crop to the ink box, scale the longer side to 56 px with the aspect ratio preserved, center it.
- **Why:** Clef size scales with `u`, so raw-pixel matching would need a new template per resolution. Normalization makes the two shipped templates valid at any scale. The templates are independent of `samples/score.png`, so the real-sample test is not circular.
- **Template provenance:** Segoe UI Symbol was verified to contain U+1D11E and U+1D122 (Arial, Calibri and DejaVu Sans do not). The generator refuses to write a template when the font lacks the glyph and suggests Bravura.
- **Trade-off:** Font differences reduce the absolute NCC score on the sample to 0.265–0.416. The margin between classes, not the absolute score, is the reliable signal. Templates are binary ink masks, so antialiasing detail is discarded.

### 5.14. Staff-Line Removal for Clef Segmentation

- **Chosen:** Inside the clef search region, a row is erased when it is within `0.6u` of a known `line_y` **and** its ink covers ≥ 55% of the region. The erased glyph is then reconnected with a vertical closing whose kernel is `max(3, round(0.3u) | 1)`.
- **Why:** Staff lines connect the clef to the brace and time signature into one component. Removing them is required before connected-component analysis. Removing a fixed number of rows failed: staff lines are 1–3 px thick depending on rendering, and a 3-row removal at `u = 16` split the clef into strips that a 3 px closing could not bridge.
- **Trade-off:** The coverage assumption only holds inside this small region. Aggressive removal can still clip thin glyph strokes; the closing repairs 1–3 px gaps.

### 5.15. Clef Classification: Score, Margin, and Shape

- **Chosen:** `cv2.matchTemplate(..., TM_CCOEFF_NORMED)` on the normalized glyph. Accept when the best score ≥ 0.25, the lead over the other clef ≥ 0.10, **and** the glyph height is plausible (G clef ≥ 4u, F clef ≤ 4u).
- **Why:** NCC is invariant to brightness/contrast and directly measures shape agreement. A margin requirement protects against a template that happens to score moderately on both classes. The height check rejects confident but musically impossible matches (e.g. a 2.5u-tall bar scoring as a treble clef).
- **Measured separation on `samples/score.png`:**

| Class | Chosen template | Other template | Margin |
| --- | --- | --- | --- |
| Treble (5 staves) | 0.396 – 0.416 | 0.063 – 0.078 | ≈ 0.33 |
| Bass (5 staves) | 0.265 – 0.317 | 0.136 – 0.146 | ≈ 0.12 |

- **Trade-off:** Thresholds are provisional; the lowest bass score (0.265) is close to the 0.25 floor. Both values are configurable and validated by tests, including an ambiguity test that forces the fallback path.

### 5.16. F-Clef Dot Attachment

- **Chosen:** Small components immediately right of the selected glyph are merged **only** when two of them form a vertically aligned pair separated by 0.5–1.6u, with similar areas.
- **Why:** The F-clef symbol includes two dots. At some resolutions they are separate components and would otherwise be filtered out by the minimum-size rule, making the bass glyph look like a bare curl. Requiring the pair prevents absorbing fragments of the time signature, which sit further right and are separated by ≈2u.
- **Verified:** On the synthetic fixture (`u = 16`) the dots are separate and attachment lifts the bass score from 0.21 to 0.87. On the real sample (`u = 6`) the dots are already connected, so the step is a no-op.

### 5.17. Prior Fallback and Conflict Flagging

- **Chosen:** The piano prior (upper → treble, lower → bass) is used only when a candidate is missing, the match is ambiguous, or the shape check fails. A confident template result is always kept; if it contradicts the prior, `StaffGeometry.clef_conflict` is set and a `RuntimeWarning` is emitted. A single staff has no prior and becomes `"unresolved"`.
- **Why:** This satisfies the requirement never to assume the upper staff is treble. The prior breaks ties in degenerate cases, while conflicts remain visible instead of being silently “corrected”. `clef_source` records only the origin (`"template"`, `"prior"`, `"unresolved"`); conflict state lives in its own boolean.
- **Trade-off:** If template matching fails on a non-standard layout, the prior can still produce a wrong but unflagged result; a prior fallback is indistinguishable from a correct prior without external ground truth.

---

## 6. Configuration and Constants

### 6.1. `DetectionConfig` (`src/config.py`)

| Name | Value | Purpose | Used by |
| --- | --- | --- | --- |
| `threshold` | `200` | Intended binarization threshold | **Not read by any module** |
| `use_otsu` | `False` | Intended Otsu switch | **Not read by any module** |
| `line_kernel_fraction` | `0.25` | Horizontal opening kernel width as fraction of page width | `detect_horizontal_lines` |
| `line_min_width_fraction` | `0.30` | Minimum component width as fraction of page width | `detect_horizontal_lines` |
| `line_merge_gap_fraction` | `0.01` | Max horizontal gap for merging collinear segments | `detect_horizontal_lines` |
| `line_merge_y_px` | `1.5` | Max y difference for merging segments | `detect_horizontal_lines` |
| `same_staff_max_gap_u` | `3.5` | Max gap (in `u`) that keeps lines in one staff | `_cluster_into_staves` |
| `system_break_gap_u` | `9.0` | Gap at or above which a new system starts | `_pair_into_systems` |
| `expected_staff_lines` | `5` | Lines per staff | `_cluster_into_staves` |
| `ledger_min_width_u` | `1.8` | Minimum ledger-line width | `detect_ledger_lines` |
| `ledger_max_width_u` | `4.5` | Maximum ledger-line width | `detect_ledger_lines` |
| `ledger_max_thickness_u` | `0.35` | Maximum ledger-line thickness | `detect_ledger_lines` |
| `ledger_min_distance_u` | `0.9` | Minimum distance from a staff line | `detect_ledger_lines` |
| `ledger_max_attach_u` | `3.5` | Max distance for attaching a ledger to a staff | `_attach_ledger_lines` |
| `barline_coverage` | `0.85` | Required column ink coverage for a barline | `_positions_from_coverage` |
| `barline_max_width_u` | `1.5` | Maximum barline cluster width | `_positions_from_coverage` |
| `barline_merge_u` | `2.5` | Merge distance for double/repeat barlines | `detect_barlines` |
| `brace_margin_u` | `1.5` | Left margin tolerance when filtering barlines | `detect_barlines` |
| `measure_min_width_u` | `1.5` | Minimum measure width | `segment_measures` |
| `measure_edge_tolerance_u` | `3.0` | Right-edge clamp distance | `segment_measures` |
| `clef_search_width_u` | `5.0` | Search-region width from `staff.left` | `clef_search_region` |
| `clef_vertical_margin_u` | `3.5` | Margin above/below the staff | `clef_search_region` |
| `clef_max_start_u` | `4.0` | Max distance of a candidate from `staff.left` | `select_clef_candidate` |
| `clef_min_width_u` | `0.6` | Minimum candidate width (rejects the brace) | `find_clef_candidates` |
| `clef_max_width_u` | `4.5` | Maximum candidate width | `find_clef_candidates` |
| `clef_min_height_u` | `2.2` | Minimum candidate height | `find_clef_candidates` |
| `clef_max_height_u` | `9.0` | Maximum candidate height | `find_clef_candidates` |
| `clef_dot_max_area_u2` | `0.5` | Max area of a dot blob (u²) | `attach_clef_dots` |
| `clef_dot_max_size_u` | `1.6` | Max dot width/height | `attach_clef_dots` |
| `clef_dot_max_gap_u` | `1.2` | Max gap between glyph and dots | `attach_clef_dots` |
| `clef_dot_band_u` | `0.5` | Vertical tolerance around the glyph | `attach_clef_dots` |
| `clef_dot_min_separation_u` | `0.5` | Min vertical dot separation | `attach_clef_dots` |
| `clef_dot_max_separation_u` | `1.6` | Max vertical dot separation | `attach_clef_dots` |
| `clef_dot_align_u` | `0.6` | Max horizontal misalignment of the pair | `attach_clef_dots` |
| `clef_treble_min_height_u` | `4.0` | Minimum plausible G-clef height | `classify_clef` |
| `clef_bass_max_height_u` | `4.0` | Maximum plausible F-clef height | `classify_clef` |
| `clef_line_band_u` | `0.6` | Rows this close to a staff line may be erased | `remove_staff_lines` |
| `clef_line_coverage` | `0.55` | Required row ink coverage to count as a staff line | `remove_staff_lines` |
| `clef_close_kernel` | `3` | Minimum vertical closing kernel (px) | `remove_staff_lines` |
| `clef_template_size` | `64` | Canonical template/glyph canvas | `normalize_glyph`, `load_clef_templates` |
| `clef_min_score` | `0.25` | Minimum NCC score (**provisional**) | `classify_clef` |
| `clef_min_margin` | `0.10` | Minimum lead over the other clef (**provisional**) | `classify_clef` |
| `clef_prior_confidence` | `0.20` | Confidence assigned to a prior fallback | `detect_clefs` |

### 6.2. Other Constants

| Constant | Location | Value / purpose |
| --- | --- | --- |
| `DEFAULT_CONFIG` | `src/config.py` | `DetectionConfig()` |
| `_PALETTE` | `src/staff_detector.py` | 8 BGR colors for per-system visualization |
| `_TEMPLATE_DIR` | `src/clef_detector.py` | `<package>/templates` |
| `_TEMPLATE_FILES` | `src/clef_detector.py` | `{"treble": "clef_treble.png", "bass": "clef_bass.png"}` |
| `_CLEF_COLOURS` | `src/clef_detector.py` | Green for treble, blue for bass, red for conflicts/unknown |
| `CLEF_CODEPOINTS` | `tools/generate_clef_templates.py` | U+1D11E (G clef), U+1D122 (F clef) |
| `DEFAULT_FONT` | `tools/generate_clef_templates.py` | `C:/Windows/Fonts/seguisym.ttf` |
| Template canvas | `src/templates/*.png` | 128 px longest side, ink = 255 |
| Default binarization threshold | `src/image_processor.py` | `200`, duplicated from config but independent |
| Inversion on save | `src/image_processor.py` | `255 - binary` for the saved PNG |
| `pythonpath` | `pytest.ini` | `.` |
| `testpaths` | `pytest.ini` | `tests` |
| `addopts` | `pytest.ini` | `-q` |

No other numeric constants are shared across modules.

---

## 7. Testing

### 7.1. Framework and Layout

- Framework: **pytest 9.2.0**.
- Config: `pytest.ini` (`pythonpath = .`, `testpaths = tests`, `addopts = -q`).
- Files:
  - `tests/__init__.py` (empty package marker)
  - `tests/fixtures.py` (synthetic image + clef generator)
  - `tests/test_staff_detector.py` (16 tests)
  - `tests/test_clef_detector.py` (21 tests)
- No `tests/conftest.py` exists.

### 7.2. Test Coverage

**Phase 02 — staff, system and measure geometry (16 tests)**

| # | Test | Covers |
| --- | --- | --- |
| 1 | `test_detects_ten_staff_lines_for_one_system` | 10 lines found for a synthetic grand staff; all lines are long |
| 2 | `test_estimates_staff_space` | `u` = 16 on synthetic image |
| 3 | `test_staff_space_tolerates_different_resolutions` | `u` = 12/16/24 within 5% |
| 4 | `test_single_system_has_two_staves` | One system, upper + lower, 5 lines each |
| 5 | `test_multiple_systems_are_separated` | 3 systems, 6 staves, 30 lines, IDs 1–3 |
| 6 | `test_missing_staff_line_is_repaired` | Erasing a line still yields 5 evenly spaced lines |
| 7 | `test_ledger_line_is_not_a_staff_line` | Ledger line detected separately and attached |
| 8 | `test_raises_on_blank_image` | Blank image raises `ValueError` |
| 9 | `test_measures_are_segmented_left_to_right` | 4 measures, contiguous and ordered, ≥ 4 barlines |
| 10 | `test_barlines_span_and_are_detected_on_both_staves` | 3-measure fixture detects barlines within bounds |
| 11 | `test_vertical_stem_is_not_a_barline` | Stem does not create a measure boundary |
| 12 | `test_geometry_is_json_serializable` | `to_dict()` survives `json.dumps`/`loads` |
| 13 | `test_draw_and_save_visualization` | Drawing preserves shape; nested output path is created and saved |
| 14 | `test_real_sample_page_structure` | Sample: 50 lines, 10 staves, 5 systems, `u` ≈ 6, 2 staves/system |
| 15 | `test_real_sample_staff_spacing_is_consistent` | All staff gaps match page `u` within 0.75 px |
| 16 | `test_real_sample_measure_counts_match_printed_numbers` | Measure counts `[3, 6, 5, 5, 5]`, total 24 |

**Phase 03 — clef identification (21 tests)**

| # | Test | Covers |
| --- | --- | --- |
| 1 | `test_search_region_wraps_the_staff_start` | Region starts at `staff.left`, spans `5u`, extends above/below |
| 2 | `test_search_region_is_clipped_to_image_bounds` | Off-image box is clipped and the origin is returned |
| 3 | `test_remove_staff_lines_reconnects_a_cut_glyph` | Line removal plus vertical closing keeps one 50-px-tall component |
| 4 | `test_candidates_reject_brace_and_far_right_glyphs` | Thin brace rejected; leftmost eligible candidate selected |
| 5 | `test_attach_clef_dots_joins_nearby_blobs` | An aligned dot pair widens the candidate and increases its area |
| 6 | `test_select_returns_none_without_candidates` | Empty candidate list → `None` |
| 7 | `test_normalize_glyph_preserves_aspect_and_centers` | 64×64 canvas, 56 px long side, centered, aspect preserved |
| 8 | `test_normalize_glyph_rejects_empty_input` | Ink-free glyph raises `ValueError` |
| 9 | `test_templates_load_as_normalized_pair` | Two 64×64 templates keyed `treble`/`bass` |
| 10 | `test_template_matching_prefers_the_correct_clef` | Self-score ≈ 1.0 and beats the other class by > 0.2 |
| 11–12 | `test_synthetic_clefs_are_classified_from_the_glyph` (2 params × 2 staves) | Printed treble/bass classified from the glyph; swapped fixture keeps the result, sets `clef_conflict`, warns |
| 13 | `test_missing_clef_falls_back_to_the_piano_prior` | No glyph → `source="prior"`, confidence `0.20`, no conflict |
| 14 | `test_ambiguous_margin_falls_back_to_the_prior` | An impossible margin forces the prior path even for a perfect glyph |
| 15 | `test_unknown_glyph_falls_back_to_the_prior` | Implausible 2.5u bar → prior on a piano staff |
| 16 | `test_unknown_glyph_on_single_staff_is_unresolved` | No prior for `"single"` → `clef=None`, `source="unresolved"` |
| 17 | `test_detect_clefs_returns_the_same_page` | Pipeline mutates and returns the same `PageGeometry` |
| 18 | `test_detect_clefs_ignores_a_page_without_systems` | Empty page passes through unchanged |
| 19 | `test_clef_table_and_json_include_clef_metadata` | Table keys; `to_dict()` exposes clef, confidence, source, conflict |
| 20 | `test_draw_and_save_clef_visualization` | BGR overlay shape; nested output directory created |
| 21 | `test_real_sample_assigns_five_treble_and_five_bass_staves` | Sample: 5 treble + 5 bass, all `source="template"`, scores ≥ 0.25, no conflicts |

### 7.3. How to Run

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m pytest -v
```

Or activate the venv first, then use `python -m pytest`.

### 7.4. Actual Results

Verified on 2026-11-10:

```
collected 37 items

tests\test_clef_detector.py ..................... [ 56%]
tests\test_staff_detector.py ................    [100%]

37 passed in 0.50s
```

### 7.5. Important Untested Cases

- Every function in `src/image_processor.py`: loading, invalid path, grayscale shape/range, binary dimensions/values, `save_binary_image`.
- `preprocess_image` invalid-image handling.
- Single-staff-system warning path.
- Cross-staff barline fallback (the primary path is always taken on both fixtures and the sample).
- Ledger-line false positives from beams.
- Dense chords, beamed groups, rests, dots, text.
- Clef matching on a font other than Segoe UI Symbol (no Bravura fixture).
- A clef change in the middle of a system; only the staff-start clef is examined.
- Key signatures (not modeled; a busy key signature adjacent to the clef is untested).
- Very low/high resolution beyond `u` = 12/16/24 for geometry and `u` = 6/16 for clefs.
- Any Phase 04+ behaviour (not implemented).
- End-to-end `annotate_sheet_music()` (does not exist).

---

## 8. Known Issues and Limitations

### 8.1. Verified Issues

These were confirmed from the files or from live execution.

- `README.md` does not exist.
- The project is not a Git repository; `git status` fails and there is no `.gitignore`.
- `requirements.txt` is unpinned and omits Pillow, although Pillow is installed via Matplotlib.
- `DetectionConfig.threshold` and `DetectionConfig.use_otsu` are not consumed by any module.
- `tests/conftest.py` does not exist, despite being listed in the plan.
- `annotate_sheet_music()` and all Phase 04–09 modules do not exist.
- After Phase 02, `StaffGeometry.clef` is `None` and `clef_source` is `"unknown"`; Phase 03 is what fills them in.
- Clef NCC scores on the real sample are low in absolute terms (bass 0.265–0.317, treble 0.396–0.416) because the templates come from a different font than the printed score. Classification relies on the ≈0.12–0.33 class margin.
- `clef_min_score = 0.25` sits only 0.015 below the lowest real bass score (staff 10, 0.265); the value is provisional.
- Clef identification only inspects the staff start. A clef change mid-system would be ignored.
- Key signatures are not detected, so a dense key signature near the clef is not explicitly excluded from the search region (the ≤ `4u` start limit is the only guard).
- Ledger detection returns 119 segments on the sample; it is heuristic and unvalidated.
- `main.py` has hard-coded paths, no CLI arguments, and blocks on `plt.show()`.
- The sample has **no key signature** and only a few inline accidentals. Visual inspection confirmed at least one sharp (`♯`) in the bass staff of system 2 (roughly x≈240, y≈305); no exhaustive accidental inventory exists, so a dedicated fixture is still required for Phase 06.
- The sample is low resolution: `u` = 6 px, 1 px staff lines, roughly 8 × 6 px noteheads.

### 8.2. Documentation Drift in `to-do.md`

Verified contradictions between the roadmap text and the implementation:

- D1 says `u` is measured **per staff**; the code measures one page-wide `u`.
- D3 says barlines use a vertical `1 × 3u` opening with height ≥ 4u; the code uses **column coverage ≥ 0.85** over the system band.
- D3 says ledger lines are short runs `< 8u`; the code uses **1.8u–4.5u**.
- D7 lists modules and directories that do not exist yet (pipeline, conftest; the clef templates now exist).
- Phase 03 says "Build G-clef and F-clef templates at the measured `u`"; the implementation builds canonical 128 px templates once and normalizes every glyph instead.
- `to-do.md` states the sample has "no accidentals" (sections 1.6 and 7). Visual inspection shows at least one sharp in the system-2 bass staff, so the roadmap's claim is inaccurate; `to-do.md` should be corrected when Phase 06 starts.

The implementation is authoritative. Update the roadmap when those areas are touched.

### 8.3. Potential Risks (not observed, but plausible)

- A system with three staves (organ-style) or an odd staff count is paired incorrectly; only a warning is emitted.
- Two consecutive missing staff lines could be reconstructed at the wrong position.
- Per-staff barlines plus vertically aligned stems could still create false barlines in the fallback.
- The 3u right-edge clamp could merge a genuinely narrow final measure.
- Page-wide `u` breaks if staff sizes differ within one image.
- Ledger detection may classify short beams or beam fragments as ledger lines.
- Barline thresholds were tuned on one sample and one synthetic generator.
- Clef matching uses one font (Segoe UI Symbol); a score printed with a different music font may score below `clef_min_score` and silently fall back to the piano prior.
- The F-clef dot attachment could absorb unrelated small blobs that happen to form a ~1u vertical pair inside the search region.
- With no key-signature model, a missing clef leaves the key signature as the leftmost candidate, which will then be classified (and likely rejected) as a clef.
- `clef_conflict` only compares against the piano prior; it cannot detect a wrong classification that happens to agree with the prior.

### 8.4. Unsupported Musical Notation (Initial Scope)

Key signatures, time signatures (not interpreted), chords as harmonic units, rhythm/duration, rests, ties, slurs, articulations, dynamics, repeats (only as merged barlines), tuplets, grace notes, cross-staff notation, handwritten or photographed scores. Clef support is limited to G and F clefs at the staff start; alto/tenor (C) clefs, percussion clefs, octave-transposing clefs and mid-system clef changes are not modeled.

### 8.5. Image Quality Assumptions

- White or near-white background; dark ink.
- Reasonably uniform illumination.
- Staff lines present and mostly continuous (repair exists but is limited).
- Sharp enough for glyph work. `u` = 6 px is workable for geometry but marginal for notehead template matching; `u ≥ 8` is preferred.

---

## 9. Development Conventions

### 9.1. Observed Conventions

- **Type hints:** used in all new modules (`src/config.py`, `src/models.py`, `src/staff_detector.py`, `tests/`). `src/image_processor.py` and `main.py` are partially typed.
- **Docstrings:** module docstrings and public function docstrings with Args/Returns/Raises in the newer modules.
- **Naming:** `snake_case` functions and variables, `PascalCase` dataclasses, `_leading_underscore` for private helpers, `UPPER_CASE` for constants.
- **Configuration:** frozen dataclass + `DEFAULT_CONFIG`; thresholds in units of `u`, not raw pixels.
- **Error handling:** explicit exceptions with the offending path or reason (`FileNotFoundError`, `ValueError`, `IOError`); `RuntimeWarning` for recoverable structural anomalies.
- **Data flow:** small pure functions returning dataclasses or NumPy arrays; one module per pipeline stage.
- **Tests:** synthetic fixtures for exact assertions; `pytest.approx` for floats; `tmp_path` for file output; real sample only for structural regression tests.
- **Visualization:** overlays drawn on a copy of the original; per-system color palette; debug PNGs saved under `output/debug/`.

### 9.2. Recommended Rules for Changes

1. Keep geometric thresholds in `DetectionConfig` and in units of `u`.
2. Do not duplicate constants between modules; fix the binarization/config duplication rather than adding more.
3. Keep public functions free of I/O except explicit load/save helpers.
4. Preserve the foreground=255 convention internally; invert only when saving for viewing.
5. Add a synthetic fixture before implementing a detector.
6. Assert structural invariants (5 lines/staff, 2 staves/system, line count) in tests.
7. Document any change to a shared dataclass in both this file and `to-do.md`.

---

## 10. Next Steps

### 10.1. Next Incomplete Phase

**Phase 04 — Notehead Detection** (matches `to-do.md`; Phases 01–03 are complete).

### 10.2. Objective

Detect filled and hollow noteheads, including chords and ledger-line notes, without confusing stems, beams, rests, dots, clefs or text.

### 10.3. Expected Input

- The binary image from `preprocess_image()`.
- A `PageGeometry` from `detect_staff_geometry()` with clef metadata from `detect_clefs()`, giving per staff:
  - `bbox`, `line_y` (5 lines), `staff_space` (`u`),
  - `position`, `clef`, `measures`, `system_id`,
  - `ledger_lines` (heuristic, not yet reliable).

### 10.4. Expected Output

For every detected notehead, at minimum:

- page-space center `(x, y)`,
- bounding box and confidence,
- `staff_id` / `system_id`,
- measure index,
- filled vs. hollow (whole-note) class.

Downstream, Phase 05 converts `y` to a pitch using the staff's clef (treble bottom line E4, bass bottom line G2).

### 10.5. Dependencies on Completed Work

- Phase 01 binary image with preserved staff lines (threshold 200).
- Phase 02 staff/system geometry, `u`, measures and ledger lines.
- Phase 03 `clef` on every staff.
- `src/config.py` for new `notehead_*` thresholds.
- `tests/fixtures.py` — must gain notehead drawing helpers (none exist yet).

### 10.6. Proposed Implementation Direction (not implemented)

1. Work on a **separate** line-removed image; keep the original binary for reference and for restoring notehead pixels that overlap staff lines.
2. Reuse the Phase 03 coverage-based line removal idea, but expand it horizontally over whole measures and restore notehead-shaped gaps instead of closing blindly.
3. Detect noteheads by NCC against filled and hollow templates normalized to the measured `u`, followed by non-maximum suppression at ≈ `0.8u`.
4. Validate candidates using component geometry (width ≈ 1.2–1.6u, height ≈ 1u) and fill ratio; reject stems, beams, rests, dots, clefs, barlines and text by size/shape/position.
5. Handle chords by allowing multiple detections at nearly the same `x` with different `y`; do not merge them.
6. Assign each notehead to the staff whose `top`/`bottom` band contains its center (with ledger tolerance), then sort left to right per measure.
7. Draw boxes and centers, and save `output/debug/detected_noteheads.png`.

### 10.7. Key Challenges to Investigate

- At `u` = 6 px a notehead is only ≈ 8 × 6 px, so template matching and NMS are coarse and stems/beams dominate.
- Removing staff lines cuts noteheads in half; the restoration step is the critical part.
- Chords stacked at a second share almost the same `x` and may touch, becoming one component.
- Beams and stems create elongated components that must not be mistaken for notes.
- Whole notes (hollow) look like thick rings and are small at this resolution.
- The sample's ledger detection is noisy (119 segments), so ledger lines cannot yet be trusted as a filter.
- Acceptance requires ≥ 95% recall on synthetic fixtures **and** zero stems/beams/rests/dots/clefs/text reported as noteheads.

**Do not start Phase 04 until the Phase 03 report is accepted.**

---

## 11. Commands and Environment

### 11.1. Environment (verified)

- OS shell: Windows PowerShell.
- Virtual environment: `.venv/`.
- Python: 3.12.7.
- pip: 24.2.
- Activation script exists: `.venv\Scripts\Activate.ps1`.

### 11.2. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 11.3. Install Dependencies

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Note: `requirements.txt` does not declare Pillow; it is currently present only because Matplotlib depends on it.

### 11.4. Run the Full Demo (Phases 01–03)

```powershell
.venv\Scripts\python.exe main.py
```

This prints the page/staff/clef report, writes `output/binary.png`, `output/debug/staff_geometry.png` and `output/debug/clefs.png`, then opens a 5-panel Matplotlib window (preprocessing row plus staff and clef overlays); close the window to exit. Headless:

```powershell
$env:MPLBACKEND = "Agg"; .venv\Scripts\python.exe main.py
```

Verified output (abridged):

```
Page: 717x861 px, staff spacing u=6.00 px
Systems: 5, staves: 10, staff lines: 50

Staff 1 (system 1, upper)
  line y: 112.5, 118.5, 124.5, 130.5, 136.5
  clef: treble
  source: template
  conflict: no
  confidence: 0.412
...
Clefs: 5 treble, 5 bass, 0 prior, 0 unresolved, 0 conflicts
Staff overlay: output\debug\staff_geometry.png
Clef overlay: output\debug\clefs.png
```

### 11.5. Run the Phase 02 Demo

```powershell
.venv\Scripts\python.exe -m src.staff_detector
.venv\Scripts\python.exe -m src.staff_detector samples/score.png output/debug/staff_geometry.png
```

It prints a page summary and writes the overlay PNG.

Verified summary:

```
page 717x861
u=6.00px
systems=5
staves=10
lines=50
  S1: upper+lower, measures=3, barlines=4
  S2: upper+lower, measures=6, barlines=7
  S3: upper+lower, measures=5, barlines=6
  S4: upper+lower, measures=5, barlines=6
  S5: upper+lower, measures=5, barlines=6
```

### 11.6. Run the Phase 03 Demo

```powershell
.venv\Scripts\python.exe -m src.clef_detector
.venv\Scripts\python.exe -m src.clef_detector samples/score.png output/debug/clefs.png
```

It prints one record per staff and writes the overlay PNG.

Verified summary (first four rows):

```
{'staff_id': 1, 'system_id': 1, 'position': 'upper', 'clef': 'treble', 'confidence': 0.412, 'source': 'template', 'conflict': False}
{'staff_id': 2, 'system_id': 1, 'position': 'lower', 'clef': 'bass', 'confidence': 0.317, 'source': 'template', 'conflict': False}
{'staff_id': 3, 'system_id': 2, 'position': 'upper', 'clef': 'treble', 'confidence': 0.416, 'source': 'template', 'conflict': False}
{'staff_id': 4, 'system_id': 2, 'position': 'lower', 'clef': 'bass', 'confidence': 0.317, 'source': 'template', 'conflict': False}
```

All 10 staves are assigned by template matching with `conflict=False`.

### 11.7. Regenerate the Clef Templates

```powershell
.venv\Scripts\python.exe tools\generate_clef_templates.py
.venv\Scripts\python.exe tools\generate_clef_templates.py --font C:/Windows/Fonts/seguisym.ttf --size 128
```

Writes `src/templates/clef_treble.png` and `clef_bass.png`. Not needed at runtime.

### 11.8. Run Tests

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m pytest -v
```

Verified result: 37 passed in 0.50 s.

---

## 12. Instructions for Future AI Sessions

1. **Read `PROJECT_CONTEXT.md` first.**
2. **Read `to-do.md`** to understand the current phase and remaining work.
3. **Inspect the actual source files** before changing anything. This document describes the verified state, but code is authoritative.
4. **Never assume documented behaviour exists** without checking the implementation. In particular, `annotate_sheet_music()` does not exist yet.
5. **Do not rewrite working code unnecessarily.** Phases 01–03 pass their tests.
6. **Preserve the existing architecture** unless there is a justified reason: `config.py`, `models.py`, `image_processor.py`, `staff_detector.py`, `clef_detector.py`, and one test module per stage.
7. **Explain complex computer vision algorithms before implementing them** (kernel sizes, coordinate conventions, failure modes).
8. **Write tests for new functionality**, preferably with a synthetic fixture and exact assertions.
9. **Run the complete test suite after changes** (`python -m pytest`) and report the real count.
10. **Update both `PROJECT_CONTEXT.md` and `to-do.md` when completing a phase.**

Additional reminders:

- Internal binary convention is foreground = 255.
- All new geometry thresholds must be expressed in units of `u` and placed in `DetectionConfig`.
- Do not modify `samples/score.png`.
- Keep debug output under `output/debug/`.
- If you change `DetectionConfig`, update the table in Section 6.
- If you change the public API of a module, update Section 3.
- If you add a test, add it to the coverage table in Section 7.

---

## Verification Notes (for this document)

**Verified against the live project:**

- All source files and their contents (Sections 3, 5, 6), including `src/clef_detector.py`, `tools/generate_clef_templates.py` and the shipped templates.
- `pytest` collection and result: **37 passed in 0.50 s**.
- Python and dependency versions.
- Sample and output image dimensions.
- Absence of `README.md`, `tests/conftest.py`, `.gitignore`, and Git metadata.
- Sample geometry: 5 systems, 10 staves, 50 lines, `u` = 6, measures `[3, 6, 5, 5, 5]`.
- Sample clefs: 10/10 assigned by template matching (`clef_source="template"`, no conflicts); confidence 0.265–0.416.
- That `DetectionConfig.threshold` and `use_otsu` are not read anywhere.
- That `StaffGeometry.clef` remains `None` and `clef_source` remains `"unknown"` after Phase 02 (Phase 03 fills them in).
- That the Python runtime does not require a font: only the PNG templates are read.

**Not verifiable from the repository:**

- Whether `main.py` renders correctly on every machine (it requires a GUI backend; not executed during documentation because it blocks on `plt.show()`).
- The complete printed content of the score: the title, tempo marking, system numbers, time signature and the confirmed sharp are visible, but the full accidental inventory was not enumerated.
- Accuracy of ledger-line detection (no ground truth).
- Clef classification on scores printed with a different music font (only Segoe-rendered templates exist).
- Behaviour on real scores other than `samples/score.png` (none provided).
- Whether the original source of `samples/score.png` can be re-rendered at higher resolution.

No secrets or credentials are present in the inspected files.
